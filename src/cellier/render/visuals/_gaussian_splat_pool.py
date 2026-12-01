"""The GPU pages of a Gaussian splat visual, and what is drawn from them.

A page is one scheduler slot: 4,096 rows of one brick in one vertex buffer.  A
brick draws only when all its pages are here.  Which level draws a region is
decided per base cell (`GaussianSplatIndex.paint`), and a draw is a list of
runs of rows, cut to the view of each canvas by the node itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
import wgpu
from pygfx.renderers.wgpu.engine.shared import get_shared

from cellier.data.gaussian_splat._grid import PAGE_ROWS
from cellier.data.gaussian_splat._requests import (
    GaussianSplatPage,
    GaussianSplatPageRequest,
)
from cellier.render._splats import INSTANCE_DTYPE, SplatNode
from cellier.render.block_cache._image_residency import new_cache_id
from cellier.render.scheduling._types import CachePolicy, ChunkState
from cellier.render.visuals._gaussian_splat_index import (
    GaussianSplatIndex,
    boxes_meet_planes,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from cellier.render.scheduling import RegistryView
    from cellier.render.visuals._gaussian_splat_plan import (
        GaussianSplatPlan,
        GaussianSplatPlanner,
    )

#: Bytes of one page on the GPU.
PAGE_BYTES: int = PAGE_ROWS * INSTANCE_DTYPE.itemsize

#: How far outside the view, as a share of its half width, a splat's mean may
#: be and still be drawn for the pixels its smallest footprint adds.
_VIEW_MARGIN = 0.01


def page_instances(page: GaussianSplatPage, channel: int) -> np.ndarray:
    """A page's rows as instances of the splat shader."""
    n, d = page.positions.shape
    out = np.zeros(n, INSTANCE_DTYPE)
    out["position"][:, :d] = page.positions
    out["weight"] = page.weight
    c = page.covariance
    if d == 3:
        out["cov_a"] = c[:, :4]
        out["cov_b"] = c[:, 4:]
    else:
        out["cov_a"][:, 0] = c[:, 0]
        out["cov_a"][:, 1] = c[:, 1]
        out["cov_a"][:, 3] = c[:, 2]
    out["color"] = 255
    out["channel"] = channel
    return out


def clip_planes_of(matrix: np.ndarray, margin: float = _VIEW_MARGIN) -> np.ndarray:
    """The six half-spaces of a clip matrix, inward; the sides a little wide."""
    m = np.asarray(matrix, np.float64)
    w = m[3] * (1.0 + margin)
    return np.stack([w + m[0], w - m[0], w + m[1], w - m[1], m[2], m[3] - m[2]])


class GaussianSplatNode(SplatNode):
    """A splat node that draws the painted cells a view can see."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.camera_motion: str = "half_resolution"
        self._paintings: dict[bool, _Painting] = {}

    def set_paintings(self, full: _Painting, coarse: _Painting) -> None:
        """What to draw, and what to draw of it while the camera moves."""
        self._paintings = {False: full, True: coarse}
        self.runs = ((0, 1),) if len(full.first) else ()

    def painting(self, *, camera_moving: bool) -> _Painting | None:
        """The painting a view draws now."""
        coarse = camera_moving and self.camera_motion == "coarse"
        return self._paintings.get(coarse)

    def runs_in_view(
        self, clip_from_data: np.ndarray, *, camera_moving: bool
    ) -> Sequence[tuple[int, int]]:
        """The runs of rows whose splats can reach the view."""
        painting = self.painting(camera_moving=camera_moving)
        if painting is None or not len(painting.first):
            return ()
        seen = boxes_meet_planes(
            painting.middle, self.reach(painting), clip_planes_of(clip_from_data)
        )
        return join_runs(painting.first[seen], painting.count[seen])

    def runs_at_pixel(
        self,
        clip_from_data: np.ndarray,
        pixel: tuple[int, int],
        size: tuple[int, int],
        *,
        camera_moving: bool,
    ) -> Sequence[tuple[int, int]]:
        """The runs of rows whose splats can light a pixel."""
        painting = self.painting(camera_moving=camera_moving)
        if painting is None or not len(painting.first):
            return ()
        m = np.asarray(clip_from_data, np.float64)
        # The floor widens a splat by at most this many pixels.
        grow = 0.5 + self.cutoff * self.floor_px
        x, y = pixel[0] + 0.5, pixel[1] + 0.5
        left = 2 * (x - grow) / size[0] - 1
        right = 2 * (x + grow) / size[0] - 1
        down = 1 - 2 * (y + grow) / size[1]
        up = 1 - 2 * (y - grow) / size[1]
        reach = self.reach(painting) - painting.half
        # How far below a box's nearest corner its splats reach in depth.  A
        # footprint is linearised at its mean, so near the camera it can be
        # larger than its splat; very near it has no bound.
        w = np.abs(m[3, :3])
        nearest = painting.middle @ m[3, :3] + m[3, 3] - painting.half @ w
        deep = reach @ w
        unbounded = nearest <= 2 * deep
        factor = np.where(
            unbounded, 1.0, nearest / np.where(unbounded, 1.0, nearest - deep)
        )
        half = painting.half + factor[:, None] * reach
        planes = np.stack(
            [
                m[0] - left * m[3],
                right * m[3] - m[0],
                m[1] - down * m[3],
                up * m[3] - m[1],
            ]
        )
        seen = boxes_meet_planes(painting.middle, half, planes) | unbounded
        return join_runs(painting.first[seen], painting.count[seen])

    def reach(self, painting: _Painting) -> np.ndarray:
        """Half sizes of the boxes the painting's splats can reach."""
        variance = painting.variance + np.asarray(self.extra_variance)
        return painting.half + self.cutoff * np.sqrt(variance)


class _Painting:
    """Segments of rows in instance order, and the boxes they lie in.

    Attributes
    ----------
    first, count : np.ndarray
        Instances.
    cell : np.ndarray
        The cell of each segment.
    level : np.ndarray
        Its level.
    middle, half : np.ndarray
        ``(n, 3)`` and ``(3,)``: the cell's box in the data frame.
    variance : np.ndarray
        ``(n, 3)``: the largest variance in its brick.
    """

    __slots__ = ("cell", "count", "first", "half", "level", "middle", "variance")

    def __init__(self, first, count, cell, level, middle, half, variance) -> None:
        self.first = first
        self.count = count
        self.cell = cell
        self.level = level
        self.middle = middle
        self.half = half
        self.variance = variance


def join_runs(first: np.ndarray, count: np.ndarray) -> list[tuple[int, int]]:
    """Touching runs joined; *first* ascends."""
    if not len(first):
        return []
    new = np.ones(len(first), bool)
    new[1:] = first[1:] != (first + count)[:-1]
    at = np.flatnonzero(new)
    total = np.add.reduceat(count, at)
    return list(zip(first[at].tolist(), total.tolist(), strict=True))


class GaussianSplatPool:
    """The scheduler's adapter for a visual's pages.

    Parameters
    ----------
    index : GaussianSplatIndex
        The store's bricks.
    planner : GaussianSplatPlanner
        Where they are.
    node : GaussianSplatNode
        Draws from the pool.
    budget_pages : int
        Pages of the GPU budget; the pool is this, or the whole store where
        that is less.
    on_paint : Callable[[], None] or None
        Called after what is drawn has changed.
    """

    policy = CachePolicy()

    def __init__(
        self,
        index: GaussianSplatIndex,
        planner: GaussianSplatPlanner,
        node: GaussianSplatNode,
        budget_pages: int,
        on_paint: Callable[[], None] | None = None,
    ) -> None:
        self.index = index
        self.planner = planner
        self.node = node
        self.budget_pages = budget_pages
        self.max_rows = 0
        self.cache_id = new_cache_id()
        # One slot more than may be wanted: the scheduler needs a free one
        # while it commits.
        self.n_slots = max(2, min(budget_pages, index.total_pages + 1))
        self._on_paint = on_paint
        self._device = get_shared().device
        self.buffer = self._device.create_buffer(
            size=self.n_slots * PAGE_BYTES,
            usage=wgpu.BufferUsage.VERTEX
            | wgpu.BufferUsage.COPY_DST
            | wgpu.BufferUsage.COPY_SRC,
        )
        node._instances = self.buffer
        self.slot_key = np.full(self.n_slots, -1, np.int64)
        #: Per slot, ``(n, 3)`` rows ``(cell, first instance, count)``.
        self._segments: list[np.ndarray | None] = [None] * self.n_slots
        self._segment_level = np.zeros(self.n_slots, np.int64)
        self.plan: GaussianSplatPlan | None = None
        self.present: list[np.ndarray] = index.empty_masks()
        self.complete = False
        self._table: np.ndarray = np.zeros((0, 4), np.int64)
        #: Counts of the last painting, for logs and tests.
        self.stats: dict[str, int] = {}

    @property
    def pool_pages(self) -> int:
        """Pages a plan may want."""
        return self.n_slots - 1

    def close(self) -> None:
        """Forget the pages.  The node frees the buffer."""
        self._segments = [None] * self.n_slots
        self._table = np.zeros((0, 4), np.int64)

    # -- the scheduler's side -----------------------------------------------

    def build_request(self, keys: np.ndarray) -> list[GaussianSplatPageRequest]:
        """One store request per key."""
        level, brick, page = self.index.unpack(keys)
        slice_request_id = uuid4()
        return [
            GaussianSplatPageRequest(slice_request_id, uuid4(), k, b, p)
            for k, b, p in zip(
                level.tolist(), brick.tolist(), page.tolist(), strict=True
            )
        ]

    def write(self, slot: int, key: int, data: GaussianSplatPage) -> None:
        """Upload a page."""
        series = int(self.index.series[data.level][data.brick])
        instances = page_instances(data, series // self.index.n_steps)
        self._device.queue.write_buffer(self.buffer, slot * PAGE_BYTES, instances)
        cells = self.index.find_cells(series, data.base_cells)
        starts = np.asarray(data.base_starts, np.int64)
        counts = np.diff(np.append(starts, data.n_rows))
        self._segments[slot] = np.column_stack(
            [cells, slot * PAGE_ROWS + starts, counts]
        )
        self._segment_level[slot] = data.level
        self.slot_key[slot] = key

    def rebuild_draw(self, view: RegistryView) -> None:
        """Paint again from what is resident."""
        resident = view.state == ChunkState.RESIDENT
        slots = view.slot[resident]
        level, brick, _ = self.index.unpack(view.key[resident])
        present = []
        for k in range(self.index.n_levels):
            n_here = np.bincount(brick[level == k], minlength=len(self.index.counts[k]))
            present.append(n_here == self.index.pages[k])
        self.present = present
        self.complete = bool(view.complete)
        parts = [
            np.column_stack(
                [
                    self._segments[slot],
                    np.full(len(self._segments[slot]), self._segment_level[slot]),
                ]
            )
            for slot in np.sort(slots).tolist()
            if self._segments[slot] is not None
        ]
        self._table = np.concatenate(parts) if parts else np.zeros((0, 4), np.int64)
        self.paint()

    def keys_in_region(self, keys: np.ndarray, region: Any) -> np.ndarray:
        """Every key: a Gaussian splat store has no regions to invalidate."""
        return np.ones(len(keys), bool)

    # -- painting -----------------------------------------------------------

    def set_plan(self, plan: GaussianSplatPlan) -> None:
        """Adopt the plan whose pages are about to be asked for."""
        self.plan = plan

    def release(self) -> None:
        """Draw nothing until the next plan."""
        self.plan = None
        self.paint()

    def paint(self) -> None:
        """Decide which level draws each cell, and hand the node its runs."""
        index, plan = self.index, self.plan
        if plan is None:
            nothing = self._painting(np.full(index.n_cells, -1, np.int64))
            self.node.set_paintings(nothing, nothing)
            self._painted()
            return
        coarse, target, kept = [], [], []
        for k in range(index.n_levels):
            here = self.present[k] & plan.shown[index.series[k]]
            is_target = here & plan.target[k]
            is_coarse = here & plan.coarse[k] & ~is_target
            target.append(is_target)
            coarse.append(is_coarse)
            kept.append(here & ~is_target & ~is_coarse)
        painted = index.paint(coarse, target)
        n_kept = 0
        if not self.complete:
            painted, n_kept = self._with_kept(coarse, target, kept, painted)
        moving = index.paint(coarse)
        # A cell no coarse brick holds yet keeps what is drawn, and so does one
        # whose target is the coarser: far out that is so of the backstop.
        moving = np.where(moving < painted, painted, moving)
        full = self._painting(painted)
        self.node.set_paintings(full, self._painting(moving))
        self.stats = {
            "rows": int(full.count.sum()),
            "kept": n_kept,
            "complete": int(self.complete),
        }
        self._painted()

    def _painted(self) -> None:
        if self._on_paint is not None:
            self._on_paint()

    def _with_kept(self, coarse, target, kept, painted):
        """Paint earlier bricks among the coarse ones, nearest first.

        As many as *max_rows* has room for, since a plan's own bricks were cut
        to it and these come on top.
        """
        index, plan = self.index, self.plan
        rows = [(k, b) for k in range(index.n_levels) for b in np.flatnonzero(kept[k])]
        if not rows:
            return painted, 0
        rows = np.array(rows, np.int64)
        distance = np.zeros(len(rows))
        for k in np.unique(rows[:, 0]).tolist():
            mine = rows[:, 0] == k
            distance[mine] = self.planner._distance(plan.view, k, rows[mine, 1])
        rows = rows[np.argsort(distance, kind="stable")]

        def paint(n):
            masks = [mask.copy() for mask in coarse]
            for k in np.unique(rows[:n, 0]).tolist():
                masks[k][rows[:n][rows[:n, 0] == k, 1]] = True
            return index.paint(masks, target)

        everything = paint(len(rows))
        if index.rows(everything, plan.seen) <= self.max_rows:
            return everything, len(rows)
        low, high = 0, len(rows)
        while high - low > 1:
            middle = (low + high) // 2
            if index.rows(paint(middle), plan.seen) <= self.max_rows:
                low = middle
            else:
                high = middle
        return (paint(low), low) if low else (painted, 0)

    def _painting(self, painted: np.ndarray) -> _Painting:
        table = self._table
        table = table[painted[table[:, 0]] == table[:, 3]] if len(table) else table
        # A page that arrived before the rest of its brick: its cells are
        # painted only when the brick is whole, and then by it alone.
        index = self.index
        cell, level = table[:, 0], table[:, 3]
        variance = np.zeros((len(table), 3))
        for k in np.unique(level).tolist():
            mine = level == k
            variance[mine, : index.n_axes] = index.reach_variance[k][
                index.owner[k][cell[mine]]
            ]
        return _Painting(
            table[:, 1],
            table[:, 2],
            cell,
            level,
            self.planner.middles[0][cell],
            self.planner.halves[0],
            variance,
        )

    # -- picks ---------------------------------------------------------------

    def locate(self, instance: int) -> tuple[int, int, int]:
        """``(level, brick, row in the brick)`` of an instance."""
        slot, at = divmod(int(instance), PAGE_ROWS)
        if self.slot_key[slot] < 0:
            raise KeyError(f"slot {slot} holds no page")
        level, brick, page = self.index.unpack(self.slot_key[slot : slot + 1])
        return int(level[0]), int(brick[0]), int(page[0]) * PAGE_ROWS + at

    def read_instances(self, first: int, count: int) -> np.ndarray:
        """Instances read back from the GPU."""
        size = INSTANCE_DTYPE.itemsize
        raw = self._device.queue.read_buffer(self.buffer, first * size, count * size)
        return np.frombuffer(raw, INSTANCE_DTYPE)

    def level_zero_run(self, instance: int) -> tuple[int, int]:
        """The level 0 rows an instance stands for, ``(first, count)``.

        Rows are stored so that those of one base cell follow each other at
        every level, so the rows before this one in its cell tell where its
        run starts.
        """
        level, brick, row = self.locate(instance)
        index = self.index
        if level == 0:
            return int(index.starts[0][brick]) + row, 1
        slot_of = {key: slot for slot, key in enumerate(self.slot_key.tolist())}
        # The brick's segments, by where they start in it.
        segments = []
        for page, key in enumerate(index.page_keys(level, np.array([brick])).tolist()):
            slot = slot_of[key]
            segments += [
                (page * PAGE_ROWS + first - slot * PAGE_ROWS, cell, first, count)
                for cell, first, count in self._segments[slot].tolist()
            ]
        at, cell, first, _ = next(s for s in reversed(segments) if s[0] <= row)
        own = round(float(self.read_instances(first + row - at, 1)["weight"][0]))
        before = 0.0
        for start, other, first, count in segments:
            n = min(count, row - start)
            if other == cell and n > 0:
                weights = self.read_instances(first, n)["weight"]
                before += float(weights.sum(dtype=np.float64))
        start = int(index.starts[0][index.owner[0][cell]])
        return start + round(before), own
