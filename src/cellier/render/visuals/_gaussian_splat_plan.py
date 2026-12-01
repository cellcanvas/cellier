"""Which bricks of localizations a view wants, in load order.

The image visual's model: a coarse backstop, a stage one level coarser than
the target, then the target, nearest first.  On top of the image's:

- the whole coarsest level of the steps shown is always loaded;
- a brick is several pages, and a plan is cut by rows as well as pages;
- a parallel view draws one uniform level, the finest whose rows and pages
  fit.

Distances are measured in the rendered frame, so data with other units along
one axis are planned as they look.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from cellier.render._backstop import backstop_level
from cellier.render._level_of_detail import (
    select_level_orthographic,
    select_levels_from_cache,
)
from cellier.render.scheduling import ChunkClass
from cellier.render.visuals._chunked import fit_classes
from cellier.render.visuals._gaussian_splat_index import (
    PAGE_SHIFT,
    GaussianSplatIndex,
    boxes_meet_planes,
)

if TYPE_CHECKING:
    from cellier.data.gaussian_splat._grid import GaussianSplatGrid
    from cellier.visuals._loading import ProgressiveLoadingConfig


class GaussianSplatView(NamedTuple):
    """One view, as the planner needs it.

    Attributes
    ----------
    rendered_from_data : np.ndarray
        ``(4, 4)``: data frame (downsampled axes about the grid's centre) to
        rendered ``(x, y, z)``.  A 2D view flattens it.
    planes : np.ndarray or None
        ``(m, 4)`` half-spaces of the view in the data frame; ``None`` culls
        nothing.
    clips : np.ndarray
        ``(m, 4)`` further half-spaces in the data frame (clipping planes, a
        slab).
    eye : np.ndarray
        ``(3,)`` rendered: the camera, or the middle of a 2D view.
    focal_px : float or None
        Pixels per unit of (size / distance) under perspective; ``None`` for a
        parallel view.
    world_per_px : float
        Rendered units a pixel spans, in a parallel view.
    """

    rendered_from_data: np.ndarray
    planes: np.ndarray | None
    clips: np.ndarray
    eye: np.ndarray
    focal_px: float | None
    world_per_px: float


class GaussianSplatPlan(NamedTuple):
    """What is wanted, and what may draw.

    Attributes
    ----------
    keys, cls, slice_ids : np.ndarray
        The desired set's columns, one entry per page, in load order.
    shown : np.ndarray
        Per series, whether it is on screen.
    coarse, target : list[np.ndarray]
        Per level, a bool per brick.
    seen : np.ndarray
        Per cell, whether it is in the view it was planned for.
    eye : np.ndarray
        Where distances are measured from, rendered.
    view : GaussianSplatView
        The view.
    n_truncated_target, n_truncated_backstop, n_truncated_intermediate : int
        Pages dropped.
    target_cut_by_pool : bool
        The pool, and not ``max_rows``, cut the target.
    backstop_only : bool
        No stage and no target were planned.
    """

    keys: np.ndarray
    cls: np.ndarray
    slice_ids: np.ndarray
    shown: np.ndarray
    coarse: list[np.ndarray]
    target: list[np.ndarray]
    seen: np.ndarray
    eye: np.ndarray
    view: GaussianSplatView
    n_truncated_target: int
    n_truncated_backstop: int
    n_truncated_intermediate: int
    target_cut_by_pool: bool
    backstop_only: bool


class GaussianSplatPlanner:
    """Plans views of one store.

    Parameters
    ----------
    index : GaussianSplatIndex
        The store's bricks.
    grid : GaussianSplatGrid
        Where they are.
    """

    def __init__(self, index: GaussianSplatIndex, grid: GaussianSplatGrid) -> None:
        self.index = index
        base = np.ones(3)
        corner = np.zeros(3)
        nominal = np.zeros(3)
        n = index.n_axes
        base[:n] = grid.base
        corner[:n] = grid.origin - grid.centre
        nominal[:n] = grid.nominal
        self._nominal = nominal
        self._base = np.where(nominal > 0, base, 0.0)
        #: Per level, brick middles in the data frame and their half size.
        self.middles: list[np.ndarray] = []
        self.halves: list[np.ndarray] = []
        for level in range(index.n_levels):
            size = self._base * 2.0**level
            places = np.zeros((len(index.grid[level]), 3))
            places[:, :n] = index.grid[level]
            self.middles.append(corner + (places + 0.5) * size)
            self.halves.append(size / 2)

    def cell_world(self, rendered_from_data: np.ndarray) -> float:
        """The longest edge of a nominal cell, rendered."""
        edges = np.asarray(rendered_from_data)[:3, :3] * self._nominal
        return float(np.linalg.norm(edges, axis=0).max())

    def _distance(self, view: GaussianSplatView, level: int, bricks: np.ndarray):
        m = view.rendered_from_data
        centres = self.middles[level][bricks] @ m[:3, :3].T + m[:3, 3]
        return np.linalg.norm(centres - view.eye, axis=1)

    def _nearest_first(self, view, level: int, bricks: np.ndarray) -> np.ndarray:
        order = np.argsort(self._distance(view, level, bricks), kind="stable")
        return bricks[order]

    def in_view(
        self, view: GaussianSplatView, level: int, shown: np.ndarray
    ) -> np.ndarray:
        """Per brick of *level*: shown, in the view, not clipped away."""
        out = shown[self.index.series[level]]
        planes = [view.clips] if view.planes is None else [view.planes, view.clips]
        for rows in planes:
            if len(rows):
                out = out & boxes_meet_planes(
                    self.middles[level], self.halves[level], rows
                )
        return out

    def seen_cells(self, view: GaussianSplatView, shown: np.ndarray) -> np.ndarray:
        """Per cell: shown, in the view, not clipped away."""
        return self.in_view(view, 0, shown)

    def _select_perspective(self, view, shown, bias: float) -> list[tuple]:
        """``(level, brick)`` rows by distance, each in view, unsorted."""
        index = self.index
        m = view.rendered_from_data
        grids, keep = [], []
        for level in range(index.n_levels):
            mask = self.in_view(view, level, shown)
            centres = self.middles[level] @ m[:3, :3].T + m[:3, 3]
            n = len(centres)
            grids.append(
                {
                    "arr": np.column_stack([np.full(n, level), np.arange(n)]),
                    "centres": centres,
                    "half_extents": np.abs(m[:3, :3]) @ self.halves[level],
                }
            )
            keep.append(mask)
        cell = self.cell_world(m)
        bands = [
            cell * 2.0**level * view.focal_px / (2.0 * bias)
            for level in range(1, index.n_levels)
        ]
        arr = select_levels_from_cache(
            grids, index.n_levels, view.eye, thresholds=bands, keep=keep
        )
        arr = np.asarray(arr, np.int64)[:, :2].reshape(-1, 2)
        distance = np.zeros(len(arr))
        for level in np.unique(arr[:, 0]).tolist():
            mine = arr[:, 0] == level
            distance[mine] = self._distance(view, level, arr[mine, 1])
        return arr[np.argsort(distance, kind="stable")]

    def _whole_level(self, view, level: int, shown, *, cull: bool) -> np.ndarray:
        """Rows ``(level, brick)`` of one level, nearest first."""
        mask = (
            self.in_view(view, level, shown)
            if cull
            else shown[self.index.series[level]]
        )
        bricks = self._nearest_first(view, level, np.flatnonzero(mask))
        return np.column_stack([np.full(len(bricks), level), bricks])

    def parents(self, rows: np.ndarray, offset: int) -> np.ndarray:
        """Rows *offset* levels coarser, each once, where the first child was."""
        index = self.index
        out = np.empty((0, 2), np.int64)
        places = []
        for level in np.unique(rows[:, 0]).tolist():
            if level + offset >= index.n_levels:
                continue
            at = np.flatnonzero(rows[:, 0] == level)
            bricks = rows[at, 1]
            up = index.find_bricks(
                level + offset,
                index.series[level][bricks],
                index.grid[level][bricks] >> offset,
            )
            places.append(at)
            out = np.concatenate(
                [out, np.column_stack([np.full(len(up), level + offset), up])]
            )
        if not len(out):
            return out
        out = out[np.argsort(np.concatenate(places), kind="stable")]
        _, first = np.unique(out, axis=0, return_index=True)
        return out[np.sort(first)]

    def plan(
        self,
        view: GaussianSplatView,
        shown: np.ndarray,
        *,
        loading: ProgressiveLoadingConfig,
        pool_pages: int,
        budget_pages: int,
        max_rows: int,
        bias: float,
        force_level: int | None,
        backstop_only: bool = False,
    ) -> GaussianSplatPlan:
        """Plan one view.

        Parameters
        ----------
        view : GaussianSplatView
            The view.
        shown : np.ndarray
            Per series, whether it is on screen.
        loading : ProgressiveLoadingConfig
            The coarse levels loaded first.
        pool_pages : int
            Pages a plan may want.
        budget_pages : int
            Pages of the GPU budget, which the shares of *loading* are of.
        max_rows : int
            Rows to aim for.
        bias : float
            Over 1 is coarser.
        force_level : int or None
            1-based level for the whole view.
        backstop_only : bool
            Plan no stage and no target.
        """
        index = self.index
        last = index.n_levels - 1
        seen = self.seen_cells(view, shown)
        cull_backstop = loading.backstop_extent == "view"
        always = self._whole_level(view, last, shown, cull=False)
        back_level = backstop_level(loading, index.n_levels) - 1
        backstop = np.empty((0, 2), np.int64)
        if back_level != last:
            backstop = self._whole_level(view, back_level, shown, cull=cull_backstop)

        def fit(target):
            stages = [
                (int(offset), _ids(self.parents(target, offset)))
                for offset in loading.intermediate_offsets
            ]
            return fit_classes(
                _ids(backstop),
                stages,
                _ids(target),
                always=_ids(always),
                size_of=lambda ids: self._pages_of(ids),
                budget=pool_pages,
                backstop_cap=int(loading.backstop_max_slot_fraction * budget_pages),
                stage_cap=int(loading.intermediate_max_slot_fraction * budget_pages),
            )

        none = np.empty((0, 2), np.int64)
        if backstop_only:
            fitted = fit(none)
        elif force_level is not None:
            level = min(max(int(force_level), 1), index.n_levels) - 1
            fitted = fit(self._whole_level(view, level, shown, cull=True))
        elif view.focal_px is not None:
            fitted = fit(self._select_perspective(view, shown, bias))
        else:
            fitted = self._fit_uniform(view, shown, seen, bias, max_rows, fit)

        cut_by_pool = fitted.n_truncated_target > 0
        coarse = self._masks(
            [fitted.always, fitted.backstop, *(ids for _, ids in fitted.stages)]
        )
        target_ids = fitted.target
        n_cut_rows = 0
        if not backstop_only:
            fitted, coarse, target_ids, n_cut_rows = self._cut_rows(
                fitted, coarse, seen, max_rows
            )

        # A brick that is wanted as backstop or stage and as target paints
        # with the target; the one key keeps the more urgent class.
        overlap = self._masks([fitted.target_overlap])
        target = self._masks([target_ids])
        if not n_cut_rows:
            target = [a | b for a, b in zip(target, overlap, strict=True)]

        blocks = [
            (fitted.always, int(ChunkClass.BACKSTOP)),
            (fitted.backstop, int(ChunkClass.BACKSTOP)),
            *((ids, offset) for offset, ids in fitted.stages),
            (target_ids, int(ChunkClass.TARGET)),
        ]
        keys, cls, slice_ids = [], [], []
        for ids, value in blocks:
            page_keys, series = self._expand(ids)
            keys.append(page_keys)
            cls.append(np.full(len(page_keys), value, np.uint8))
            slice_ids.append(series)
        return GaussianSplatPlan(
            keys=np.concatenate(keys),
            cls=np.concatenate(cls),
            slice_ids=np.concatenate(slice_ids),
            shown=shown,
            coarse=coarse,
            target=target,
            seen=seen,
            eye=np.asarray(view.eye, np.float64),
            view=view,
            n_truncated_target=int(fitted.n_truncated_target + n_cut_rows),
            n_truncated_backstop=int(fitted.n_truncated_backstop),
            n_truncated_intermediate=int(fitted.n_truncated_stages),
            target_cut_by_pool=cut_by_pool,
            backstop_only=backstop_only,
        )

    def _fit_uniform(self, view, shown, seen, bias, max_rows, fit):
        """One level for a parallel view, coarser until it fits."""
        index = self.index
        ratio = view.world_per_px / max(self.cell_world(view.rendered_from_data), 1e-30)
        scales = [2.0**level for level in range(index.n_levels)]
        level = select_level_orthographic(scales, ratio, bias) - 1
        while True:
            fitted = fit(self._whole_level(view, level, shown, cull=True))
            rows = float(index.estimate[level][seen].sum())
            fits = rows <= max_rows and not fitted.n_truncated_target
            if fits or level == index.n_levels - 1:
                return fitted
            level += 1

    def _cut_rows(self, fitted, coarse, seen, max_rows):
        """Cut the target, then the stages, to *max_rows*, nearest first."""
        index = self.index
        overlap = self._masks([fitted.target_overlap])
        target_ids = fitted.target

        def rows(masks, n):
            target = self._masks([target_ids[:n]])
            if n == len(target_ids):
                target = [a | b for a, b in zip(target, overlap, strict=True)]
            return index.rows(index.paint(masks, target), seen)

        whole = rows(coarse, len(target_ids))
        # Far out the backstop can be finer than the target: cutting the
        # target would then add rows.
        if whole <= max_rows or rows(coarse, 0) >= whole:
            return fitted, coarse, target_ids, 0
        n = _most(len(target_ids), lambda k: rows(coarse, k) <= max_rows)
        dropped = int(self._pages_of(target_ids[n:]).sum())
        if n == 0 and rows(coarse, 0) > max_rows and fitted.stages:
            flat = [(offset, i) for offset, ids in fitted.stages for i in ids.tolist()]

            def stage_masks(k):
                return self._masks(
                    [
                        fitted.always,
                        fitted.backstop,
                        np.array([i for _, i in flat[:k]], np.int64),
                    ]
                )

            k = _most(len(flat), lambda k: rows(stage_masks(k), 0) <= max_rows)
            coarse = stage_masks(k)
            stages = [
                (offset, np.array([i for o, i in flat[:k] if o == offset], np.int64))
                for offset, _ in fitted.stages
            ]
            fitted = fitted._replace(stages=stages)
        return fitted, coarse, target_ids[:n], dropped

    # -- brick ids: level and brick in one int64 -----------------------------

    def _pages_of(self, ids: np.ndarray) -> np.ndarray:
        out = np.zeros(len(ids), np.int64)
        level, brick = ids >> 40, ids & _BRICK_BITS
        for k in np.unique(level).tolist():
            mine = level == k
            out[mine] = self.index.pages[k][brick[mine]]
        return out

    def _masks(self, groups: list[np.ndarray]) -> list[np.ndarray]:
        masks = self.index.empty_masks()
        for ids in groups:
            level, brick = ids >> 40, ids & _BRICK_BITS
            for k in np.unique(level).tolist():
                masks[k][brick[level == k]] = True
        return masks

    def _expand(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(page keys, series)`` of bricks, in order."""
        level, brick = ids >> 40, ids & _BRICK_BITS
        brick_keys = np.zeros(len(ids), np.int64)
        series = np.zeros(len(ids), np.int64)
        pages = self._pages_of(ids)
        for k in np.unique(level).tolist():
            mine = level == k
            brick_keys[mine] = self.index.brick_keys[k][brick[mine]]
            series[mine] = self.index.series[k][brick[mine]]
        first = np.repeat(np.cumsum(pages) - pages, pages)
        page = np.arange(int(pages.sum())) - first
        return (
            np.repeat(brick_keys, pages) | (page << PAGE_SHIFT),
            np.repeat(series, pages).astype(np.int32),
        )


_BRICK_BITS = (1 << 40) - 1


def _ids(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, np.int64).reshape(-1, 2)
    return (rows[:, 0] << 40) | rows[:, 1]


def _most(n: int, fits) -> int:
    """The largest ``k <= n`` that fits, for a rule that fails from some k on."""
    low, high = 0, n + 1
    while high - low > 1:
        middle = (low + high) // 2
        if fits(middle):
            low = middle
        else:
            high = middle
    return low
