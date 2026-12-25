"""Render visual of localizations: splats from a page pool."""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pygfx as gfx
from pygfx.renderers.wgpu.engine.shared import get_shared

from cellier.data.gaussian_splat._scale import linear_part, world_per_data
from cellier.events._events import GaussianSplatPickInfo
from cellier.render._clipping import ClippingPlanesMixin, notify_planes_placed
from cellier.render._frustum import frustum_planes_from_corners
from cellier.render._spaces import (
    affine_for_node,
    data_slice_positions,
    geometry_data_region,
)
from cellier.render._splats import (
    MAX_SPLAT_CHANNELS,
    MAX_SPLAT_CLIPS,
    SplatChannel,
    SplatRegion,
    SplatSlab,
)
from cellier.render.scheduling import DesiredSet, PlanMode
from cellier.render.visuals._aabb import box_wireframe_positions, make_aabb_line
from cellier.render.visuals._chunked import viewport_prism
from cellier.render.visuals._gaussian_splat_index import GaussianSplatIndex
from cellier.render.visuals._gaussian_splat_plan import (
    GaussianSplatPlanner,
    GaussianSplatView,
)
from cellier.render.visuals._gaussian_splat_pool import (
    PAGE_BYTES,
    GaussianSplatNode,
    GaussianSplatPool,
)
from cellier.transform import NonAffineTransformError, effective_transform

if TYPE_CHECKING:
    from collections.abc import Mapping
    from uuid import UUID

    from cellier.data.gaussian_splat._base_store import BaseMultiscaleGaussianSplatStore
    from cellier.render._requests import ReslicingRequest
    from cellier.render._spaces import RenderSpaces
    from cellier.render.scene_config import VisualRenderConfig
    from cellier.transform import BaseTransform
    from cellier.visuals._gaussian_splat import (
        GaussianSplatChannelAppearance,
        GaussianSplatHighlight,
        MultiscaleGaussianSplatVisual,
    )

_LOGGER = logging.getLogger(__name__)

#: A slab bound that stands for none, in half extents of the grid.
_UNBOUNDED = 1.0e3


class GFXMultiscaleGaussianSplatVisual(ClippingPlanesMixin):
    """Draws one `MultiscaleGaussianSplatVisual`.

    One node serves 2D and 3D views.  Rows stay in the data frame on the GPU:
    the downsampled axes in declared order, about the grid's centre.  A view
    is a matrix from there to the rendered frame, so changing the transform or
    the displayed axes reads and uploads nothing.

    Parameters
    ----------
    visual_model : MultiscaleGaussianSplatVisual
        The model.
    store : BaseMultiscaleGaussianSplatStore
        Its store.
    render_modes : set[str]
        ``{"2d"}``, ``{"3d"}`` or both.
    transform : BaseTransform
        Data to world.

    Raises
    ------
    ValueError
        If the model names channels or sigmas the store does not have, or the
        GPU cannot hold what is asked for.
    """

    chunked = True
    clipping_planes_affect_request = True

    def __init__(
        self,
        visual_model: MultiscaleGaussianSplatVisual,
        store: BaseMultiscaleGaussianSplatStore,
        render_modes: set[str],
        transform: BaseTransform,
    ) -> None:
        self.visual_model_id: UUID = visual_model.id
        self.render_modes = render_modes
        self._model = visual_model
        self._transform = effective_transform(transform)
        self._spaces: RenderSpaces | None = None
        self._closed = False
        self._displayed: tuple[int, ...] | None = None
        #: Where the sliced axes sit, data steps, from the last request.
        self._step_positions: dict[int, float] = {}
        self._steps: np.ndarray | None = None
        self._slab: SplatSlab | None = None
        self._slab_empty = False
        self._side_planes: list[np.ndarray] = []
        self._warned: set[str] = set()

        self._downsampled = tuple(store.downsampled_axes)
        self._sliced = tuple(store.sliced_axes)
        self._data_ndim = store.ndim
        self._channel_names = tuple(store.channel_names)
        self._grid = store.grid
        self._extents = store.axis_extents
        check_against_store(visual_model, store)
        self.index = GaussianSplatIndex(store)
        self.planner = GaussianSplatPlanner(self.index, store.grid)

        config = visual_model.render_config
        budget_pages = config.gpu_budget_bytes // PAGE_BYTES
        check_coarsest_fits(visual_model, self.index, budget_pages)
        check_device(self.index, budget_pages)

        self.node = GaussianSplatNode([])
        self.node.name = visual_model.name
        self.node.render_order = visual_model.appearance.render_order
        self.node.visible = visual_model.appearance.visible
        self.pool = GaussianSplatPool(self.index, self.planner, self.node, budget_pages)
        self.pool.max_rows = config.max_rows
        self.node.pickable = visual_model.pick_write

        self._aabb_enabled = visual_model.aabb.enabled
        self._aabb_line = make_aabb_line(
            visual_model.aabb.color, visual_model.aabb.line_width
        )
        self.node.add(self._aabb_line)
        self._apply_appearance()
        self._apply_channels()

    # ------------------------------------------------------------------
    # The render visual's protocol
    # ------------------------------------------------------------------

    @property
    def n_levels(self) -> int:
        """Levels of the store."""
        return self.index.n_levels

    def get_node_for_dims(self, displayed_axes: tuple[int, ...]) -> gfx.WorldObject:
        """The node; one for every view."""
        if displayed_axes != self._displayed:
            self._displayed = tuple(displayed_axes)
            self._place()
        return self.node

    def has_node(self, mode: str) -> bool:
        return True

    def get_node(self, mode: str) -> gfx.WorldObject:
        return self.node

    def build_node(
        self, mode, visual_model, displayed_axes, level_shapes, level_transforms
    ):
        return self.get_node_for_dims(displayed_axes)

    def rebuild_node_geometry(
        self, mode, displayed_axes, level_shapes, level_transforms
    ):
        return self.get_node_for_dims(displayed_axes)

    def set_render_spaces(self, spaces: RenderSpaces | None) -> None:
        """Receive the coordinate systems this visual is placed with."""
        self._spaces = spaces
        self._place()

    @property
    def awaits_data(self) -> bool:
        """Whether nothing is drawn yet that a plan asked for."""
        return self.pool.plan is not None and not self.pool.complete

    def tick(self) -> None:
        """Nothing changes from frame to frame."""

    def close(self) -> None:
        """Free the GPU memory."""
        if self._closed:
            return
        self._closed = True
        self.pool.close()
        self.node.close()

    # ------------------------------------------------------------------
    # Placing
    # ------------------------------------------------------------------

    def _placed(self) -> bool:
        return (
            self._spaces is not None
            and self._transform is not None
            and self._displayed is not None
        )

    def _rendered_from_data(self) -> np.ndarray | None:
        """``(4, 4)``: data frame to rendered ``(x, y, z)``, float64."""
        if not self._placed():
            return None
        constants = {axis: self._step_positions.get(axis, 0.0) for axis in self._sliced}
        affine = affine_for_node(self._transform, constants)
        linear = np.asarray(affine.linear, np.float64)
        origin = np.zeros(self._data_ndim)
        for axis, value in constants.items():
            origin[axis] = value
        origin[list(self._downsampled)] = self._grid.centre
        rendered = self._spaces.world_to_rendered
        to_rendered = np.asarray(rendered.linear, np.float64)
        columns = to_rendered @ linear[:, list(self._downsampled)]
        offset = to_rendered @ (
            linear @ origin + np.asarray(affine.translation, np.float64)
        ) + np.asarray(rendered.translation, np.float64)
        n_rendered, n_axes = columns.shape
        out = np.zeros((4, 4))
        # Cellier's displayed order is pygfx's reversed.
        out[:n_rendered, :n_axes] = columns[::-1]
        out[:n_rendered, 3] = offset[::-1]
        if n_rendered == 3 and n_axes == 2:
            raise_flat_data(out)
        out[3, 3] = 1.0
        return out

    def _place(self) -> None:
        """Give the node its matrix, bounds, planes and limits."""
        try:
            matrix = self._rendered_from_data()
        except NonAffineTransformError:
            # The view says why it draws nothing.
            matrix = None
        if matrix is None:
            return
        self.node.data_matrix = matrix
        self._apply_displayed()
        self._apply_bounds()
        self._apply_channels()
        self._apply_clipping_planes()

    def _box(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The localizations' box in the data frame, padded to three axes."""
        if self._extents is None:
            return None
        low, high = np.zeros(3), np.zeros(3)
        n = self.index.n_axes
        picked = np.array([self._extents[a] for a in self._downsampled], np.float64)
        low[:n] = picked[:, 0] - self._grid.centre
        high[:n] = picked[:, 1] - self._grid.centre
        return low, high

    def _apply_bounds(self) -> None:
        box = self._box()
        if box is None:
            return
        corners = box_wireframe_positions(*box).astype(np.float64)
        m = self.node.data_matrix
        rendered = corners @ m[:3, :3].T + m[:3, 3]
        self.node.bounds = np.stack([rendered.min(axis=0), rendered.max(axis=0)])
        self._aabb_line.geometry = gfx.Geometry(
            positions=box_wireframe_positions(*self.node.bounds)
        )
        self._aabb_line.visible = self._aabb_enabled
        notify_planes_placed(self)

    # ------------------------------------------------------------------
    # Appearance
    # ------------------------------------------------------------------

    def _limit_factor(self) -> float:
        """Localizations per square world unit, per one per square data unit."""
        linear = linear_part(self._transform, self._downsampled, self._sliced)
        return 1.0 / world_per_data(linear) ** 2

    def data_density(self, density: np.ndarray) -> np.ndarray:
        """Densities per square world unit as per square data unit."""
        return density / self._limit_factor()

    @property
    def slot_channels(self) -> list[int | None]:
        """The channel of each accumulation slot; ``None`` is the highlight."""
        slots: list[int | None] = list(self.node.visible_channels)
        region = self.node.region
        if region is not None and region.channel is not None:
            slots.append(None)
        return slots

    def _apply_channels(self) -> None:
        hidden = SplatChannel((0.0, 0.0, 0.0), (0.0, 1.0), visible=False)
        channels = [hidden] * self.index.n_channels
        factor = self._limit_factor()
        per_splat = self._model.appearance.color_mode == "vertex"
        for number, channel in self._model.channels.items():
            channels[number] = splat_channel(channel, factor, per_splat=per_splat)
        self.node.channels = tuple(channels)
        self._apply_highlight()

    def _apply_highlight(self) -> None:
        highlight = self._model.highlight
        if highlight is None:
            self.node.region = None
            return
        n = self.index.n_axes
        center, half = np.zeros(3), np.ones(3)
        shape = highlight.shape
        center[:n] = np.asarray(shape.center) - self._grid.centre
        if shape.kind == "sphere":
            half[:n] = shape.radius
        else:
            half[:n] = (np.asarray(shape.high) - np.asarray(shape.low)) / 2
        channel = None
        if highlight.mode == "highlight":
            channel = splat_channel(highlight, self._limit_factor())
        self.node.region = SplatRegion(shape.kind, tuple(center), tuple(half), channel)

    def _apply_displayed(self) -> None:
        """Set what depends on whether the view is 3D."""
        a, node = self._model.appearance, self.node
        in_3d = self._displayed is not None and len(self._displayed) == 3
        node.material.depth_test = a.depth_test and in_3d
        node.transparency_mode = a.transparency_mode if in_3d else "add"
        # A 2D view keeps its level while it is panned: there, "coarse" is
        # half resolution.
        motion = a.camera_motion
        if motion == "coarse" and not in_3d:
            motion = "half_resolution"
        node.camera_motion = motion
        node.half_resolution_while_moving = motion == "half_resolution"

    def _apply_appearance(self) -> None:
        a = self._model.appearance
        node = self.node
        node.render_order = a.render_order
        node.floor_px = a.floor_px
        node.cutoff = a.cutoff
        node.depth_falloff = a.depth_falloff
        node.color_mode = a.color_mode
        node.depth_weight = a.depth_weight
        self._apply_displayed()
        variance = np.zeros(3)
        if a.extra_sigma is not None:
            variance[: self.index.n_axes] = np.square(a.extra_sigma)
        node.extra_variance = tuple(variance)

    # ------------------------------------------------------------------
    # Clipping
    # ------------------------------------------------------------------

    def _clip_targets(self):
        """One group, with no pygfx material: the splat shader clips."""
        constants = (
            {
                axis: self._step_positions.get(axis, 0.0)
                for axis in self._spaces.collapsed_axes
            }
            if self._spaces is not None
            else {}
        )
        yield (), constants

    def outline_box(self):
        """The data box over the retained axes, for outlines of planes."""
        if self._extents is None or self._spaces is None:
            return None
        picked = np.array(
            [self._extents[a] for a in self._spaces.retained_axes], np.float64
        )
        return picked[:, 0], picked[:, 1]

    def _clip_rows(self) -> np.ndarray:
        """Enabled planes as ``(n, 4)`` rows ``(normal, w)``, data frame.

        Kept where ``dot(normal, p) + w >= 0``.  A plane that reads only
        sliced axes is not among them: it keeps or drops whole steps.
        """
        rows = []
        n = self.index.n_axes
        for item in self._clipping_planes:
            if not item.enabled:
                continue
            normal = np.asarray(item.plane.normal, np.float64)
            spatial = normal[list(self._downsampled)]
            if not spatial.any():
                continue
            w = spatial @ self._grid.centre - float(item.plane.offset)
            for axis in self._sliced:
                w += normal[axis] * self._step_positions.get(axis, 0.0)
            row = np.zeros(4)
            row[:n] = spatial
            row[3] = w
            rows.append(row)
        return np.array(rows, np.float64).reshape(-1, 4)

    def _apply_clipping_planes(self) -> None:
        rows = np.concatenate(
            [self._clip_rows(), np.array(self._side_planes).reshape(-1, 4)]
        )
        # The shader keeps dot(normal, p) >= w.
        self.node.clips = np.column_stack([rows[:, :3], -rows[:, 3]])
        notify_planes_placed(self)

    def _steps_kept_by_planes(self, steps: np.ndarray) -> np.ndarray:
        """Per step, whether the planes that read only sliced axes keep it."""
        keep = np.ones(len(steps), bool)
        for item in self._clipping_planes:
            if not item.enabled:
                continue
            normal = np.asarray(item.plane.normal, np.float64)
            if normal[list(self._downsampled)].any():
                continue
            keep &= steps @ normal[list(self._sliced)] >= float(item.plane.offset)
        return keep

    # ------------------------------------------------------------------
    # The scheduler's side
    # ------------------------------------------------------------------

    def residencies(self) -> Mapping[int, GaussianSplatPool]:
        """The page pool."""
        return {} if self._closed else {self.pool.cache_id: self.pool}

    def _adopt_request(self, request: ReslicingRequest) -> np.ndarray | None:
        """Follow the request's slice; the series on screen, or ``None``."""
        selection = request.selection
        displayed = tuple(request.dims_state.selection.displayed_axes)
        self._displayed = displayed
        if selection is None or self._spaces is None:
            return None
        region = geometry_data_region(
            selection, self._transform, self._spaces.world, self._spaces.data
        )
        try:
            positions = data_slice_positions(
                selection.region, self._transform, self._spaces.world
            )
        except ValueError:
            # The selection holds no point the data can reach.
            return None
        self._step_positions = {
            axis: float(positions.get(axis, 0.0)) for axis in self._sliced
        }
        shape = self.index.step_shape
        if self._sliced:
            steps = np.stack(
                np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), axis=-1
            ).reshape(-1, len(shape))
        else:
            steps = np.zeros((1, 0))
        shown = np.ones(len(steps), bool)
        spatial_rows = []
        for half_space in region.half_spaces:
            normal = np.asarray(half_space.normal, np.float64)
            offset = float(half_space.offset)
            spatial = normal[list(self._downsampled)]
            if not spatial.any():
                if self._sliced:
                    at = steps @ normal[list(self._sliced)]
                    slack = 1e-6 * max(1.0, abs(offset))
                    shown &= at <= offset + slack
                elif offset < 0:
                    shown[:] = False
                continue
            row = np.zeros(4)
            row[: self.index.n_axes] = -spatial
            row[3] = (
                offset
                - spatial @ self._grid.centre
                - sum(normal[a] * self._step_positions[a] for a in self._sliced)
            )
            spatial_rows.append(row)
        shown &= self._steps_kept_by_planes(steps)
        # A position that rounded to no step still names the nearest one.
        self._steps = np.flatnonzero(shown)
        self._set_slab(spatial_rows, n_displayed=len(displayed))
        self._place()
        if not len(self._steps):
            return None
        series = np.zeros(self.index.n_channels * self.index.n_steps, bool)
        for number, channel in self._model.channels.items():
            if channel.visible:
                series[number * self.index.n_steps + self._steps] = True
        return series if series.any() else None

    def _set_slab(self, rows: list[np.ndarray], *, n_displayed: int) -> None:
        """Turn the selection's half-spaces into a slab, in ``"slab"`` mode."""
        self._slab = None
        self._slab_empty = False
        self._side_planes = []
        uses = (
            self._model.appearance.depth_projection == "slab"
            and n_displayed == 2
            and self.index.n_axes == 3
        )
        if uses and rows:
            rows = [row / np.linalg.norm(row[:3] * self._unit()) for row in rows]
            normal = rows[0][:3]
            extent = float(np.abs(normal) @ np.abs(self._frame_half()))
            low, high = -_UNBOUNDED * extent, _UNBOUNDED * extent
            for row in rows:
                same = np.abs(row[:3] * self._unit() - normal * self._unit()).max()
                opposite = np.abs(row[:3] * self._unit() + normal * self._unit()).max()
                if same < 1e-9:
                    low = max(low, -row[3])
                elif opposite < 1e-9:
                    high = min(high, row[3])
                else:
                    self._side_planes.append(row)
            cell = float(np.abs(normal) @ self._unit())
            if high - low <= 1e-9 * cell:
                self._slab_empty = True
                self._warn_once(
                    "slab",
                    f"Gaussian splat visual {self._model.name!r} draws a slab "
                    f'(depth_projection="slab") and the scene\'s thickness is 0, so '
                    f"nothing is drawn.  Give the sliced axis a thickness, or use "
                    f'depth_projection="full".',
                )
            else:
                self._slab = SplatSlab(tuple(normal), low, high)
        self.node.slab = self._slab

    def _unit(self) -> np.ndarray:
        """A nominal cell on each axis of the data frame, to compare by."""
        out = np.ones(3)
        out[: self.index.n_axes] = self._grid.nominal
        return out

    def _frame_half(self) -> np.ndarray:
        out = np.zeros(3)
        out[: self.index.n_axes] = (
            np.asarray(self._grid.shape, np.float64) * self._grid.base / 2
        )
        return np.maximum(out, self._unit())

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(message, RuntimeWarning, stacklevel=2)

    def view_of(self, request: ReslicingRequest, frustum_cull: bool):
        """The request as the planner takes it; ``None`` when not placed."""
        matrix = self._rendered_from_data()
        if matrix is None:
            return None
        eye = np.array(request.camera_pos, np.float64)
        focal = None
        if len(self._displayed) == 2:
            corners = viewport_prism(request)
            eye[2] = 0.0
        else:
            corners = request.frustum_corners
            if request.fov_y_rad > 0:
                focal = (request.screen_size_px[1] / 2) / np.tan(request.fov_y_rad / 2)
        planes = None
        if frustum_cull:
            planes = frustum_planes_from_corners(np.asarray(corners)) @ matrix
        clips = [self._clip_rows(), np.array(self._side_planes).reshape(-1, 4)]
        if self._slab is not None:
            normal = np.asarray(self._slab.normal)
            clips.append(
                np.array([[*normal, -self._slab.low], [*(-normal), self._slab.high]])
            )
        height = max(request.screen_size_px[1], 1.0)
        return GaussianSplatView(
            rendered_from_data=matrix,
            planes=planes,
            clips=np.concatenate(clips),
            eye=eye,
            focal_px=focal,
            world_per_px=float(request.world_extent[1]) / height,
        )

    def plan(
        self,
        request: ReslicingRequest,
        config: VisualRenderConfig,
        mode: PlanMode = PlanMode.FULL,
    ) -> list[DesiredSet]:
        """The chunk scheduler's planner contract."""
        before = self.pool.plan
        try:
            shown = self._adopt_request(request)
            view = self.view_of(request, config.frustum_cull)
        except NonAffineTransformError:
            shown = view = None
        if shown is None or view is None or self._slab_empty:
            self.pool.release()
            return []
        loading = config.loading or self._model.render_config.loading
        # A scrub loads only the coarse levels of each new step.  A step that
        # was planned in full before the scrub came to it stays so: the slider
        # of an axis that is projected away reads nothing.
        coarse_only = mode is PlanMode.BACKSTOP_ONLY and not (
            before is not None
            and not before.backstop_only
            and np.array_equal(before.shown, shown)
        )
        plan = self.planner.plan(
            view,
            shown,
            loading=loading,
            pool_pages=self.pool.pool_pages,
            budget_pages=self.pool.budget_pages,
            max_rows=self.pool.max_rows,
            bias=config.settled_lod_bias,
            force_level=config.force_level,
            backstop_only=coarse_only,
        )
        if plan.target_cut_by_pool:
            self._warn_once(
                "pool",
                f"Gaussian splat visual {self._model.name!r}: the view wants more rows "
                f"than its pool of {self.pool.pool_pages:,} pages holds, so the far "
                f"part is drawn coarser.  Raise render_config.gpu_budget_bytes, or "
                f"lower max_rows.",
            )
        self.pool.set_plan(plan)
        return [
            DesiredSet(
                cache_id=self.pool.cache_id,
                keys=plan.keys,
                cls=plan.cls,
                slice_ids=plan.slice_ids,
                build_request=self.pool.build_request,
                store=None,
                n_truncated_target=plan.n_truncated_target,
                n_truncated_backstop=plan.n_truncated_backstop,
                n_truncated_intermediate=plan.n_truncated_intermediate,
                intermediate_offsets=tuple(loading.intermediate_offsets),
            )
        ]

    # ------------------------------------------------------------------
    # Picks
    # ------------------------------------------------------------------

    def pick_info(
        self, instance: int, mass_share: float, n_rows: int
    ) -> GaussianSplatPickInfo | None:
        """Describe the row of an instance, without its stored columns.

        ``None`` when its page has been replaced since the frame it was in.
        """
        index = self.index
        try:
            level, brick, _ = self.pool.locate(instance)
            first_row, row_count = self.pool.level_zero_run(instance)
        except KeyError:
            return None
        row = self.pool.read_instances(instance, 1)[0]
        channel, step = divmod(int(index.series[level][brick]), index.n_steps)
        n = index.n_axes
        variance = np.array([row["cov_a"][0], row["cov_a"][3], row["cov_b"][1]])[:n]
        return GaussianSplatPickInfo(
            channel=channel,
            channel_name=self._channel_names[channel],
            steps=tuple(int(v) for v in np.unravel_index(step, index.step_shape))
            if index.step_shape
            else (),
            level=level,
            weight=float(row["weight"]),
            mean=tuple((row["position"][:n] + self._grid.centre).tolist()),
            sigma=tuple(np.sqrt(variance).tolist()),
            mass_share=mass_share,
            n_rows=n_rows,
            first_row=first_row,
            row_count=row_count,
            rows=None,
        )

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def on_transform_changed(self, event: Any) -> None:
        self._transform = effective_transform(event.transform)
        self._place()

    def on_appearance_changed(self, event: Any) -> None:
        self._apply_appearance()
        if event.field_name == "color_mode":
            self._apply_channels()

    def on_channel_appearance_changed(self, event: Any) -> None:
        self._apply_channels()

    def on_gaussian_splat_channels_changed(self, event: Any) -> None:
        self._apply_channels()

    def on_gaussian_splat_highlight_changed(self, event: Any) -> None:
        self._apply_highlight()

    def on_render_config_changed(self, config: Any) -> None:
        """Take what applies at run time: ``max_rows``."""
        self.pool.max_rows = config.max_rows

    def on_visibility_changed(self, event: Any) -> None:
        self.node.visible = event.visible

    def on_pick_write_changed(self, event: Any) -> None:
        self.node.pickable = event.pick_write

    def on_aabb_changed(self, event: Any) -> None:
        if event.field_name == "enabled":
            self._aabb_enabled = event.new_value
            self._aabb_line.visible = event.new_value and self.node.bounds is not None
        elif event.field_name == "color":
            self._aabb_line.material.color = event.new_value
        elif event.field_name == "line_width":
            self._aabb_line.material.thickness = event.new_value


def raise_flat_data(rendered_from_data: np.ndarray) -> None:
    """Give data of two axes in a 3D view a third, along the normal of its plane.

    The data is at 0 on it, so nothing moves; but the matrix can then be
    inverted, which depth weights need.

    Parameters
    ----------
    rendered_from_data : np.ndarray
        ``(4, 4)``, changed in place.
    """
    normal = np.cross(*rendered_from_data[:3, :2].T)
    length = np.linalg.norm(normal)
    if length > 0:
        rendered_from_data[:3, 2] = normal / np.sqrt(length)


def splat_channel(
    channel: GaussianSplatChannelAppearance | GaussianSplatHighlight,
    limit_factor: float,
    *,
    per_splat: bool = False,
) -> SplatChannel:
    """How the shaders draw a channel, or a highlight.

    Parameters
    ----------
    channel : GaussianSplatChannelAppearance or GaussianSplatHighlight
        The model.
    limit_factor : float
        From its limits' unit to localizations per square world unit.
    per_splat : bool
        Whether its splats bring their own colours: then the channel's colour,
        alpha included, is not used.
    """
    color, alpha = (1.0, 1.0, 1.0), 1.0
    if not per_splat:
        parsed = gfx.Color(channel.color)
        color, alpha = tuple(float(v) for v in parsed.to_physical()), parsed.a
    low, high = channel.contrast_limits
    return SplatChannel(
        color=color,
        limits=(low * limit_factor, high * limit_factor),
        # A highlight has neither.
        opacity=float(getattr(channel, "opacity", 1.0) * alpha),
        visible=bool(getattr(channel, "visible", True)),
    )


# ---------------------------------------------------------------------------
# Checks when a visual is added
# ---------------------------------------------------------------------------


def check_against_store(
    visual: MultiscaleGaussianSplatVisual, store: BaseMultiscaleGaussianSplatStore
) -> None:
    """Refuse a visual that names what its store does not have.

    Raises
    ------
    ValueError
        With the numbers.
    """
    names = store.channel_names
    if len(names) > MAX_SPLAT_CHANNELS:
        raise ValueError(
            f"{store.name!r} has {len(names)} channels; at most "
            f"{MAX_SPLAT_CHANNELS} can be drawn."
        )
    check_channel_numbers(visual.channels, names)
    n = len(store.downsampled_axes)
    check_extra_sigma(visual.appearance.extra_sigma, n)
    check_color_mode(visual.appearance.color_mode, store)
    check_highlight(visual.highlight, n)


def check_channel_numbers(channels: Any, names: tuple[str, ...]) -> None:
    """Refuse channel numbers the store does not have."""
    unknown = sorted(i for i in channels if not 0 <= i < len(names))
    if unknown:
        raise ValueError(
            f"channels {unknown} are not in the store, which has "
            f"{len(names)}: {dict(enumerate(names))}."
        )


def check_extra_sigma(
    extra: tuple[float, ...] | None, n_axes: int, axes: str = "downsampled axes"
) -> None:
    """Refuse an ``extra_sigma`` without one number per axis of the store."""
    if extra is not None and len(extra) != n_axes:
        raise ValueError(
            f"extra_sigma has {len(extra)} numbers; the store has {n_axes} {axes}."
        )


def check_color_mode(color_mode: str, store: BaseMultiscaleGaussianSplatStore) -> None:
    """Refuse colours per splat from a store that has none."""
    if color_mode == "vertex" and not store.has_colors:
        raise ValueError(
            f"color_mode='vertex' needs a store with a colour per row, and "
            f"{store.name!r} has none.  Build its levels with color=ColorColumns(...)."
        )


def check_highlight(highlight: Any, n_axes: int) -> None:
    """Refuse a highlight of another number of axes than the store's."""
    if highlight is not None and len(highlight.shape.center) != n_axes:
        raise ValueError(
            f"the highlight's shape has {len(highlight.shape.center)} axes; the "
            f"store has {n_axes} downsampled axes."
        )


def check_clip_count(planes: Any) -> None:
    """Refuse more clipping planes than the splat shader applies."""
    enabled = sum(1 for item in planes if item.enabled)
    if enabled > MAX_SPLAT_CLIPS - 2:
        raise ValueError(
            f"{enabled} clipping planes are enabled; a Gaussian splat visual draws "
            f"with at most {MAX_SPLAT_CLIPS - 2}."
        )


def check_coarsest_fits(
    visual: MultiscaleGaussianSplatVisual, index: GaussianSplatIndex, budget_pages: int
) -> None:
    """Refuse a store whose coarsest level does not fit as a backstop.

    Raises
    ------
    ValueError
        With the ways out.
    """
    last = index.n_levels - 1
    numbers = np.array(sorted(visual.channels))
    series = index.series[last]
    declared = np.isin(series // index.n_steps, numbers)
    per_step = np.bincount(
        series[declared] % index.n_steps,
        weights=index.pages[last][declared],
        minlength=index.n_steps,
    )
    need = int(per_step.max(initial=0))
    if index.total_pages + 1 <= budget_pages:
        return
    share = visual.render_config.loading.backstop_max_slot_fraction
    room = int(share * budget_pages)
    if need > room:
        raise ValueError(
            f"The coarsest level ({last}) takes {need:,} pages for one step and is "
            f"always loaded whole, but backstop_max_slot_fraction={share:g} of the "
            f"{budget_pages:,}-page GPU budget is {room:,}.  Raise gpu_budget_bytes "
            f"(at least {int(np.ceil(need / share)) * PAGE_BYTES:,} bytes) or the "
            f"fraction, draw fewer channels, or build the levels with a larger "
            f"block_size, which allows a coarser level."
        )


def check_device(index: GaussianSplatIndex, budget_pages: int) -> None:
    """Refuse a pool the device cannot hold, or a device without the features."""
    device = get_shared().device
    limits = device.limits
    nbytes = max(2, min(budget_pages, index.total_pages + 1)) * PAGE_BYTES
    if nbytes > limits["max-buffer-size"]:
        raise ValueError(
            f"The visual's pool is {nbytes:,} bytes and this GPU's buffers hold at "
            f"most {limits['max-buffer-size']:,}.  Lower gpu_budget_bytes."
        )
    if limits["max-storage-buffers-per-shader-stage"] < 1:
        raise ValueError("This GPU has no storage buffers in fragment shaders.")
