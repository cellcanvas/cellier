"""Render visual of splats rewritten every frame: one buffer, no loading."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pygfx as gfx

from cellier.data.gaussian_splat._scale import linear_part, world_per_data
from cellier.render._spaces import affine_for_node
from cellier.render._splats import INSTANCE_DTYPE, SplatChannel, SplatNode
from cellier.render.visuals._aabb import box_wireframe_positions, make_aabb_line
from cellier.render.visuals._gaussian_splat import (
    check_extra_sigma,
    raise_flat_data,
    splat_channel,
)
from cellier.transform import NonAffineTransformError, effective_transform

if TYPE_CHECKING:
    from collections.abc import Mapping
    from uuid import UUID

    from cellier.data.gaussian_splat import GaussianSplatMemoryStore
    from cellier.render._requests import ReslicingRequest
    from cellier.render._spaces import RenderSpaces
    from cellier.render.scene_config import VisualRenderConfig
    from cellier.render.scheduling import DesiredSet, PlanMode
    from cellier.transform import BaseTransform
    from cellier.visuals._gaussian_splat_memory import GaussianSplatVisual


class GFXGaussianSplatMemoryVisual:
    """Draws one `GaussianSplatVisual`.

    One `SplatNode` serves 2D and 3D views.  The store's frame goes into its
    GPU buffer as is, in the data frame; a view is a matrix from there to the
    rendered frame, so the transform and the displayed axes change no data.
    A 2D view of a 3D store adds up every depth.

    It is a scheduled visual whose plan loads nothing: dims and transform
    changes reach it the usual way, and frames arrive through
    `on_data_store_contents_changed`, which the controller calls when the
    store announces a write.

    Parameters
    ----------
    visual_model : GaussianSplatVisual
        The model.
    store : GaussianSplatMemoryStore
        Its store.
    render_modes : set[str]
        ``{"2d"}``, ``{"3d"}`` or both.
    transform : BaseTransform
        Data to world.
    """

    chunked = True
    clipping_planes_affect_request = False

    def __init__(
        self,
        visual_model: GaussianSplatVisual,
        store: GaussianSplatMemoryStore,
        render_modes: set[str],
        transform: BaseTransform,
    ) -> None:
        if store.instances.dtype != INSTANCE_DTYPE:
            raise RuntimeError(
                "SPLAT_INSTANCE_DTYPE no longer matches the splat shaders' layout."
            )
        check_extra_sigma(visual_model.appearance.extra_sigma, store.ndim, "axes")
        self.visual_model_id: UUID = visual_model.id
        self.render_modes = render_modes
        self._model = visual_model
        self._store = store
        self._transform = effective_transform(transform)
        self._spaces: RenderSpaces | None = None
        self._displayed: tuple[int, ...] | None = None
        self._closed = False
        self._warned: set[str] = set()
        #: The store frame in the GPU buffer; -1 for none yet.
        self.uploaded_frame = -1

        self.node = SplatNode([])
        self.node.name = visual_model.name
        # Splats write no pick ids; picking finds what is under them.
        self.node.pickable = False
        self._aabb_enabled = visual_model.aabb.enabled
        self._aabb_line = make_aabb_line(
            visual_model.aabb.color, visual_model.aabb.line_width
        )
        self.node.add(self._aabb_line)
        self._apply_appearance()
        self._apply_channels()
        self.upload()

    # ------------------------------------------------------------------
    # The render visual's protocol
    # ------------------------------------------------------------------

    @property
    def n_levels(self) -> int:
        """One level."""
        return 1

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
        """Never: what is drawn is whatever was written last."""
        return False

    def residencies(self) -> Mapping[int, Any]:
        """None: nothing is loaded through the scheduler."""
        return {}

    def plan(
        self,
        request: ReslicingRequest,
        config: VisualRenderConfig,
        mode: PlanMode | None = None,
    ) -> list[DesiredSet]:
        """Load nothing; catch up with the store if a write was missed."""
        if self._store.frame != self.uploaded_frame:
            self.upload()
        return []

    def tick(self) -> None:
        """Nothing changes from frame to frame on its own."""

    def close(self) -> None:
        """Free the GPU memory."""
        if self._closed:
            return
        self._closed = True
        self.node.close()

    # ------------------------------------------------------------------
    # Frames
    # ------------------------------------------------------------------

    def upload(self) -> None:
        """Write the store's latest frame into the GPU buffer."""
        if self._closed:
            return
        self.node.write_instances(self._store.instances)
        self.uploaded_frame = self._store.frame

    def on_data_store_contents_changed(self, event: Any) -> None:
        """A write to the store: upload it."""
        self.upload()

    def on_data_store_metadata_changed(self, event: Any) -> None:
        """New bounds: place the box again."""
        self._apply_bounds()

    # ------------------------------------------------------------------
    # Placing
    # ------------------------------------------------------------------

    def _rendered_from_data(self) -> np.ndarray | None:
        """``(4, 4)``: data frame to rendered ``(x, y, z)``, float64."""
        if self._spaces is None or self._displayed is None:
            return None
        affine = affine_for_node(self._transform, {})
        linear = np.asarray(affine.linear, np.float64)
        rendered = self._spaces.world_to_rendered
        to_rendered = np.asarray(rendered.linear, np.float64)
        columns = to_rendered @ linear
        offset = to_rendered @ np.asarray(affine.translation, np.float64) + np.asarray(
            rendered.translation, np.float64
        )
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
        """Give the node its matrix, bounds and limits."""
        try:
            matrix = self._rendered_from_data()
        except NonAffineTransformError:
            self._warn_once(
                "affine",
                f"in-memory Gaussian splat visual {self._model.name!r}: its transform "
                "is not affine on the displayed axes, so nothing is drawn.",
            )
            matrix = None
        if matrix is None:
            return
        self.node.data_matrix = matrix
        self._apply_displayed()
        self._apply_bounds()
        self._apply_channels()

    def _apply_bounds(self) -> None:
        """The store's bounds, in the rendered frame, as the node's bounds."""
        if self._displayed is None or self._spaces is None:
            return
        low, high = np.zeros(3), np.zeros(3)
        bounds = np.asarray(self._store.bounds, np.float64)
        low[: len(bounds)], high[: len(bounds)] = bounds[:, 0], bounds[:, 1]
        corners = box_wireframe_positions(low, high).astype(np.float64)
        m = self.node.data_matrix
        rendered = corners @ m[:3, :3].T + m[:3, 3]
        self.node.bounds = np.stack([rendered.min(axis=0), rendered.max(axis=0)])
        self._aabb_line.geometry = gfx.Geometry(
            positions=box_wireframe_positions(*self.node.bounds)
        )
        self._aabb_line.visible = self._aabb_enabled

    # ------------------------------------------------------------------
    # Appearance
    # ------------------------------------------------------------------

    def _limit_factor(self) -> float:
        """Weight per square world unit, per one per square data unit."""
        axes = range(self._store.ndim)
        try:
            linear = linear_part(self._transform, axes, ())
        except NonAffineTransformError:
            return 1.0
        return 1.0 / world_per_data(linear) ** 2

    def _apply_channels(self) -> None:
        channels = self._model.channels
        hidden = SplatChannel((0.0, 0.0, 0.0), (0.0, 1.0), visible=False)
        slots = [hidden] * (max(channels) + 1)
        factor = self._limit_factor()
        per_splat = self._model.appearance.color_mode == "vertex"
        for number, channel in channels.items():
            slots[number] = splat_channel(channel, factor, per_splat=per_splat)
        self.node.channels = tuple(slots)

    def _apply_displayed(self) -> None:
        """Set what depends on whether the view is 3D."""
        a, node = self._model.appearance, self.node
        in_3d = self._displayed is not None and len(self._displayed) == 3
        node.material.depth_test = a.depth_test and in_3d
        node.transparency_mode = a.transparency_mode if in_3d else "add"

    def _apply_appearance(self) -> None:
        a = self._model.appearance
        node = self.node
        node.visible = a.visible
        node.render_order = a.render_order
        node.floor_px = a.floor_px
        node.cutoff = a.cutoff
        node.depth_falloff = a.depth_falloff
        node.color_mode = a.color_mode
        node.depth_weight = a.depth_weight
        node.half_resolution_while_moving = a.camera_motion == "half_resolution"
        self._apply_displayed()
        variance = np.zeros(3)
        if a.extra_sigma is not None:
            variance[: len(a.extra_sigma)] = np.square(a.extra_sigma)
        node.extra_variance = tuple(variance)

    def set_clipping_planes(self, planes: Any) -> None:
        """Clipping planes are not applied yet; say so once."""
        if planes:
            self._warn_once(
                "planes",
                f"in-memory Gaussian splat visual {self._model.name!r}: clipping "
                "planes are not applied to in-memory Gaussian splats yet.",
            )

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(message, stacklevel=3)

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

    def on_visibility_changed(self, event: Any) -> None:
        self.node.visible = event.visible

    def on_aabb_changed(self, event: Any) -> None:
        if event.field_name == "enabled":
            self._aabb_enabled = event.new_value
            self._aabb_line.visible = event.new_value and self.node.bounds is not None
        elif event.field_name == "color":
            self._aabb_line.material.color = event.new_value
        elif event.field_name == "line_width":
            self._aabb_line.material.thickness = event.new_value
