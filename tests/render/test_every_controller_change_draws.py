"""Every controller method that changes the picture asks for a frame.

``CHANGES`` has one call for each such method; each must ask for a frame, and
leave the picture that a forced frame shows too.  ``QUIET`` has those that change
no picture, and why.  A method or settable property added to the controller fails
`test_every_member_is_listed` until it is in one of them.  Writes to the models
themselves are in ``test_every_model_change_draws.py``, and the render settings in
``tests/v2/test_draw_requests.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
import pytest
from transformnd.transforms.affine import Affine

from cellier.controller import CellierController
from cellier.scene import BackgroundAppearance
from cellier.transform import Plane
from cellier.visuals import (
    CenteredAxes2D,
    ClippingPlane,
    DrawStatusOverlay,
    GaussianSplatHighlight,
    GaussianSplatSphere,
    InMemoryImageChannelAppearance,
    SceneBoundingBox,
    TrailConfig,
)
from tests.render._shown import ALL_2D, ALL_3D, Shown

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.usefixtures("offscreen_renderer")

GREEN = (0.0, 1.0, 0.0, 1.0)

_READS = "reads only"
_SUBSCRIBES = "subscribes or unsubscribes"
_SCOPE = "opens or closes a scope; the changes inside it ask"
_LATER = "a setting of what happens at the next change"
_NO_CANVAS = "nothing that a canvas shows yet"
_RENDER_SETTING = "a render setting: see tests/v2/test_draw_requests.py"

QUIET: dict[str, str] = {
    "from_model": "makes a controller",
    "from_file": "makes a controller",
    "close": "the canvases are gone",
    "add_canvas": "the new canvas asks for its own first frame",
    "add_canvas_model": "the new canvas asks for its own first frame",
    **dict.fromkeys(
        (
            "clipping_plane_gizmo_blocked",
            "coordinate_system",
            "camera_interaction_state",
            "data_to_world",
            "default_render_plane",
            "dims_interaction_state",
            "draw_status",
            "get_camera_state",
            "get_canvas_ids",
            "get_canvas_view",
            "get_clipping_plane",
            "get_data_store",
            "get_overlay",
            "get_plane_gizmo",
            "get_render_plane",
            "get_scene",
            "get_scene_by_name",
            "get_subscribers",
            "get_visual_ambient_occlusion",
            "get_visual_model",
            "get_visual_outline",
            "get_visual_scene_id",
            "loading_progress",
            "paint_refusal",
            "plane_interaction_state",
            "render_plane_gizmo_blocked",
            "render_planes_blocked",
            "render_spaces",
            "screenshot",
            "screenshot_scene",
            "slot_usage",
            "to_file",
            "to_model",
            "transform_interaction_state",
            "value_render_spaces",
            "view_classification",
            "visual_world_extent",
            "visuals_outlined_beyond",
        ),
        _READS,
    ),
    **dict.fromkeys(
        (
            "connect_widget",
            "on_aabb_changed",
            "on_appearance_changed",
            "on_backstop_complete",
            "on_camera_changed",
            "on_camera_interaction",
            "on_canvas_connected",
            "on_canvas_first_frame",
            "on_clipping_planes_changed",
            "on_dims_changed",
            "on_dims_interaction",
            "on_draw_status_changed",
            "on_lod_config_changed",
            "on_mouse_move_2d",
            "on_mouse_move_3d",
            "on_mouse_press_2d",
            "on_mouse_press_3d",
            "on_mouse_release_2d",
            "on_mouse_release_3d",
            "on_pick",
            "on_plane_gizmo_changed",
            "on_plane_interaction",
            "on_render_planes_changed",
            "on_reslice_completed",
            "on_reslice_progress",
            "on_reslice_started",
            "on_scene_added",
            "on_scene_ready",
            "on_scene_removed",
            "on_section_changed",
            "on_visibility_changed",
            "on_visual_added",
            "on_visual_removed",
            "subscribe",
            "unsubscribe",
            "unsubscribe_owner",
        ),
        _SUBSCRIBES,
    ),
    **dict.fromkeys(
        (
            "begin_camera_interaction",
            "begin_dims_interaction",
            "begin_plane_interaction",
            "begin_transform_interaction",
            "camera_interaction",
            "dims_interaction",
            "end_camera_interaction",
            "end_dims_interaction",
            "end_plane_interaction",
            "end_transform_interaction",
            "plane_interaction",
            "suppress_reslice",
            "transform_interaction",
        ),
        _SCOPE,
    ),
    **dict.fromkeys(
        (
            "add_paint_controller",
            "camera_reslice_enabled",
            "camera_settle_threshold_s",
            "set_camera_controller_enabled",
            "set_max_fps",
            "set_slider_override",
            "set_widget_parent",
        ),
        _LATER,
    ),
    **dict.fromkeys(
        (
            "add_data_store",
            "add_scene",
            "add_scene_model",
            "remove_canvas",
            "remove_data_store",
            "remove_scene",
        ),
        _NO_CANVAS,
    ),
    **dict.fromkeys(
        (
            "ambient_occlusion_auto_radius_fraction",
            "ambient_occlusion_bias",
            "ambient_occlusion_blur_radius",
            "ambient_occlusion_enabled",
            "ambient_occlusion_n_samples",
            "ambient_occlusion_power",
            "ambient_occlusion_radius",
            "ambient_occlusion_strength",
            "apply_ambient_occlusion_config",
            "apply_outline_config",
            "outline_boundaries_enabled",
            "outline_enabled",
            "outline_selection_enabled",
            "reset_temporal_accumulation",
            "temporal_blend_weight",
            "temporal_enabled",
        ),
        _RENDER_SETTING,
    ),
    "set_update_mode": "asks: see tests/render/test_update_mode.py",
}


def _add(kind: str) -> Callable:
    """Add a second visual, of *kind*, to the scene shown."""
    from tests.render._shown import KINDS

    return lambda s: KINDS[kind](s)


def _plane(s: Shown) -> ClippingPlane:
    system = s.store.data_coordinate_systems[0]
    return ClippingPlane.from_point_normal(
        system, (8, 8, 8), (0, 0, 1), axes=("z", "y", "x")
    )


def _clip_first(s: Shown) -> None:
    s.plane = _plane(s)
    s.visual.clipping_planes = (s.plane,)


def _plane_mode_first(s: Shown) -> None:
    s.plane = s.controller.default_render_plane(s.visual.id)
    s.visual.single.render_mode = "plane"
    s.visual.render_planes = (s.plane,)


def _clip_gizmo_first(s: Shown) -> None:
    _clip_first(s)
    s.controller.add_clipping_plane_gizmo(s.visual.id, s.canvas_id, s.plane.id)


def _moved_plane(s: Shown):
    origin = tuple(value + 2.0 for value in s.plane.origin)
    return s.plane.model_copy(update={"origin": origin})


def _moved_camera(s: Shown):
    state = s.controller.get_camera_state(s.canvas_id)
    return state._replace(position=tuple(v + 3.0 for v in state.position))


def _moved_transform(s: Shown):
    matrix = np.array(s.visual.transform.matrix)
    matrix[-2, -1] += 3.0
    return s.visual.transform.model_copy(update={"transform": Affine(matrix)})


def _overlay_first(s: Shown) -> None:
    s.overlay = s.controller.add_canvas_overlay(s.canvas_id, CenteredAxes2D(name="a"))


_SPHERE = GaussianSplatHighlight(
    shape=GaussianSplatSphere(center=(15.0, 20.0, 4000.0), radius=60.0), mode="keep"
)


class Call(SimpleNamespace):
    """One method called on a `Shown` of *kind*, after *first*."""

    def __init__(
        self,
        kind: str,
        do: Callable[[Shown], Any],
        first: Callable[[Shown], Any] = lambda s: None,
        displayed=ALL_3D,
    ) -> None:
        super().__init__(kind=kind, do=do, first=first, displayed=displayed)


CHANGES: dict[str, Call] = {
    # -- what is in the scene
    "add_visual": Call(
        "points",
        lambda s: s.controller.add_visual(
            s.scene.id,
            type(s.visual)(name="again", data_store_id=s.visual.data_store_id),
            s.store,
        ),
    ),
    "add_image": Call("points", _add("image")),
    "add_labels": Call("points", _add("labels")),
    "add_mesh": Call("points", _add("mesh_flat")),
    "add_multiscale_mesh": Call("points", _add("multiscale_mesh")),
    "add_points": Call("mesh_flat", _add("points")),
    "add_lines": Call("points", _add("lines")),
    "add_graph": Call("points", _add("graph")),
    "add_image_multiscale": Call("points", _add("multiscale_image")),
    "add_labels_multiscale": Call("points", _add("multiscale_labels")),
    "add_masked_image": Call("points", _add("masked_image")),
    "add_gaussian_splat": Call("splats", _add("splats")),
    "add_gaussian_splat_multiscale": Call("points", _add("multiscale_splats")),
    "remove_visual": Call("points", lambda s: s.controller.remove_visual(s.visual.id)),
    "add_channel": Call(
        "image",
        lambda s: s.controller.add_channel(
            s.visual.id, 1, InMemoryImageChannelAppearance(color_map="green")
        ),
        first=lambda s: setattr(s.visual, "composite", True),
    ),
    "remove_channel": Call(
        "image",
        lambda s: s.controller.remove_channel(s.visual.id, 0),
        first=lambda s: setattr(s.visual, "composite", True),
    ),
    # -- overlays and gizmos
    "add_canvas_overlay": Call(
        "points",
        lambda s: s.controller.add_canvas_overlay(
            s.canvas_id, CenteredAxes2D(name="a")
        ),
    ),
    "show_draw_status": Call(
        "points",
        lambda s: s.controller.show_draw_status(s.canvas_id, DrawStatusOverlay()),
    ),
    "add_scene_overlay": Call(
        "points",
        lambda s: s.controller.add_scene_overlay(
            s.scene.id, SceneBoundingBox(name="b")
        ),
    ),
    "remove_overlay": Call(
        "points",
        lambda s: s.controller.remove_overlay(s.overlay.id),
        first=_overlay_first,
    ),
    "update_overlay_field": Call(
        "points",
        lambda s: s.controller.update_overlay_field(
            s.overlay.id, "appearance.axis_a_color", GREEN
        ),
        first=_overlay_first,
    ),
    "set_overlay_visible": Call(
        "points",
        lambda s: s.controller.set_overlay_visible(s.overlay.id, False),
        first=_overlay_first,
    ),
    "add_clipping_plane_gizmo": Call(
        "image",
        lambda s: s.controller.add_clipping_plane_gizmo(
            s.visual.id, s.canvas_id, s.plane.id
        ),
        first=_clip_first,
    ),
    "add_render_plane_gizmo": Call(
        "image",
        lambda s: s.controller.add_render_plane_gizmo(
            s.visual.id, s.canvas_id, s.plane.id
        ),
        first=_plane_mode_first,
    ),
    "remove_plane_gizmo": Call(
        "image",
        lambda s: s.controller.remove_plane_gizmo(s.canvas_id),
        first=_clip_gizmo_first,
    ),
    # -- canvases and cameras
    "fit_camera": Call(
        "points",
        lambda s: s.controller.fit_camera(s.scene.id),
        first=lambda s: s.controller.set_camera_state(s.canvas_id, _moved_camera(s)),
    ),
    "set_camera_state": Call(
        "points", lambda s: s.controller.set_camera_state(s.canvas_id, _moved_camera(s))
    ),
    "look_at_visual": Call(
        "points",
        lambda s: s.controller.look_at_visual(
            s.visual.id, s.canvas_id, view_direction={"x": 1.0}, up={"z": 1.0}
        ),
    ),
    "set_camera_depth_range": Call(
        "points",
        lambda s: s.controller.set_camera_depth_range(s.canvas_id, (1.0, 20.0)),
    ),
    # -- dims
    "update_slice_indices": Call(
        "image", lambda s: s.controller.update_slice_indices(s.scene.id, {0: 1.0})
    ),
    "update_thickness": Call(
        "points",
        lambda s: s.controller.update_thickness(s.scene.id, {1: 9.0}),
        displayed=ALL_2D,
    ),
    "update_displayed_axes": Call(
        "image", lambda s: s.controller.update_displayed_axes(s.scene.id, (2, 3))
    ),
    "set_displayed_axes": Call(
        "image", lambda s: s.controller.set_displayed_axes(s.scene.id, (2, 3))
    ),
    # -- appearance
    "update_appearance_field": Call(
        "points",
        lambda s: s.controller.update_appearance_field(s.visual.id, "color", GREEN),
    ),
    "update_appearance_group_field": Call(
        "points",
        lambda s: s.controller.update_appearance_group_field(
            [s.visual.id], "color", GREEN
        ),
    ),
    "update_aabb_field": Call(
        "points",
        lambda s: s.controller.update_aabb_field(s.visual.id, "enabled", True),
    ),
    "update_aabb_group_field": Call(
        "points",
        lambda s: s.controller.update_aabb_group_field([s.visual.id], "enabled", True),
    ),
    "update_channel_appearance_field": Call(
        "image",
        lambda s: s.controller.update_channel_appearance_field(
            s.visual.id, 0, "clim", (0.0, 0.5)
        ),
        first=lambda s: setattr(s.visual, "composite", True),
    ),
    "update_channel_group_field": Call(
        "image",
        lambda s: s.controller.update_channel_group_field(
            [s.visual.id], 0, "clim", (0.0, 0.5)
        ),
        first=lambda s: setattr(s.visual, "composite", True),
    ),
    "update_single_appearance_field": Call(
        "image",
        lambda s: s.controller.update_single_appearance_field(
            s.visual.id, "clim", (0.0, 0.5)
        ),
    ),
    "update_single_group_field": Call(
        "image",
        lambda s: s.controller.update_single_group_field(
            [s.visual.id], "clim", (0.0, 0.5)
        ),
    ),
    "set_image_render_mode": Call(
        "image", lambda s: s.controller.set_image_render_mode(s.visual.id, "iso")
    ),
    "set_image_composite": Call(
        "image", lambda s: s.controller.set_image_composite(s.visual.id, True)
    ),
    "set_image_composite_group": Call(
        "image", lambda s: s.controller.set_image_composite_group([s.visual.id], True)
    ),
    "set_visual_visible": Call(
        "points", lambda s: s.controller.set_visual_visible(s.visual.id, False)
    ),
    "set_visual_transform": Call(
        "points",
        lambda s: s.controller.set_visual_transform(s.visual.id, _moved_transform(s)),
    ),
    "update_background_field": Call(
        "points",
        lambda s: s.controller.update_background_field(s.scene.id, "visible", False),
    ),
    "set_background": Call(
        "points",
        lambda s: s.controller.set_background(
            s.scene.id, BackgroundAppearance(mode="uniform", color=GREEN)
        ),
    ),
    "set_gaussian_splat_highlight": Call(
        "multiscale_splats",
        lambda s: s.controller.set_gaussian_splat_highlight(s.visual.id, _SPHERE),
    ),
    "fit_gaussian_splat_contrast": Call(
        "multiscale_splats",
        lambda s: s.controller.fit_gaussian_splat_contrast(s.visual.id),
    ),
    "update_visual_trail": Call(
        "graph",
        lambda s: s.controller.update_visual_trail(
            s.visual.id, 0, TrailConfig(before=2.0, after=0.0)
        ),
    ),
    # -- planes and sections
    "set_clipping_planes": Call(
        "image",
        lambda s: s.controller.set_clipping_planes(s.visual.id, [_plane(s)]),
    ),
    "set_clipping_plane": Call(
        "image",
        lambda s: s.controller.set_clipping_plane(
            s.visual.id,
            s.plane.id,
            Plane(
                coordinate_system=s.plane.plane.coordinate_system,
                normal=s.plane.plane.normal,
                offset=s.plane.plane.offset + 2.0,
            ),
        ),
        first=_clip_first,
    ),
    "set_render_planes": Call(
        "image",
        lambda s: s.controller.set_render_planes(s.visual.id, [_moved_plane(s)]),
        first=_plane_mode_first,
    ),
    "set_render_plane": Call(
        "image",
        lambda s: s.controller.set_render_plane(
            s.visual.id, s.plane.id, _moved_plane(s)
        ),
        first=_plane_mode_first,
    ),
    "update_section_field": Call(
        "mesh_flat",
        lambda s: s.controller.update_section_field(s.visual.id, "fill", False),
        displayed=ALL_2D,
    ),
    # -- outlines, occlusion and loading
    "set_visual_outline": Call(
        "points", lambda s: s.controller.set_visual_outline(s.visual.id, 3)
    ),
    "set_visual_ambient_occlusion": Call(
        "mesh_flat",
        lambda s: s.controller.set_visual_ambient_occlusion(s.visual.id, False),
    ),
    "update_visual_render_field": Call(
        "points",
        lambda s: s.controller.update_visual_render_field(
            s.visual.id, "outline.slot", 3
        ),
    ),
    "set_label_selection": Call(
        "labels", lambda s: s.controller.set_label_selection(s.visual.id, {3: 2})
    ),
    "set_loading_config": Call(
        "multiscale_image",
        lambda s: s.controller.set_loading_config(s.visual.id, backstop_level=None),
        first=lambda s: s.controller.set_loading_config(s.visual.id, backstop_level=1),
    ),
    "set_lod_config": Call(
        "multiscale_mesh",
        lambda s: s.controller.set_lod_config(s.visual.id, camera_motion="full"),
    ),
    # -- asking for it
    "reslice_all": Call(
        "image",
        lambda s: s.controller.reslice_all(),
        first=lambda s: s.controller.render_manager.invalidate_store(s.store.id),
    ),
    "reslice_scene": Call(
        "image",
        lambda s: s.controller.reslice_scene(s.scene.id),
        first=lambda s: s.controller.render_manager.invalidate_store(s.store.id),
    ),
    "reslice_visual": Call(
        "image",
        lambda s: s.controller.reslice_visual(s.visual.id),
        first=lambda s: s.controller.render_manager.invalidate_store(s.store.id),
    ),
    "request_draw": Call("points", lambda s: s.controller.request_draw()),
    "update_render_config_field": Call(
        "points",
        lambda s: s.controller.update_render_config_field("outline", "enabled", False),
    ),
}


def _members() -> set[str]:
    """The controller's public methods and settable properties."""
    return {
        name
        for name, member in vars(CellierController).items()
        if not name.startswith("_")
        and (
            member.fset is not None
            if isinstance(member, property)
            else callable(member) or isinstance(member, (classmethod, staticmethod))
        )
    }


def test_every_member_is_listed():
    assert not set(CHANGES) & set(QUIET)
    assert set(CHANGES) | set(QUIET) == _members()


@pytest.mark.parametrize("name", CHANGES)
async def test_a_change_draws(name, tmp_path):
    call = CHANGES[name]
    shown = Shown(call.kind, tmp_path, call.displayed)
    await shown.load()
    await shown.change(lambda: call.first(shown))

    outcome = await shown.change(lambda: call.do(shown))

    assert outcome == (True, False)


@pytest.mark.parametrize("moved", ["camera", "dims", "planes", "transform"])
async def test_a_scope_ends_with_the_right_picture(moved, tmp_path):
    """The changes in the scope, and what its end loads, are all drawn."""
    shown = Shown("multiscale_image", tmp_path)
    await shown.load()
    controller, visual_id = shown.controller, shown.visual.id
    _clip_first(shown)
    further = shown.plane.plane.model_copy(
        update={"offset": shown.plane.plane.offset + 2.0}
    )
    scope, change = {
        "camera": (
            lambda: controller.camera_interaction(shown.canvas_id),
            lambda: controller.set_camera_state(shown.canvas_id, _moved_camera(shown)),
        ),
        "dims": (
            lambda: controller.dims_interaction(shown.scene.id),
            lambda: controller.update_slice_indices(shown.scene.id, {0: 1.0}),
        ),
        "planes": (
            lambda: controller.plane_interaction(visual_id),
            lambda: controller.set_clipping_plane(visual_id, shown.plane.id, further),
        ),
        "transform": (
            lambda: controller.transform_interaction(visual_id),
            lambda: controller.set_visual_transform(visual_id, _moved_transform(shown)),
        ),
    }[moved]

    def move() -> None:
        with scope():
            change()

    assert await shown.change(move) == (True, False)


@pytest.mark.parametrize("kind", ["labels", "multiscale_labels"])
async def test_a_paint_session_draws_every_step(kind, tmp_path):
    shown = Shown(kind, tmp_path, ALL_2D)
    await shown.load()
    paint = shown.controller.add_paint_controller(
        shown.visual.id, shown.canvas_id, brush_value=9, brush_radius_voxels=3.0
    )
    gesture = uuid4()
    press, move, release = (
        SimpleNamespace(
            world_coordinate=np.array([0.0, 0.0, y, x]),
            gesture_id=gesture,
            button=1,
            buttons=(1,),
            modifiers=(),
        )
        for y, x in ((6.0, 6.0), (10.0, 10.0), (10.0, 10.0))
    )

    assert await shown.change(lambda: paint._on_mouse_press(press)) == (True, False)
    assert await shown.change(lambda: paint._on_mouse_move(move)) == (True, False)
    assert not (await shown.change(lambda: paint._on_mouse_release(release))).stale
    for step in (paint.undo, paint.redo, paint.abort):
        assert await shown.change(step) == (True, False)
