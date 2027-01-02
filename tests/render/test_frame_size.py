"""Drawing a canvas with fewer pixels while something moves.

``FrameSize`` writes rendercanvas's private ``_size_info``, so the first group
draws on every canvas class cellier makes: a rendercanvas that stops reading
the size there fails here.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pygfx as gfx
import pytest
from pydantic import ValidationError

from cellier.controller import CellierController
from cellier.data.image._image_memory_store import ImageMemoryStore
from cellier.render import ReduceCanvasResolutionConfig, RenderManagerConfig
from cellier.render._frame_size import FrameSize
from cellier.scene.dims import spatial_axes, world_coordinate_system
from cellier.visuals import InMemoryImageSingleAppearance

SECTION = "reduce_canvas_resolution_while_moving"


# ---------------------------------------------------------------------------
# Every canvas class
# ---------------------------------------------------------------------------


@pytest.fixture(params=["offscreen", "qt", "anywidget"])
def drawn(request, offscreen_renderer):
    """A canvas of one toolkit, its renderer, and a draw that returns a picture."""
    if request.param == "offscreen":
        from rendercanvas.offscreen import OffscreenRenderCanvas

        canvas = OffscreenRenderCanvas(size=(80, 60), pixel_ratio=2.0)
    elif request.param == "qt":
        request.getfixturevalue("qtbot")
        from rendercanvas.pyside6 import QRenderWidget

        canvas = QRenderWidget(size=(80, 60), present_method="bitmap")
        canvas._size_info.set_physical_size(160, 120, 2.0)
    else:
        pytest.importorskip("anywidget")
        from cellier.gui.anywidget._canvas import AnywidgetCanvas

        canvas = AnywidgetCanvas()
        canvas._size_info.set_physical_size(160, 120, 2.0)

    renderer = gfx.WgpuRenderer(canvas)
    scene = gfx.Scene()
    scene.add(gfx.Background.from_color("#f00"))
    camera = gfx.OrthographicCamera(10, 10)
    pictures = []

    def draw() -> tuple[int, ...]:
        pictures.clear()
        canvas.request_draw(lambda: renderer.render(scene, camera))
        canvas._rc_present_bitmap = lambda *, data, **_: pictures.append(
            np.asarray(data)
        )
        canvas._draw_and_present(force_sync=True)
        return pictures[-1].shape[:2]

    yield SimpleNamespace(canvas=canvas, renderer=renderer, draw=draw)
    canvas.close()


def test_a_canvas_draws_fewer_pixels_and_then_all_again(drawn):
    size = FrameSize(drawn.canvas, drawn.renderer)
    logical = drawn.canvas.get_logical_size()
    assert drawn.draw() == (120, 160)

    assert size.apply(0.5) is True
    assert drawn.draw() == (30, 40)
    assert drawn.renderer.physical_size == (40, 30)
    assert drawn.canvas.get_logical_size() == logical
    assert size.full == (160, 120)

    assert size.apply(None) is True
    assert drawn.draw() == (120, 160)
    assert drawn.canvas.get_logical_size() == logical


def test_the_logical_size_survives_an_odd_size(drawn):
    """A rounded physical size must not move pointer positions."""
    drawn.canvas._size_info.set_physical_size(161, 121, 2.0)
    size = FrameSize(drawn.canvas, drawn.renderer)
    size.apply(0.3)
    assert drawn.canvas.get_logical_size() == (80.5, 60.5)
    size.apply(None)
    assert drawn.canvas.get_physical_size() == (161, 121)
    assert drawn.canvas.get_logical_size() == (80.5, 60.5)


def test_a_resize_while_small_is_kept(drawn):
    """The toolkit sets a new size mid-motion, and that is the one restored."""
    size = FrameSize(drawn.canvas, drawn.renderer)
    size.apply(1.0)
    drawn.canvas._size_info.set_physical_size(200, 100, 2.0)
    assert size.full == (200, 100)
    assert size.apply(1.0) is True
    assert drawn.draw() == (50, 100)
    size.apply(None)
    assert drawn.draw() == (100, 200)


def test_it_never_raises_the_resolution(drawn):
    size = FrameSize(drawn.canvas, drawn.renderer)
    assert size.apply(4.0) is False
    assert drawn.draw() == (120, 160)


def test_changing_the_size_asks_for_no_resize_event(drawn):
    drawn.canvas._size_info["changed"] = False
    size = FrameSize(drawn.canvas, drawn.renderer)
    size.apply(1.0)
    size.apply(None)
    assert drawn.canvas._size_info["changed"] is False


# ---------------------------------------------------------------------------
# When a viewer's canvases use it
# ---------------------------------------------------------------------------


@pytest.fixture
def moving(offscreen_renderer):
    """A scene with a 2D and a 3D view, drawn on demand by the test."""
    controller = CellierController(gui="offscreen")
    controller.camera_reslice_enabled = False
    views = {}
    for name, axes in (("2d", ("y", "x")), ("3d", ("z", "y", "x"))):
        scene = controller.add_scene(
            displayed_axes=axes,
            coordinate_system=world_coordinate_system(spatial_axes("z", "y", "x")),
            name=name,
        )
        controller.add_image(
            ImageMemoryStore(data=np.ones((8, 16, 16), dtype=np.float32)),
            scene.id,
            single=InMemoryImageSingleAppearance(color_map="viridis", clim=(0, 1)),
        )
        controller.add_canvas(scene.id, canvas_size=(80, 60))
        (canvas_id,) = controller.get_canvas_ids(scene.id)
        view = controller.render_manager._canvases[canvas_id]
        view._canvas._size_info.set_physical_size(160, 120, 2.0)
        views[name] = SimpleNamespace(scene_id=scene.id, canvas_id=canvas_id, view=view)

    def size(name: str) -> tuple[int, int]:
        view = views[name].view
        view._draw_frame()
        return view._canvas.get_physical_size()

    def set_(field, value):
        controller.update_render_config_field(SECTION, field, value)

    yield SimpleNamespace(
        controller=controller,
        manager=controller.render_manager,
        views=views,
        size=size,
        set=set_,
    )
    controller.close()


def test_it_is_off_by_default(moving):
    config = RenderManagerConfig().reduce_canvas_resolution_while_moving
    assert (config.camera_2d, config.camera_3d, config.dims) == (False, False, False)
    moving.manager.set_camera_moving(moving.views["3d"].canvas_id, True)
    moving.manager.set_dims_scrubbing(moving.views["3d"].scene_id, True)
    assert moving.size("3d") == (160, 120)


@pytest.mark.parametrize("name", ["2d", "3d"])
def test_each_camera_has_its_own_switch(moving, name):
    other = {"2d": "3d", "3d": "2d"}[name]
    for view in moving.views.values():
        moving.manager.set_camera_moving(view.canvas_id, True)
    moving.set(f"camera_{name}", True)
    assert moving.size(name) == (80, 60)
    assert moving.size(other) == (160, 120)

    moving.manager.set_camera_moving(moving.views[name].canvas_id, False)
    assert moving.size(name) == (160, 120)


def test_a_slider_lowers_the_canvases_of_its_scene(moving):
    moving.set("dims", True)
    moving.manager.set_dims_scrubbing(moving.views["2d"].scene_id, True)
    assert moving.size("2d") == (80, 60)
    assert moving.size("3d") == (160, 120)
    moving.manager.set_dims_scrubbing(moving.views["2d"].scene_id, False)
    assert moving.size("2d") == (160, 120)


def test_overlapping_motions_restore_at_the_last(moving):
    view = moving.views["3d"]
    moving.set("dims", True)
    moving.set("camera_3d", True)
    moving.manager.set_dims_scrubbing(view.scene_id, True)
    moving.manager.set_camera_moving(view.canvas_id, True)
    assert moving.size("3d") == (80, 60)
    moving.manager.set_dims_scrubbing(view.scene_id, False)
    assert moving.size("3d") == (80, 60)
    moving.manager.set_camera_moving(view.canvas_id, False)
    assert moving.size("3d") == (160, 120)


def test_a_canvas_added_during_a_drag_joins_it(moving):
    scene_id = moving.views["3d"].scene_id
    moving.set("dims", True)
    moving.manager.set_dims_scrubbing(scene_id, True)
    moving.controller.add_canvas(scene_id, canvas_size=(80, 60))
    view = moving.manager._canvases[moving.controller.get_canvas_ids(scene_id)[-1]]
    view._canvas._size_info.set_physical_size(160, 120, 2.0)
    view._draw_frame()
    assert view._canvas.get_physical_size() == (80, 60)


def test_a_field_set_during_the_motion_takes_effect(moving):
    moving.set("camera_3d", True)
    moving.manager.set_camera_moving(moving.views["3d"].canvas_id, True)
    assert moving.size("3d") == (80, 60)
    moving.set("pixel_ratio", 0.5)
    assert moving.size("3d") == (40, 30)
    moving.set("camera_3d", False)
    assert moving.size("3d") == (160, 120)


def test_a_screenshot_while_moving_is_at_full_size(moving):
    view = moving.views["3d"]
    before = moving.controller.screenshot(view.canvas_id)
    moving.set("camera_3d", True)
    moving.manager.set_camera_moving(view.canvas_id, True)
    assert moving.size("3d") == (80, 60)
    assert moving.controller.screenshot(view.canvas_id).shape == before.shape


async def test_a_pick_lands_on_the_same_node(moving, reslice):
    view = moving.views["2d"]
    await reslice(moving.controller, view.scene_id)
    moving.controller.fit_camera(view.scene_id)
    moving.size("2d")
    at_rest = view.view._renderer.get_pick_info((40, 30))["world_object"]
    moving.set("camera_2d", True)
    moving.manager.set_camera_moving(view.canvas_id, True)
    assert moving.size("2d") == (80, 60)
    assert view.view._renderer.get_pick_info((40, 30))["world_object"] is at_rest
    assert at_rest is not None


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_the_ratio_is_above_zero(value):
    with pytest.raises(ValidationError):
        ReduceCanvasResolutionConfig(pixel_ratio=value)
