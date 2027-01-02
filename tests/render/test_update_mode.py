"""When a canvas draws: ``update_mode``, settling, and input at a resting canvas.

An on-demand canvas draws a frame only when one was asked for.  After a change it
asks for each next frame itself until temporal accumulation has settled, and then
rests.  Most tests count those requests on an offscreen canvas, which draws when
told to; one runs a Qt canvas on its own scheduler.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from cellier.controller import CellierController
from cellier.data.image._image_memory_store import ImageMemoryStore
from cellier.render import RenderManagerConfig
from cellier.render._config import TemporalAccumulationConfig
from cellier.render.canvas_view import CanvasView
from cellier.visuals import InMemoryImageSingleAppearance

#: Frames to settle at the default blend weight of 0.1.
SETTLED = 44


@pytest.fixture
def make_viewer(qtbot):
    """Build controllers with one image in one scene; close them afterwards."""
    controllers = []

    def make(axes=("z", "y", "x"), n_canvases=1, gui="offscreen", **config):
        controller = CellierController(
            gui=gui, render_config=RenderManagerConfig(**config)
        )
        controllers.append(controller)
        scene = controller.add_scene(
            displayed_axes=axes, name="scene", render_modes={"2d", "3d"}
        )
        controller.add_image(
            ImageMemoryStore(data=np.zeros((8, 16, 16), dtype=np.float32)),
            scene.id,
            single=InMemoryImageSingleAppearance(color_map="viridis", clim=(0, 1)),
        )
        for _ in range(n_canvases):
            controller.add_canvas(scene.id, canvas_size=(64, 48))
        views = [
            controller.get_canvas_view(canvas_id)
            for canvas_id in controller.get_canvas_ids(scene.id)
        ]
        return SimpleNamespace(
            controller=controller, scene=scene, views=views, view=views[0]
        )

    yield make
    for controller in controllers:
        controller.close()


class OnDemand:
    """Draws an offscreen canvas as the on-demand scheduler does."""

    def __init__(self, view) -> None:
        self.canvas = view.widget
        self.asked = False
        ask = self.canvas.request_draw

        def request_draw(draw_function=None) -> None:
            self.asked = True
            ask(draw_function)

        self.canvas.request_draw = request_draw

    def frames(self, limit: int = 200) -> int:
        """Draw while frames are asked for, *limit* at most; how many it took."""
        for drawn in range(limit):
            if not self.asked:
                return drawn
            self.asked = False
            self.canvas.draw()
        return limit


# -- settling -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("temporal", "expected"),
    [
        ({}, SETTLED),
        ({"blend_weight": 0.2}, 21),
        ({"blend_weight": 1.0}, 1),
        ({"enabled": False}, 1),
    ],
)
def test_a_changed_3d_canvas_draws_until_settled_then_rests(
    make_viewer, temporal, expected
):
    viewer = make_viewer(temporal=TemporalAccumulationConfig(**temporal))
    canvas = OnDemand(viewer.view)

    viewer.view.request_draw()

    assert canvas.frames() == expected
    assert canvas.frames() == 0


def test_a_changed_2d_canvas_draws_one_frame(make_viewer):
    viewer = make_viewer(axes=("y", "x"))
    canvas = OnDemand(viewer.view)

    viewer.view.request_draw()

    assert canvas.frames() == 1


def test_a_change_while_settling_starts_the_count_again(make_viewer):
    viewer = make_viewer()
    canvas = OnDemand(viewer.view)
    viewer.view.request_draw()
    assert canvas.frames(limit=10) == 10

    viewer.view.request_draw()

    assert canvas.frames() == SETTLED


def test_a_frame_of_a_settled_picture_does_not_settle_again(make_viewer):
    viewer = make_viewer()
    canvas = OnDemand(viewer.view)
    viewer.view.request_draw()
    canvas.frames()

    viewer.view.request_frame()

    assert canvas.frames() == 1


def test_each_canvas_settles_on_its_own(make_viewer):
    viewer = make_viewer(n_canvases=2)
    moved, still = (OnDemand(view) for view in viewer.views)

    viewer.view.request_draw()

    assert moved.frames() == SETTLED
    assert still.frames() == 0


def test_a_capture_asks_for_no_frames(make_viewer):
    viewer = make_viewer()
    canvas = OnDemand(viewer.view)
    viewer.view.is_capture = True

    canvas.canvas.draw()

    assert not canvas.asked


# -- accumulation is 3D only, and stays as configured -----------------------------


def _switch(viewer, axes) -> None:
    viewer.controller.set_displayed_axes(viewer.scene.id, axes)


def test_switching_to_3d_leaves_accumulation_off_if_it_is_off(make_viewer):
    viewer = make_viewer(
        axes=("y", "x"), temporal=TemporalAccumulationConfig(enabled=False)
    )

    _switch(viewer, (0, 1, 2))

    assert not viewer.view._accum_pass.enabled


def test_accumulation_enabled_in_2d_takes_effect_in_3d(make_viewer):
    viewer = make_viewer(
        axes=("y", "x"), temporal=TemporalAccumulationConfig(enabled=False)
    )

    viewer.controller.temporal_enabled = True
    assert not viewer.view._accum_pass.enabled

    _switch(viewer, (0, 1, 2))
    assert viewer.view._accum_pass.enabled

    _switch(viewer, (1, 2))
    assert not viewer.view._accum_pass.enabled


def test_the_frame_count_leaves_out_canvases_that_do_not_accumulate(make_viewer):
    viewer = make_viewer(n_canvases=2)
    manager = viewer.controller.render_manager
    for view in viewer.views:
        view.invalidate_accumulation()
    for _ in range(3):
        viewer.view.widget.draw()
    assert manager.temporal_frame_count == 0

    viewer.views[1].set_accumulation_enabled(False)
    assert manager.temporal_frame_count == 3

    _switch(viewer, (1, 2))
    assert manager.temporal_frame_count is None


# -- the setting -------------------------------------------------------------------


def test_update_mode_is_configured_and_set_live(make_viewer):
    assert RenderManagerConfig().update_mode == "ondemand"
    viewer = make_viewer()

    viewer.controller.set_update_mode("continuous")

    assert viewer.controller.render_config.update_mode == "continuous"
    with pytest.raises(ValueError, match="ondemand"):
        viewer.controller.set_update_mode("on_demand")
    with pytest.raises(ValidationError):
        RenderManagerConfig(update_mode="on_demand")


def _scheduler(view):
    return view.widget._BaseRenderCanvas__scheduler


@pytest.mark.parametrize("gui", ["qt", "anywidget"])
def test_every_canvas_follows_the_setting(make_viewer, gui):
    viewer = make_viewer(gui=gui, update_mode="ondemand", max_fps=50.0)
    controller, view = viewer.controller, viewer.view
    assert (_scheduler(view)._mode, _scheduler(view)._max_fps) == ("ondemand", 50.0)

    controller.set_max_fps(60)
    assert (_scheduler(view)._mode, _scheduler(view)._max_fps) == ("ondemand", 60.0)

    controller.set_update_mode("continuous")
    assert (_scheduler(view)._mode, _scheduler(view)._max_fps) == ("continuous", 60.0)

    controller.add_canvas(viewer.scene.id)
    later = controller.get_canvas_view(controller.get_canvas_ids(viewer.scene.id)[-1])
    assert _scheduler(later)._mode == "continuous"


@pytest.mark.parametrize("gui", ["qt", "anywidget"])
def test_switching_to_on_demand_asks_for_a_frame(make_viewer, gui):
    """A picture still settling must go on, and now each frame is asked for."""
    viewer = make_viewer(gui=gui, update_mode="continuous")
    _scheduler(viewer.view)._draw_requested = False

    viewer.controller.set_update_mode("ondemand")

    assert _scheduler(viewer.view)._draw_requested


# -- a canvas on its own scheduler ---------------------------------------------------


def test_a_qt_canvas_settles_rests_and_wakes(make_viewer, qtbot):
    viewer = make_viewer(
        gui="qt",
        update_mode="ondemand",
        max_fps=100.0,
        temporal=TemporalAccumulationConfig(blend_weight=0.5),
    )
    view, frames = viewer.view, []
    draw = view._draw_frame_inner
    view._draw_frame_inner = lambda: (frames.append(1), draw())
    viewer.controller.fit_camera(viewer.scene.id)
    qtbot.addWidget(view.widget)
    view.widget.resize(64, 48)
    view.widget.show()

    def at_rest() -> bool:
        return view._accum_pass.settled and not _scheduler(view)._draw_requested

    qtbot.waitUntil(lambda: bool(frames) and at_rest(), timeout=10_000)
    qtbot.wait(100)
    rested = len(frames)
    qtbot.wait(300)
    assert len(frames) == rested

    viewer.controller.request_draw()
    qtbot.waitUntil(lambda: len(frames) > rested and at_rest(), timeout=10_000)
    qtbot.wait(100)
    # 7 frames settle a blend weight of 0.5.
    assert len(frames) == rested + 7


# -- input -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("event", "asks"),
    [
        ({"event_type": "wheel"}, True),
        ({"event_type": "pointer_down", "buttons": (1,)}, True),
        ({"event_type": "pointer_up", "buttons": ()}, True),
        ({"event_type": "pointer_move", "buttons": (1,)}, True),
        ({"event_type": "pointer_move", "buttons": ()}, False),
        ({"event_type": "pointer_move"}, False),
        ({"event_type": "key_down"}, True),
        ({"event_type": "key_up"}, True),
        ({"event_type": "pointer_enter"}, False),
        ({"event_type": "char"}, False),
    ],
)
def test_input_that_may_change_the_picture_asks_for_a_frame(event, asks):
    requests = []

    canvas = SimpleNamespace(request_draw=lambda: requests.append(1))
    CanvasView._on_canvas_input(SimpleNamespace(_canvas=canvas), event)

    assert bool(requests) is asks


@pytest.mark.parametrize("gui", ["qt", "anywidget"])
def test_a_canvas_asks_before_the_input_is_handled(make_viewer, gui):
    """A request made by the handler would be seen one tick late."""
    view = make_viewer(gui=gui).view
    handled = []
    view.widget.add_event_handler(handled.append, "wheel")
    _scheduler(view)._draw_requested = False

    view.widget.submit_event(
        {"event_type": "wheel", "dx": 0.0, "dy": 1.0, "x": 1.0, "y": 1.0}
        | {"buttons": (), "modifiers": ()}
    )

    assert not handled
    assert _scheduler(view)._draw_requested
