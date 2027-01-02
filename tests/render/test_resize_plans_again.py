"""A canvas that changed size is planned for again once the size is still.

The size sets the detail level and, in a 2D view, how much of the world is in
view.  Nothing about the camera changes, so nothing else plans the scene.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from cellier.controller import CellierController
from cellier.events import CameraChangedEvent, CameraInteractionEvent
from cellier.render._config import (
    CameraConfig,
    RenderManagerConfig,
    TemporalAccumulationConfig,
)
from cellier.visuals import (
    MultiscaleImageRenderConfig,
    MultiscaleImageSingleAppearance,
)
from tests.render._masked import lazy_store
from tests.render.conftest import drain_loading

VIEW_2D = ("y", "x")
VIEW_3D = ("z", "y", "x")
SETTLE_S = 0.05


class _Scene:
    """A two-level volume of noise on one canvas."""

    def __init__(self, store, displayed, size, *, gui="offscreen", **camera) -> None:
        camera = {"settle_threshold_s": SETTLE_S, **camera}
        self.controller = controller = CellierController(
            gui=gui,
            render_config=RenderManagerConfig(
                camera=CameraConfig(**camera),
                temporal=TemporalAccumulationConfig(enabled=False),
            ),
        )
        self.scene = controller.add_scene(
            coordinate_system=[(axis, "space") for axis in "zyx"],
            displayed_axes=displayed,
            name="scene",
            render_modes={"2d", "3d"},
        )
        controller.add_image_multiscale(
            store.model_copy(deep=True),
            self.scene.id,
            single=MultiscaleImageSingleAppearance(color_map="grays", clim=(0, 1)),
            render_config=MultiscaleImageRenderConfig(
                gpu_budget_bytes=32 * 1024**2,
                gpu_budget_bytes_2d=32 * 1024**2,
                block_size=8,
            ),
        )
        controller.add_canvas(self.scene.id, canvas_size=size)
        (self.canvas_id,) = controller.get_canvas_ids(self.scene.id)
        self.view = controller.get_canvas_view(self.canvas_id)
        controller.fit_camera(self.scene.id)
        self.plans = []
        plan = controller._run_camera_reslice
        controller._run_camera_reslice = lambda scene_id: (
            self.plans.append(scene_id),
            plan(scene_id),
        )

    def resize(self, size: tuple[int, int]) -> None:
        """What a backend does when its window changes size."""
        self.view.widget.set_logical_size(*size)
        self.view._on_canvas_resize(*size)

    def draw(self) -> np.ndarray:
        # Ray starts vary from frame to frame.  Draw every frame alike.
        self.controller.render_manager.reset_frame_counters(self.scene.id)
        return np.asarray(self.view.widget.draw()).astype(int)


@pytest.fixture(scope="module")
def noise(tmp_path_factory):
    data = np.random.default_rng(0).random((64, 64, 64)).astype(np.float32)
    return lazy_store(tmp_path_factory.mktemp("resize"), "noise", data)


@pytest.mark.parametrize(
    ("displayed", "small", "large", "zoom"),
    [
        (VIEW_2D, (24, 24), (240, 240), 1.0),
        (VIEW_2D, (40, 40), (120, 40), 0.3),
        (VIEW_3D, (24, 24), (240, 240), 1.0),
    ],
    ids=["2d finer", "2d wider", "3d finer"],
)
async def test_an_enlarged_canvas_ends_as_a_fresh_one(
    noise, displayed, small, large, zoom
):
    resized, fresh = (_Scene(noise, displayed, size) for size in (small, large))
    state = resized.controller.get_camera_state(resized.canvas_id)
    state = state._replace(extent=tuple(zoom * length for length in state.extent))
    for shown in (resized, fresh):
        shown.controller.set_camera_state(shown.canvas_id, state)
        shown.controller.reslice_all()
        await drain_loading(shown.controller)
    resized.draw()

    resized.resize(large)
    at_once = resized.draw()
    await drain_loading(resized.controller)

    wanted = fresh.draw()
    assert np.abs(at_once - wanted).max() > 100
    difference = np.abs(resized.draw() - wanted).max(axis=-1)
    if displayed == VIEW_2D:
        assert not difference.any()
    else:
        # The bricks sit elsewhere in the 3D cache, where the sampling rounds
        # differently: a few rays change, by how much depends on the machine.
        assert (difference > 10).mean() < 0.001


async def test_a_resize_is_planned_once_and_is_no_camera_motion(noise):
    shown = _Scene(noise, VIEW_3D, (24, 24))
    shown.draw()
    heard = []
    for event in (CameraChangedEvent, CameraInteractionEvent):
        shown.controller._outgoing_events.subscribe(event, heard.append)
    # Moved by hand: a slow draw would outlast the settle time of a real clock.
    now = 0.0
    shown.controller._resize_driver._clock = lambda: now

    for width in (40, 60, 80):
        shown.resize((width, 40))
        shown.draw()
        now += 0.6 * SETTLE_S  # two of these outlast it, so each resize must restart it
        await asyncio.sleep(1.2 * SETTLE_S)  # the timer wakes and reads the clock
    assert not shown.plans

    now += SETTLE_S
    await drain_loading(shown.controller)
    assert shown.plans == [shown.scene.id]
    assert not heard


def test_without_a_loop_it_is_planned_at_once_for_the_new_shape(noise):
    """Ahead of the frame, which is what gives pygfx's camera its aspect."""
    shown = _Scene(noise, VIEW_3D, (40, 40))
    shown.draw()
    requests = []
    capture = shown.view.capture_reslicing_request
    shown.view.capture_reslicing_request = lambda *args, **kwargs: (
        requests.append(capture(*args, **kwargs)) or requests[-1]
    )

    shown.resize((160, 40))

    (request,) = requests
    near = request.frustum_corners[0]
    sides = np.linalg.norm(near[1] - near[0]), np.linalg.norm(near[2] - near[1])
    assert sides[0] / sides[1] == pytest.approx(4.0)


async def test_a_moving_camera_plans_when_it_stops(noise):
    shown = _Scene(noise, VIEW_3D, (24, 24))
    shown.draw()
    state = shown.controller.get_camera_state(shown.canvas_id)
    x, y, z = state.position
    shown.resize((80, 40))
    with shown.controller.camera_interaction(shown.canvas_id):
        for step in range(15):
            shown.controller.set_camera_state(
                shown.canvas_id, state._replace(position=(x + step + 1.0, y, z))
            )
            await asyncio.sleep(SETTLE_S / 5)
        assert not shown.controller._resize_driver.tasks()
        assert not shown.plans

    await drain_loading(shown.controller)
    assert shown.plans == [shown.scene.id]


@pytest.mark.parametrize("end", ["remove_canvas", "remove_scene", "close"])
async def test_no_plan_follows_a_canvas_that_is_gone(noise, end):
    shown = _Scene(noise, VIEW_2D, (24, 24))
    shown.resize((80, 40))
    assert shown.controller._resize_driver.tasks()

    if end == "close":
        shown.controller.close()
    elif end == "remove_scene":
        shown.controller.remove_scene(shown.scene.id)
    else:
        shown.controller.remove_canvas(shown.canvas_id)

    assert not shown.controller._resize_driver.tasks()
    await asyncio.sleep(3 * SETTLE_S)
    assert not shown.plans


def test_a_qt_window_plans_again(noise, qtbot):
    shown = _Scene(noise, VIEW_2D, None, gui="qt")
    widget = shown.view.widget
    qtbot.addWidget(widget)
    widget.resize(60, 40)
    widget.show()
    qtbot.waitUntil(lambda: bool(shown.plans), timeout=10_000)
    shown.plans.clear()

    widget.resize(120, 90)

    qtbot.waitUntil(lambda: bool(shown.plans), timeout=10_000)
    assert shown.scene.canvases[shown.canvas_id].size == (120, 90)
