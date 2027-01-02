"""A viewer with ``gui="terminal"`` on a fake terminal."""

from __future__ import annotations

import asyncio
import gc
import weakref

import numpy as np
import pytest

from cellier.convenience import Viewer
from cellier.convenience._launch import _init_view
from cellier.convenience._startup import StartupState
from cellier.data.image._image_memory_store import ImageMemoryStore
from cellier.scene.dims import spatial_axes
from cellier.visuals import InMemoryImageSingleAppearance
from tests.gui.terminal._fake_terminal import (
    GHOSTTY,
    GHOSTTY_OVER_SSH,
    FakeLink,
    FakeSurface,
    FakeTerminal,
)
from tests.gui.terminal.test_canvas import until


@pytest.fixture(autouse=True)
def gpu(offscreen_gpu): ...


def _viewer(displayed=("z", "y", "x")) -> tuple[Viewer, object]:
    viewer = Viewer(
        spatial_axes("z", "y", "x"), displayed_axes=displayed, gui="terminal"
    )
    z, y, x = np.ogrid[-1:1:32j, -1:1:32j, -1:1:32j]
    data = np.exp(-4 * (z**2 + y**2 + x**2)).astype(np.float32)
    viewer.add_image(
        ImageMemoryStore(data=data),
        single=InMemoryImageSingleAppearance(color_map="viridis", clim=(0, 1)),
    )
    viewer.add_canvas()
    canvas_id = viewer.canvases[0]
    return viewer, viewer.controller.get_canvas_view(canvas_id)


def _assert_same_picture(shown: np.ndarray, shot: np.ndarray) -> None:
    """Alike but for the edges: a capture averages four samples a pixel."""
    assert shown.shape == shot.shape
    difference = np.abs(shown.astype(int) - shot.astype(int))
    assert difference.mean() < 1.5
    assert (difference > 8).mean() < 0.06


def _show(view, answers) -> FakeTerminal:
    terminal = FakeTerminal()
    link = FakeLink(terminal, answers, asyncio.get_running_loop())
    view.widget.attach(FakeSurface(link))
    return terminal


async def test_the_settled_picture_is_what_a_capture_shows():
    viewer, view = _viewer()
    _init_view(viewer)
    terminal = _show(view, GHOSTTY)
    await until(lambda: viewer.startup_state is StartupState.READY, 10)
    await until(lambda: view._frame_state == "settled", 10)
    await asyncio.sleep(0.1)

    shot = viewer.controller.screenshot(view.canvas_id)
    assert shot.shape == (120, 120, 4)
    assert shot[..., :3].max() > 100
    _assert_same_picture(terminal.last, shot)

    # At rest nothing is drawn.
    received = len(terminal.received)
    await asyncio.sleep(0.2)
    assert len(terminal.received) == received
    viewer.controller.close()
    assert not terminal.pictures


async def test_as_text_a_change_sends_two_pictures():
    viewer, view = _viewer()
    _init_view(viewer)
    terminal = _show(view, GHOSTTY_OVER_SSH)
    await until(lambda: view._frame_state == "settled", 10)
    await asyncio.sleep(0.5)
    before = len(terminal.received)

    visual = viewer.scene.visuals[0]
    visual.single.clim = (0.0, 0.5)
    await until(lambda: view._frame_state == "changing", 10)
    await until(lambda: view._frame_state == "settled", 10)
    await asyncio.sleep(0.5)

    assert len(terminal.received) == before + 2
    colors = [
        len(np.unique(picture.reshape(-1, 4), axis=0))
        for _, picture in terminal.received[-2:]
    ]
    assert colors[0] <= 64 < colors[1]
    viewer.controller.close()


async def test_in_2d_each_frame_is_a_change():
    viewer, view = _viewer(("y", "x"))
    _init_view(viewer)
    terminal = _show(view, GHOSTTY_OVER_SSH)
    await until(lambda: viewer.startup_state is StartupState.READY, 10)
    await asyncio.sleep(0.5)
    assert view._frame_state == "changing"
    shot = viewer.controller.screenshot(view.canvas_id)
    _assert_same_picture(terminal.last, shot)
    viewer.controller.close()


async def test_a_motion_is_followed_by_the_exact_picture():
    viewer, view = _viewer()
    _init_view(viewer)
    controller = viewer.controller
    controller.update_render_config_field(
        "reduce_canvas_resolution_while_moving", "camera_3d", True
    )
    terminal = _show(view, GHOSTTY_OVER_SSH)
    await until(lambda: view._frame_state == "settled", 10)
    base = {"y": 30, "ntouches": 0, "touches": {}, "modifiers": ()}
    canvas = view.widget
    down = {"button": 1, "buttons": (1,), **base}
    canvas.submit_event({"event_type": "pointer_down", "x": 30, **down})
    for x in range(30, 50, 2):
        canvas.submit_event({"event_type": "pointer_move", "x": x, **down})
        await asyncio.sleep(0.03)
    assert terminal.last.shape == (60, 60, 4)
    canvas.submit_event({"event_type": "pointer_up", "x": 50, **down})
    await until(lambda: terminal.last.shape == (120, 120, 4), 5)
    await until(lambda: view._frame_state == "settled", 5)
    await asyncio.sleep(0.5)
    shot = controller.screenshot(view.canvas_id)
    _assert_same_picture(terminal.last, shot)
    controller.close()


async def test_a_closed_viewer_is_freed():
    viewer, view = _viewer()
    _init_view(viewer)
    terminal = _show(view, GHOSTTY)
    await until(lambda: terminal.received, 10)
    viewer.controller.close()
    gone = [weakref.ref(thing) for thing in (view, view.widget, view._renderer)]
    del viewer, view
    await asyncio.sleep(0.2)
    gc.collect()
    assert [ref() for ref in gone] == [None, None, None]


def test_it_is_made_before_any_loop_runs():
    viewer, view = _viewer()
    assert view.widget.surface is None
    assert not view.connected
    viewer.controller.close()
