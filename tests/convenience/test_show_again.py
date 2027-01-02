"""Closing a viewer and showing it again, in Qt and in a notebook.

Closing takes the viewer off the screen and keeps it; ``controller.close()``
frees it.  Each test shows the same viewer and layout three times.
"""

from __future__ import annotations

import asyncio
import gc
import os
import signal
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from cellier.convenience import (
    AppearanceControls,
    ImageControl,
    Layout,
    OrthoViewer,
    Viewer,
    ViewerHandle,
    axis_values_from_ortho,
    axis_values_from_viewer,
    run_qt,
    show_notebook,
    show_qt,
)
from cellier.convenience._launch import _qt_runs_asyncio, _Showing
from cellier.convenience._startup import StartupState
from cellier.convenience.gui import build_canvas_widget, build_ortho_grid_widget
from cellier.data.image._image_memory_store import ImageMemoryStore
from cellier.render._canvas_listener import SILENT_LISTENER
from cellier.scene.dims import spatial_axes
from cellier.visuals import InMemoryImageSingleAppearance


@pytest.fixture(autouse=True)
def nothing_left_open():
    yield
    left = [showing.viewer for showing in _Showing.open_now]
    for viewer in left:
        viewer.controller.close()
    assert not left


def _add_image(viewer) -> None:
    viewer.add_image(
        ImageMemoryStore(data=np.random.default_rng(0).random((8, 16, 16), np.float32)),
        single=InMemoryImageSingleAppearance(color_map="viridis", clim=(0, 1)),
        controls=[ImageControl(fields=["visible", "clim"])],
    )


def _viewer(gui: str):
    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui=gui)
    _add_image(viewer)
    canvas_widget = build_canvas_widget(viewer, axis_values_from_viewer(viewer))
    layout = Layout(center=canvas_widget, left_dock=AppearanceControls())
    return viewer, layout, canvas_widget


def _canvas_views(viewer) -> list:
    return list(viewer.controller.render_manager._canvases.values())


# ---------------------------------------------------------------------------
# Qt
# ---------------------------------------------------------------------------


@pytest.fixture
def qt(qtbot, qapp, offscreen_gpu):
    """A Qt application that runs asyncio too, as `show_qt` needs."""
    with _qt_runs_asyncio(qapp):
        yield qtbot


def _slider(canvas_widget) -> float:
    return canvas_widget.dims_control._sliders[0].value()


def _show(qt, viewer, layout, **options):
    handle = show_qt(viewer, layout, **options)
    qt.waitUntil(lambda: viewer.startup_state is StartupState.READY, timeout=10_000)
    return handle


@pytest.mark.parametrize("close_by", ["handle", "window"])
def test_a_viewer_is_shown_three_times_in_qt_and_then_freed(qt, close_by):
    viewer, layout, canvas_widget = _viewer("qt")
    (view,) = _canvas_views(viewer)
    handles = []
    for position in (2, 3, 4):
        handle = _show(qt, viewer, layout)
        assert isinstance(handle, ViewerHandle)
        assert handle.is_open
        assert view.widget.window() is handle.window
        assert view.widget.isVisible()

        viewer.controller.update_slice_indices(viewer.scene.id, {0: position})
        assert _slider(canvas_widget) == position

        if close_by == "handle":
            handle.close()
        else:
            handle.window.close()
            qt.waitUntil(lambda handle=handle: not handle.is_open)
        handles.append(handle)
        # The canvas is the viewer's: taken out, and not closed.
        assert view.widget.parent() is None
        assert not view.widget.get_closed()
    assert not any(handle.is_open for handle in handles)

    viewer.controller.close()
    gone = [weakref.ref(view), weakref.ref(view._renderer)]
    del view, viewer, layout, canvas_widget, handle, handles
    gc.collect()
    assert [ref() for ref in gone] == [None, None]


def test_the_camera_and_a_setting_survive_closing(qt):
    viewer, layout, _ = _viewer("qt")
    (view,) = _canvas_views(viewer)
    _show(qt, viewer, layout).close()
    view._camera_2d.local.position = (3.0, 4.0, view._camera_2d.local.z)
    before = view._camera_2d.get_state()

    _show(qt, viewer, layout).close()

    assert np.allclose(view._camera_2d.get_state()["position"], before["position"])
    viewer.controller.close()


def test_closed_controls_hear_nothing(qt):
    viewer, layout, canvas_widget = _viewer("qt")
    _show(qt, viewer, layout).close()
    old = canvas_widget.dims_control
    _show(qt, viewer, layout)
    assert canvas_widget.dims_control is not old

    viewer.controller.update_slice_indices(viewer.scene.id, {0: 5})

    assert old._sliders[0].value() != 5
    viewer.controller.close()


def test_the_toggle_remembers_the_axes_it_showed(qt):
    viewer, layout, canvas_widget = _viewer("qt")
    _show(qt, viewer, layout)
    viewer.controller.set_displayed_axes(viewer.scene.id, (0, 2))
    viewer.controller.set_displayed_axes(viewer.scene.id, (0, 1, 2))
    remembered = canvas_widget.dims_control.toggle_axes
    _Showing.of(viewer).close_handle()
    _show(qt, viewer, layout)
    assert canvas_widget.dims_control.toggle_axes == remembered == ((0, 2), (0, 1, 2))
    viewer.controller.close()


def test_an_ortho_viewer_is_shown_again(qt):
    viewer = OrthoViewer(spatial_axes("z", "y", "x"), gui="qt")
    _add_image(viewer)
    grid = build_ortho_grid_widget(viewer, axis_values_from_ortho(viewer))
    layout = Layout(center=grid, left_dock=AppearanceControls())
    for _ in range(3):
        handle = _show(qt, viewer, layout)
        for view in _canvas_views(viewer):
            assert view.widget.window() is handle.window
        handle.close()
    viewer.controller.close()


def test_a_viewer_on_the_screen_is_refused(qt):
    viewer, layout, _ = _viewer("qt")
    handle = _show(qt, viewer, layout)
    with pytest.raises(RuntimeError, match="on the screen already"):
        show_qt(viewer, layout)
    with pytest.raises(RuntimeError, match="on the screen already"):
        run_qt(viewer, layout)
    assert handle.is_open
    viewer.controller.close()


def test_closing_the_controller_closes_the_window(qt):
    viewer, layout, _ = _viewer("qt")
    handle = _show(qt, viewer, layout)
    viewer.controller.close()
    assert not handle.is_open
    assert not handle.window.isVisible()


def test_nobody_has_to_keep_the_handle(qt):
    viewer, layout, _ = _viewer("qt")
    window = weakref.ref(_show(qt, viewer, layout).window)
    gc.collect()
    qt.wait(20)
    assert window() is not None
    assert window().isVisible()
    viewer.controller.close()


def test_a_window_that_refuses_to_close_is_still_open(qt):
    from PySide6.QtWidgets import QMainWindow

    class Stubborn(QMainWindow):
        refuses = True

        def closeEvent(self, event) -> None:
            if self.refuses:
                event.ignore()

    viewer, _, canvas_widget = _viewer("qt")
    window = Stubborn()
    window.setCentralWidget(canvas_widget.widget)
    handle = _show(qt, viewer, window)
    handle.close()
    assert handle.is_open

    window.refuses = False
    handle.close()
    assert not handle.is_open
    # A window of your own keeps its controls and can be shown again.
    _show(qt, viewer, window).close()
    viewer.controller.close()


def test_closing_before_the_data_is_there(qt):
    viewer, layout, _ = _viewer("qt")
    ready = []
    handle = show_qt(viewer, layout, on_ready=lambda: ready.append("first"))
    handle.close()
    assert viewer.controller.camera_reslice_enabled is True
    _show(qt, viewer, layout, on_ready=lambda: ready.append("second"))
    assert ready == ["second"]
    viewer.controller.close()


def test_a_stuck_start_is_reported_by_run_qt(qt):
    """The timer is a Qt one: ``run_qt`` starts it before its loop runs."""
    from PySide6.QtCore import QTimer

    viewer, layout, _ = _viewer("qt")
    (view,) = _canvas_views(viewer)
    view.widget.listener = SILENT_LISTENER
    stalled = []
    QTimer.singleShot(
        0, lambda: viewer.on_startup_stalled(lambda states: stalled.append(states))
    )
    QTimer.singleShot(400, lambda: _Showing.of(viewer).close_handle())
    run_qt(viewer, layout, stall_timeout=0.1)
    assert [list(states) for states in stalled] == [["scene"]]
    viewer.controller.close()


# ---------------------------------------------------------------------------
# run_qt
# ---------------------------------------------------------------------------


def _close_when_ready(viewer, then=lambda: None) -> None:
    """Close *viewer*'s window a moment after its data is there."""
    from PySide6.QtCore import QTimer

    def look() -> None:
        if viewer.startup_state is StartupState.READY:
            timer.stop()
            then()
            showing = _Showing.of(viewer)
            if showing is not None:
                showing.close_handle()

    timer = QTimer()
    timer.timeout.connect(look)
    timer.start(20)
    _close_when_ready.timer = timer


def test_run_qt_waits_and_leaves_the_application_running(qt, qapp):
    viewer, layout, canvas_widget = _viewer("qt")
    quits = []
    qapp.aboutToQuit.connect(lambda: quits.append(1))
    seen = []
    for position in (2, 3, 4):
        # Loading needs asyncio, which run_qt runs with Qt.
        viewer._startup = None
        _close_when_ready(
            viewer,
            lambda position=position: (
                viewer.controller.update_slice_indices(viewer.scene.id, {0: position}),
                seen.append(_slider(canvas_widget)),
            ),
        )
        assert run_qt(viewer, layout) is None
    assert seen == [2, 3, 4]
    assert not quits
    viewer.controller.close()


@pytest.mark.skipif(os.name == "nt", reason="os.kill ends the process on Windows")
def test_ctrl_c_closes_the_window_and_raises(qt):
    viewer, layout, _ = _viewer("qt")
    before = signal.getsignal(signal.SIGINT)
    for _ in range(2):
        viewer._startup = None
        from PySide6.QtCore import QTimer

        QTimer.singleShot(300, lambda: os.kill(os.getpid(), signal.SIGINT))
        with pytest.raises(KeyboardInterrupt):
            run_qt(viewer, layout)
        assert _Showing.of(viewer) is None
        assert signal.getsignal(signal.SIGINT) is before
    viewer.controller.close()


# ---------------------------------------------------------------------------
# Notebook
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["jupyter", "marimo"])
def test_a_viewer_is_shown_three_times_in_a_notebook_and_then_freed(host):
    pytest.importorskip("anywidget")
    if host == "marimo":
        pytest.importorskip("marimo")
    viewer, layout, canvas_view = _viewer("anywidget")
    (view,) = _canvas_views(viewer)
    for position in (2, 3, 4):
        handle = show_notebook(viewer, layout, host=host)
        assert isinstance(handle, ViewerHandle)
        viewer.controller.update_slice_indices(viewer.scene.id, {0: position})
        assert canvas_view.dims.slice_indices["0"] == position
        handle.close()
        assert not handle.is_open
        assert view.widget.comm is not None
        assert not view.widget.get_closed()

    viewer.controller.close()
    gone = weakref.ref(view)
    del view, viewer, layout, canvas_view, handle
    gc.collect()
    assert gone() is None


def test_running_a_cell_again_closes_what_it_showed():
    pytest.importorskip("anywidget")
    viewer, layout, _ = _viewer("anywidget")
    first = show_notebook(viewer, layout, host="jupyter")
    second = show_notebook(viewer, layout, host="jupyter")
    assert not first.is_open
    assert second.is_open
    viewer.controller.close()
    assert not second.is_open


def test_drawing_goes_on_when_every_prompt_sets_asyncios_hooks(qt):
    """What an IPython prompt with ``%gui qt`` does between two draws.

    rendercanvas would take its own tasks for asyncio's and close the canvas.
    """
    viewer, layout, _ = _viewer("qt")
    (view,) = _canvas_views(viewer)
    _show(qt, viewer, layout)
    before = sys.get_asyncgen_hooks()

    async def asyncio_hooks():
        return sys.get_asyncgen_hooks()

    # In a thread: Qt's own asyncio loop is running in this one.
    with ThreadPoolExecutor() as pool:
        hooks = pool.submit(asyncio.run, asyncio_hooks()).result()
    sys.set_asyncgen_hooks(*hooks)
    try:
        # Longer than rendercanvas's own look at its canvases, every 0.1 s.
        qt.wait(350)
    finally:
        sys.set_asyncgen_hooks(*before)

    assert not view.widget.get_closed()
    viewer.controller.close()
