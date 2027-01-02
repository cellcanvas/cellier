"""Tests for ``cellier.convenience._launch`` orchestration.

``_init_view`` is pure controller-orchestration, so it is exercised with a stub
controller/viewer and no Qt event loop. The notebook handle is likewise driven
with stubs.  Showing real viewers is in ``test_show_again.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

from cellier.convenience._launch import NotebookViewerHandle, _init_view
from cellier.convenience._startup import on_viewer_ready


def _handle(undo=lambda: None):
    """A subscription handle whose ``unsubscribe`` can be called twice."""
    done: list = []

    def unsubscribe():
        if not done:
            done.append(True)
            undo()

    return SimpleNamespace(unsubscribe=unsubscribe)


class StubController:
    """Records the calls ``_init_view`` makes; fires first-frame callbacks on demand."""

    def __init__(self, canvas_ids_map=None):
        self._id = uuid4()
        self._close_callbacks: list = []
        self.camera_reslice_enabled = True
        self._canvas_ids = canvas_ids_map or {}
        self.fit_calls: list = []
        self.reslice_enabled_at_fit: list = []
        self.reslice_calls: list = []
        self._first_frame_cbs: list = []
        self._connected_cbs: list = []
        # Canvases whose shown camera was placed from its model.
        self.placed: set = set()

    def _canvas_camera_placed(self, canvas_id):
        return canvas_id in self.placed

    def get_canvas_ids(self, scene_id):
        return self._canvas_ids.get(scene_id, [])

    def fit_camera(self, scene_id):
        self.fit_calls.append(scene_id)
        self.reslice_enabled_at_fit.append(self.camera_reslice_enabled)

    def on_scene_ready(self, scene_id, callback, owner_id=None):
        self.reslice_calls.append(scene_id)
        callback()
        return _handle()

    def on_scene_removed(self, scene_id, callback, owner_id=None):
        return _handle()

    def on_canvas_first_frame(self, canvas_id, cb, owner_id=None):
        self._first_frame_cbs.append(cb)
        return _handle(lambda: self._first_frame_cbs.remove(cb))

    def on_canvas_connected(self, canvas_id, cb, owner_id=None):
        self._connected_cbs.append(cb)
        return _handle(lambda: self._connected_cbs.remove(cb))

    def fire_connected(self):
        """Simulate the front end reporting the canvas live."""
        for cb in list(self._connected_cbs):
            cb()

    def fire_first_frames(self):
        """Simulate a rendered frame.

        Fires the connection first: a frame implies a live canvas, and
        startup now waits for the two in order.
        """
        self.fire_connected()
        for cb in list(self._first_frame_cbs):
            cb()


def _single_scene_viewer(controller, gui="qt"):
    scene = SimpleNamespace(id=uuid4())
    viewer = SimpleNamespace(
        controller=controller, scene=scene, gui=gui, _ready_callbacks=[]
    )
    return viewer, scene


# ---------------------------------------------------------------------------
# _init_view -- no-canvas branch
# ---------------------------------------------------------------------------


def test_no_canvas_reslices_directly_and_restores_reslice():
    controller = StubController()  # no canvas registered for the scene
    viewer, scene = _single_scene_viewer(controller)
    called = []

    _init_view(viewer, fit="ready", on_ready=lambda: called.append(1))

    assert controller.reslice_calls == [scene.id]
    assert controller.fit_calls == []  # no canvas -> never fits
    assert called == [1]
    assert controller.camera_reslice_enabled is True  # restored


def test_viewer_ready_callbacks_and_on_ready_both_fire():
    controller = StubController()
    viewer, _scene = _single_scene_viewer(controller)
    order = []
    viewer._ready_callbacks.append(lambda: order.append("viewer"))

    _init_view(viewer, on_ready=lambda: order.append("arg"))

    assert order == ["viewer", "arg"]


def _canvas_viewer():
    """A one-scene viewer whose startup waits for a first frame."""
    canvas_id = uuid4()
    scene_id = uuid4()
    controller = StubController({scene_id: [canvas_id]})
    viewer = SimpleNamespace(
        controller=controller,
        scene=SimpleNamespace(id=scene_id),
        gui="qt",
        _ready_callbacks=[],
    )
    return viewer, controller


def test_on_ready_cancelled_after_startup_began_does_not_fire():
    """The launcher reads the viewer's callbacks when startup finishes."""
    viewer, controller = _canvas_viewer()
    fired: list[int] = []
    handle = on_viewer_ready(viewer, lambda: fired.append(1))

    _init_view(viewer, fit="none")
    handle.unsubscribe()
    controller.fire_first_frames()

    assert fired == []
    assert not handle.active


def test_on_ready_registered_during_startup_fires_at_the_end():
    viewer, controller = _canvas_viewer()
    fired: list[int] = []

    _init_view(viewer, fit="none")
    handle = on_viewer_ready(viewer, lambda: fired.append(1))
    assert fired == []
    assert handle.active

    controller.fire_first_frames()

    assert fired == [1]
    assert not handle.active


def test_on_ready_after_startup_runs_at_once():
    viewer, controller = _canvas_viewer()
    _init_view(viewer, fit="none")
    controller.fire_first_frames()
    fired: list[int] = []

    handle = on_viewer_ready(viewer, lambda: fired.append(1))

    assert fired == [1]
    assert not handle.active


def test_on_ready_fires_on_the_first_startup_only():
    viewer, _controller = _single_scene_viewer(StubController())
    fired: list[int] = []
    on_viewer_ready(viewer, lambda: fired.append(1))

    _init_view(viewer)
    _init_view(viewer)

    assert fired == [1]


# ---------------------------------------------------------------------------
# _init_view -- canvas branch fit-policy matrix
# ---------------------------------------------------------------------------


def test_reslice_suppressed_until_ready_then_restored():
    canvas_id = uuid4()
    scene_id = uuid4()
    controller = StubController({scene_id: [canvas_id]})
    scene = SimpleNamespace(id=scene_id)
    viewer = SimpleNamespace(
        controller=controller, scene=scene, gui="qt", _ready_callbacks=[]
    )

    _init_view(viewer, fit="ready")

    # First frame has not fired yet: reslicing is suppressed, no fit happened.
    assert controller.camera_reslice_enabled is False
    assert controller.fit_calls == []

    controller.fire_first_frames()

    # fit="ready": fit on first frame + re-fit on ready == two fits.
    assert controller.fit_calls == [scene_id, scene_id]
    assert controller.camera_reslice_enabled is True  # restored after ready
    # The startup fit is suppressed.  The re-fit is not: it is a camera jump,
    # which reslices at once or not at all, so with reslicing still off the
    # re-fitted view would never load.
    assert controller.reslice_enabled_at_fit == [False, True]


def test_fit_immediate_fits_once():
    canvas_id = uuid4()
    scene_id = uuid4()
    controller = StubController({scene_id: [canvas_id]})
    scene = SimpleNamespace(id=scene_id)
    viewer = SimpleNamespace(
        controller=controller, scene=scene, gui="qt", _ready_callbacks=[]
    )

    _init_view(viewer, fit="immediate")
    controller.fire_first_frames()

    assert controller.fit_calls == [scene_id]  # no re-fit on ready


def test_fit_none_never_fits():
    canvas_id = uuid4()
    scene_id = uuid4()
    controller = StubController({scene_id: [canvas_id]})
    scene = SimpleNamespace(id=scene_id)
    viewer = SimpleNamespace(
        controller=controller, scene=scene, gui="qt", _ready_callbacks=[]
    )

    _init_view(viewer, fit="none")
    controller.fire_first_frames()

    assert controller.fit_calls == []


def test_default_fit_is_ready_for_unplaced_cameras():
    canvas_id = uuid4()
    scene_id = uuid4()
    controller = StubController({scene_id: [canvas_id]})
    viewer, _ = _single_scene_viewer(controller)
    viewer.scene.id = scene_id

    _init_view(viewer)
    controller.fire_first_frames()

    assert controller.fit_calls == [scene_id, scene_id]


def test_default_fit_keeps_cameras_placed_from_their_models():
    """A restored viewer keeps its saved view; an unplaced scene still fits."""
    placed_canvas, other_canvas = uuid4(), uuid4()
    placed_scene, other_scene = uuid4(), uuid4()
    controller = StubController(
        {placed_scene: [placed_canvas], other_scene: [other_canvas]}
    )
    controller.placed.add(placed_canvas)
    viewer = SimpleNamespace(
        controller=controller,
        scenes={
            "a": SimpleNamespace(id=placed_scene),
            "b": SimpleNamespace(id=other_scene),
        },
        gui="qt",
        _ready_callbacks=[],
    )

    _init_view(viewer)
    controller.fire_first_frames()

    assert controller.fit_calls == [other_scene, other_scene]


def test_an_explicit_fit_overrides_placed_cameras():
    canvas_id = uuid4()
    scene_id = uuid4()
    controller = StubController({scene_id: [canvas_id]})
    controller.placed.add(canvas_id)
    viewer, _ = _single_scene_viewer(controller)
    viewer.scene.id = scene_id

    _init_view(viewer, fit="immediate")
    controller.fire_first_frames()

    assert controller.fit_calls == [scene_id]


def test_empty_scene_list_fires_startup_immediately():
    controller = StubController()
    viewer = SimpleNamespace(controller=controller, scenes={}, _ready_callbacks=[])
    called = []

    _init_view(viewer, on_ready=lambda: called.append(1))

    assert called == [1]
    assert controller.camera_reslice_enabled is True


# ---------------------------------------------------------------------------
# _init_view -- shown again, and closed before it was ready
# ---------------------------------------------------------------------------


def test_a_viewer_that_was_ready_keeps_its_view_when_shown_again():
    viewer, controller = _canvas_viewer()
    scene_id = viewer.scene.id
    _init_view(viewer)
    controller.fire_first_frames()
    assert controller.fit_calls == [scene_id, scene_id]

    controller._first_frame_cbs.clear()
    _init_view(viewer)
    controller.fire_first_frames()

    assert controller.fit_calls == [scene_id, scene_id]


def test_closing_during_startup_restores_reslicing_and_drops_on_ready():
    viewer, controller = _canvas_viewer()
    ready = []

    startup = _init_view(viewer, on_ready=lambda: ready.append(1))
    assert controller.camera_reslice_enabled is False
    startup.cancel()

    assert controller.camera_reslice_enabled is True
    controller.fire_first_frames()
    assert ready == []


def test_cancelling_a_finished_startup_changes_nothing():
    viewer, controller = _canvas_viewer()
    startup = _init_view(viewer)
    controller.fire_first_frames()
    controller.camera_reslice_enabled = "set since"

    startup.cancel()

    assert controller.camera_reslice_enabled == "set since"


def test_the_stall_timer_is_stopped_when_the_viewer_is_closed():
    viewer, _controller = _canvas_viewer()
    timers = []

    def call_later(seconds, callback):
        timers.append((seconds, callback))
        return lambda: timers.append("stopped")

    startup = _init_view(viewer, stall_timeout=7.0, call_later=call_later)
    assert timers[0][0] == 7.0
    startup.cancel()

    assert timers[1:] == ["stopped"]


# ---------------------------------------------------------------------------
# The notebook handle
# ---------------------------------------------------------------------------


def _counting(name, log):
    return SimpleNamespace(close=lambda: log.append(name))


def test_a_notebook_handle_closes_the_view_and_then_the_sidecar_once():
    viewer, _scene = _single_scene_viewer(StubController(), gui="anywidget")
    log: list[str] = []
    host = SimpleNamespace(close_presented=lambda: log.append("host"))

    handle = NotebookViewerHandle(
        viewer,
        _counting("view", log),
        host=host,
        cell_value=None,
        sidecar=_counting("sidecar", log),
    )
    assert handle.is_open
    handle.close()
    handle.close()

    assert not handle.is_open
    assert log == ["view", "host", "sidecar"]


def test_a_notebook_handle_shows_nothing_twice():
    """Jupyter has rendered the viewer; marimo asks the handle for it."""
    viewer, _scene = _single_scene_viewer(StubController(), gui="anywidget")
    handle = NotebookViewerHandle(
        viewer, _counting("view", []), host=object(), cell_value="the widget"
    )
    assert handle._repr_mimebundle_() == {}
    assert repr(handle) == ""
    assert handle._display_() == "the widget"

    handle.close()
    assert handle._display_() == ""
