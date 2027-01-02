"""Show a viewer: in a Qt window, a notebook cell or a terminal.

Each function is named for two things: whether it waits, and where the viewer
appears.  ``run_*`` runs the event loop itself and waits until the viewer is
closed; ``show_*`` adds the viewer to a loop the host runs already, and returns
a handle.

Closing takes the viewer off the screen and keeps it: the same viewer and
layout can be shown again.  ``viewer.controller.close()`` frees it.

Qt imports are lazy so that importing this module does not require a Qt
installation.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager, suppress
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Literal,
    Protocol,
    runtime_checkable,
)

from cellier.convenience._startup import StartupState, StartupTracker
from cellier.events._bus import fire_registered

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Iterator

    from PySide6.QtWidgets import QWidget

    from cellier.convenience._ortho_viewer import OrthoViewer
    from cellier.convenience._sidecar import SidecarOptions
    from cellier.convenience._viewer import Viewer
    from cellier.convenience.layout._spec import Layout
    from cellier.events import SubscriptionHandle
    from cellier.gui.terminal._app import ViewerApp
    from cellier.gui.terminal._link import TerminalLink, TransportName
    from cellier.gui.terminal._split import Direction

    ViewerLike = Viewer | OrthoViewer

FitMode = Literal["ready", "immediate", "none"]

#: Starts a timer: seconds and a callback in, a function that stops it out.
CallLater = Callable[[float, Callable[[], None]], Callable[[], None]]

#: Seconds that closing a viewer waits for its terminal.
_CLOSE_TIMEOUT_S = 5.0
#: Seconds that `show_terminal` waits for the layout to be there.
_OPEN_TIMEOUT_S = 10.0

#: Seconds before startup is reported stalled.  Long enough that slow
#: remote data is not maligned, short enough to notice within one look.
_DEFAULT_STALL_TIMEOUT = 30.0


# ---------------------------------------------------------------------------
# Handles
# ---------------------------------------------------------------------------


@runtime_checkable
class ViewerHandle(Protocol):
    """A viewer on the screen, as every ``show_*`` function returns it."""

    @property
    def is_open(self) -> bool:
        """Whether the viewer is still on the screen."""
        ...

    def close(self) -> None:
        """Take the viewer off the screen; it can be shown again.

        The handle stays closed.  Safe to call more than once.
        """
        ...


class _Showing:
    """One time a viewer is on the screen, and what closing it undoes.

    Every handle holds one.  Cellier keeps it, and so the viewer, until it is
    closed, whether or not the caller keeps the handle.
    """

    #: Everything on the screen now.
    open_now: ClassVar[list[_Showing]] = []

    def __init__(self, viewer: ViewerLike, close: Callable[[], None]) -> None:
        self.viewer = viewer
        self.is_open = True
        self._on_closed: list[Callable[[], None]] = []
        # How the handle closes, for the controller when it is closed itself.
        self._close_handle = close
        viewer.controller._close_callbacks.append(close)
        self.open_now.append(self)

    @classmethod
    def of(cls, viewer: ViewerLike) -> _Showing | None:
        """What shows *viewer* now, if anything."""
        return next((s for s in cls.open_now if s.viewer is viewer), None)

    def on_closed(self, callback: Callable[[], None]) -> None:
        """Run *callback* when this is closed, in the order they were given."""
        self._on_closed.append(callback)

    def close_handle(self) -> None:
        """Close it the way its handle does."""
        self._close_handle()

    def closed(self) -> None:
        """Record that the viewer is off the screen, and clean up after it."""
        if not self.is_open:
            return
        self.is_open = False
        self.open_now.remove(self)
        with suppress(ValueError):
            self.viewer.controller._close_callbacks.remove(self._close_handle)
        callbacks, self._on_closed = self._on_closed, []
        for callback in callbacks:
            callback()


class QtViewerHandle:
    """A viewer in a Qt window, as `show_qt` returns it.

    Attributes
    ----------
    window : QMainWindow or QWidget
        The window.  Once closed, a window made from a ``Layout`` is finished:
        showing the viewer again makes another.
    """

    def __init__(self, viewer: ViewerLike, window: QWidget) -> None:
        self.window = window
        self._showing = _Showing(viewer, self.close)
        self._watch = _watch_for_close(window, self._showing.closed)
        self._showing.on_closed(self._watch.stop)

    @property
    def is_open(self) -> bool:
        """Whether the window is still on the screen."""
        return self._showing.is_open

    def close(self) -> None:
        """Close the window; the viewer can be shown again."""
        if not self._showing.is_open:
            return
        with suppress(RuntimeError):  # Qt deleted it already
            self.window.close()
        # Now, not when the event loop gets to it.  A window that refused to
        # close is still open.
        self._watch.check()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {'open' if self.is_open else 'closed'}>"


class NotebookViewerHandle:
    """A viewer in a notebook cell, as `show_notebook` returns it.

    It is the cell's value.  In Jupyter the viewer is rendered before it is
    returned, so there it shows nothing of its own; in marimo the cell shows
    it, and the viewer with it.
    """

    def __init__(
        self,
        viewer: ViewerLike,
        view: Any,
        *,
        host: Any,
        cell_value: object | None,
        sidecar: Any = None,
    ) -> None:
        self._cell_value = cell_value
        # The tab it is in, for another viewer to be placed beside
        # (``SidecarOptions.ref``).
        self._sidecar = sidecar
        self._showing = _Showing(viewer, self.close)
        self._showing.on_closed(view.close)
        # A host that renders by itself has wrappers only it knows.
        close_presented = getattr(host, "close_presented", None)
        if close_presented is not None:
            self._showing.on_closed(close_presented)
        if sidecar is not None:
            self._showing.on_closed(sidecar.close)

    @property
    def is_open(self) -> bool:
        """Whether the viewer is still shown."""
        return self._showing.is_open

    def close(self) -> None:
        """Take the viewer out of the notebook; it can be shown again.

        Closes its controls, and the sidecar panel if it is in one.  In marimo
        a cell cannot change what another one shows, so the canvas stays where
        it was until that cell is run again.
        """
        self._showing.closed()
        self._cell_value = None

    def _display_(self) -> object:
        """What marimo shows for this handle."""
        return "" if self._cell_value is None else self._cell_value

    def _repr_mimebundle_(self, **kwargs) -> dict:
        # Jupyter has shown the viewer already; no second copy in the cell.
        return {}

    def __repr__(self) -> str:
        # IPython falls back to repr() when the mime bundle is empty; blank,
        # so no ``Out[]`` text appears under the viewer.
        return ""


class TerminalViewerHandle:
    """A viewer on a terminal, as `show_terminal` returns it."""

    def __init__(self, viewer: ViewerLike) -> None:
        self._showing = _Showing(viewer, self.close)
        # What runs its app, where `show_terminal` started it.
        self._task: asyncio.Task | None = None

    @property
    def is_open(self) -> bool:
        """Whether the viewer is still on the terminal."""
        return self._showing.is_open

    def close(self) -> None:
        """Take the viewer off the terminal; it can be shown again."""
        self._showing.closed()
        # The pane is given back by the time this returns, unless this runs on
        # the loop that has to do it.
        if self._task is not None and not self._task.done():
            _run_for_a_while(self._task, _CLOSE_TIMEOUT_S)

    def update(self, seconds: float = 0.05) -> None:
        """Let the viewer draw and load for a moment, from inside a long cell.

        At a prompt it otherwise waits until the cell is done.  In a cell that
        awaits, use ``await asyncio.sleep(...)`` instead.

        Parameters
        ----------
        seconds : float
            How long.

        Raises
        ------
        RuntimeError
            If the event loop is running, so that it cannot be run here.
        """
        import asyncio

        from cellier.gui.terminal._loop import viewer_loop

        loop = viewer_loop()
        if loop.is_running():
            raise RuntimeError(
                "update() is for code that does not await. Here the viewer goes on "
                "during `await asyncio.sleep(...)`."
            )
        loop.run_until_complete(asyncio.sleep(seconds))

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {'open' if self.is_open else 'closed'}>"


#: The functions that show each ``gui``.
_SHOWN_BY = {
    "qt": "run_qt() or show_qt()",
    "anywidget": "show_notebook()",
    "terminal": "run_terminal() or show_terminal()",
}


def _check_gui(viewer: ViewerLike, gui: str, function: str) -> None:
    """Raise when *function*, which shows *gui* viewers, cannot show *viewer*."""
    from cellier.convenience._backend import backend_for

    # Refuses a gui with no widgets, "offscreen" among them.
    backend_for(viewer.gui, lacks="no window to show", what="viewer.gui")
    if viewer.gui != gui:
        raise ValueError(
            f"{function}() shows a viewer made with gui={gui!r}, and this one has "
            f"gui={viewer.gui!r}. Use {_SHOWN_BY[viewer.gui]}."
        )


def _check_not_open(viewer: ViewerLike) -> None:
    if _Showing.of(viewer) is not None:
        raise RuntimeError(
            "This viewer is on the screen already. Close its handle or its "
            "window before showing it again."
        )


# ---------------------------------------------------------------------------
# Qt
# ---------------------------------------------------------------------------


def run_qt(
    viewer: ViewerLike,
    layout: Layout | QWidget,
    *,
    fit: FitMode | None = None,
    on_ready: Callable[[], None] | None = None,
    stall_timeout: float | None = _DEFAULT_STALL_TIMEOUT,
    handle_sigint: bool = True,
) -> None:
    """Show *viewer* in a Qt window and wait until it is closed.

    For scripts: it runs Qt's event loop together with asyncio, which loads
    the data.  At an IPython prompt or in a notebook use `show_qt`.

    The Qt application goes on after the window is closed, so a script can
    show the same viewer again, or another one.  To end it from code close the window:
    Qt ignores ``QApplication.quit()`` here, as it always does outside
    ``QApplication.exec()``.

    Parameters
    ----------
    viewer : Viewer or OrthoViewer
        The viewer, made with ``gui="qt"``.
    layout : Layout or QMainWindow or QWidget
        What to show: a `Layout`, or a top-level Qt window built by hand.
    fit : "ready", "immediate", "none" or None
        When to fit the camera.  ``"ready"`` fits it on the first frame and
        again once the first data has loaded; ``"immediate"`` on the first
        frame only; ``"none"`` never.  Both fit to the box measured from the
        stores (see ``CellierController.fit_camera``), so they differ only
        when that box changes while the data loads.  ``None`` (the default) is
        ``"ready"``, except for a viewer shown before and a scene whose
        cameras were all placed from their models (a viewer loaded with
        ``from_file``), which keep their view.
    on_ready : Callable[[], None] or None
        Called once, when the first data of every scene is on the GPU.  In
        addition to any callbacks registered with ``viewer.on_ready``.
    stall_timeout : float or None
        Seconds before startup is reported stalled through
        ``viewer.on_startup_stalled``.  ``None`` disables the check.
    handle_sigint : bool
        Whether Ctrl+C closes the window and raises ``KeyboardInterrupt``
        here.

    Raises
    ------
    ValueError
        If the viewer was made for another ``gui``.
    RuntimeError
        If the viewer is on the screen already.
    """
    from PySide6.QtCore import QEventLoop
    from PySide6.QtWidgets import QApplication

    _check_gui(viewer, "qt", "run_qt")
    _check_not_open(viewer)
    app = QApplication.instance() or QApplication([sys.argv[0]])

    with _qt_runs_asyncio(app), _ctrl_c(handle_sigint) as ctrl_c:
        handle = _open_qt(
            viewer, layout, fit=fit, on_ready=on_ready, stall_timeout=stall_timeout
        )
        ctrl_c.start(handle.close)
        until_closed = QEventLoop()
        handle._showing.on_closed(until_closed.quit)
        if handle.is_open:
            until_closed.exec()
        # The application was quit, which ends every loop.
        handle.close()


def show_qt(
    viewer: ViewerLike,
    layout: Layout | QWidget,
    *,
    fit: FitMode | None = None,
    on_ready: Callable[[], None] | None = None,
    stall_timeout: float | None = _DEFAULT_STALL_TIMEOUT,
) -> QtViewerHandle:
    """Show *viewer* in a Qt window and return at once.

    Something else has to run the event loop:

    - At an IPython prompt this turns on ``%gui qt`` if nothing is on yet.
    - In Jupyter it lets Qt run on the kernel's own loop while the window is
      open.  ``%gui qt`` must be off there: with it data would load only while
      a cell runs.
    - Your own Qt application must run Qt together with asyncio, as
      ``PySide6.QtAsyncio.run`` does.

    Parameters
    ----------
    viewer : Viewer or OrthoViewer
        The viewer, made with ``gui="qt"``.
    layout : Layout or QMainWindow or QWidget
        What to show: a `Layout`, or a top-level Qt window built by hand.
    fit : "ready", "immediate", "none" or None
        When to fit the camera; see `run_qt`.
    on_ready : Callable[[], None] or None
        Called once, when the first data of every scene is on the GPU.
    stall_timeout : float or None
        Seconds before startup is reported stalled through
        ``viewer.on_startup_stalled``.  ``None`` disables the check.

    Returns
    -------
    QtViewerHandle
        With ``is_open``, ``close()`` and the ``window``.  The viewer stays
        on the screen until it is closed, also if the handle is not kept.

    Raises
    ------
    ValueError
        If the viewer was made for another ``gui``.
    RuntimeError
        If the viewer is on the screen already, or nothing here runs an event
        loop: then use `run_qt`.
    """
    _check_gui(viewer, "qt", "show_qt")
    _check_not_open(viewer)
    _join_the_hosts_loop()
    return _open_qt(
        viewer, layout, fit=fit, on_ready=on_ready, stall_timeout=stall_timeout
    )


def _open_qt(
    viewer: ViewerLike,
    layout: Layout | QWidget,
    *,
    fit: FitMode | None,
    on_ready: Callable[[], None] | None,
    stall_timeout: float | None,
) -> QtViewerHandle:
    """Show the window and start the viewer in it."""
    window = _resolve_qt_window(layout, viewer)
    handle = QtViewerHandle(viewer, window)
    window.show()
    # Only waits for the first frame, which a loop draws: the fit and the
    # first load run then, when the canvas has its final size.
    startup = _init_view(
        viewer,
        fit=fit,
        on_ready=on_ready,
        stall_timeout=stall_timeout,
        call_later=_qt_call_later,
    )
    handle._showing.on_closed(startup.cancel)
    return handle


def _resolve_qt_window(layout: Layout | QWidget, viewer: ViewerLike) -> QWidget:
    """The window to show: *layout* rendered, or the window it already is."""
    from cellier.convenience.layout._spec import Layout

    if isinstance(layout, Layout):
        from cellier.convenience.layout._qt_renderer import render_qt

        return render_qt(layout, viewer)
    if getattr(layout, "_cellier_torn_down", False):
        raise RuntimeError(
            "This window was closed, and its controls with it. Pass the Layout "
            "to show the viewer again."
        )
    return layout


def _qt_call_later(seconds: float, callback: Callable[[], None]) -> Callable[[], None]:
    """Call *callback* after *seconds*, with or without an asyncio loop."""
    from PySide6.QtCore import QTimer

    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(callback)
    timer.start(round(seconds * 1000))
    return timer.stop


def _watch_for_close(window: QWidget, on_closed: Callable[[], None]) -> Any:
    """Call *on_closed* once *window* is closed or deleted.

    The returned object has ``check()``, which looks now, and ``stop()``.
    """
    from PySide6.QtCore import QEvent, QObject, QTimer

    class CloseWatch(QObject):
        def __init__(self) -> None:
            super().__init__()
            self._stopped = False
            window.installEventFilter(self)
            window.destroyed.connect(self._deleted)

        def eventFilter(self, watched, event) -> bool:
            if event.type() == QEvent.Type.Close:
                # After the window has handled it: it may refuse.
                QTimer.singleShot(0, self.check)
            return False

        def check(self) -> None:
            if self._stopped:
                return
            try:
                is_open = window.isVisible()
            except RuntimeError:
                is_open = False
            if not is_open:
                on_closed()

        def _deleted(self) -> None:
            if not self._stopped:
                on_closed()

        def stop(self) -> None:
            self._stopped = True
            with suppress(RuntimeError):
                window.removeEventFilter(self)

    return CloseWatch()


#: The asyncio loop of `run_qt`.  One for all its calls, because what a viewer
#: started on it must still be running when the viewer is shown again.
_qt_asyncio_loop: Any = None


@contextmanager
def _qt_runs_asyncio(app: Any) -> Iterator[None]:
    """Let Qt's event loop run asyncio, and keep the application going after it.

    ``PySide6.QtAsyncio.run`` quits the application when it ends, and
    rendercanvas then closes every canvas.
    """
    import asyncio

    from PySide6.QtAsyncio.events import QAsyncioEventLoop

    global _qt_asyncio_loop

    before = asyncio._get_running_loop()
    loop = before if isinstance(before, QAsyncioEventLoop) else _qt_asyncio_loop
    if loop is None or loop.is_closed():
        loop = _qt_asyncio_loop = QAsyncioEventLoop(app, quit_qapp=False)
    quits = app.quitOnLastWindowClosed()
    app.setQuitOnLastWindowClosed(False)
    asyncio._set_running_loop(loop)
    try:
        yield
    finally:
        asyncio._set_running_loop(before)
        app.setQuitOnLastWindowClosed(quits)


class _CtrlC:
    """Ctrl+C while `run_qt` waits.

    Qt's loop runs no Python of its own, so a timer does, which is when Python
    calls a signal handler.
    """

    INTERVAL_MS = 100

    def __init__(self) -> None:
        self.pressed = False
        self._timer: Any = None
        self._close: Callable[[], None] | None = None

    def start(self, close: Callable[[], None]) -> None:
        """Call *close* on Ctrl+C from now on."""
        if self._timer is not None:
            self._close = close
            self._timer.start(self.INTERVAL_MS)

    def _on_signal(self, signum, frame) -> None:
        import signal

        if self._timer is None:
            # rendercanvas put this back after `run_qt` was done with it.
            signal.default_int_handler(signum, frame)
        # Closed from the timer: this can run in the middle of a draw.
        self.pressed = True

    def _tick(self) -> None:
        import signal

        if self.pressed:
            self._timer.stop()
            self._close()
        elif signal.getsignal(signal.SIGINT) != self._on_signal:
            # rendercanvas sets its own, which closes every canvas.
            signal.signal(signal.SIGINT, self._on_signal)


@contextmanager
def _ctrl_c(enabled: bool) -> Iterator[_CtrlC]:
    """Turn Ctrl+C into a closed window and then a ``KeyboardInterrupt``."""
    import signal
    import threading

    from PySide6.QtCore import QTimer

    ctrl_c = _CtrlC()
    if not enabled or threading.current_thread() is not threading.main_thread():
        yield ctrl_c
        return
    before = signal.getsignal(signal.SIGINT)
    ctrl_c._timer = QTimer()
    ctrl_c._timer.timeout.connect(ctrl_c._tick)
    signal.signal(signal.SIGINT, ctrl_c._on_signal)
    try:
        yield ctrl_c
    finally:
        ctrl_c._timer.stop()
        ctrl_c._timer = None
        signal.signal(signal.SIGINT, signal.SIG_DFL if before is None else before)
    if ctrl_c.pressed:
        raise KeyboardInterrupt


def _join_the_hosts_loop() -> None:
    """Let Qt run where this code runs, or raise when nothing can run it."""
    from PySide6.QtCore import QThread
    from PySide6.QtWidgets import QApplication

    from cellier.convenience._hosts import _marimo_running

    if _marimo_running():
        raise RuntimeError(
            "A Qt window cannot be shown from marimo. Make the viewer with "
            "gui='anywidget' and use show_notebook()."
        )
    app = QApplication.instance()
    if app is not None and QThread.currentThread().loopLevel() > 0:
        return

    ipython = sys.modules.get("IPython")
    shell = None if ipython is None else ipython.get_ipython()
    if shell is None:
        # An application made by cellier has nobody else to run it.
        if app is None or app.property(MADE_BY_CELLIER):
            raise RuntimeError(
                "show_qt() needs a Qt event loop, and nothing here runs one. In a "
                "script use run_qt(). In an application of your own, make the "
                "QApplication before the viewer's widgets."
            )
        return

    app = app or QApplication([sys.argv[0]])
    # Nothing calls ``app.exec`` here, and after a quit no loop would start.
    app.setQuitOnLastWindowClosed(False)
    if hasattr(shell, "kernel"):
        if getattr(shell.kernel, "eventloop", None) is not None:
            raise RuntimeError(
                "Turn %gui off before show_qt(): with it, data loads only while a "
                "cell runs. Run `%gui` in a cell, then show_qt() again."
            )
        _run_qt_on_the_kernels_loop(app)
    elif shell.active_eventloop is None:
        shell.enable_gui("qt")
    elif not str(shell.active_eventloop).startswith(("qt", "pyside", "pyqt")):
        raise RuntimeError(
            f"%gui {shell.active_eventloop} is on, and show_qt() needs %gui qt. "
            "Run `%gui qt`, then show_qt() again."
        )


#: Set on a ``QApplication`` that cellier made; see `_join_the_hosts_loop`.
MADE_BY_CELLIER = "made_by_cellier"

#: The task that runs Qt in a Jupyter kernel, kept so that it is not collected.
_kernel_task: Any = None


def _run_qt_on_the_kernels_loop(app: Any) -> None:
    """Give Qt its turn on the running asyncio loop while a window is open."""
    import asyncio

    from PySide6.QtCore import QEvent

    global _kernel_task

    async def run() -> None:
        # The first turn comes after the cell, when the window is open.
        while True:
            await asyncio.sleep(0.005)
            app.processEvents()
            app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            if not any(s.viewer.gui == "qt" for s in _Showing.open_now):
                return

    if _kernel_task is None or _kernel_task.done():
        _kernel_task = asyncio.get_running_loop().create_task(run())


# ---------------------------------------------------------------------------
# Notebook
# ---------------------------------------------------------------------------


def show_notebook(
    viewer: ViewerLike,
    layout: Layout,
    *,
    fit: FitMode | None = None,
    on_ready: Callable[[], None] | None = None,
    stall_timeout: float | None = _DEFAULT_STALL_TIMEOUT,
    host: str | None = None,
    sidecar: bool | SidecarOptions | None = None,
) -> NotebookViewerHandle:
    """Show *viewer* in a notebook cell, in Jupyter or marimo.

    In marimo the returned handle has to be the cell's last expression, which
    is what marimo shows.

    Showing a viewer that is shown already closes the earlier one first, so
    that a cell can be run again.

    Parameters
    ----------
    viewer : Viewer or OrthoViewer
        The viewer, made with ``gui="anywidget"``.
    layout : Layout
        The canvases and the controls round them.
    fit : "ready", "immediate", "none" or None
        When to fit the camera; see `run_qt`.
    on_ready : Callable[[], None] or None
        Called once, when the first data of every scene is on the GPU.
    stall_timeout : float or None
        Seconds before startup is reported stalled through
        ``viewer.on_startup_stalled``.  ``None`` disables the check.
    host : "jupyter", "marimo", or None
        The notebook, detected when ``None``.
    sidecar : True, SidecarOptions, or None
        Show the viewer in a ``jupyterlab-sidecar`` tab instead of below the
        cell.  ``True`` uses the defaults of `SidecarOptions`.  Needs the
        optional ``sidecar`` package, and Jupyter: marimo places cell output
        in a tab of its own already.

    Returns
    -------
    NotebookViewerHandle
        With ``is_open`` and ``close()``.

    Raises
    ------
    ValueError
        If the viewer was made for another ``gui``.
    RuntimeError
        If this is not a notebook, or *sidecar* is asked for in marimo.
    """
    from cellier.convenience._hosts import JupyterHost, resolve_host
    from cellier.convenience.layout._anywidget_renderer import render_anywidget

    _check_gui(viewer, "anywidget", "show_notebook")
    resolved_host = resolve_host(host)

    sidecar_instance = None
    if sidecar:
        if not isinstance(resolved_host, JupyterHost):
            raise RuntimeError(
                "sidecar=... requires the Jupyter host; marimo already "
                "places cell output in its own re-arrangeable tab."
            )
        from cellier.convenience._sidecar import resolve_sidecar

        sidecar_instance = resolve_sidecar(sidecar)

    shown = _Showing.of(viewer)
    if shown is not None:
        shown.close_handle()

    view = render_anywidget(layout, viewer, resolved_host)
    if sidecar_instance is not None:
        with sidecar_instance:
            cell_value = resolved_host.present(view.root)
    else:
        cell_value = resolved_host.present(view.root)

    handle = NotebookViewerHandle(
        viewer,
        view,
        host=resolved_host,
        cell_value=cell_value,
        sidecar=sidecar_instance,
    )
    startup = _init_view(
        viewer, fit=fit, on_ready=on_ready, stall_timeout=stall_timeout
    )
    handle._showing.on_closed(startup.cancel)
    return handle


# ---------------------------------------------------------------------------
# Terminal
# ---------------------------------------------------------------------------


def run_terminal(
    viewer: ViewerLike,
    layout: Layout,
    *,
    fit: FitMode | None = None,
    on_ready: Callable[[], None] | None = None,
    stall_timeout: float | None = _DEFAULT_STALL_TIMEOUT,
    transport: TransportName | None = None,
    pixel_ratio: float | None = None,
    in_flight: int | None = None,
) -> None:
    """Show *viewer* in the terminal this runs in and wait until it is closed.

    Works in Ghostty and in VS Code's terminal, also over ssh, and in tmux
    inside Ghostty.  It takes over the terminal and gives it back as it was.
    Close it with ``q``; Ctrl+C closes it too and raises ``KeyboardInterrupt``.
    At an IPython prompt it takes the prompt's place meanwhile; `show_terminal`
    puts the viewer beside it.

    What is printed meanwhile goes to a log file, whose path is shown at the
    end if anything was.

    Parameters
    ----------
    viewer : Viewer or OrthoViewer
        The viewer, made with ``gui="terminal"``.
    layout : Layout
        The canvases and the controls round them.
    fit : "ready", "immediate", "none" or None
        When to fit the camera; see `run_qt`.
    on_ready : Callable[[], None] or None
        Called once, when the first data of every scene is on the GPU.
    stall_timeout : float or None
        Seconds before startup is reported stalled through
        ``viewer.on_startup_stalled``.  ``None`` disables the check.
    transport : "shared_memory", "text" or None
        How pictures reach the terminal.  ``None`` uses shared memory where the
        terminal can open it, which needs this machine, and text elsewhere.
    pixel_ratio : float or None
        Screen pixels per logical pixel.  A smaller one draws larger text and
        thicker lines.  ``None`` is 2, and 1 in VS Code.
    in_flight : int or None
        Pictures that may be on their way at once, 1 to 3.  ``None`` is 1 with
        shared memory and 3 with text.

    Raises
    ------
    ValueError
        If the viewer was made for another ``gui``.
    RuntimeError
        If the viewer is on the screen already, if this does not run in a
        terminal, or if the terminal cannot show pictures.
    """
    import os

    from cellier.gui.terminal._link import TerminalLink
    from cellier.gui.terminal._loop import viewer_loop

    _check_gui(viewer, "terminal", "run_terminal")
    _check_not_open(viewer)
    try:
        device = os.ttyname(0)
    except OSError:
        raise RuntimeError(
            "run_terminal() needs a terminal to draw in, and the input of this "
            "program is not one."
        ) from None
    loop = viewer_loop()
    if loop.is_running():
        raise RuntimeError(
            "run_terminal() runs the event loop itself, and one is running here "
            "already. Use show_terminal()."
        )
    link = TerminalLink(
        device, transport=transport, pixel_ratio=pixel_ratio, in_flight=in_flight
    )
    signals = _TerminalSignals(loop)

    async def until_closed() -> bool:
        handle, app = _open_terminal(
            viewer,
            layout,
            link,
            fit=fit,
            on_ready=on_ready,
            stall_timeout=stall_timeout,
        )
        signals.start(handle, app)
        try:
            await app.run_on_terminal()
        finally:
            handle.close()
        return app.interrupted

    with _output_to_file(), signals:
        try:
            interrupted = loop.run_until_complete(until_closed())
        finally:
            link.close()
    signals.pass_on()
    if interrupted:
        raise KeyboardInterrupt


def show_terminal(
    viewer: ViewerLike,
    layout: Layout,
    *,
    split: Direction = "right",
    fit: FitMode | None = None,
    on_ready: Callable[[], None] | None = None,
    stall_timeout: float | None = _DEFAULT_STALL_TIMEOUT,
    transport: TransportName | None = None,
    pixel_ratio: float | None = None,
    in_flight: int | None = None,
) -> TerminalViewerHandle:
    """Show *viewer* in a second terminal pane and return to the prompt.

    For IPython in a terminal.  It turns on ``%gui asyncio`` if nothing is on
    yet, so that the viewer runs while the prompt waits for input, and edits at
    the prompt show in the pane.  The picture waits while a cell runs; see
    ``handle.update()``.

    The pane is one that ``cellier-pane`` runs in and waits.  Without one,
    it is opened: in Ghostty on macOS, and inside tmux.  Elsewhere, as in VS
    Code and over ssh, this prints what to run in a second terminal and waits
    for it.

    Parameters
    ----------
    viewer : Viewer or OrthoViewer
        The viewer, made with ``gui="terminal"``.
    layout : Layout
        The canvases and the controls round them.
    split : "right", "left", "up" or "down"
        Where a pane that is opened goes.
    fit : "ready", "immediate", "none" or None
        When to fit the camera; see `run_qt`.
    on_ready : Callable[[], None] or None
        Called once, when the first data of every scene is on the GPU.
    stall_timeout : float or None
        Seconds before startup is reported stalled through
        ``viewer.on_startup_stalled``.  ``None`` disables the check.
    transport, pixel_ratio, in_flight
        See `run_terminal`.

    Returns
    -------
    TerminalViewerHandle
        With ``is_open``, ``close()`` and ``update()``.  The viewer stays on
        its pane until it is closed, also if the handle is not kept.

    Raises
    ------
    ValueError
        If the viewer was made for another ``gui``.
    RuntimeError
        If the viewer is on the screen already, if nothing here runs an event
        loop (then use `run_terminal`), or if the pane cannot show pictures.
    """
    import atexit

    from cellier.gui.terminal._link import TerminalLink
    from cellier.gui.terminal._loop import viewer_loop
    from cellier.gui.terminal._pane import claim_pane

    _check_gui(viewer, "terminal", "show_terminal")
    _check_not_open(viewer)
    _join_the_prompts_loop()
    pane = claim_pane(split)
    try:
        link = TerminalLink(
            pane.device,
            tmux=pane.tmux,
            transport=transport,
            pixel_ratio=pixel_ratio,
            in_flight=in_flight,
        )
    except BaseException:
        pane.release()
        raise
    handle, app = _open_terminal(
        viewer,
        layout,
        link,
        fit=fit,
        on_ready=on_ready,
        stall_timeout=stall_timeout,
    )

    async def until_closed() -> None:
        try:
            await app.run_on_terminal()
        finally:
            handle._showing.closed()
            link.close()
            pane.release()

    loop = viewer_loop()
    task = handle._task = loop.create_task(until_closed(), name="cellier viewer")
    atexit.register(handle.close)
    task.add_done_callback(lambda _task: atexit.unregister(handle.close))
    if not loop.is_running():
        # So that a layout that cannot be made fails here, and not later.
        started = loop.create_task(app.started.wait())
        _run_for_a_while(task, _OPEN_TIMEOUT_S, started)
        started.cancel()
    if task.done():
        task.result()
    else:
        task.add_done_callback(_print_failure)
    return handle


def _run_for_a_while(
    task: asyncio.Task, seconds: float, *or_until: asyncio.Task
) -> None:
    """Run the loop until one of the tasks is done, if it is not running."""
    import asyncio

    loop = task.get_loop()
    if loop.is_running() or loop.is_closed():
        return
    loop.run_until_complete(
        asyncio.wait(
            {task, *or_until}, timeout=seconds, return_when=asyncio.FIRST_COMPLETED
        )
    )


def _print_failure(task: asyncio.Task) -> None:
    """Show what ended a viewer beside the prompt; nobody waits for it."""
    import traceback

    if not task.cancelled() and task.exception() is not None:
        traceback.print_exception(task.exception())


def _join_the_prompts_loop() -> None:
    """Let asyncio run where this code runs, or raise when nothing can run it."""
    import asyncio

    with suppress(RuntimeError):
        asyncio.get_running_loop()
        return
    ipython = sys.modules.get("IPython")
    shell = None if ipython is None else ipython.get_ipython()
    if shell is None or hasattr(shell, "kernel"):
        raise RuntimeError(
            "show_terminal() needs an event loop, and nothing here runs one. In a "
            "script use run_terminal()."
        )
    if shell.simple_prompt:
        raise RuntimeError(
            "This IPython runs with its simple prompt, which runs no event loop "
            "while it waits. It does so with --simple-prompt, and when its input, "
            "output or errors do not go to a terminal."
        )
    if shell.active_eventloop is None:
        shell.enable_gui("asyncio")
    elif shell.active_eventloop != "asyncio":
        raise RuntimeError(
            f"%gui {shell.active_eventloop} is on, and show_terminal() needs %gui "
            "asyncio. Run `%gui` and then show_terminal() again."
        )


def _open_terminal(
    viewer: ViewerLike,
    layout: Layout,
    link: TerminalLink,
    *,
    fit: FitMode | None,
    on_ready: Callable[[], None] | None,
    stall_timeout: float | None,
) -> tuple[TerminalViewerHandle, ViewerApp]:
    """Make the app that shows *viewer* on *link*, and start the viewer in it."""
    from cellier.convenience._terminal_host import TextualHost
    from cellier.convenience.layout._anywidget_renderer import _RenderView
    from cellier.convenience.layout._walk import render_layout
    from cellier.gui.terminal._app import ViewerApp

    handle = TerminalViewerHandle(viewer)

    def build() -> Any:
        rendered = render_layout(layout, viewer, TextualHost())
        # The app drops the widgets; the controls and the canvases are ours.
        view = _RenderView(None, rendered.closeables)
        handle._showing.on_closed(view.close)
        return rendered.root

    app = ViewerApp(link, build, close=handle.close, fit=viewer.fit_camera)
    handle._showing.on_closed(app.close_app)
    # Waits for the first frame, which comes when the canvas has its size.
    startup = _init_view(
        viewer, fit=fit, on_ready=on_ready, stall_timeout=stall_timeout
    )
    handle._showing.on_closed(startup.cancel)
    return handle, app


@contextmanager
def _output_to_file() -> Iterator[None]:
    """Send what this process prints to a file, and say where it is at the end.

    All of it, so the file descriptors and not ``sys.stderr``: graphics drivers
    print too.
    """
    import os
    import tempfile

    def flush() -> None:
        for stream in (sys.stdout, sys.stderr):
            with suppress(Exception):
                stream.flush()

    flush()
    file, path = tempfile.mkstemp(prefix="cellier-terminal-", suffix=".log")
    before = {number: os.dup(number) for number in (1, 2)}
    try:
        for number in before:
            os.dup2(file, number)
        yield
    finally:
        flush()
        for number, copy in before.items():
            os.dup2(copy, number)
            os.close(copy)
        is_empty = os.fstat(file).st_size == 0
        os.close(file)
        if is_empty:
            os.unlink(path)
        else:
            print(f"Printed while the viewer was open: {path}", file=sys.stderr)


class _TerminalSignals:
    """What signals do while `run_terminal` waits.

    Those that end the program close the viewer first, so that the terminal is
    given back, and then get their usual effect (`pass_on`).
    """

    def __init__(self, loop: Any) -> None:
        self._loop = loop
        self._before: dict[int, Any] = {}
        self._ended_by: int | None = None

    def start(self, handle: TerminalViewerHandle, app: ViewerApp) -> None:
        """Act on signals from now on."""
        import signal
        import threading

        def end(number: int) -> None:
            self._ended_by = number
            handle.close()

        if threading.current_thread() is not threading.main_thread():
            return
        actions = {
            signal.SIGINT: app.action_interrupt,
            signal.SIGTERM: lambda: end(signal.SIGTERM),
            signal.SIGHUP: lambda: end(signal.SIGHUP),
            signal.SIGWINCH: app.check_size,
            signal.SIGCONT: app.resume,
        }
        for number, action in actions.items():
            self._before[number] = signal.getsignal(number)
            self._loop.add_signal_handler(number, action)

    def __enter__(self) -> _TerminalSignals:
        return self

    def __exit__(self, *_: object) -> None:
        import signal

        for number, before in self._before.items():
            self._loop.remove_signal_handler(number)
            signal.signal(number, signal.SIG_DFL if before is None else before)
        self._before = {}

    def pass_on(self) -> None:
        """Send the signal that closed the viewer again, if one did."""
        import signal

        if self._ended_by is not None:
            signal.raise_signal(self._ended_by)


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------


def _init_view(
    viewer: ViewerLike,
    *,
    fit: FitMode | None = None,
    on_ready: Callable[[], None] | None = None,
    stall_timeout: float | None = _DEFAULT_STALL_TIMEOUT,
    call_later: CallLater | None = None,
) -> StartupTracker:
    """Arm startup (fit + reslice) for every scene, and track its progress.

    Supports both the single-scene `Viewer` (which exposes ``scene``)
    and the multi-panel `OrthoViewer` (which exposes ``scenes``).

    Startup runs in stages, each observable through the returned tracker and
    through ``viewer.startup_state``: the canvas must reach the front end,
    render a frame, load its data, and commit it.  Splitting them is what lets
    a viewer that never finishes say *where* it stopped instead of just
    staying blank.

    The fit policy controls how the camera is framed:

    * ``"ready"`` -- fit on the first frame, then **re-fit** once the
      scene's data has committed to the GPU.  Both fits use the box measured
      from the stores, so the re-fit moves the camera only when that box
      changed while the data loaded.
    * ``"immediate"`` — fit on the first frame only; no re-fit after load.
    * ``"none"`` — never fit; just trigger the initial data load.
    * ``None`` (default) — ``"none"`` for a viewer that finished starting
      before, and for a scene whose canvases all show a camera placed from
      its model (a viewer restored with ``from_file``, or a camera model's
      pose assigned before startup); ``"ready"`` for every other scene.

    Any callbacks registered on the viewer via ``viewer.on_ready`` plus the
    *on_ready* argument fire once, after the *last* scene becomes ready.  A
    ``viewer.on_ready`` callback fires on the first startup only; it is
    dropped once it has run.  A scene removed (``remove_scene``) before it
    is ready counts as done, so the remaining scenes can still finish
    startup; removing the last one finishes it at once.

    Camera-driven reslicing is suppressed for the duration of the startup load
    and restored once every scene is ready.  Without this, the initial
    ``fit_camera`` (a camera jump, which reslices at once) would add a second
    reslice to the startup load.  The ``fit="ready"`` re-fit is the one
    exception: reslicing is on for it, so the re-fitted view loads.

    Parameters
    ----------
    viewer : Viewer or OrthoViewer
        The viewer to start.
    fit : "ready", "immediate", "none" or None
        Camera-fit policy; ``None`` picks it per scene, as above.
    on_ready : Callable[[], None] or None
        Fired once, after every scene is ready.
    stall_timeout : float or None
        Seconds to wait before declaring startup stalled.  ``None`` disables
        the check.
    call_later : callable or None
        Starts the stall timer.  ``None`` uses the running asyncio loop;
        without one the timer is simply not armed, which is why the state is
        also readable directly.

    Returns
    -------
    StartupTracker
        Also attached to the viewer as ``_startup``.  Its ``cancel()`` ends a
        startup that is not finished.
    """
    controller = viewer.controller
    scenes = getattr(viewer, "scenes", None)
    scene_items = (
        list(scenes.items()) if scenes is not None else [("scene", viewer.scene)]
    )

    earlier = getattr(viewer, "_startup", None)
    if fit is None and earlier is not None and earlier.state is StartupState.READY:
        fit = "none"

    tracker = StartupTracker([key for key, _ in scene_items])
    viewer._startup = tracker

    # Read when startup finishes, not now: ``viewer.on_ready`` may add to it
    # or cancel from it until then.
    ready_callbacks = getattr(viewer, "_ready_callbacks", None)

    # Suppress camera reslices during startup (the initial ``fit_camera`` is a
    # jump, which reslices) so the initial load is a single generation;
    # restore the prior setting once ready.
    prev_reslice_enabled = controller.camera_reslice_enabled
    controller.camera_reslice_enabled = False

    aggregate = {"remaining": len(scene_items), "fired": False}

    # Everything waited for: removed scenes, and each scene's next step.
    handles: list[SubscriptionHandle] = []

    def _stop_waiting() -> None:
        aggregate["fired"] = True
        for handle in handles:
            handle.unsubscribe()
        controller.camera_reslice_enabled = prev_reslice_enabled

    def _cancel() -> None:
        if not aggregate["fired"]:
            _stop_waiting()

    tracker.on_cancel(_cancel)

    def _finish_startup() -> None:
        _stop_waiting()
        if ready_callbacks is not None:
            fire_registered(ready_callbacks, once=True)
        if on_ready is not None:
            on_ready()

    def _scene_ready(key: str) -> None:
        tracker.advance(key, StartupState.READY)
        aggregate["remaining"] -= 1
        if aggregate["remaining"] <= 0 and not aggregate["fired"]:
            _finish_startup()

    def _scene_removed(key: str) -> None:
        # Removing a scene cancels its readiness callback, so a scene removed
        # before it was ready would hold startup open for good: no
        # ``on_ready``, and camera reslicing left off for every other scene.
        # Count it as done instead.  (Only armed until startup finishes.)
        counted = tracker.scene_states.get(key) is StartupState.READY
        tracker.forget(key)
        if not counted:
            aggregate["remaining"] -= 1
            if aggregate["remaining"] <= 0 and not aggregate["fired"]:
                _finish_startup()

    if not scene_items:
        _finish_startup()
        return tracker

    for key, scene in scene_items:
        handles.append(
            controller.on_scene_removed(
                scene.id,
                lambda _event, k=key: _scene_removed(k),
                owner_id=controller._id,
            )
        )

    for key, scene in scene_items:
        canvas_ids = controller.get_canvas_ids(scene.id)
        if not canvas_ids:
            # No canvas attached yet; still load data so the model is populated.
            tracker.advance(key, StartupState.LOADING)
            handles.append(
                controller.on_scene_ready(scene.id, lambda k=key: _scene_ready(k))
            )
            continue

        tracker.set_canvas(key, canvas_ids[0])
        tracker.advance(key, StartupState.WAITING_FOR_CANVAS)

        def _start(s=scene, k=key) -> None:
            tracker.advance(k, StartupState.LOADING)
            scene_fit = fit
            if scene_fit is None:
                placed = all(
                    controller._canvas_camera_placed(cid)
                    for cid in controller.get_canvas_ids(s.id)
                )
                scene_fit = "none" if placed else "ready"
            if scene_fit != "none":
                controller.fit_camera(s.id)

            def _ready(s=s, k=k, scene_fit=scene_fit) -> None:
                if scene_fit == "ready":
                    # The re-fit is a camera jump, and a jump reslices at
                    # once or not at all: with camera reslicing still off
                    # the re-fitted view would never load.  So it is on for
                    # the re-fit, and off again until every scene is ready.
                    controller.camera_reslice_enabled = prev_reslice_enabled
                    try:
                        controller.fit_camera(s.id)
                    finally:
                        controller.camera_reslice_enabled = False
                _scene_ready(k)

            handles.append(controller.on_scene_ready(s.id, _ready))

        # ``start=_start`` is bound now, not looked up later: ``_connected``
        # runs asynchronously, and without the default it would close over the
        # loop variable and every scene would run the *last* scene's starter.
        def _connected(cid=canvas_ids[0], k=key, start=_start) -> None:
            tracker.advance(k, StartupState.WAITING_FOR_FRAME)
            handles.append(
                controller.on_canvas_first_frame(cid, start, owner_id=controller._id)
            )

        # Two steps, not one: the canvas has to be live before a frame can be
        # asked of it, and on the anywidget backend that can be a long wait --
        # or never.  Splitting them is what lets a stalled viewer say which of
        # the two it is stuck on.
        handles.append(
            controller.on_canvas_connected(
                canvas_ids[0], _connected, owner_id=controller._id
            )
        )

    _arm_stall_timer(tracker, stall_timeout, call_later)
    return tracker


def _arm_stall_timer(
    tracker: StartupTracker, timeout: float | None, call_later: CallLater | None
) -> None:
    """Mark *tracker* stalled if startup has not finished within *timeout*.

    Best-effort: without *call_later* it needs a running asyncio loop, and
    there is not always one (a synchronous test).  Then the timer is skipped
    rather than raising -- the state stays readable either way.
    """
    if not timeout:
        return
    if call_later is None:
        import asyncio

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        def call_later(seconds, callback):
            return loop.call_later(seconds, callback).cancel

    tracker.on_cancel(call_later(timeout, tracker.mark_stalled))
