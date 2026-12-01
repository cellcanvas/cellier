"""Which event loop, and so which thread, a notebook viewer runs on.

The whole of a viewer runs on one thread: ``ChunkScheduler`` and the controller
have no locks.  A notebook host can break that in two ways.

- ``marimo run`` gives each page a kernel **thread** in one process, while
  rendercanvas has one loop per process, bound to the first asyncio loop it
  sees.  The second page would draw on the first page's thread, and its canvas
  would be closed when the first page's session ends.  `canvas_group` gives
  each asyncio loop its own rendercanvas loop.
- JupyterLab sends widget messages to an ipykernel **subshell**, a thread of its
  own, while cells and the draws run on the main thread.  `LoopOwned` passes a
  message that arrives on another loop to the one the widget was built on.

``marimo edit`` has a process per notebook and delivers everything on one
thread.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import weakref
from typing import Any

import anywidget
from rendercanvas.anywidget import AnywidgetCanvasGroup, AnywidgetRenderCanvas
from rendercanvas.asyncio import AsyncioLoop

_LOGGER = logging.getLogger(__name__)

_local = threading.local()


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def canvas_group() -> AnywidgetCanvasGroup:
    """The rendercanvas group for canvases of the running asyncio loop.

    One group, with its own rendercanvas loop, per asyncio loop.  Not one per
    canvas: on the main thread each rendercanvas loop replaces the SIGINT
    handler while it runs and puts the one it found back when it stops, so
    several of them stopped in another order than they started would leave a
    dead handler behind.

    Without a running asyncio loop this is rendercanvas's own group, whose
    draws wait for a loop.

    Returns
    -------
    AnywidgetCanvasGroup
        The group to set as a canvas's ``_rc_canvas_group``.
    """
    running = _running_loop()
    if running is None:
        return AnywidgetRenderCanvas._rc_canvas_group
    # A thread runs one loop at a time, so remembering the last is enough, and
    # the entry goes away with the thread.
    entry = getattr(_local, "entry", None)
    if entry is None or entry[0] is not running:
        entry = (running, AnywidgetCanvasGroup(AsyncioLoop()))
        _local.entry = entry
    return entry[1]


class LoopOwned:
    """Mixin for an ipywidgets widget: handle messages on the loop that built it.

    Mix in before the widget class.  A message on the owner loop is handled at
    once, as ipywidgets does; one that arrives on another thread is passed to
    the owner, in order.  A widget built without a running loop has no owner
    and handles every message where it arrives.
    """

    _owner_loop: weakref.ref[asyncio.AbstractEventLoop] | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Ahead of ``super``: ipywidgets opens the comm in its ``__init__``.
        # Weak, because ipywidgets holds a widget that nobody closed for the
        # life of the process.
        running = _running_loop()
        self._owner_loop = None if running is None else weakref.ref(running)
        super().__init__(*args, **kwargs)

    def _handle_msg(self, msg: dict[str, Any]) -> None:
        if self._owner_loop is None:
            super()._handle_msg(msg)
            return
        owner = self._owner_loop()
        if owner is not None and owner is _running_loop():
            super()._handle_msg(msg)
            return
        try:
            if owner is None:
                raise RuntimeError("the owner loop is gone")
            owner.call_soon_threadsafe(super()._handle_msg, msg)
        except RuntimeError as exc:
            # The kernel that owns the viewer has ended.
            _LOGGER.debug("message dropped  widget=%s  %s", type(self).__name__, exc)


class CellierAnyWidget(LoopOwned, anywidget.AnyWidget):
    """An ``anywidget.AnyWidget`` that runs on its viewer's thread.

    The base of every cellier anywidget, and of the ones you write.  It handles
    messages from the browser on the event loop the widget was built on.
    JupyterLab delivers them on a thread of their own, and a controller may
    only be used from the thread its viewer runs on.

    Use it in place of ``anywidget.AnyWidget``; everything else is the same.
    A subclass that defines ``__init__`` must call ``super().__init__()``.
    Build the widget in a notebook cell or a callback, next to its viewer: one
    built outside an event loop handles each message where it arrives.  In
    JupyterLab a message that arrives while a cell is running is handled once
    the cell is done.
    """
