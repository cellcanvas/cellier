"""The event loop that a terminal viewer runs on.

Cellier, rendercanvas and Textual all run on one asyncio loop.  A canvas is
tied to its loop when it is made, which is before the viewer is shown and so
mostly before that loop runs.
"""

from __future__ import annotations

import asyncio
import atexit
import sys
import threading
from typing import Any

from rendercanvas.asyncio import AsyncioLoop
from rendercanvas.base import BaseCanvasGroup

_local = threading.local()
#: How long the end of a program waits for its tasks.
END_TIMEOUT_S = 2.0


def viewer_loop() -> asyncio.AbstractEventLoop:
    """The asyncio loop for viewers made here.

    The running one if there is one.  At an IPython prompt it is the loop that
    IPython runs with ``%gui asyncio``, and in a script one that cellier makes
    and keeps, because a viewer can be closed and shown again.

    Returns
    -------
    asyncio.AbstractEventLoop
        The same loop each time, within one thread and place.
    """
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        pass
    ipython = sys.modules.get("IPython")
    shell = ipython.get_ipython() if ipython is not None else None
    if shell is not None and not hasattr(shell, "kernel"):
        from IPython.core.async_helpers import get_asyncio_loop

        return get_asyncio_loop()
    loop = getattr(_local, "loop", None)
    if loop is None or loop.is_closed():
        loop = _local.loop = asyncio.new_event_loop()
        if threading.current_thread() is threading.main_thread():
            atexit.register(_end, loop)
    return loop


def _end(loop: asyncio.AbstractEventLoop) -> None:
    """Cancel what still waits on *loop* at the end of the program.

    Python would print a complaint for each such task.
    """
    if loop.is_running() or loop.is_closed():
        return
    tasks = asyncio.all_tasks(loop)
    for task in tasks:
        task.cancel()
    if tasks:
        loop.run_until_complete(asyncio.wait(tasks, timeout=END_TIMEOUT_S))
    loop.close()


class TerminalLoop(AsyncioLoop):
    """A rendercanvas loop on an asyncio loop that it is given.

    Somebody else runs that loop, for as long as they like and as often.  This
    one never stops it.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self.asyncio_loop = loop

    def _rc_init(self) -> None:
        # Not the running one, as rendercanvas has it: there may be none yet.
        self._interactive_loop = self.asyncio_loop
        self._mark_as_interactive()

    def _BaseLoop__setup_interrupt_hooks(self) -> dict[Any, Any]:
        # rendercanvas would make Ctrl+C close every canvas, where the cell or
        # the script has to stop.
        return {}


class TerminalCanvasGroup(BaseCanvasGroup):
    """The terminal canvases of one loop."""


def canvas_group() -> TerminalCanvasGroup:
    """The rendercanvas group for canvases on `viewer_loop`."""
    loop = viewer_loop()
    # A thread uses one loop at a time, so remembering the last is enough, and
    # the entry goes away with the thread.
    entry = getattr(_local, "group", None)
    if entry is None or entry[0] is not loop:
        entry = _local.group = (loop, TerminalCanvasGroup(TerminalLoop(loop)))
    return entry[1]
