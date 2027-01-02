"""The rendercanvas loop that draws Qt canvases.

rendercanvas finds out which async library runs it from Python's async
generator hooks, which it sets once, when it starts.  At an IPython prompt with
``%gui qt`` that goes wrong: every prompt is an asyncio run of its own, which
sets the hooks to asyncio's, so from the second prompt on rendercanvas waits
with asyncio in a task that asyncio does not run.  The task fails, and
rendercanvas closes every canvas.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from rendercanvas import qt as rendercanvas_qt
from rendercanvas.qt import QtCanvasGroup, QtLoop

if TYPE_CHECKING:
    from collections.abc import Callable


class CellierQtLoop(QtLoop):
    """A ``QtLoop`` that has its own hooks while it runs, and only then."""

    def _rc_init(self) -> None:
        super()._rc_init()
        # A canvas's ``force_draw`` asks rendercanvas's own loop for the
        # application, whichever loop draws it.
        rendercanvas_qt.loop._app = self._app

    def _rc_call_later(self, delay: float, callback: Callable[[], None]) -> None:
        def step() -> None:
            before = sys.get_asyncgen_hooks()
            sys.set_asyncgen_hooks(
                firstiter=self._asyncgen_firstiter_hook,
                finalizer=self._asyncgen_finalizer_hook,
            )
            try:
                callback()
            finally:
                sys.set_asyncgen_hooks(*before)

        super()._rc_call_later(delay, step)


#: The group of every cellier Qt canvas.
canvas_group = QtCanvasGroup(CellierQtLoop())
