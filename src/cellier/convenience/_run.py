"""One call that shows a viewer in the way that suits where it is called.

For those who prefer one entry point to a clear one; ``run_qt``, ``show_qt``,
``show_notebook``, ``run_terminal`` and ``show_terminal`` say what they do.
This file uses public functions only, so it can be copied and changed.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any, Literal

from cellier.convenience._launch import (
    ViewerHandle,
    run_qt,
    run_terminal,
    show_notebook,
    show_qt,
    show_terminal,
)

if TYPE_CHECKING:
    from cellier.convenience._ortho_viewer import OrthoViewer
    from cellier.convenience._viewer import Viewer
    from cellier.convenience.layout import Layout
    from cellier.gui._constants import GuiName


def where() -> Literal["notebook", "prompt", "script"]:
    """Where this code runs.  A prompt is IPython in a terminal."""
    if "marimo" in sys.modules and sys.modules["marimo"].running_in_notebook():
        return "notebook"
    if "IPython" not in sys.modules:
        return "script"
    shell = sys.modules["IPython"].get_ipython()
    if shell is None:
        return "script"
    if hasattr(shell, "kernel"):
        return "notebook"
    # `ipython file.py` ends with the file; `ipython -i file.py` goes on to a
    # prompt.
    from IPython.terminal.ipapp import TerminalIPythonApp

    app = TerminalIPythonApp.instance() if TerminalIPythonApp.initialized() else None
    return "prompt" if app is None or app.interact else "script"


def guess_gui() -> GuiName:
    """The ``gui`` to make a viewer with, here, for `run` to show it.

    ``"anywidget"`` in a notebook, ``"terminal"`` in a terminal over ssh, and
    ``"qt"`` anywhere else.  Spyder and the Jupyter console use a notebook's
    kernel and cannot show its widgets: pass ``gui="qt"`` there.
    """
    if where() == "notebook":
        return "anywidget"
    over_ssh = "SSH_CONNECTION" in os.environ or "SSH_TTY" in os.environ
    if over_ssh and sys.stdin.isatty():
        return "terminal"
    return "qt"


def run(
    viewer: Viewer | OrthoViewer, layout: Layout, **options: Any
) -> ViewerHandle | None:
    """Show *viewer* in the way that suits where this code runs.

    Waits in a script and returns ``None``; returns a handle at once at an
    IPython prompt and in a notebook.  Plain ``python -i`` counts as a script.

    Parameters
    ----------
    viewer : Viewer or OrthoViewer
        The viewer, made with the ``gui`` that `guess_gui` gives.
    layout : Layout
        The canvases and the controls round them.
    **options
        ``fit``, ``on_ready`` and ``stall_timeout``, which every function
        takes; see `run_qt`.  Anything else needs the function itself.

    Returns
    -------
    ViewerHandle or None

    Raises
    ------
    RuntimeError
        If the viewer's ``gui`` cannot be shown here.
    """
    here = where()
    if viewer.gui == "anywidget" and here == "notebook":
        return show_notebook(viewer, layout, **options)
    if viewer.gui == "terminal" and here == "prompt":
        return show_terminal(viewer, layout, **options)
    if viewer.gui == "terminal" and here == "script":
        return run_terminal(viewer, layout, **options)
    if viewer.gui == "qt" and (here != "script" or _qt_is_running()):
        return show_qt(viewer, layout, **options)  # raises in marimo
    if viewer.gui == "qt":
        return run_qt(viewer, layout, **options)
    raise RuntimeError(
        f"gui={viewer.gui!r} cannot be shown in a {here}; make the viewer with "
        "gui=guess_gui(). A viewer with gui='offscreen' is for screenshot() only."
    )


def _qt_is_running() -> bool:
    """Whether this is called from inside a Qt application's own loop."""
    from PySide6.QtCore import QCoreApplication, QThread

    app = QCoreApplication.instance()
    return app is not None and QThread.currentThread().loopLevel() > 0
