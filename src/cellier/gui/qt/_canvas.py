"""The Qt canvas."""

from __future__ import annotations

from rendercanvas.qt import QRenderWidget

from cellier.gui.qt._loop import canvas_group
from cellier.render._canvas_listener import SILENT_LISTENER, CanvasListener


class QtRenderCanvas(QRenderWidget):
    """A ``QRenderWidget`` that reports to a `CanvasListener`.

    It draws on cellier's own rendercanvas loop; see ``cellier.gui.qt._loop``.
    """

    _rc_canvas_group = canvas_group

    listener: CanvasListener = SILENT_LISTENER

    def submit_event(self, event: dict) -> None:
        super().submit_event(event)
        self.listener.on_input(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        size = event.size()
        self.listener.on_resize(size.width(), size.height())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.listener.on_connected()
