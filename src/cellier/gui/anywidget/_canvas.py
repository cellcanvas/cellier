"""The notebook canvas."""

from __future__ import annotations

from typing import Any

from rendercanvas.anywidget import RenderCanvas

from cellier.gui.anywidget._loop import LoopOwned, canvas_group
from cellier.gui.anywidget._teardown import close_aux_widgets
from cellier.render._canvas_listener import SILENT_LISTENER, CanvasListener


class AnywidgetCanvas(LoopOwned, RenderCanvas):
    """rendercanvas's anywidget canvas, reporting to a `CanvasListener`.

    It draws on the event loop it is built on; see
    ``cellier.gui.anywidget._loop``.

    Resizes are read from the browser's "resize" message.  rendercanvas's
    ``_css_width`` traitlet is only ever written from Python, so observing it
    would miss a resize made in the browser.  The message arrives on every
    ``ResizeObserver`` event, and rendercanvas derives the logical size from
    it, corrected for the device pixel ratio.
    """

    listener: CanvasListener = SILENT_LISTENER

    _closing = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Ahead of ``super``, which registers the canvas with its group.
        self._rc_canvas_group = canvas_group()
        super().__init__(*args, **kwargs)

    def submit_event(self, event: dict) -> None:
        super().submit_event(event)
        self.listener.on_input(event)

    def _rfb_handle_msg(self, widget, content, buffers) -> None:
        super()._rfb_handle_msg(widget, content, buffers)
        # Any inbound message means the browser has mounted this canvas and
        # can draw -- which is the one thing Python cannot otherwise know, and
        # which it may wait forever for.
        self.listener.on_connected()
        if content.get("type") == "resize":
            width, height = self._size_info["logical_size"]
            self.listener.on_resize(round(width), round(height))

    def _rc_close(self) -> None:
        # rendercanvas's anywidget backend closes re-entrantly: _rc_close
        # dispatches a synthetic "close" message whose handler calls close()
        # again, and it only sets _is_closed *after* that dispatch -- while
        # close() never checks it anyway.  Left alone this recurses until the
        # stack blows.
        if self._closing:
            return
        self._closing = True
        super()._rc_close()
        # The canvas is an ipywidgets widget, so it owns a ``Layout`` widget
        # registered in the same process-global table and not released with
        # its owner -- see ``cellier.gui.anywidget._teardown``.
        close_aux_widgets(self)
