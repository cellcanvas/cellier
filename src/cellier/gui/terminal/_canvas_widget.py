"""The cells of a canvas in a Textual app, and the mouse over them."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from rich.segment import Segment
from rich.style import Style
from textual._compositor import ChopsUpdate, LayoutUpdate
from textual.strip import Strip
from textual.widget import Widget

from cellier.gui.terminal._canvas import Place
from cellier.gui.terminal._tmux import placeholder_cells

if TYPE_CHECKING:
    from textual import events
    from textual.timer import Timer

    from cellier.gui.terminal._app import ViewerApp
    from cellier.gui.terminal._canvas import TextualTerminalRenderCanvas
    from cellier.gui.terminal._link import TerminalLink

#: Stands for a cell of a picture above the text.  Textual lays these out and
#: crops them like text; `skip_holes` then moves the cursor over them, since a
#: blank would erase the picture there.
_HOLE = "\ue0ff"
_HOLES = re.compile(_HOLE + "+")
#: VS Code tells a program its new size before its own grid has it.  What is
#: painted in between is partly lost.
REPAINT_AFTER_S = 0.3
#: rendercanvas's number for each of Textual's mouse buttons.
_BUTTONS = {1: 1, 2: 3, 3: 2}


def skip_holes(text: str) -> str:
    """Turn the cells of pictures above the text into cursor movements."""
    return _HOLES.sub(lambda holes: f"\x1b[{len(holes[0])}C", text)


class CanvasWidget(Widget, can_focus=True):
    """Shows a terminal canvas: the `Surface` that it draws on.

    Parameters
    ----------
    canvas : TextualTerminalRenderCanvas
        Attached when this widget gets its size, so that its first picture has
        the right one.
    """

    DEFAULT_CSS = "CanvasWidget { width: 1fr; height: 1fr; min-height: 3; }"

    def __init__(self, canvas: TextualTerminalRenderCanvas) -> None:
        super().__init__()
        self.canvas = canvas
        # Kept here: the canvas may still write when this has left the app.
        self._viewer_app: ViewerApp | None = None
        self._shown_at: Place | None = None
        self._repaint_timer: Timer | None = None

    # -- the surface -------------------------------------------------------------

    @property
    def link(self) -> TerminalLink:
        """The terminal."""
        return self._viewer_app.link

    def place(self) -> Place:
        """The cells that the picture fills."""
        area = self.content_region
        return Place(area.y + 1, area.x + 1, area.width, area.height)

    def covered(self) -> list[tuple[float, float, float, float]]:
        """What is in front of the picture, as fractions of it."""
        area, found = self.content_region, []
        # Front to back, so what comes before the canvas is in front of it.
        for widget, where in self.screen._compositor.layers:
            if widget is self:
                break
            part = where.region.intersection(where.clip).intersection(area)
            if part and widget.visible:
                found.append(
                    (
                        (part.x - area.x) / area.width,
                        (part.y - area.y) / area.height,
                        (part.right - area.x) / area.width,
                        (part.bottom - area.y) / area.height,
                    )
                )
        return found

    def write(self, text: str) -> None:
        """Write *text* to the terminal, in turn with Textual's output."""
        self._viewer_app.write_to_terminal(text)

    def repaint(self) -> None:
        """Paint the placeholder cells again."""
        self.refresh()

    def leave(self) -> None:
        """Take the canvas off the terminal.

        When the app is closing it does so itself, after the last answers.
        """
        if self._viewer_app is None or not self._viewer_app.is_leaving:
            self._take_off()

    def leave_now_if_closing(self) -> None:
        """Give the canvas to another app, which shows it again already."""
        if self._viewer_app.is_leaving:
            self._take_off()

    def _take_off(self) -> None:
        if self.canvas.surface is self:
            self.canvas.detach()

    # -- cells -------------------------------------------------------------------

    def render_line(self, y: int) -> Strip:
        width, style = self.size.width, Style.null()
        layer = self.link.settings.layer
        if layer == "above":
            text = _HOLE * width
        elif layer == "cells" and self.canvas.picture_number is not None:
            text = placeholder_cells(y, width)
            style = Style(color=f"#{self.canvas.picture_number:06x}")
        else:
            text = " " * width
        return Strip([Segment(text, style)], width)

    def painted(self, update: object) -> None:
        """Send the picture again if *update* changed where or what of it is seen."""
        if self.canvas.surface is not self:
            return
        if self.place() != self._shown_at:
            resized = self._shown_at is None or self.place()[2:] != self._shown_at[2:]
            self._shown_at = self.place()
            if not resized:  # else `on_resize` does it
                self.canvas.send_again()
        elif self.link.settings.layer == "above" and self._is_hit(update):
            self.canvas.send_again()

    def _is_hit(self, update: object) -> bool:
        area = self.content_region
        if isinstance(update, ChopsUpdate):
            return any(
                area.y <= y < area.bottom and left < area.right and right > area.x
                for y, left, right in update.spans
            )
        return isinstance(update, LayoutUpdate) and update.region.overlaps(area)

    def on_mount(self) -> None:
        self._viewer_app = self.app

    def on_unmount(self) -> None:
        self._take_off()

    def on_resize(self) -> None:
        if not self.size:  # hidden, or no room for it
            return
        shown_by = self.canvas.surface
        if isinstance(shown_by, CanvasWidget) and shown_by is not self:
            shown_by.leave_now_if_closing()
        if self.canvas.surface is None:
            self.canvas.attach(self)
        elif self.canvas.surface is self:
            self.canvas.resized()
        if self.link.settings.layer == "above":
            if self._repaint_timer is not None:
                self._repaint_timer.stop()
            self._repaint_timer = self.set_timer(REPAINT_AFTER_S, self.screen.refresh)

    # -- mouse -------------------------------------------------------------------

    def _submit(self, event: events.MouseEvent, kind: str, **extra: Any) -> None:
        event.stop()
        if self.canvas.surface is not self:
            return
        *_, width, height = self.link.size()
        ratio = self.link.settings.pixel_ratio
        # A whole cell means its middle.
        half = 0.0 if self.app.mouse_in_pixels else 0.5
        button = _BUTTONS.get(event.button, 0)
        held = ("Shift", event.shift), ("Alt", event.meta), ("Control", event.ctrl)
        self.canvas.submit_event(
            {
                "event_type": kind,
                "x": (event.pointer_x + half) * width / ratio,
                "y": (event.pointer_y + half) * height / ratio,
                "button": 0 if kind == "pointer_move" else button,
                "buttons": (button,) if button and kind != "pointer_up" else (),
                "modifiers": tuple(name for name, is_held in held if is_held),
                "ntouches": 0,
                "touches": {},
                **extra,
            }
        )

    def on_mouse_down(self, event: events.MouseDown) -> None:
        self.capture_mouse()
        self._submit(event, "pointer_down")

    def on_mouse_up(self, event: events.MouseUp) -> None:
        self.release_mouse()
        self._submit(event, "pointer_up")

    def on_mouse_move(self, event: events.MouseMove) -> None:
        self._submit(event, "pointer_move")

    def _scroll(self, event: events.MouseEvent, dx: int, dy: int) -> None:
        self._submit(event, "wheel", dx=dx, dy=dy, button=0, buttons=())

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self._scroll(event, 0, -100)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        self._scroll(event, 0, 100)

    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        self._scroll(event, -100, 0)

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        self._scroll(event, 100, 0)
