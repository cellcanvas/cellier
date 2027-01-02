"""One control as one line: a label, the control, and its value.

A row knows nothing of cellier.  It shows a value (`show`) and calls back when
the user changes it.  An edit that fails is caught here: Textual would end the
program at an exception in a handler.
"""

from __future__ import annotations

import math
from contextlib import suppress
from typing import TYPE_CHECKING, Any, ClassVar

from rich.segment import Segment
from rich.style import Style
from textual.containers import Vertical
from textual.strip import Strip
from textual.widget import Widget
from textual.widgets import Static

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual import events

#: Columns for the focus mark and the label: the first that the label fits in.
#: A few widths, so that the controls of a dock mostly line up.
LABEL_WIDTHS = (15, 18, 24)


def label_width(*labels: str) -> int:
    """Columns for rows with these labels."""
    longest = max((len(label) for label in labels), default=0) + 2
    return next((width for width in LABEL_WIDTHS if width >= longest), LABEL_WIDTHS[-1])


def discard(widget: Widget) -> None:
    """Take a closed control's widget out of the app, if it is in one."""
    if widget.is_attached and widget.app.is_running:
        with widget.app._context():
            widget.remove()


def heading(text: str) -> Static:
    """A bold line above a group of rows."""
    line = Static(text, markup=False)
    line.styles.text_style = "bold"
    line.styles.height = 1
    return line


def column(*widgets: Widget) -> Vertical:
    """*widgets* below each other, as high as they are together."""
    box = Vertical(*widgets)
    box.styles.height = "auto"
    return box


def titled(title: str, *widgets: Widget) -> Vertical:
    """A control of several rows, under its name."""
    box = column(heading(title), *widgets)
    box.styles.margin = (1, 0, 0, 0)
    return box


class NoteLine(Static):
    """A line of text that takes no room while there is none."""

    DEFAULT_CSS = "NoteLine { height: auto; color: $text-muted; }"

    def __init__(self) -> None:
        super().__init__("", markup=False)
        self.text = ""
        self.display = False

    def show(self, text: str) -> None:
        """Show *text*, or nothing for an empty one."""
        if text != self.text:
            self.text = text
            self.update(text)
            self.display = bool(text)


class ErrorLine(NoteLine):
    """Why an edit was refused."""

    DEFAULT_CSS = "ErrorLine { color: $error; }"


class GrowingColumn(Vertical):
    """Widgets below each other, whose number changes.

    Parameters
    ----------
    make : Callable[[int], Widget]
        Makes the widget for a place, counted from 0.
    """

    DEFAULT_CSS = "GrowingColumn { height: auto; }"

    def __init__(self, make: Callable[[int], Widget]) -> None:
        super().__init__()
        self._make = make
        self.items: list[Widget] = []
        #: Those that are not mounted yet.
        self.waiting: list[Widget] = []
        self._composed = False

    def compose(self):
        self._composed = True
        yield from self.waiting
        self.waiting = []

    def set_count(self, count: int) -> None:
        """Make or remove widgets at the end, until there are *count*."""
        while len(self.items) > count:
            item = self.items.pop()
            if self._composed:
                discard(item)
            else:
                self.waiting.remove(item)
        added = [self._make(at) for at in range(len(self.items), count)]
        self.items += added
        if not self._composed:
            self.waiting += added
        elif added:
            with self.app._context():
                self.mount(*added)


def format_number(value: float, decimals: int | None = None) -> str:
    """A number for a row: with *decimals*, or as short as it can be."""
    # "z": a small negative number is 0, and not -0.
    return f"{value:z.4g}" if decimals is None else f"{value:z.{decimals}f}"


#: How many digits `shorten` keeps, tried in turn.  0 allows an exponent.
SHORTER = (None, 5, 4, 3, 0)


def shorten(text: str, digits: int | None) -> str:
    """The number *text* rounded to *digits* digits that say something.

    Digits before the point always stay.  0 writes two digits with an
    exponent where that is shorter, and ``None`` changes nothing.
    """
    if digits is None:
        return text
    try:
        value = float(text)
    except ValueError:  # not only a number
        return text
    if digits == 0:
        return f"{value:z.2g}"
    if value == 0:
        return "0"
    decimals = max(0, digits - 1 - math.floor(math.log10(abs(value))))
    short = f"{value:z.{decimals}f}"
    short = short.rstrip("0").rstrip(".") if "." in short else short
    return min(text, short, key=len)


class Row(Widget, can_focus=True):
    """Base of the rows: focus, label, and the one place that sends edits.

    Parameters
    ----------
    label : str
        Shown on the left, cut to *width*.
    width : int or None
        Columns for the focus mark and the label.  ``None`` is as many as
        `label_width` says.
    """

    DEFAULT_CSS = "Row { height: 1; width: 1fr; }"
    BINDINGS: ClassVar[list] = [
        ("up", "app.focus_previous"),
        ("down", "app.focus_next"),
    ]

    def __init__(self, label: str, *, width: int | None = None) -> None:
        super().__init__()
        self.label = label
        self.label_width = label_width(label) if width is None else width

    def redraw(self) -> None:
        """Draw it again, if it is in an app."""
        if self.is_attached:
            self.refresh()

    def show(self, value: Any) -> None:
        """Show *value*, from the model; nothing is sent."""
        raise NotImplementedError

    def send(self, callback: Callable[..., None] | None, *args: Any) -> bool:
        """Call *callback*; report a failure and return whether it went well."""
        if callback is None:
            return True
        try:
            callback(*args)
        except Exception as error:
            self.app.report(error)
            return False
        return True

    # -- picture -----------------------------------------------------------------

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        """The part right of the label, in at most *width* cells."""
        raise NotImplementedError

    def render_line(self, y: int) -> Strip:
        width, styles = self.size.width, RowStyles(self)
        if y:
            return Strip.blank(width, styles.base)
        out = []
        if self.label_width:
            room = self.label_width - 2
            label = self.label[:room].ljust(room + 1)
            out.append(Segment("\u25b8" if self.has_focus else " ", styles.bright))
            out.append(Segment(label, styles.base + Style(bold=self.has_focus)))
        out += self.control(max(0, width - self.label_width), styles)
        # Padded in our own style: a cell without a background shows the image.
        return Strip(out).adjust_cell_length(width, styles.base)

    # -- mouse -------------------------------------------------------------------

    def column(self, event: events.MouseEvent) -> float:
        """Where the mouse is, in cells from the end of the label."""
        half = 0.0 if self.app.mouse_in_pixels else 0.5
        return event.pointer_x + half - self.label_width


class RowStyles:
    """The styles of a row, from its theme."""

    def __init__(self, row: Row) -> None:
        self.base = row.rich_style
        if row.is_disabled:
            self.base += Style(dim=True)
        self.dim = self.base + Style(dim=True)
        self.bright = self.base + Style(color=row.app.current_theme.primary)


class ButtonRow(Row):
    """A line that does something when pressed.

    Parameters
    ----------
    label : str
        What it does.
    on_press : Callable[[], None]
        Does it.
    """

    BINDINGS: ClassVar[list] = [("enter,space", "press")]

    def __init__(self, label: str, on_press: Callable[[], None]) -> None:
        super().__init__(label, width=0)
        self._on_press = on_press

    def show(self, value: str) -> None:
        """Show another label."""
        self.label = value
        self.redraw()

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        mark = "\u25b8" if self.has_focus else " "
        text = f"[ {self.label} ]"[: max(0, width - 1)]
        style = styles.bright + Style(bold=self.has_focus)
        return [Segment(mark, styles.bright), Segment(text, style)]

    def action_press(self) -> None:
        """Do it."""
        if not self.is_disabled:
            self.send(self._on_press)

    def on_mouse_down(self, event: events.MouseDown) -> None:
        event.stop()
        self.action_press()


class NumberEntry:
    """A number being typed in a row.  Enter takes it, Escape gives up."""

    def __init__(self) -> None:
        #: What is typed so far, or None when nothing is.
        self.text: str | None = None

    def key(self, event: events.Key) -> float | None:
        """Handle a key; return the number when it is complete."""
        character = event.character or ""
        if event.key == "enter" and self.text is not None:
            event.stop()
            event.prevent_default()
            text, self.text = self.text, None
            with suppress(ValueError):
                return float(text)
            return None
        if event.key == "escape" and self.text is not None:
            self.text = None
        elif event.key == "backspace" and self.text:
            self.text = self.text[:-1] or None
        elif character and character in "0123456789.-":
            self.text = (self.text or "") + character
        elif character == "e" and self.text:
            self.text += character
        else:
            return None
        event.stop()
        event.prevent_default()
        return None


class NumberRow(Row):
    """A number without a track: typed, or stepped with the arrows.

    Parameters
    ----------
    label : str
        Shown on the left.
    value : float
        The first value.
    on_change : Callable[[float, bool], None]
        Gets the new value and whether it was a step, one of many.
    low, high : float or None
        The bounds, where it has some.
    step : float
        What an arrow key or a turn of the wheel adds.
    text : Callable[[float], str]
        Formats the value.
    width : int or None
        Columns for the label.
    """

    BINDINGS: ClassVar[list] = [
        ("left", "step(-1)"),
        ("right", "step(1)"),
        ("shift+left", "step(-10)"),
        ("shift+right", "step(10)"),
    ]

    def __init__(
        self,
        label: str,
        value: float,
        on_change: Callable[[float, bool], None],
        *,
        low: float | None = None,
        high: float | None = None,
        step: float = 1.0,
        text: Callable[[float], str] = format_number,
        width: int | None = None,
    ) -> None:
        super().__init__(label, width=width)
        self.value, self.low, self.high, self.step = value, low, high, step
        self._on_change, self._text = on_change, text
        self.entry = NumberEntry()

    def show(self, value: float) -> None:
        """Show *value*, from the model."""
        self.value = value
        self.redraw()

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        if self.entry.text is not None:
            return [Segment(f"{self.entry.text}\u2581"[-width:], styles.bright)]
        value = self._text(self.value)
        if not self.has_focus:
            return [Segment(f"  {value}"[:width], styles.base)]
        return [
            Segment("\u2039 ", styles.bright),
            Segment(value[: max(0, width - 4)], styles.base),
            Segment(" \u203a", styles.bright),
        ]

    def _set(self, value: float, stepped: bool) -> None:
        if self.low is not None:
            value = max(self.low, value)
        if self.high is not None:
            value = min(self.high, value)
        before = self.value
        if value == before or self.is_disabled:
            self.redraw()
            return
        self.show(value)
        if not self.send(self._on_change, value, stepped):
            self.show(before)

    def action_step(self, steps: int) -> None:
        """Add *steps* steps."""
        # Rounded, or 0.1 + 0.2 shows.
        self._set(round(self.value + steps * self.step, 12), True)

    def on_key(self, event: events.Key) -> None:
        value = self.entry.key(event)
        if value is not None:
            self._set(value, False)
        self.redraw()

    def on_blur(self) -> None:
        self.entry.text = None
        self.redraw()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        if self.has_focus:
            event.stop()
            self.action_step(1)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        if self.has_focus:
            event.stop()
            self.action_step(-1)
