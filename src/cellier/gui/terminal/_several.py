"""Rows with several numbers, or several buttons, on one line."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from rich.segment import Segment
from rich.style import Style

from cellier.gui.terminal._row import NumberEntry, Row, format_number, shorten

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from textual import events

    from cellier.gui.terminal._row import RowStyles


class NumbersRow(Row):
    """A few numbers on one line, one of which the keys edit.

    Enter takes the next one, left and right step it, and a typed number
    replaces it.

    Parameters
    ----------
    label : str
        Shown on the left.
    values : Sequence[float]
        The first values.
    on_change : Callable[[list[float]], None]
        Gets all the values when one changed.
    low, high : float or None
        The bounds, where they have some.
    step : float
        What an arrow key adds.
    decimals : int
        Decimal places shown.  Fewer where they do not fit.
    width : int or None
        Columns for the label.
    """

    BINDINGS: ClassVar[list] = [
        ("left", "step(-1)"),
        ("right", "step(1)"),
        ("shift+left", "step(-10)"),
        ("shift+right", "step(10)"),
        ("enter,space", "next"),
    ]

    def __init__(
        self,
        label: str,
        values: Sequence[float],
        on_change: Callable[[list[float]], None],
        *,
        low: float | None = None,
        high: float | None = None,
        step: float = 1.0,
        decimals: int = 2,
        width: int | None = None,
    ) -> None:
        super().__init__(label, width=width)
        self.value = list(values)
        self.low, self.high, self.step, self.decimals = low, high, step, decimals
        self._on_change = on_change
        #: Which number the keys edit.
        self.active = 0
        self.entry = NumberEntry()

    def show(self, values: Sequence[float]) -> None:
        """Show *values*, from the model."""
        self.value = list(values)
        self.redraw()

    def _texts(self, width: int) -> list[str]:
        """The numbers, equally wide if they fit, with as many decimals as fit."""
        for decimals in range(self.decimals, -1, -1):
            texts = [format_number(value, decimals) for value in self.value]
            # Room for a sign, so that flipping one moves nothing.
            longest = max(len(text.lstrip("-")) for text in texts) + 1
            if (longest + 1) * len(texts) - 1 <= width:
                return [text.rjust(longest) for text in texts]
        if sum(map(len, texts)) + len(texts) - 1 > width:
            texts = [shorten(format_number(value), 0) for value in self.value]
        return texts

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        out: list[Segment] = []
        for at, text in enumerate(self._texts(width)):
            style = styles.base
            if self.has_focus and at == self.active:
                style = styles.bright + Style(reverse=True)
                if self.entry.text is not None:
                    typed = f"{self.entry.text}\u2581"
                    text = typed[-len(text) :].rjust(len(text))
            if at:
                out.append(Segment(" ", styles.base))
            out.append(Segment(text, style))
        return out

    def _set(self, number: float) -> None:
        """Replace the active number."""
        if self.low is not None:
            number = max(self.low, number)
        if self.high is not None:
            number = min(self.high, number)
        before = self.value
        if number == before[self.active] or self.is_disabled:
            self.redraw()
            return
        values = list(before)
        values[self.active] = number
        self.show(values)
        if not self.send(self._on_change, values):
            self.show(before)

    def action_step(self, steps: int) -> None:
        """Add *steps* steps to the active number."""
        # Rounded, or 0.1 + 0.2 shows.
        self._set(round(self.value[self.active] + steps * self.step, 12))

    def action_next(self) -> None:
        """Take the next number."""
        self.active = (self.active + 1) % len(self.value)
        self.redraw()

    def on_key(self, event: events.Key) -> None:
        number = self.entry.key(event)
        if number is not None:
            self._set(number)
        self.redraw()

    def on_blur(self) -> None:
        self.entry.text = None
        self.redraw()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        event.stop()
        start = self.label_width
        for at, text in enumerate(self._texts(max(0, self.size.width - start))):
            end = start + len(text) + 1
            if start <= int(event.x) < end:
                self.active, self.entry.text = at, None
                self.redraw()
                return
            start = end


class ButtonsRow(Row):
    """Several buttons on one line.

    Left and right choose one, Enter or a click presses it.

    Parameters
    ----------
    buttons : Mapping[str, Callable[[], None]]
        What each is called, and what it does.
    """

    BINDINGS: ClassVar[list] = [
        ("left", "step(-1)"),
        ("right", "step(1)"),
        ("enter,space", "press"),
    ]

    def __init__(self, buttons: Mapping[str, Callable[[], None]]) -> None:
        super().__init__("", width=0)
        self.buttons = dict(buttons)
        #: The buttons that are on or off, drawn with a dot.  Pressing one
        #: changes nothing here: what it does decides, and calls `show`.
        self.pressed: dict[str, bool] = {}
        #: Why a button does nothing now, for those that do not.
        self.blocked: dict[str, str] = {}
        #: Which button the keys press.
        self.active = 0

    def show(
        self,
        pressed: Mapping[str, bool] | None = None,
        blocked: Mapping[str, str] | None = None,
    ) -> None:
        """Show which buttons are on, and which do nothing and why."""
        self.pressed = dict(pressed or {})
        self.blocked = {name: why for name, why in (blocked or {}).items() if why}
        self.redraw()

    def _text(self, name: str) -> str:
        mark = {True: "\u25cf ", False: "\u25cb "}.get(self.pressed.get(name), "")
        return f"[ {mark}{name} ]"

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        out = []
        for at, name in enumerate(self.buttons):
            style = styles.dim if name in self.blocked else styles.bright
            if self.has_focus and at == self.active:
                style += Style(reverse=True)
            out += [Segment(" ", styles.base), Segment(self._text(name), style)]
        return out

    def action_step(self, steps: int) -> None:
        """Take the next button."""
        self.active = (self.active + steps) % len(self.buttons)
        self.redraw()

    def action_press(self) -> None:
        """Press the active button, or say why it does nothing."""
        if self.is_disabled:
            return
        name = list(self.buttons)[self.active]
        if name in self.blocked:
            self.app.tell(self.blocked[name])
        else:
            self.send(self.buttons[name])

    def on_mouse_down(self, event: events.MouseDown) -> None:
        event.stop()
        start = 1
        for at, name in enumerate(self.buttons):
            end = start + len(self._text(name))
            if start <= int(event.x) < end:
                self.active = at
                self.redraw()
                self.action_press()
                return
            start = end + 1
