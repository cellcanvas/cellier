"""Rows with a track: one number, or the two ends of a range."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from rich.segment import Segment
from rich.style import Style

from cellier.gui.terminal._row import SHORTER, NumberEntry, Row, format_number, shorten

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual import events

    from cellier.gui.terminal._row import RowStyles


#: The shortest track, unless not even the shortest numbers leave room for it.
MIN_TRACK = 6


class TrackRow(Row):
    """Base of the rows with a track.

    The value is a number or a pair of them; `_numbers` gives the handles and
    `_with` the value with the active one moved.

    Parameters
    ----------
    label : str
        Shown on the left.
    value : Any
        The first value.
    low, high : float
        The bounds.
    on_change : Callable[[Any], None]
        Gets each new value.
    step : float or None
        What an arrow key adds.  ``None`` is a hundredth of the range.
    whole_steps : bool
        Whether only *low* plus whole steps can be chosen.
    text : Callable[[float], str]
        Formats a number.
    typed : Callable[[float], float] or None
        Turns a typed number into one of the track, where the two differ.
    on_begin, on_end : Callable[[], None] or None
        Called when the mouse takes a handle, and when it lets go.
    live : bool
        Whether a drag sends every value, or only the last one.
    wheel : bool
        Whether the wheel moves it.  Not in a dock, which the wheel scrolls.
    width : int or None
        Columns for the label.
    """

    BINDINGS: ClassVar[list] = [
        ("left", "step(-1)"),
        ("right", "step(1)"),
        ("shift+left", "step(-10)"),
        ("shift+right", "step(10)"),
        ("home", "end(0)"),
        ("end", "end(1)"),
    ]

    def __init__(
        self,
        label: str,
        value: Any,
        low: float,
        high: float,
        on_change: Callable[[Any], None],
        *,
        step: float | None = None,
        whole_steps: bool = False,
        text: Callable[[float], str] = format_number,
        typed: Callable[[float], float] | None = None,
        on_begin: Callable[[], None] | None = None,
        on_end: Callable[[], None] | None = None,
        live: bool = True,
        wheel: bool = False,
        width: int | None = None,
    ) -> None:
        super().__init__(label, width=width)
        self.value, self.low, self.high = value, low, high
        self.step = step or (high - low) / 100 or 1.0
        self.whole_steps, self.live, self.wheel = whole_steps, live, wheel
        self._on_change, self._text, self._typed = on_change, text, typed
        self._on_begin, self._on_end = on_begin, on_end
        #: Which handle the keys and the mouse move.
        self.active = 0
        self._dragging = False
        # The model's value, while a drag shows others without sending them.
        self._not_sent: Any = None
        self.entry = NumberEntry()

    def show(self, value: Any) -> None:
        """Show *value*, from the model."""
        self.value = value
        self.redraw()

    def set_range(self, low: float, high: float) -> None:
        """Give it other bounds.  The value stays."""
        self.low, self.high = low, high
        self.redraw()

    # -- the two kinds of value --------------------------------------------------

    def _numbers(self) -> tuple[float, ...]:
        raise NotImplementedError

    def _with(self, number: float) -> Any:
        raise NotImplementedError

    def _take(self, number: float) -> None:
        """The mouse went down at *number*: choose the handle."""

    # -- picture -----------------------------------------------------------------

    def _parts(self, width: int) -> tuple[int, str]:
        """Columns of the track, and the numbers, rounded if they have to be.

        Without room for both there is no track: a cut number would be another
        one, and the keys still work.
        """
        numbers = self._numbers()
        for digits in SHORTER:
            texts = [
                shorten(self._text(n), digits) for n in (*numbers, self.low, self.high)
            ]
            # Room for any number, so that the track does not change its length.
            longest = max(len(text) for text in texts)
            track = width - max(6, (longest + 1) * len(numbers) - 1) - 1
            # Three digits are worth a shorter track.
            if track >= (3 if digits == 3 else MIN_TRACK):
                break
        if track >= 3:
            return track, " ".join(texts[: len(numbers)])
        for digits in SHORTER:
            text = " ".join(shorten(self._text(n), digits) for n in numbers)
            if len(text) < width:
                break
        return 0, text

    def _at(self, number: float, track: int) -> int:
        span = self.high - self.low
        fraction = (number - self.low) / span if span > 0 else 0.0
        return round(min(1.0, max(0.0, fraction)) * (track - 1))

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        (track, text), numbers = self._parts(width), self._numbers()
        places = [self._at(number, track) for number in numbers]
        first = places[0] if len(places) > 1 else 0
        out = []
        for x in range(track):
            if x in places:
                now = self.has_focus and x == places[self.active]
                handle = styles.bright + Style(reverse=now)
                out.append(Segment("\u25cf", handle))
            elif first <= x < places[-1]:
                out.append(Segment("\u2501", styles.bright))
            else:
                out.append(Segment("\u2500", styles.dim))
        if self.entry.text is not None:
            value, style = f"{self.entry.text}\u2581", styles.bright
        else:
            value, style = text, styles.base
        room = max(0, width - track)
        out.append(Segment(value[: max(0, room - 1)].rjust(room), style))
        return out

    # -- edits -------------------------------------------------------------------

    def _set(self, number: float) -> None:
        """Move the active handle to *number*."""
        number = min(self.high, max(self.low, number))
        if self.whole_steps:
            number = self.low + round((number - self.low) / self.step) * self.step
            number = min(self.high, number)
        value, before = self._with(number), self.value
        if value == before or self.is_disabled:
            self.redraw()
            return
        self.show(value)
        if self._dragging and not self.live:
            return
        if not self.send(self._on_change, value):
            self.show(before)

    def action_step(self, steps: int) -> None:
        """Move by *steps* steps."""
        # Rounded, or 0.1 + 0.2 shows.
        self._set(round(self._numbers()[self.active] + steps * self.step, 12))

    def action_end(self, high: int) -> None:
        """Move to an end."""
        self._set(self.high if high else self.low)

    def on_key(self, event: events.Key) -> None:
        number = self.entry.key(event)
        if number is not None:
            self._set(number if self._typed is None else self._typed(number))
        self.redraw()

    def on_blur(self) -> None:
        self.entry.text = None
        self.redraw()

    # -- mouse -------------------------------------------------------------------

    def _track(self) -> int:
        """Columns of the track now.  0 where there is no room for one."""
        return self._parts(max(0, self.size.width - self.label_width))[0]

    def _number_at(self, event: events.MouseEvent) -> float:
        track = self._track()
        fraction = min(1.0, max(0.0, (self.column(event) - 0.5) / (track - 1)))
        return self.low + fraction * (self.high - self.low)

    def on_mouse_down(self, event: events.MouseDown) -> None:
        event.stop()
        if self.is_disabled or self.column(event) < 0 or not self._track():
            return
        self._dragging, self._not_sent = True, self.value
        self.capture_mouse()
        self.send(self._on_begin)
        number = self._number_at(event)
        self._take(number)
        self._set(number)

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self._dragging:
            event.stop()
            self._set(self._number_at(event))

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if not self._dragging:
            return
        event.stop()
        self._dragging = False
        self.release_mouse()
        if not self.live and self.value != self._not_sent:
            if not self.send(self._on_change, self.value):
                self.show(self._not_sent)
        self.send(self._on_end)

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        if self.wheel:
            event.stop()
            self.action_step(1)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        if self.wheel:
            event.stop()
            self.action_step(-1)


class SliderRow(TrackRow):
    """A number between two bounds.  Parameters: see `TrackRow`."""

    def _numbers(self) -> tuple[float, ...]:
        return (self.value,)

    def _with(self, number: float) -> float:
        return number


class RangeRow(TrackRow):
    """Two numbers between two bounds.  Parameters: see `TrackRow`.

    Enter and space choose the handle that the keys and a typed number move.
    """

    BINDINGS: ClassVar[list] = [("enter,space", "switch")]

    def _numbers(self) -> tuple[float, ...]:
        return tuple(self.value)

    def _with(self, number: float) -> tuple[float, float]:
        low, high = self.value
        # A handle stops at the other one.
        return (
            (min(number, high), high) if self.active == 0 else (low, max(number, low))
        )

    def _take(self, number: float) -> None:
        low, high = self.value
        if low == high:
            self.active = int(number > low)
        else:
            self.active = int(abs(number - high) < abs(number - low))

    def action_switch(self) -> None:
        """Take the other handle."""
        self.active = 1 - self.active
        self.redraw()
