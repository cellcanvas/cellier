"""A color as a row: stepped through the hues, chosen in a grid, or typed."""

from __future__ import annotations

import colorsys
from typing import TYPE_CHECKING, Any, ClassVar

from rich.segment import Segment
from rich.style import Style
from textual.strip import Strip
from textual.widget import Widget

from cellier.gui._appearance_fields import as_rgba, hex_to_rgba, rgba_to_hex
from cellier.gui.terminal._choices import LIST_LAYER, SWATCH
from cellier.gui.terminal._row import Row, RowStyles, format_number
from cellier.gui.terminal._slider import SliderRow

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual import events

_HUES = 12


def _hex(hue: float, lightness: float, saturation: float) -> str:
    return rgba_to_hex((*colorsys.hls_to_rgb(hue, lightness, saturation), 1.0))


#: The open grid: light, plain and dark hues, and grays.
GRID: tuple[tuple[str, ...], ...] = (
    *(
        tuple(_hex(at / _HUES, lightness, 1.0) for at in range(_HUES))
        for lightness in (0.75, 0.5, 0.3)
    ),
    tuple(_hex(0.0, 1 - at / (_HUES - 1), 0.0) for at in range(_HUES)),
)
#: What left and right go round: the plain hues, white and black.
ROUND: tuple[str, ...] = (*GRID[1], "#ffffff", "#000000")

#: Columns and lines of the open grid, with its border.
_GRID_WIDTH, _GRID_HEIGHT = 3 * _HUES + 3, len(GRID) + 3
#: Where the closing arrow of a row is, from the end of its label.
_NEXT_COLUMN = 13


def parse_color(text: str) -> str:
    """A typed color as ``#rrggbb``: a name, or hex with or without the #.

    Raises
    ------
    ValueError
        If *text* is no color.
    """
    import pygfx as gfx

    for spelling in (text, f"#{text}"):
        try:
            return gfx.Color(spelling).hex[:7]
        except ValueError:
            pass
    raise ValueError(f"{text!r} is not a color")


class ColorRow(Row):
    """A color, without its alpha.

    Left and right go round the plain hues, Enter or a click opens a grid of
    colors, and ``#`` starts a typed value.

    Parameters
    ----------
    label : str
        Shown on the left.
    value : str
        The first value, ``#rrggbb``.
    on_change : Callable[[str], None]
        Gets each new value, ``#rrggbb``.
    width : int or None
        Columns for the label.
    """

    BINDINGS: ClassVar[list] = [
        ("left", "step(-1)"),
        ("right", "step(1)"),
        ("enter,space", "open"),
    ]

    def __init__(
        self,
        label: str,
        value: str,
        on_change: Callable[[str], None],
        *,
        width: int | None = None,
    ) -> None:
        super().__init__(label, width=width)
        self.value, self._on_change = value, on_change
        #: What is typed so far, or None when nothing is.
        self.typed: str | None = None

    def show(self, value: str) -> None:
        """Show *value*, from the model."""
        self.value = value
        self.redraw()

    def choose(self, value: str) -> None:
        """Take *value*, as the user does."""
        before = self.value
        if value == before or self.is_disabled:
            return
        self.show(value)
        if not self.send(self._on_change, value):
            self.show(before)

    def take_typed(self, text: str) -> None:
        """Take what the user typed, or say that it is no color."""
        try:
            color = parse_color(text)
        except ValueError as error:
            self.app.tell(str(error))
        else:
            self.choose(color)

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        if self.typed is not None:
            return [Segment(f"{self.typed}\u2581"[-width:], styles.bright)]
        return [
            Segment("\u2039 ", styles.bright),
            Segment(SWATCH, styles.base + Style(color=self.value)),
            Segment(f" {self.value} ", styles.base),
            Segment("\u203a", styles.bright),
        ]

    # -- edits -------------------------------------------------------------------

    def action_step(self, steps: int) -> None:
        """Go to the next hue.  A color between them goes to the first."""
        at = ROUND.index(self.value) if self.value in ROUND else -max(steps, 0)
        self.choose(ROUND[(at + steps) % len(ROUND)])

    def action_open(self) -> None:
        """Open the grid."""
        if not self.is_disabled:
            self.screen.mount(ColorGrid(self))

    def on_mouse_down(self, event: events.MouseDown) -> None:
        event.stop()
        at = int(event.x - self.label_width)
        if at == 0:
            self.action_step(-1)
        elif at == _NEXT_COLUMN:
            self.action_step(1)
        elif 0 < at < _NEXT_COLUMN:
            self.action_open()

    def on_key(self, event: events.Key) -> None:
        if self.typed is None and event.character != "#":
            return
        if event.key == "enter":
            text, self.typed = self.typed, None
            self.take_typed(text)
        elif event.key == "escape":
            self.typed = None
        elif event.key == "backspace":
            self.typed = self.typed[:-1] or None
        elif event.is_printable:
            self.typed = (self.typed or "") + event.character
        elif event.key not in ("left", "right"):
            return
        event.stop()
        event.prevent_default()
        self.redraw()

    def on_blur(self) -> None:
        self.typed = None
        self.redraw()


class ColorGrid(Widget, can_focus=True):
    """The open grid of a `ColorRow`, over everything else."""

    DEFAULT_CSS = f"""
    ColorGrid {{
        layer: {LIST_LAYER}; position: absolute;
        width: {_GRID_WIDTH}; height: {_GRID_HEIGHT};
        border: round $primary; background: $background;
    }}
    """
    BINDINGS: ClassVar[list] = [
        ("left", "move(0, -1)"),
        ("right", "move(0, 1)"),
        ("up", "move(-1, 0)"),
        ("down", "move(1, 0)"),
        ("enter", "take"),
        ("escape", "close_grid"),
    ]

    def __init__(self, row: ColorRow) -> None:
        super().__init__()
        self._row = row
        #: What is typed so far.
        self.typed = ""
        #: The line and column of the marked color.
        self.at = next(
            (
                (y, line.index(row.value))
                for y, line in enumerate(GRID)
                if row.value in line
            ),
            (1, 0),
        )

    def on_mount(self) -> None:
        row, screen = self._row, self.screen.size
        y = row.region.bottom
        if y + _GRID_HEIGHT > screen.height:
            y = max(0, row.region.y - _GRID_HEIGHT)
        x = max(0, min(row.region.x, screen.width - _GRID_WIDTH))
        self.styles.offset = (x, y)
        self.focus()

    def render_line(self, y: int) -> Strip:
        styles, width = RowStyles(self._row), self.size.width
        if y >= len(GRID):
            text = (
                f" {self.typed}\u2581" if self.typed else " or type a name or #rrggbb"
            )
            style = styles.bright if self.typed else styles.dim
            return Strip([Segment(text, style)]).adjust_cell_length(width, styles.base)
        out = []
        for x, color in enumerate(GRID[y]):
            marked = (y, x) == self.at and not self.typed
            out.append(Segment("\u25b8" if marked else " ", styles.bright))
            out.append(Segment(SWATCH, styles.base + Style(color=color)))
        return Strip(out).adjust_cell_length(width, styles.base)

    def action_move(self, down: int, right: int) -> None:
        """Mark another color, round the ends."""
        y, x = self.at
        self.at = (y + down) % len(GRID), (x + right) % _HUES
        self.refresh()

    def action_take(self) -> None:
        """Take what is typed, or the marked color, and close."""
        if self.typed:
            self._row.take_typed(self.typed)
        else:
            self._row.choose(GRID[self.at[0]][self.at[1]])
        self.action_close_grid()

    def action_close_grid(self) -> None:
        """Close it, and go back to the row."""
        self._row.focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "backspace":
            self.typed = self.typed[:-1]
        elif event.is_printable:
            self.typed += event.character
        else:
            return
        event.stop()
        event.prevent_default()
        self.refresh()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        event.stop()
        offset = event.get_content_offset(self)
        if offset is not None and offset.y < len(GRID) and offset.x // 3 < _HUES:
            self.at, self.typed = (offset.y, offset.x // 3), ""
            self.action_take()

    def on_blur(self) -> None:
        self.remove()


class RgbaRows:
    """A color and its alpha, as two rows that edit one value.

    Parameters
    ----------
    label : str
        The label of the color.
    value : Any
        The first value, three or four floats in ``[0, 1]``.
    on_change : Callable[[tuple[float, ...]], None]
        Gets each new value, as four floats.
    width : int or None
        Columns for the labels.
    """

    def __init__(
        self,
        label: str,
        value: Any,
        on_change: Callable[[tuple[float, ...]], None],
        *,
        width: int | None = None,
    ) -> None:
        self.value, self._on_change = as_rgba(value), on_change
        self.color = ColorRow(
            label, rgba_to_hex(self.value), self._on_color, width=width
        )
        self.alpha = SliderRow(
            "Alpha",
            self.value[3],
            0.0,
            1.0,
            self._on_alpha,
            text=lambda value: format_number(value, 2),
            width=self.color.label_width,
        )

    def show(self, value: Any) -> None:
        """Show *value*, from the model."""
        self.value = as_rgba(value)
        self.color.show(rgba_to_hex(self.value))
        self.alpha.show(self.value[3])

    def _on_color(self, color: str) -> None:
        self._take(hex_to_rgba(color, self.value[3]))

    def _on_alpha(self, alpha: float) -> None:
        self._take((*self.value[:3], float(alpha)))

    def _take(self, value: tuple[float, ...]) -> None:
        # Kept only once it is accepted: a refusal leaves the row with the
        # old value, and this with it.
        self._on_change(value)
        self.value = value
