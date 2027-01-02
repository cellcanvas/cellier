"""Rows to choose with: on or off, one of a list, a colormap."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual.widgets import OptionList
from textual.widgets.option_list import Option

from cellier.gui._appearance_fields import as_rgba, rgba_to_hex
from cellier.gui.terminal._row import Row

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from textual import events

    from cellier.gui.terminal._row import RowStyles

#: What no slot of the palette is called.
_NO_SLOT = "off"
#: The layer of an open list, above everything of the layout.
LIST_LAYER = "list"
#: Rows that an open list takes at most, with its border.
_LIST_HEIGHT = 14


class ToggleRow(Row):
    """Something that is on or off.

    Parameters
    ----------
    label : str
        Shown on the left.
    value : bool
        The first value.
    on_change : Callable[[bool], None]
        Gets each new value.
    width : int or None
        Columns for the label.
    """

    BINDINGS: ClassVar[list] = [("enter,space,left,right", "flip")]

    def __init__(
        self,
        label: str,
        value: bool,
        on_change: Callable[[bool], None],
        *,
        width: int | None = None,
    ) -> None:
        super().__init__(label, width=width)
        self.value, self._on_change = bool(value), on_change

    def show(self, value: bool) -> None:
        """Show *value*, from the model."""
        self.value = bool(value)
        self.redraw()

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        if self.value:
            return [Segment("\u25cf on ", styles.bright)]
        return [Segment("\u25cb off", styles.dim)]

    def action_flip(self) -> None:
        """Turn it on or off."""
        if self.is_disabled:
            return
        self.show(not self.value)
        if not self.send(self._on_change, self.value):
            self.show(not self.value)

    def on_mouse_down(self, event: events.MouseDown) -> None:
        event.stop()
        self.action_flip()


class ChoiceRow(Row):
    """One of a list: stepped with the arrows, or chosen from the open list.

    Parameters
    ----------
    label : str
        Shown on the left.
    value : str
        The first value.  One that is not in *choices* is shown as it is.
    choices : Sequence[str]
        What can be chosen.  Two may be the same; `index` tells them apart.
    on_change : Callable[[str], None]
        Gets each new value.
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
        choices: Sequence[str],
        on_change: Callable[[str], None],
        *,
        width: int | None = None,
    ) -> None:
        super().__init__(label, width=width)
        self._on_change = on_change
        self.choices: tuple[str, ...] = tuple(choices)
        #: Which choice is shown, or -1 for a value that is not one of them.
        self.index = -1
        self.value = ""
        self.show(value)

    def show(self, value: str) -> None:
        """Show *value*, from the model."""
        value = str(value)
        found = value in self.choices
        self.index = self.choices.index(value) if found else -1
        self.value = value
        self.redraw()

    def show_index(self, index: int) -> None:
        """Show the choice number *index*."""
        self.index, self.value = index, self.choices[index]
        self.redraw()

    def set_choices(self, choices: Sequence[str], index: int) -> None:
        """Offer others, and show number *index* of them."""
        self.choices = tuple(choices)
        if self.choices:
            self.show_index(index)
        else:
            self.index, self.value = -1, ""
            self.redraw()

    def choose(self, index: int) -> None:
        """Take the choice number *index*, as the user does."""
        if index == self.index or self.is_disabled:
            return
        before = self.index, self.value
        self.show_index(index)
        if not self.send(self._on_change, self.value):
            self.index, self.value = before
            self.redraw()

    # -- picture -----------------------------------------------------------------

    def _name_width(self, width: int) -> int:
        longest = max((len(c) for c in (*self.choices, self.value)), default=0)
        return max(1, min(longest, width - 4))

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        room = self._name_width(width)
        name = self.value
        if len(name) > room:
            name = name[: room - 1] + "\u2026"
        return [
            Segment("\u2039", styles.bright),
            Segment(f" {name.ljust(room)} ", styles.base),
            Segment("\u203a", styles.bright),
        ]

    def option(self, index: int) -> Text:
        """The line of a choice in the open list.  No string: that is markup."""
        return Text(self.choices[index])

    # -- edits -------------------------------------------------------------------

    def action_step(self, steps: int) -> None:
        """Go to the next choice, round the end."""
        if self.choices:
            start = self.index if self.index >= 0 else -max(steps, 0)
            self.choose((start + steps) % len(self.choices))

    def action_open(self) -> None:
        """Open the list."""
        if self.choices and not self.is_disabled:
            self.screen.mount(ChoiceList(self))

    def on_mouse_down(self, event: events.MouseDown) -> None:
        event.stop()
        at = int(event.x - self.label_width)
        end = self._name_width(max(0, self.size.width - self.label_width)) + 3
        if at == 0:
            self.action_step(-1)
        elif at == end:
            self.action_step(1)
        elif 0 < at < end:
            self.action_open()


class ColormapRow(ChoiceRow):
    """A colormap, with its colors beside the name.

    Parameters
    ----------
    label, value, choices, on_change, width
        See `ChoiceRow`.
    colormaps : Mapping[str, Any]
        The colormaps whose name alone does not find them.
    """

    def __init__(
        self,
        label: str,
        value: str,
        choices: Sequence[str],
        on_change: Callable[[str], None],
        *,
        colormaps: Mapping[str, Any] | None = None,
        width: int | None = None,
    ) -> None:
        self._colormaps = dict(colormaps or {})
        super().__init__(label, value, choices, on_change, width=width)

    def show(self, value: str) -> None:
        """Show *value*, from the model."""
        # cmap calls it "bids:viridis" where "viridis" was asked for.
        plain = str(value).rpartition(":")[2]
        known = value in self.choices or plain not in self.choices
        super().show(value if known else plain)

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        out = super().control(width, styles)
        free = width - sum(len(segment.text) for segment in out) - 1
        if free < 3:
            return out
        out.append(Segment(" ", styles.base))
        for color in self._colors(free):
            out.append(Segment("\u2584", styles.base + Style(color=color)))
        return out

    def _colors(self, count: int) -> list[str]:
        """*count* colors along the colormap; none for an unknown one."""
        import cmap
        import numpy as np

        try:
            colormap = cmap.Colormap(self._colormaps.get(self.value, self.value))
        except (TypeError, ValueError):
            return []
        rgb = np.round(colormap(np.linspace(0, 1, count))[:, :3] * 255).astype(int)
        return ["#{:02x}{:02x}{:02x}".format(*color) for color in rgb.tolist()]


#: What a colour is shown with.
SWATCH = "\u2588\u2588"


class SlotRow(ChoiceRow):
    """One colour of the outline palette, by its number, or none.

    Parameters
    ----------
    label : str
        Shown on the left.
    slot : int
        The first value: 0 for none, 1 for the first colour.
    palette : Sequence[Sequence[float]]
        The colours.
    on_change : Callable[[int], None]
        Gets each new slot.
    optional : bool
        Whether none can be chosen.
    width : int or None
        Columns for the label.
    """

    def __init__(
        self,
        label: str,
        slot: int,
        palette: Sequence[Sequence[float]],
        on_change: Callable[[int], None],
        *,
        optional: bool = True,
        width: int | None = None,
    ) -> None:
        self._optional = optional
        self._colors: list[str] = []
        super().__init__(
            label,
            "",
            (),
            lambda _name: on_change(self.slot),
            width=width,
        )
        self.set_palette(palette, slot)

    @property
    def slot(self) -> int:
        """The slot shown, 0 for none."""
        return int(self.value) if self.value.isdecimal() else 0

    def show_slot(self, slot: int) -> None:
        """Show *slot*, from the model.  It may be one without a colour."""
        self.show(str(slot) if slot else _NO_SLOT)

    def set_palette(self, palette: Sequence[Sequence[float]], slot: int) -> None:
        """Offer other colours, and show *slot*."""
        self._colors = [rgba_to_hex(as_rgba(entry)) for entry in palette]
        names = [str(at + 1) for at in range(len(self._colors))]
        self.choices = (_NO_SLOT, *names) if self._optional else tuple(names)
        self.show_slot(slot)

    def _swatch(self, slot: int, base: Style) -> Segment:
        """The colour of a slot, or as many blanks."""
        if 1 <= slot <= len(self._colors):
            return Segment(SWATCH, base + Style(color=self._colors[slot - 1]))
        return Segment(" " * len(SWATCH), base)

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        out = super().control(width, styles)
        return [*out, Segment(" ", styles.base), self._swatch(self.slot, styles.base)]

    def option(self, index: int) -> Text:
        """The number and the colour of a slot."""
        name = self.choices[index]
        slot = int(name) if name.isdecimal() else 0
        swatch = self._swatch(slot, Style())
        return Text.assemble(name.rjust(3), " ", (swatch.text, swatch.style))


class ChoiceList(OptionList):
    """The open list of a `ChoiceRow`, over everything else."""

    DEFAULT_CSS = f"""
    ChoiceList, ChoiceList:focus {{
        layer: {LIST_LAYER}; position: absolute; padding: 0;
        border: round $primary; background: $background;
    }}
    """
    BINDINGS: ClassVar[list] = [("escape", "close_list")]

    def __init__(self, row: ChoiceRow) -> None:
        options = [Option(row.option(at)) for at in range(len(row.choices))]
        super().__init__(*options)
        self._row = row

    def on_mount(self) -> None:
        row, screen = self._row, self.screen.size
        longest = max(row.option(at).cell_len for at in range(len(row.choices)))
        width = min(screen.width, longest + 6)
        height = min(len(row.choices) + 2, _LIST_HEIGHT, screen.height)
        y = row.region.bottom
        if y + height > screen.height:
            y = max(0, row.region.y - height)
        x = max(0, min(row.region.x + row.label_width, screen.width - width))
        self.styles.width, self.styles.height = width, height
        self.styles.offset = (x, y)
        self.highlighted = max(0, row.index)
        self.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self._row.choose(event.option_index)
        self.action_close_list()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        event.stop()

    def on_blur(self) -> None:
        self.remove()

    def action_close_list(self) -> None:
        """Close it, and go back to the row."""
        self._row.focus()
