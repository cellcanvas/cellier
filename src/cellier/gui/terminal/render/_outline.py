"""The screen-space outline settings, in a terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from cellier.gui._appearance_fields import as_rgba, hex_to_rgba, rgba_to_hex
from cellier.gui._render_controls import (
    next_palette_color,
    render_config_path,
    with_api_path,
)
from cellier.gui.terminal._color import ColorRow, RgbaRows
from cellier.gui.terminal._row import GrowingColumn
from cellier.gui.terminal._several import ButtonsRow
from cellier.gui.terminal.render._panels import READOUT_S, TerminalRenderConfigPanel
from cellier.render._config import MAX_OUTLINE_SLOT

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from textual.widget import Widget

    from cellier.gui._render_controls import RenderControl
    from cellier.render._config import OutlineConfig


class PaletteRows(GrowingColumn):
    """The colors a visual can be outlined in: a row for each slot.

    Parameters
    ----------
    entries : Sequence[Any]
        The first colors, as RGBA.
    on_change : Callable[[list[tuple[float, ...]]], None]
        Gets all the colors when one changed, or their number did.
    slot_usage : Callable[[], dict[int, int]] or None
        Gives how many visuals use each slot, which is shown beside it.
    width : int
        Columns for the labels.
    """

    def __init__(
        self,
        entries: Sequence[Any],
        on_change: Callable[[list[tuple[float, ...]]], None],
        *,
        slot_usage: Callable[[], dict[int, int]] | None,
        width: int,
    ) -> None:
        super().__init__(self._make_row)
        self._on_change, self._slot_usage = on_change, slot_usage
        self._width = width
        self.entries: list[tuple[float, ...]] = []
        #: Adds a slot, or removes the last one.
        self.buttons = ButtonsRow({"Add": self.add, "Remove last": self.remove_last})
        self.show(entries)

    def _make_row(self, at: int) -> ColorRow:
        return ColorRow(
            "", "#ffffff", lambda color: self._on_color(at, color), width=self._width
        )

    def on_mount(self) -> None:
        # No event of the render settings says that a visual took a slot.
        self.set_interval(READOUT_S, self.read)

    def show(self, entries: Sequence[Any]) -> None:
        """Show *entries*, from the model."""
        self.entries = [as_rgba(entry) for entry in entries]
        self.set_count(len(self.entries))
        for row, entry in zip(self.items, self.entries, strict=True):
            row.show(rgba_to_hex(entry))
        count = len(self.entries)
        self.buttons.show(
            blocked={
                "Add": (
                    f"There are at most {MAX_OUTLINE_SLOT} colors."
                    if count >= MAX_OUTLINE_SLOT
                    else ""
                ),
                "Remove last": "One color has to stay." if count <= 1 else "",
            }
        )
        self.read()

    def read(self) -> None:
        """Read again how many visuals use each slot."""
        usage = {} if self._slot_usage is None else self._slot_usage()
        for at, row in enumerate(self.items):
            used = usage.get(at + 1, 0)
            label = f"Color {at + 1}" + (f" ({used})" if used else "")
            if label != row.label:
                row.label = label
                row.redraw()

    def _take(self, entries: list[tuple[float, ...]]) -> None:
        self._on_change(entries)
        self.show(entries)

    def _on_color(self, at: int, color: str) -> None:
        entries = list(self.entries)
        entries[at] = hex_to_rgba(color, entries[at][3])
        self._take(entries)

    def add(self) -> None:
        """Add a color that differs from the others."""
        self._take([*self.entries, next_palette_color(self.entries)])

    def remove_last(self) -> None:
        """Remove the last color.  Any other would renumber those after it."""
        self._take(self.entries[:-1])


class TerminalOutlineControls(TerminalRenderConfigPanel):
    """Outline settings, with the palette.

    The terminal's twin of ``QtOutlineControls``.

    Parameters
    ----------
    config : OutlineConfig
        The live config, ``controller.render_config.outline``.
    slot_usage : Callable[[], dict[int, int]] or None
        Gives how many visuals use each slot of the palette.  ``None`` shows
        none of it.
    """

    section: ClassVar[str] = "outline"

    def __init__(
        self,
        config: OutlineConfig,
        *,
        slot_usage: Callable[[], dict[int, int]] | None = None,
    ) -> None:
        self._slot_usage = slot_usage
        #: Field -> the rows of its color.
        self.colors: dict[str, RgbaRows] = {}
        super().__init__(config)

    def _spec_parts(self, spec: RenderControl, value: Any) -> list[Widget]:
        field = spec.field
        if spec.kind not in ("color", "palette"):
            return super()._spec_parts(spec, value)

        def send(value: Any) -> None:
            self._emit(field, value)

        if spec.kind == "color":
            rows = RgbaRows(spec.label, value, send, width=self._label_width)
            self.colors[field] = rows
            self._appliers[field] = rows.show
            parts: list[Widget] = [rows.color, rows.alpha]
        else:
            self.palette = PaletteRows(
                value, send, slot_usage=self._slot_usage, width=self._label_width
            )
            self._appliers[field] = self.palette.show
            parts = [self.palette, self.palette.buttons]
        parts[0].tooltip = with_api_path(
            spec.tooltip, render_config_path(self.section, field)
        )
        return parts
