"""Dataset metadata in a terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual.strip import Strip
from textual.widget import Widget
from textual.widgets import Static

from cellier.gui._dataset_info import DatasetInfo, MatrixSection, RowSection
from cellier.gui.terminal._collapsible_section import TerminalCollapsibleSection
from cellier.gui.terminal._row import column, heading

if TYPE_CHECKING:
    from collections.abc import Sequence


def elide(text: str, width: int) -> str:
    """Cut the middle out of *text*: both ends of a path are worth reading."""
    if len(text) <= width:
        return text
    if width < 2:
        return text[:width]
    left = (width - 1) // 2
    return f"{text[:left]}\u2026{text[len(text) - (width - 1 - left) :]}"


class InfoLine(Widget):
    """A label and its value on one line.  The whole value shows on hovering."""

    DEFAULT_CSS = "InfoLine { height: 1; width: 1fr; }"

    def __init__(self, label: str, value: str, width: int) -> None:
        super().__init__()
        self.label, self.value, self._label_width = label, value, width

    def render_line(self, y: int) -> Strip:
        width, base = self.size.width, self.rich_style
        room = max(0, width - self._label_width - 1)
        value = elide(self.value, room)
        label = self.label[: self._label_width].ljust(self._label_width + 1)
        parts = [Segment(label, base + Style(dim=True)), Segment(value, base)]
        return Strip(parts).adjust_cell_length(width, base)

    def on_resize(self) -> None:
        room = self.size.width - self._label_width - 1
        self.tooltip = None if len(self.value) <= room else Text(self.value)


def matrix_text(section: MatrixSection) -> str:
    """A matrix in aligned columns, with its labels."""
    table = [["", *map(str, section.col_labels)]]
    for name, row in zip(section.row_labels, section.matrix, strict=True):
        table.append([str(name), *(f"{value:.4g}" for value in row)])
    widths = [max(len(line[at]) for line in table) for at in range(len(table[0]))]
    return "\n".join(
        " ".join(cell.rjust(width) for cell, width in zip(line, widths, strict=True))
        for line in table
    )


class TerminalDatasetInfo:
    """Read-only display of dataset metadata, closed at first.

    The terminal's twin of ``QtDatasetInfo``.

    Parameters
    ----------
    rows : Sequence[tuple[str, str]]
        ``(label, value)`` pairs, in order.
    title : str or None
        The name on the title line.  Defaults to `DEFAULT_TITLE`.
    """

    DEFAULT_TITLE = "Dataset info"

    def __init__(
        self, rows: Sequence[tuple[str, str]] = (), *, title: str | None = None
    ) -> None:
        sections = [RowSection(None, list(rows))] if rows else []
        self._fill(DatasetInfo(sections=sections), title)

    @classmethod
    def from_info(
        cls, info: DatasetInfo, *, title: str | None = None
    ) -> TerminalDatasetInfo:
        """Build it from a store's ``dataset_info()``."""
        made = cls.__new__(cls)
        made._fill(info, title)
        return made

    def _fill(self, info: DatasetInfo, title: str | None) -> None:
        self._section_labels: list[str] = []
        parts = []
        for section in info.sections:
            if isinstance(section, MatrixSection):
                self._section_labels.append(section.label)
                text = Static(matrix_text(section), markup=False)
                parts.append(column(heading(section.label), text))
                continue
            rows = [(str(label), str(value)) for label, value in section.rows]
            width = min(14, max((len(label) for label, _ in rows), default=0))
            lines = column(*(InfoLine(label, value, width) for label, value in rows))
            if section.label is None:
                self._section_labels.append(rows[0][0] if rows else "")
                parts.append(lines)
            else:
                self._section_labels.append(section.label)
                expanded = not section.collapsed
                nested = TerminalCollapsibleSection(
                    section.label, [lines], expanded=expanded
                )
                parts.append(nested.widget)
        title = self.DEFAULT_TITLE if title is None else title
        self._section = TerminalCollapsibleSection(title, parts)
        self._section.widget.styles.margin = (1, 0, 0, 0)

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._section.widget

    def section_labels(self) -> list[str]:
        """The sections shown, in order; one without a label by its first row."""
        return list(self._section_labels)

    def close(self) -> None:
        """Take it out of the app."""
        self._section.close()
