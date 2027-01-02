"""A titled section that opens and closes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cellier.gui.terminal._row import ButtonRow, column, discard

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.segment import Segment
    from textual.containers import Vertical
    from textual.widget import Widget

    from cellier.gui.terminal._row import RowStyles


class SectionRow(ButtonRow):
    """The title of a section, with whether it is open."""

    expanded = False

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        mark, title = super().control(width, styles)
        text = f"[{'-' if self.expanded else '+'}] {self.label}"[: max(0, width - 1)]
        return [mark, title._replace(text=text)]


class TerminalCollapsibleSection:
    """A column of controls under a title that hides and shows them.

    Like ``QtCollapsibleSection``: local state, nothing on the bus.

    Parameters
    ----------
    title : str
        The text of the title.
    widgets : Sequence[object]
        The controls inside, each a Textual widget or exposing ``widget``.
    expanded : bool
        Whether it starts open.
    """

    def __init__(
        self, title: str, widgets: Sequence[object] = (), *, expanded: bool = False
    ) -> None:
        self._title = SectionRow(title, self._flip)
        self._content = column(*(getattr(item, "widget", item) for item in widgets))
        self._content.styles.padding = (0, 0, 0, 2)
        self._widget = column(self._title, self._content)
        self.set_expanded(expanded)

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._widget

    @property
    def content(self) -> Vertical:
        """The column that holds the controls."""
        return self._content

    @property
    def title(self) -> str:
        """The text of the title."""
        return self._title.label

    @property
    def expanded(self) -> bool:
        """Whether the section is open."""
        return self._title.expanded

    def set_title(self, title: str) -> None:
        """Retitle the section."""
        self._title.show(title)

    def set_expanded(self, expanded: bool) -> None:
        """Open or close the section."""
        self._title.expanded = expanded
        self._title.redraw()
        self._content.display = expanded

    def close(self) -> None:
        """Take the section out of the app."""
        discard(self._widget)

    def _flip(self) -> None:
        self.set_expanded(not self.expanded)
