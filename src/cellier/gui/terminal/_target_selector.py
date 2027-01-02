"""The visual selector a controls dock shows when it can drive several visuals."""

from __future__ import annotations

from typing import TYPE_CHECKING

from psygnal import Signal

from cellier.gui.terminal._choices import ChoiceRow
from cellier.gui.terminal._row import discard

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.widget import Widget


class TerminalTargetSelector:
    """A choice of the configured visual that a dock drives.

    Like ``QtTargetSelector``: local state, nothing on the bus.

    Parameters
    ----------
    labels : Sequence[str]
        The entries, in order.
    index : int
        The entry to show selected.
    title : str
        The row's label.
    """

    selected = Signal(int)

    def __init__(
        self, labels: Sequence[str], index: int = 0, *, title: str = "Visual"
    ) -> None:
        self._row = ChoiceRow(title, "", (), self._on_change)
        self.set_choices(labels, index)

    @property
    def widget(self) -> Widget:
        """The row to put into a layout."""
        return self._row

    @property
    def control(self) -> ChoiceRow:
        """The row."""
        return self._row

    @property
    def labels(self) -> tuple[str, ...]:
        """The entries offered, in order."""
        return self._row.choices

    @property
    def index(self) -> int:
        """The selected entry, or ``-1`` when there are none."""
        return self._row.index

    def set_choices(self, labels: Sequence[str], index: int) -> None:
        """Replace the entries and the selection without emitting ``selected``."""
        self._row.set_choices(labels, index)

    def select(self, index: int) -> None:
        """Select entry *index* as a user would, emitting ``selected``."""
        self._row.choose(index)

    def close(self) -> None:
        """Take the row out of the app."""
        discard(self._row)

    def _on_change(self, _label: str) -> None:
        self.selected.emit(self._row.index)
