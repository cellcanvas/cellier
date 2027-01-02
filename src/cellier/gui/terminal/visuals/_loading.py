"""The loading indicator for the terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

from psygnal import Signal
from rich.segment import Segment
from textual.strip import Strip
from textual.widget import Widget
from textual.widgets import Static

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._loading import LOADING_TITLE, IndicatorState, LoadingIndicatorModel
from cellier.gui.terminal._row import RowStyles, discard, titled

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

    from cellier.events import LoadingProgress, SubscriptionSpec


class ProgressLine(Widget):
    """A bar of one line."""

    DEFAULT_CSS = "ProgressLine { height: 1; width: 1fr; }"

    def __init__(self) -> None:
        super().__init__()
        #: The part that is done, 0 to 1.
        self.fraction = 0.0

    def show(self, fraction: float) -> None:
        """Show *fraction*."""
        self.fraction = fraction
        if self.is_attached:
            self.refresh()

    def render_line(self, y: int) -> Strip:
        width, styles = self.size.width, RowStyles(self)
        done = round(self.fraction * width)
        parts = [
            Segment("\u2501" * done, styles.bright),
            Segment("\u2500" * (width - done), styles.dim),
        ]
        return Strip(parts, width)


class TerminalLoadingIndicator:
    """How far a visual's data has loaded: a bar, and a line that says it.

    The terminal's twin of ``QtLoadingIndicator``.  It sends nothing.

    Parameters
    ----------
    visual_id : UUID or Sequence[UUID]
        The visual, or a group of them, shown summed.
    initial : Mapping[UUID, LoadingProgress | None] or None
        Their progress now.
    levels : bool
        The visuals are meshes: the line names levels, not chunk counts.
    title : str or None
        The name above it.  Defaults to `DEFAULT_TITLE`.
    """

    DEFAULT_TITLE = LOADING_TITLE

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        *,
        initial: Mapping[UUID, LoadingProgress | None] | None = None,
        levels: bool = False,
        title: str | None = None,
    ) -> None:
        self.widget_id = uuid4()
        self._bar, self._line = ProgressLine(), Static("", markup=False)
        self._text = ""
        self._widget = titled(
            self.DEFAULT_TITLE if title is None else title, self._bar, self._line
        )
        self._model = LoadingIndicatorModel(
            normalize_visual_ids(visual_id), initial or {}, self._show, levels
        )
        self._show(self._model.state)

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._widget

    @property
    def state(self) -> IndicatorState:
        """What the indicator shows now."""
        return self._model.state

    @property
    def text(self) -> str:
        """The status line as drawn."""
        return self._text

    @property
    def visual_ids(self) -> tuple[UUID, ...]:
        """The visual ids this widget follows, always as a tuple."""
        return self._model.visual_ids

    def close(self) -> None:
        """Leave the bus, and the app."""
        self.closed.emit()
        discard(self._widget)

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """One ``ResliceProgressEvent`` subscription per visual."""
        return self._model.subscription_specs()

    def _show(self, state: IndicatorState) -> None:
        self._bar.show(state.value / state.maximum)
        if state.text != self._text:
            self._text = state.text
            self._line.update(state.text)
