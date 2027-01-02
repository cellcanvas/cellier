"""The controls of a Gaussian splat visual, in a terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._gaussian_splat_controls import (
    GAUSSIAN_SPLAT_TITLE,
    GaussianSplatEditor,
)
from cellier.gui.terminal._choices import ChoiceRow, ToggleRow
from cellier.gui.terminal._color import ColorRow
from cellier.gui.terminal._row import (
    ButtonRow,
    ErrorLine,
    GrowingColumn,
    NumberRow,
    column,
    discard,
    format_number,
    heading,
    label_width,
    titled,
)
from cellier.gui.terminal._several import NumbersRow
from cellier.gui.terminal._slider import RangeRow, SliderRow

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from uuid import UUID

    from textual.widget import Widget

    from cellier.events import SubscriptionSpec
    from cellier.gui._gaussian_splat_controls import (
        GaussianSplatControlsModel,
        GaussianSplatRow,
    )
    from cellier.gui.terminal._row import Row


class TerminalGaussianSplatControls:
    """Every setting of a Gaussian splat visual that has a control.

    The terminal's twin of ``QtGaussianSplatControls``.  The rows are made
    again when the channels change, and otherwise updated in place.

    Parameters
    ----------
    visual_id : UUID or Sequence[UUID]
        The visual, or the visuals edited together.
    model : GaussianSplatControlsModel
        The rows and their values.
    title : str or None
        The name above the rows.  Defaults to `DEFAULT_TITLE`.
    displayed_dimensions : Mapping[UUID, int] or None
        Scene id to how many dimensions it displays now.  Rows that mean
        nothing there are hidden.  Empty shows every row.
    """

    DEFAULT_TITLE = GAUSSIAN_SPLAT_TITLE

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        model: GaussianSplatControlsModel,
        *,
        title: str | None = None,
        displayed_dimensions: Mapping[UUID, int] | None = None,
    ) -> None:
        self.widget_id = uuid4()
        self._editor = GaussianSplatEditor(
            normalize_visual_ids(visual_id),
            model,
            self.widget_id,
            self.changed.emit,
            self._show,
            displayed_dimensions,
        )
        #: The description of each row, by its id.
        self._rows: dict[str, GaussianSplatRow] = {}
        self._inputs: dict[str, Row] = {}
        # One item, which holds all rows, and is replaced to make them again.
        self._body = GrowingColumn(lambda _at: self._make())
        self._error = ErrorLine()
        self._widget = titled(
            self.DEFAULT_TITLE if title is None else title, self._body, self._error
        )
        self._show("")

    # -- public interface --------------------------------------------------------

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._widget

    @property
    def editor(self) -> GaussianSplatEditor:
        """The toolkit-neutral half (for tests and scripting)."""
        return self._editor

    @property
    def error(self) -> str:
        """The reason the last edit was refused, or ""."""
        return self._error.text

    def input(self, row: str) -> Row:
        """The control of one row (for tests and scripting)."""
        return self._inputs[row]

    def row_shown(self, row: str) -> bool:
        """Whether a row is shown."""
        return row in self._inputs and self._inputs[row].display

    @property
    def visual_ids(self) -> tuple[UUID, ...]:
        """The visual ids this widget drives, always as a tuple."""
        return self._editor.visual_ids

    def close(self) -> None:
        """Leave the bus, and the app."""
        self.closed.emit()
        discard(self._widget)

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """Every event that changes what the control shows."""
        return self._editor.subscription_specs()

    # -- model -> widget ---------------------------------------------------------

    def _show(self, error: str) -> None:
        rows = self._editor.rows
        before = [_shape(row) for row in self._rows.values()]
        # First, for the rows format their numbers by it.
        self._rows = {row.id: row for row in rows}
        if [_shape(row) for row in rows] != before:
            self._body.set_count(0)
            self._body.set_count(1)
        values, hidden = self._editor.values, set(self._editor.hidden)
        for row in rows:
            control = self._inputs[row.id]
            if row.kind == "range":
                control.set_range(row.low, row.high)
                control.step = (row.high - row.low) / 100 or 1.0
            if row.kind != "button":
                value = values[row.id]
                one = isinstance(control, NumberRow)
                control.show(value[0] if one else value)
            control.display = row.id not in hidden
        self._error.show(error)

    def _make(self) -> Widget:
        """The rows, with the name of each section above it."""
        rows = self._rows.values()
        width = label_width(*(r.label for r in rows if r.kind != "button"))
        parts: list[Widget] = []
        self._inputs = {}
        section = ""
        for row in rows:
            if row.section != section:
                section = row.section
                if section:
                    parts.append(heading(f" {section}"))
            control = self._control(row, width)
            control.tooltip = row.tooltip or None
            self._inputs[row.id] = control
            parts.append(control)
        return column(*parts)

    def _control(self, row: GaussianSplatRow, width: int) -> Row:
        name, edit = row.id, self._editor.edit
        if row.kind == "button":
            return ButtonRow(row.label, lambda: edit(name))
        value = self._editor.values[name]

        def send(value: Any) -> None:
            edit(name, value)

        def send_list(value: Sequence[float]) -> None:
            edit(name, [float(v) for v in value])

        if row.kind == "bool":
            return ToggleRow(row.label, value, send, width=width)
        if row.kind == "choice":
            return ChoiceRow(row.label, value, row.choices, send, width=width)
        if row.kind == "color":
            return ColorRow(row.label, value, send, width=width)
        if row.kind == "slider":
            return SliderRow(
                row.label,
                value,
                row.low,
                row.high,
                send,
                text=self._text(name),
                width=width,
            )
        if row.kind == "range":
            return RangeRow(
                row.label,
                value,
                row.low,
                row.high,
                send_list,
                text=self._text(name),
                width=width,
            )
        bounds = {"low": row.low, "high": row.high}
        step = 10.0 ** (1 - row.decimals)
        if len(row.labels) == 1:
            return NumberRow(
                row.label,
                value[0],
                lambda value, _stepped: send_list([value]),
                step=step,
                text=self._text(name),
                width=width,
                **bounds,
            )
        label = " ".join((row.label, *row.labels))
        return NumbersRow(
            label,
            value,
            send_list,
            step=step,
            decimals=row.decimals,
            width=max(width, len(label) + 2),
            **bounds,
        )

    def _text(self, name: str) -> Callable[[float], str]:
        # Asked each time: the decimals of a contrast follow its bounds.
        return lambda value: format_number(value, self._rows[name].decimals)


def _shape(row: GaussianSplatRow) -> GaussianSplatRow:
    """A row without what changes in place."""
    if row.kind == "range":
        return row._replace(low=0.0, high=0.0, decimals=0)
    return row
