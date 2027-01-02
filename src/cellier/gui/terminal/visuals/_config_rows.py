"""The rows of a config: one per field, as the shared modules describe them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cellier.gui.terminal._choices import ChoiceRow, ToggleRow
from cellier.gui.terminal._row import (
    ErrorLine,
    NumberRow,
    format_number,
    label_width,
    titled,
)
from cellier.gui.terminal._slider import SliderRow

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from cellier.gui._loading import LoadingConfigField
    from cellier.gui.terminal._row import Row


class ConfigRows:
    """A group of rows that edit one config, and why an edit was refused.

    Parameters
    ----------
    title : str
        The name above the rows.
    fields : Sequence[LoadingConfigField]
        What to show, in this order.
    edit : Callable[[str, Any], None]
        Gets a field and its new value.
    """

    def __init__(
        self,
        title: str,
        fields: Sequence[LoadingConfigField],
        edit: Callable[[str, Any], None],
    ) -> None:
        width = label_width(*(field.label for field in fields))
        #: Field name -> its row.
        self.rows = {field.name: _row(field, edit, width) for field in fields}
        self.error = ErrorLine()
        self.widget = titled(title, *self.rows.values(), self.error)

    def show(self, values: dict[str, Any], error: str) -> None:
        """Show the values that have a row, and *error*."""
        for name, row in self.rows.items():
            if name in values:
                row.show(values[name])
        self.error.show(error)


def _row(field: LoadingConfigField, edit: Callable, width: int) -> Row:
    """The row of one field.  Its value comes with the first `ConfigRows.show`."""
    from cellier.gui._loading import COARSEST_LEVEL_TEXT

    name, label = field.name, field.label
    if field.kind == "bool":
        row: Row = ToggleRow(label, False, lambda on: edit(name, on), width=width)
    elif field.kind == "choice":
        row = ChoiceRow(
            label, "", field.choices, lambda value: edit(name, value), width=width
        )
    elif field.kind == "level":
        row = NumberRow(
            label,
            field.minimum,
            lambda value, _stepped: edit(name, round(value)),
            low=field.minimum,
            high=field.maximum,
            # 0 stands for None, the coarsest level.
            text=lambda value: str(round(value)) if value else COARSEST_LEVEL_TEXT,
            width=width,
        )
    else:
        row = SliderRow(
            label,
            field.minimum,
            field.minimum,
            field.maximum,
            lambda value: edit(name, value),
            step=field.step,
            text=lambda value: format_number(value, 2),
            width=width,
        )
    row.tooltip = field.tooltip or None
    return row
