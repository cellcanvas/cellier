"""Shared base of the single-field controls in a terminal.

The layers are those of ``cellier.gui.qt.visuals._base``: `TerminalAppearanceField`
talks to the event bus, one class per type of control builds a row, and a few
lines per field bind a name, a label and the defaults.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar
from uuid import uuid4

from psygnal import Signal

from cellier.gui._appearance_fields import (
    FieldEditor,
    appearance_field_spec,
    normalize_visual_ids,
)
from cellier.gui.terminal._choices import ChoiceRow, ToggleRow
from cellier.gui.terminal._color import RgbaRows
from cellier.gui.terminal._row import (
    ButtonRow,
    NumberRow,
    column,
    discard,
    format_number,
)
from cellier.gui.terminal._slider import SliderRow

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from uuid import UUID

    from textual.widget import Widget

    from cellier.events import SubscriptionSpec
    from cellier.gui.terminal._row import Row


class TerminalAppearanceField:
    """Bidirectional control for **one** appearance field on one or more visuals.

    Subclasses bind ``_field`` and ``_label`` and build a row.

    Wire to the controller after construction:

        toggle = TerminalVisibleToggle(visual_id, initial_value=True)
        controller.connect_widget(
            toggle, subscription_specs=toggle.subscription_specs()
        )

    Parameters
    ----------
    visual_id :
        UUID of the visual whose field this widget controls, or a sequence of
        UUIDs to drive as one group.
    initial_value :
        Starting value -- typically read off the visual's appearance model.
        ``None`` starts the control at ``_default_value``.
    """

    _field: ClassVar[str]
    _label: ClassVar[str]
    _default_value: ClassVar[Any] = None
    #: Builds the spec from the field and the label.  An overlay control says
    #: ``OverlayFieldSpec`` here, and is otherwise an appearance control.
    _make_spec: ClassVar[Callable[[str, str], Any]] = staticmethod(
        appearance_field_spec
    )

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self, visual_id: UUID | Sequence[UUID], *, initial_value: Any = None
    ) -> None:
        self.widget_id = uuid4()
        self._editor = FieldEditor(
            self._make_spec(self._field, self._label),
            normalize_visual_ids(visual_id),
            self.widget_id,
            self.changed.emit,
            self._apply,
        )
        value = self._default_value if initial_value is None else initial_value
        self._row = self._build(value)
        self._widget = self._wrap(self._row)

    # -- public interface --------------------------------------------------------

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout, name included."""
        return self._widget

    @property
    def control(self) -> Row:
        """The row that shows the value."""
        return self._row

    @property
    def visual_ids(self) -> tuple[UUID, ...]:
        """The visual ids this widget drives, always as a tuple."""
        return self._editor.target_ids

    @property
    def field(self) -> str:
        """The appearance field name this widget writes."""
        return self._editor.spec.name

    @property
    def value(self) -> Any:
        """The control's current value.

        Assigning to it is an edit: the control moves and the change reaches
        the bus, as in the other toolkits.
        """
        return self._read()

    @value.setter
    def value(self, new_value: Any) -> None:
        self._apply(new_value)
        self._editor.edit(self._read())

    def close(self) -> None:
        """Leave the bus, and the app."""
        self.closed.emit()
        discard(self._widget)

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """Return one inbound subscription per visual id."""
        return self._editor.subscription_specs(self._on_inbound_event)

    def _on_inbound_event(self, event: Any) -> None:
        self._editor.on_changed(event)

    # -- for the types of control ------------------------------------------------

    def _build(self, initial_value: Any) -> Row:
        """Make the row.  It sends its edits to ``self._editor.edit``."""
        raise NotImplementedError

    def _wrap(self, row: Row) -> Widget:
        """What to put into the layout for *row*."""
        return row

    def _read(self) -> Any:
        """The value shown."""
        return self._row.value

    def _apply(self, value: Any) -> None:
        """Show *value* and send nothing."""
        self._row.show(value)


class TerminalToggle(TerminalAppearanceField):
    """A boolean field: on or off."""

    _default_value: ClassVar[Any] = False

    def _build(self, initial_value: Any) -> Row:
        return ToggleRow(self._label, initial_value, self._editor.edit)


class TerminalBoundedSlider(TerminalAppearanceField):
    """A float field that the **model** bounds: a slider over those bounds.

    Parameters
    ----------
    visual_id, initial_value :
        See `TerminalAppearanceField`.
    decimals : int or None
        Decimal places shown.  Defaults to 2.
    """

    _default_value: ClassVar[Any] = 1.0
    _default_range: ClassVar[tuple[float, float]] = (0.0, 1.0)
    _default_decimals: ClassVar[int] = 2

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        *,
        initial_value: Any = None,
        decimals: int | None = None,
    ) -> None:
        self._decimals = self._default_decimals if decimals is None else decimals
        super().__init__(visual_id, initial_value=initial_value)

    def _build(self, initial_value: Any) -> Row:
        decimals = self._decimals
        return SliderRow(
            self._label,
            float(initial_value),
            *self._default_range,
            self._editor.edit,
            text=lambda value: format_number(value, decimals),
        )

    def _apply(self, value: Any) -> None:
        self._row.show(float(value))


class TerminalColorPicker(TerminalAppearanceField):
    """An RGBA field: a color, and its alpha in a row of its own."""

    _default_value: ClassVar[Any] = (1.0, 1.0, 1.0, 1.0)

    def _build(self, initial_value: Any) -> Row:
        self._rgba = RgbaRows(self._label, initial_value, self._editor.edit)
        return self._rgba.color

    def _wrap(self, row: Row) -> Widget:
        return column(row, self._rgba.alpha)

    @property
    def alpha(self) -> Row:
        """The row that shows the alpha."""
        return self._rgba.alpha

    def _read(self) -> tuple[float, ...]:
        return self._rgba.value

    def _apply(self, value: Any) -> None:
        self._rgba.show(value)


class TerminalFloatSpin(TerminalAppearanceField):
    """A float field without bounds of its own: a number to type or to step.

    Parameters
    ----------
    visual_id, initial_value :
        See `TerminalAppearanceField`.
    value_range : tuple[float, float] or None
        What can be chosen.  Each field has a default that suits screen
        pixels.
    step : float or None
        What an arrow key adds.
    decimals : int or None
        Decimal places shown.
    """

    _default_value: ClassVar[Any] = 1.0
    _default_range: ClassVar[tuple[float, float]] = (0.0, 100.0)
    _default_step: ClassVar[float] = 0.1
    _default_decimals: ClassVar[int] = 2

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        *,
        initial_value: Any = None,
        value_range: tuple[float, float] | None = None,
        step: float | None = None,
        decimals: int | None = None,
    ) -> None:
        self._range = self._default_range if value_range is None else value_range
        self._step = self._default_step if step is None else step
        self._decimals = self._default_decimals if decimals is None else decimals
        super().__init__(visual_id, initial_value=initial_value)

    def _build(self, initial_value: Any) -> Row:
        edit, decimals = self._editor.edit, self._decimals
        low, high = self._range
        return NumberRow(
            self._label,
            float(initial_value),
            lambda value, _stepped: edit(value),
            low=low,
            high=high,
            step=self._step,
            text=lambda value: format_number(value, decimals),
        )

    def _apply(self, value: Any) -> None:
        self._row.show(float(value))


class TerminalIntSpin(TerminalAppearanceField):
    """An integer field, with a button for a random value where *_shuffle* says so.

    Parameters
    ----------
    visual_id, initial_value :
        See `TerminalAppearanceField`.
    value_range : tuple[int, int] or None
        What can be chosen.
    step : int or None
        What an arrow key adds.
    """

    _default_value: ClassVar[Any] = 0
    _default_range: ClassVar[tuple[int, int]] = (0, 2**31 - 1)
    _default_step: ClassVar[int] = 1
    _shuffle: ClassVar[bool] = False

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        *,
        initial_value: Any = None,
        value_range: tuple[int, int] | None = None,
        step: int | None = None,
    ) -> None:
        self._range = self._default_range if value_range is None else value_range
        self._step = self._default_step if step is None else step
        super().__init__(visual_id, initial_value=initial_value)

    def _build(self, initial_value: Any) -> Row:
        edit = self._editor.edit
        low, high = self._range
        return NumberRow(
            self._label,
            int(initial_value),
            lambda value, _stepped: edit(round(value)),
            low=low,
            high=high,
            step=self._step,
            text=lambda value: str(round(value)),
        )

    def _wrap(self, row: Row) -> Widget:
        if not self._shuffle:
            return row
        return column(row, ButtonRow("Shuffle", self._on_shuffle))

    def _on_shuffle(self) -> None:
        import random

        self.value = random.randint(*self._range)

    def _read(self) -> int:
        return round(self._row.value)

    def _apply(self, value: Any) -> None:
        self._row.show(int(value))


class TerminalChoice(TerminalAppearanceField):
    """A ``Literal`` field: one of a list.

    Each subclass writes its options out in ``_default_choices``; a test
    checks every list against its model's ``Literal``.

    Parameters
    ----------
    visual_id, initial_value :
        See `TerminalAppearanceField`.
    choices : Sequence[str] or None
        Replaces the list for one widget.
    """

    _default_value: ClassVar[Any] = ""
    _default_choices: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        *,
        initial_value: Any = None,
        choices: Sequence[str] | None = None,
    ) -> None:
        self._choices = tuple(self._default_choices if choices is None else choices)
        super().__init__(visual_id, initial_value=initial_value)

    @property
    def choices(self) -> tuple[str, ...]:
        """The options offered, in model order."""
        return self._choices

    def _build(self, initial_value: Any) -> Row:
        return ChoiceRow(self._label, initial_value, self._choices, self._editor.edit)

    def _apply(self, value: Any) -> None:
        if str(value) in self._choices:  # else one that it does not offer
            self._row.show(value)
