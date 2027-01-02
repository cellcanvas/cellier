"""The level-of-detail control for the terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._level_of_detail import (
    COARSEST_LABEL,
    LEVEL_OF_DETAIL_TITLE,
    SETTLED_BIAS_LABEL,
    SETTLED_BIAS_RANGE,
    LevelOfDetailEditor,
)
from cellier.gui.terminal._choices import ToggleRow
from cellier.gui.terminal._row import discard, format_number, titled
from cellier.gui.terminal._slider import SliderRow

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

    from textual.widget import Widget

    from cellier.events import (
        AppearanceChangedEvent,
        DimsChangedEvent,
        SubscriptionSpec,
    )


class TerminalLevelOfDetailControls:
    """Settled bias slider and "coarsest while moving" toggle.

    The terminal's twin of ``QtLevelOfDetailControls``.  Changing the bias
    loads again, so a drag sends it when the mouse lets go.

    Parameters
    ----------
    visual_id : UUID or Sequence[UUID]
        The visual, or the visuals driven together.
    values : Mapping[str, Any] or None
        The current values, from ``level_of_detail_values``.
    n_displayed_dimensions : int
        What the view displays now, 2 or 3.
    scene_ids : Sequence[UUID]
        The scenes followed to keep that number current.
    lod_range : tuple[float, float]
        The bounds of the slider.
    decimals : int
        Decimal places shown.
    title : str or None
        The name above the rows.  Defaults to `DEFAULT_TITLE`.
    """

    DEFAULT_TITLE = LEVEL_OF_DETAIL_TITLE

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        values: Mapping[str, Any] | None = None,
        *,
        n_displayed_dimensions: int = 3,
        scene_ids: Sequence[UUID] = (),
        lod_range: tuple[float, float] = SETTLED_BIAS_RANGE,
        decimals: int = 2,
        title: str | None = None,
    ) -> None:
        self.widget_id = uuid4()
        editor = self._editor = LevelOfDetailEditor(
            normalize_visual_ids(visual_id),
            values,
            n_displayed_dimensions,
            scene_ids,
            self.widget_id,
            self.changed.emit,
            self._show,
            self._show_moving,
        )
        self.bias_row = SliderRow(
            SETTLED_BIAS_LABEL,
            editor.values["settled_lod_bias"],
            *lod_range,
            lambda value: editor.edit("settled_lod_bias", value),
            text=lambda value: format_number(value, decimals),
            live=False,
        )
        self.moving_row = ToggleRow(
            COARSEST_LABEL,
            False,
            lambda value: editor.edit(editor.moving_field, value),
        )
        self._show_moving()
        self._widget = titled(
            self.DEFAULT_TITLE if title is None else title,
            self.bias_row,
            self.moving_row,
        )

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._widget

    @property
    def n_displayed_dimensions(self) -> int:
        """What the view displays, 2 or 3; picks the toggle's field."""
        return self._editor.n_displayed_dimensions

    @n_displayed_dimensions.setter
    def n_displayed_dimensions(self, value: int) -> None:
        self._editor.n_displayed_dimensions = value

    @property
    def moving_field(self) -> str:
        """The appearance field that the toggle edits now."""
        return self._editor.moving_field

    @property
    def visual_ids(self) -> tuple[UUID, ...]:
        """The visual ids this widget drives, always as a tuple."""
        return self._editor.visual_ids

    def close(self) -> None:
        """Leave the bus, and the app."""
        self.closed.emit()
        discard(self._widget)

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """One appearance subscription per visual, one dims one per scene."""
        return self._editor.subscription_specs(
            self._on_appearance_changed, self._on_dims_changed
        )

    def _on_appearance_changed(self, event: AppearanceChangedEvent) -> None:
        self._editor.on_changed(event)

    def _on_dims_changed(self, event: DimsChangedEvent) -> None:
        self._editor.on_dims_changed(event)

    def _show(self, field: str, value: Any) -> None:
        if field == "settled_lod_bias":
            self.bias_row.show(value)
        elif field == self.moving_field:
            self.moving_row.show(value)

    def _show_moving(self) -> None:
        """Show the setting of the view's dimensionality, if it has one."""
        self.moving_row.show(self._editor.values[self.moving_field])
        self.moving_row.display = self._editor.moving_shown
