"""The trail window of a graph, in a terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._trail import (
    TRAIL_FIELDS,
    TRAIL_LABELS,
    TRAIL_TITLE,
    TRAIL_TOOLTIPS,
    TrailEditor,
    enabled_label,
)
from cellier.gui.terminal._choices import ToggleRow
from cellier.gui.terminal._row import NumberRow, discard, label_width, titled

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

    from textual.widget import Widget

    from cellier.events import SubscriptionSpec, TrailChangedEvent
    from cellier.gui.terminal._row import Row
    from cellier.visuals._graph_memory import TrailConfig


class TerminalTrailControls:
    """Trail-window controls for one or more data axes of a graph visual.

    The terminal's twin of ``QtTrailControls``, where the rows and the wiring
    are explained.

    Parameters
    ----------
    visual_id : UUID or Sequence[UUID]
        The graph visual, or the visuals driven together.
    axes : Sequence[tuple[int, str]]
        ``(data-axis index, label)`` of each axis to offer, in this order.
    trail : Mapping[int, TrailConfig]
        The visual's windows now.  Read, never held.
    title : str or None
        The name above the rows.  Defaults to `DEFAULT_TITLE`.
    """

    DEFAULT_TITLE = TRAIL_TITLE

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        axes: Sequence[tuple[int, str]],
        trail: Mapping[int, TrailConfig],
        *,
        title: str | None = None,
    ) -> None:
        if not axes:
            raise ValueError("TerminalTrailControls needs at least one axis to offer.")
        self.widget_id = uuid4()
        self._editor = TrailEditor(
            normalize_visual_ids(visual_id),
            [axis for axis, _label in axes],
            trail,
            self.widget_id,
            self.changed.emit,
            self._show_all,
        )
        width = label_width(
            *TRAIL_LABELS.values(), *(enabled_label(label) for _axis, label in axes)
        )
        #: Axis -> field -> its row.
        self.rows: dict[int, dict[str, Row]] = {
            int(axis): self._axis_rows(int(axis), label, width) for axis, label in axes
        }
        self._widget = titled(
            self.DEFAULT_TITLE if title is None else title,
            *(row for rows in self.rows.values() for row in rows.values()),
        )
        self._show_all()

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._widget

    @property
    def offered_axes(self) -> tuple[int, ...]:
        """The data axes this widget offers, in display order."""
        return self._editor.axes

    def is_enabled(self, axis: int) -> bool:
        """Whether *axis* currently has a window."""
        return self._editor.is_enabled(axis)

    def window(self, axis: int) -> TrailConfig:
        """The window *axis* has, or last had before it was switched off."""
        return self._editor.window(axis)

    @property
    def visual_ids(self) -> tuple[UUID, ...]:
        """The visual ids this widget drives, always as a tuple."""
        return self._editor.visual_ids

    def close(self) -> None:
        """Leave the bus, and the app."""
        self.closed.emit()
        discard(self._widget)

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """One ``TrailChangedEvent`` subscription per driven visual."""
        return self._editor.subscription_specs(self._on_trail_changed)

    def _on_trail_changed(self, event: TrailChangedEvent) -> None:
        self._editor.on_changed(event)

    def _axis_rows(self, axis: int, label: str, width: int) -> dict[str, Row]:
        edit = self._editor.edit

        def toggle(field: str, text: str) -> Row:
            return ToggleRow(
                text,
                False,
                lambda on: (edit(axis, **{field: on}), self._show(axis)),
                width=width,
            )

        def extent(field: str) -> Row:
            return NumberRow(
                TRAIL_LABELS[field],
                0.0,
                lambda value, _stepped: edit(axis, **{field: float(value)}),
                low=0.0,
                width=width,
            )

        rows = {
            "enabled": toggle("enabled", enabled_label(label)),
            "before": extent("before"),
            "after": extent("after"),
            "fade": toggle("fade", TRAIL_LABELS["fade"]),
        }
        for field, row in rows.items():
            row.tooltip = TRAIL_TOOLTIPS[field]
        return rows

    def _show_all(self) -> None:
        for axis in self._editor.axes:
            self._show(axis)

    def _show(self, axis: int) -> None:
        values = self._editor.state(axis)
        for field, row in self.rows[axis].items():
            row.show(values[field])
        for field in TRAIL_FIELDS:
            self.rows[axis][field].disabled = not values["enabled"]
