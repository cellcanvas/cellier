"""The trail-window control of a graph, decided once for every toolkit.

``QtTrailControls`` and ``AnywidgetTrailControls`` draw the same controls per
axis from the vocabulary here, so their labels and tooltips cannot drift
apart.  `TrailEditor` holds each axis's window and carries edits to the bus and
model changes back.

Nothing here imports a toolkit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cellier._weak_callback import weak_callback
from cellier.events import TrailChangedEvent, TrailUpdateEvent
from cellier.gui._appearance_fields import group_specs
from cellier.visuals._graph_memory import TrailConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from uuid import UUID

    from cellier.events import SubscriptionSpec

TRAIL_TITLE = "Trail"
"""What a trail control calls itself."""

TRAIL_FIELDS = ("before", "after", "fade")
"""The ``TrailConfig`` fields a trail control shows, in display order.

The rest (``fade_before``, ``fade_after``, ``min_alpha``) are not shown and
ride along unchanged through every edit.
"""

TRAIL_LABELS = {"before": "Before", "after": "After", "fade": "Fade"}
"""The label beside each shown field."""

TRAIL_TOOLTIPS = {
    "enabled": (
        "Whether the graph shows a window of this axis around the slice "
        "position rather than the slice alone.  Changing it refetches the graph."
    ),
    "before": "How far the window reaches below the slice position, in world units.",
    "after": "How far the window reaches above the slice position, in world units.",
    "fade": "Fade nodes and edges with their distance from the slice position.",
}
"""Why each control exists, shown on hover."""


def enabled_label(axis_label: str) -> str:
    """The on/off checkbox's text for the axis called *axis_label*."""
    return f"Show on {axis_label}"


def edited_window(previous: TrailConfig | None, field: str, value: Any) -> TrailConfig:
    """Return *previous* with *field* set to *value*, as a new object.

    Never mutates *previous*: the result travels in a ``TrailUpdateEvent`` and
    the controller may adopt it.  With no previous window the defaults are
    the starting point.
    """
    base = previous if previous is not None else TrailConfig()
    return base.model_copy(update={field: value})


def window_state(window: TrailConfig, enabled: bool) -> dict[str, Any]:
    """What the controls of one axis show: ``enabled`` and `TRAIL_FIELDS`."""
    return {
        "enabled": bool(enabled),
        **{field: getattr(window, field) for field in TRAIL_FIELDS},
    }


class TrailEditor:
    """The toolkit-neutral half of a trail-window control.

    Keeps the window each axis last had while the axis is switched off, so
    switching it back on restores it.

    Parameters
    ----------
    visual_ids : Sequence[UUID]
        The graph visuals edited together.  One update is sent per visual.
    axes : Iterable[int]
        The data axes the control offers, in display order.
    trail : Mapping[int, TrailConfig]
        The visuals' current windows.  Read, never held.
    source_id : UUID
        The widget's id, stamped on each edit.
    emit : Callable[[TrailUpdateEvent], None]
        Sends an edit (the widget's ``changed.emit``).
    show : Callable[[], None]
        Draws every axis again, from `state`, without sending anything.  Held
        weakly (see `FieldEditor`).
    """

    def __init__(
        self,
        visual_ids: Sequence[UUID],
        axes: Iterable[int],
        trail: Mapping[int, TrailConfig],
        source_id: UUID,
        emit: Callable[[TrailUpdateEvent], None],
        show: Callable[[], None],
    ) -> None:
        self.visual_ids: tuple[UUID, ...] = tuple(visual_ids)
        self.axes: tuple[int, ...] = tuple(int(axis) for axis in axes)
        self._windows = {
            axis: (trail.get(axis) or TrailConfig()).model_copy() for axis in self.axes
        }
        self._enabled = {axis: trail.get(axis) is not None for axis in self.axes}
        self._source_id = source_id
        self._emit = emit
        self._show = weak_callback(show)

    def is_enabled(self, axis: int) -> bool:
        """Whether *axis* currently has a window."""
        return self._enabled[axis]

    def window(self, axis: int) -> TrailConfig:
        """The window *axis* has, or last had before it was switched off."""
        return self._windows[axis].model_copy()

    def state(self, axis: int) -> dict[str, Any]:
        """What the controls of *axis* show (see `window_state`)."""
        return window_state(self._windows[axis], self._enabled[axis])

    def subscription_specs(
        self, handler: Callable[[TrailChangedEvent], None]
    ) -> list[SubscriptionSpec]:
        """One subscription per visual.

        *handler* is the widget's own method that calls `on_changed` (see
        `FieldEditor.subscription_specs`).
        """
        return group_specs(TrailChangedEvent, handler, self.visual_ids)

    def edit(self, axis: int, **changes: Any) -> None:
        """Change some of an axis's controls, and send its window.

        Nothing is sent for an axis that was off and stays off: its window is
        kept for when it is switched on.

        Parameters
        ----------
        axis : int
            The data axis.
        **changes
            ``enabled``, or any of `TRAIL_FIELDS`.
        """
        was_enabled = self._enabled[axis]
        enabled = bool(changes.pop("enabled", was_enabled))
        self._enabled[axis] = enabled
        for field, value in changes.items():
            self._windows[axis] = edited_window(self._windows[axis], field, value)
        if not enabled and not was_enabled:
            return
        for visual_id in self.visual_ids:
            # A copy per visual: the controller wires handlers to the config
            # object it adopts, so visuals must never share one.
            self._emit(
                TrailUpdateEvent(
                    source_id=self._source_id,
                    visual_id=visual_id,
                    axis=axis,
                    config=self.window(axis) if enabled else None,
                )
            )

    def on_changed(self, event: TrailChangedEvent) -> None:
        """The model changed: show it, unless the change is this widget's own."""
        if event.source_id == self._source_id:
            return
        for axis in self.axes:
            window = event.trail.get(axis)
            if window is not None:
                self._windows[axis] = window.model_copy()
            self._enabled[axis] = window is not None
        self._show()
