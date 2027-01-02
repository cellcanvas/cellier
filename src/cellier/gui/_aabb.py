"""The bounding-box control of a visual, decided once for every toolkit.

Nothing here imports a toolkit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cellier._weak_callback import weak_callback
from cellier.events import AABBChangedEvent, AABBUpdateEvent
from cellier.gui._appearance_fields import group_specs

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from uuid import UUID

    from cellier.events import SubscriptionSpec

#: The ``AABBParams`` fields the control shows, in display order.
AABB_FIELDS: tuple[str, ...] = ("enabled", "line_width", "color")


class AABBEditor:
    """The toolkit-neutral half of a bounding-box control.

    Parameters
    ----------
    visual_ids : Sequence[UUID]
        The visuals edited together.  One update is sent per visual.
    source_id : UUID
        The widget's id, stamped on each edit.
    emit : Callable[[AABBUpdateEvent], None]
        Sends an edit (the widget's ``changed.emit``).
    show : Callable[[str, Any], None]
        Puts a value into the control of a field, without sending it back.
        Held weakly (see `FieldEditor`).
    """

    def __init__(
        self,
        visual_ids: Sequence[UUID],
        source_id: UUID,
        emit: Callable[[AABBUpdateEvent], None],
        show: Callable[[str, Any], None],
    ) -> None:
        self.visual_ids: tuple[UUID, ...] = tuple(visual_ids)
        self._source_id = source_id
        self._emit = emit
        self._show = weak_callback(show)

    def subscription_specs(
        self, handler: Callable[[AABBChangedEvent], None]
    ) -> list[SubscriptionSpec]:
        """One subscription per visual.

        *handler* is the widget's own method that calls `on_changed` (see
        `FieldEditor.subscription_specs`).
        """
        return group_specs(AABBChangedEvent, handler, self.visual_ids)

    def edit(self, field: str, value: Any) -> None:
        """Send *value* for *field*: one update event per visual."""
        for visual_id in self.visual_ids:
            self._emit(
                AABBUpdateEvent(
                    source_id=self._source_id,
                    visual_id=visual_id,
                    field=field,
                    value=value,
                )
            )

    def on_changed(self, event: AABBChangedEvent) -> None:
        """The model changed: show it, unless the change is this widget's own."""
        if event.source_id != self._source_id and event.field_name in AABB_FIELDS:
            self._show(event.field_name, event.new_value)
