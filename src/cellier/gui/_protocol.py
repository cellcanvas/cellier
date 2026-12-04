"""Backend-agnostic structural contract for cellier GUI elements.

The controller talks to widgets through one structural contract.  It imposes no
base class and says nothing about granularity: a widget may carry one field or
many.  ``CellierController.connect_widget`` wires its single ``changed`` /
``closed`` pair and its ``subscription_specs()`` regardless, which is what lets
the Qt widgets stay fine-grained (one per control) while an anywidget panel
carries a whole section.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from uuid import UUID

    from psygnal import SignalInstance

    from cellier.events import SubscriptionSpec


@runtime_checkable
class WidgetView(Protocol):
    """What a widget provides so `CellierController.connect_widget` can wire it.

    A structural protocol: any object with these members qualifies, with no
    base class to inherit, so a widget never imports or holds the
    controller.  Every built-in Qt and anywidget control satisfies it.

    Attributes
    ----------
    widget_id : UUID
        Identifies the widget.  The widget puts it as ``source_id`` on every
        ``*UpdateEvent`` it emits, so the changed events that come back carry
        it too and the widget can skip its own edits.  It is also the
        ``owner_id`` of the widget's subscriptions, which
        ``unsubscribe_owner`` removes when the widget closes.
    changed : SignalInstance
        A psygnal signal with one argument.  The widget emits an
        ``*UpdateEvent`` on it when the user changes a value;
        ``connect_widget`` connects it to ``incoming_events.emit``.
    closed : SignalInstance
        A psygnal signal with no argument, emitted when the widget closes.
        ``connect_widget`` connects it to ``unsubscribe_owner(widget_id)``.
    """

    widget_id: UUID
    changed: SignalInstance
    closed: SignalInstance

    @property
    def widget(self) -> object:
        """The toolkit element to embed (a ``QWidget`` or an anywidget)."""
        ...

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """Return the changed events this widget wants to receive.

        The caller passes the list to ``connect_widget``.  An empty list
        suits a widget that only sends requests.
        """
        ...

    def close(self) -> None:
        """Close the widget and emit ``closed``, which removes its subscriptions."""
        ...
