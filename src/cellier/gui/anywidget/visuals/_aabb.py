"""AABB (axis-aligned bounding box) control wired to the event bus (anywidget)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import traitlets
from psygnal import Signal

from cellier.gui._aabb import AABB_FIELDS, AABBEditor
from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui.anywidget._loop import CellierAnyWidget
from cellier.gui.anywidget._teardown import close_aux_widgets

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    from cellier.events import AABBChangedEvent, SubscriptionSpec

_STATIC = Path(__file__).parent / "static"


class AnywidgetAABBWidget(CellierAnyWidget):
    """Bidirectional AABB parameter controls wired to the event bus.

    Mirrors ``QtAABBWidget``: an *enabled* checkbox, a *line_width* number
    input, and a *color* swatch, sharing one UUID so a single subscription
    covers all three fields.

    Wire to the controller after construction:

        aabb = AnywidgetAABBWidget(visual_id, initial_enabled=True, ...)
        controller.connect_widget(aabb, subscription_specs=aabb.subscription_specs())

    Parameters
    ----------
    visual_id :
        UUID of the visual whose ``aabb`` params this widget controls. A
        sequence drives every listed visual in lock-step -- the
        ``OrthoViewer``'s four panel siblings.
    initial_enabled :
        Starting value for the *enabled* checkbox. Default ``False``.
    initial_line_width :
        Starting value for the *line_width* input. Default ``2.0``.
    initial_color :
        Starting CSS color string for the color swatch. Default ``"#ffffff"``.
    """

    _esm = _STATIC / "aabb.js"
    _css = _STATIC / "aabb.css"

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    DEFAULT_TITLE = "Bounding box"
    """Name shown when no ``title=`` is given.

    The same title the built-in viewers pass when they build this widget.
    """

    title = traitlets.Unicode(DEFAULT_TITLE).tag(sync=True)
    """What this control calls itself, drawn by its own front end.

    A control names itself rather than being named by whatever lays it out,
    which is what lets the dock stack controls and stop.
    """

    enabled = traitlets.Bool(False).tag(sync=True)
    line_width = traitlets.Float(2.0).tag(sync=True)
    color = traitlets.Unicode("#ffffff").tag(sync=True)

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        *,
        initial_enabled: bool = False,
        initial_line_width: float = 2.0,
        initial_color: str = "#ffffff",
        **kwargs,
    ) -> None:
        super().__init__(
            enabled=bool(initial_enabled),
            line_width=float(initial_line_width),
            color=str(initial_color),
            **kwargs,
        )
        self.widget_id = uuid4()
        self._editor = AABBEditor(
            normalize_visual_ids(visual_id),
            self.widget_id,
            self.changed.emit,
            self._set_field,
        )
        self._applying = False
        self.observe(self._on_trait_change, names=list(AABB_FIELDS))

    # ── Public interface ─────────────────────────────────────────────────────

    @property
    def widget(self) -> AnywidgetAABBWidget:
        """An ``AnyWidget`` is itself the embeddable element."""
        return self

    @property
    def visual_ids(self) -> tuple[UUID, ...]:
        """The visual ids this widget drives, always as a tuple."""
        return self._editor.visual_ids

    def close(self) -> None:
        """Unsubscribe from the bus and release the widget.

        ``closed`` tells the controller to drop this widget's subscriptions;
        the rest actually releases the widget.  Both are needed:
        ``ipywidgets`` holds every widget, and every widget's ``layout``, in a
        process-global table that only ``close()`` clears.
        """
        self.closed.emit()
        close_aux_widgets(self)
        super().close()

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """Return the inbound subscription this widget requires."""
        return self._editor.subscription_specs(self._on_aabb_changed)

    # ── model -> widget ──────────────────────────────────────────────────────

    def _on_aabb_changed(self, event: AABBChangedEvent) -> None:
        self._editor.on_changed(event)

    def _set_field(self, name: str, value) -> None:
        self._applying = True
        try:
            setattr(self, name, value)
        finally:
            self._applying = False

    # ── widget -> model ──────────────────────────────────────────────────────

    def _on_trait_change(self, change) -> None:
        if self._applying:
            return
        self._editor.edit(change["name"], change["new"])
