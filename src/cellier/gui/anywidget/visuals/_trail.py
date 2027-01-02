"""Trail-window controls for a graph visual, wired to the event bus (anywidget)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import traitlets
from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._trail import (
    TRAIL_LABELS,
    TRAIL_TITLE,
    TRAIL_TOOLTIPS,
    TrailEditor,
    enabled_label,
    window_state,
)
from cellier.gui.anywidget._loop import CellierAnyWidget
from cellier.gui.anywidget._teardown import close_aux_widgets
from cellier.visuals._graph_memory import TrailConfig

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

    from cellier.events import SubscriptionSpec, TrailChangedEvent

_STATIC = Path(__file__).parent / "static"


class AnywidgetTrailControls(CellierAnyWidget):
    """Trail-window controls for one or more data axes of a graph visual.

    Mirrors ``QtTrailControls``: per offered axis, whether it has a window,
    how far the window reaches before and after the slice position, and
    whether it fades.

    The browser holds one ``windows`` dict keyed by the axis index as a
    string.  Python keeps the full ``TrailConfig`` per axis beside it, so the
    fields the control does not show survive every edit.

    Parameters
    ----------
    visual_id :
        The graph visual whose trail this widget controls.  A sequence drives
        every listed visual in lock-step, as on an ``OrthoViewer``.
    axes :
        ``(data-axis index, label)`` for each axis to offer, in display order.
    trail :
        The visual's current ``{axis: TrailConfig}``.  Read, never held.
    """

    _esm = _STATIC / "trail.js"
    _css = _STATIC / "trail.css"

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    DEFAULT_TITLE = TRAIL_TITLE
    """Name shown when no ``title=`` is given.

    The same title the built-in viewers pass when they build this widget.
    """

    title = traitlets.Unicode(DEFAULT_TITLE).tag(sync=True)
    #: ``[{"axis": int, "label": str}, ...]``: which axes to draw, in order.
    axes = traitlets.List([]).tag(sync=True)
    #: ``{str(axis): {"enabled", "before", "after", "fade"}}``.
    windows = traitlets.Dict({}).tag(sync=True)
    #: The labels and tooltips the controls show, read from ``cellier.gui._trail``.
    text = traitlets.Dict({}).tag(sync=True)

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        axes: Sequence[tuple[int, str]],
        trail: Mapping[int, TrailConfig],
        **kwargs,
    ) -> None:
        offered = [(int(axis), str(label)) for axis, label in axes]
        if not offered:
            raise ValueError("AnywidgetTrailControls needs at least one axis to offer.")
        super().__init__(
            axes=[
                {"axis": axis, "label": enabled_label(label)} for axis, label in offered
            ],
            windows={
                str(axis): window_state(
                    trail.get(axis) or TrailConfig(), trail.get(axis) is not None
                )
                for axis, _label in offered
            },
            text={"labels": dict(TRAIL_LABELS), "tooltips": dict(TRAIL_TOOLTIPS)},
            **kwargs,
        )
        self.widget_id = uuid4()
        self._editor = TrailEditor(
            normalize_visual_ids(visual_id),
            [axis for axis, _label in offered],
            trail,
            self.widget_id,
            self.changed.emit,
            self._show,
        )
        self._applying = False
        self.observe(self._on_windows_change, names="windows")

    # ── Public interface ─────────────────────────────────────────────────────

    @property
    def widget(self) -> AnywidgetTrailControls:
        """An ``AnyWidget`` is itself the embeddable element."""
        return self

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
        """Unsubscribe from the bus and release the widget."""
        self.closed.emit()
        close_aux_widgets(self)
        super().close()

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """One ``TrailChangedEvent`` subscription per driven visual."""
        return self._editor.subscription_specs(self._on_trail_changed)

    # ── model -> widget ──────────────────────────────────────────────────────

    def _on_trail_changed(self, event: TrailChangedEvent) -> None:
        self._editor.on_changed(event)

    def _show(self) -> None:
        self._applying = True
        try:
            self.windows = {
                str(axis): self._editor.state(axis) for axis in self._editor.axes
            }
        finally:
            self._applying = False

    # ── widget -> model ──────────────────────────────────────────────────────

    def _on_windows_change(self, change) -> None:
        if self._applying:
            return  # bus -> widget write; do not echo back
        before = change["old"] or {}
        for key, state in (change["new"] or {}).items():
            previous = before.get(key) or {}
            if previous == state:
                continue
            axis = int(key)
            if axis not in self._editor.axes:
                continue
            self._editor.edit(
                axis,
                enabled=bool(state.get("enabled", False)),
                before=float(state.get("before", 0.0)),
                after=float(state.get("after", 0.0)),
                fade=bool(state.get("fade", False)),
            )
