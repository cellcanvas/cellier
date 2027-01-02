"""Trail-window controls for a graph visual, wired to the event bus."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

from psygnal import Signal

from cellier._weak_callback import weak_callback
from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._trail import (
    TRAIL_LABELS,
    TRAIL_TITLE,
    TRAIL_TOOLTIPS,
    TrailEditor,
    enabled_label,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

    from cellier.events import SubscriptionSpec, TrailChangedEvent
    from cellier.visuals._graph_memory import TrailConfig

#: Upper bound on a window's extent.  World units are dataset-specific -- a
#: timelapse in seconds runs into the thousands -- so the bound only has to
#: stay out of the way.
_MAXIMUM_EXTENT = 1.0e9


class QtTrailControls:
    """Trail-window controls for one or more data axes of a graph visual.

    Each offered axis gets a block of four controls: whether the axis has a
    window at all, how far it reaches before and after the slice position,
    and whether it fades.  Switching an axis off removes its window from
    ``GraphVisual.trail``; switching it back on restores the window it had.

    Wire to the controller after construction:

        trail = QtTrailControls(visual_id, [(0, "t")], visual.trail)
        controller.connect_widget(trail, subscription_specs=trail.subscription_specs())

    Parameters
    ----------
    visual_id :
        The graph visual whose trail this widget controls.  A sequence drives
        every listed visual in lock-step, as on an ``OrthoViewer``.
    axes :
        ``(data-axis index, label)`` for each axis to offer, in display order.
    trail :
        The visual's current ``{axis: TrailConfig}``.  Read, never held.
    title :
        The name shown on the group frame.  Defaults to `DEFAULT_TITLE`.
    parent :
        Optional Qt parent widget.
    """

    DEFAULT_TITLE = TRAIL_TITLE
    """Name shown when no ``title=`` is given.

    The same title the built-in viewers pass when they build this widget.
    """

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        axes: Sequence[tuple[int, str]],
        trail: Mapping[int, TrailConfig],
        *,
        title: str | None = None,
        parent=None,
    ) -> None:
        from qtpy.QtWidgets import QCheckBox, QVBoxLayout, QWidget

        from cellier.gui.qt.visuals._chrome import labelled_row, titled_group

        self.widget_id = uuid4()
        if not axes:
            raise ValueError("QtTrailControls needs at least one axis to offer.")
        self._editor = TrailEditor(
            normalize_visual_ids(visual_id),
            [axis for axis, _label in axes],
            trail,
            self.widget_id,
            self.changed.emit,
            self._show_all,
        )
        self._controls: dict[int, dict[str, object]] = {}

        self._container = QWidget(parent)
        layout = QVBoxLayout(self._container)
        layout.setContentsMargins(0, 0, 0, 0)

        # The slots below are lambdas.  They do not hold this control: Qt would
        # keep it for good.
        edit = self._editor.edit
        on_enabled = weak_callback(self._on_enabled)
        for axis, label in axes:
            axis = int(axis)
            enabled = QCheckBox(enabled_label(label))
            enabled.setToolTip(TRAIL_TOOLTIPS["enabled"])
            before = self._extent_spin(TRAIL_TOOLTIPS["before"])
            after = self._extent_spin(TRAIL_TOOLTIPS["after"])
            fade = QCheckBox(TRAIL_LABELS["fade"])
            fade.setToolTip(TRAIL_TOOLTIPS["fade"])

            layout.addWidget(enabled)
            layout.addWidget(labelled_row(TRAIL_LABELS["before"], before))
            layout.addWidget(labelled_row(TRAIL_LABELS["after"], after))
            layout.addWidget(fade)

            self._controls[axis] = {
                "enabled": enabled,
                "before": before,
                "after": after,
                "fade": fade,
            }
            self._show(axis)

            enabled.toggled.connect(lambda on, a=axis: on_enabled(a, on))
            before.valueChanged.connect(
                lambda value, a=axis: edit(a, before=float(value))
            )
            after.valueChanged.connect(
                lambda value, a=axis: edit(a, after=float(value))
            )
            fade.toggled.connect(lambda on, a=axis: edit(a, fade=bool(on)))

        self._group = titled_group(
            self.DEFAULT_TITLE if title is None else title, self._container, parent
        )

    # ── Public interface ─────────────────────────────────────────────────────

    @property
    def widget(self):
        """The titled group to insert into a layout."""
        return self._group

    @property
    def control(self):
        """The bare container inside the group."""
        return self._container

    @property
    def offered_axes(self) -> tuple[int, ...]:
        """The data axes this widget offers, in display order.

        Named to match ``AnywidgetTrailControls``, whose ``axes`` is a synced
        trait describing the same thing for the browser.
        """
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
        """Emit ``closed`` to trigger bus unsubscription via the controller."""
        self.closed.emit()

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """One ``TrailChangedEvent`` subscription per driven visual."""
        return self._editor.subscription_specs(self._on_trail_changed)

    # ── model -> widget ──────────────────────────────────────────────────────

    def _on_trail_changed(self, event: TrailChangedEvent) -> None:
        self._editor.on_changed(event)

    # ── widget -> model ──────────────────────────────────────────────────────

    def _on_enabled(self, axis: int, on: bool) -> None:
        self._set_inputs_enabled(axis, on)
        self._editor.edit(axis, enabled=bool(on))

    # ── Qt plumbing ──────────────────────────────────────────────────────────

    @staticmethod
    def _extent_spin(tooltip: str):
        from qtpy.QtWidgets import QAbstractSpinBox, QDoubleSpinBox

        spin = QDoubleSpinBox()
        spin.setRange(0.0, _MAXIMUM_EXTENT)
        spin.setDecimals(3)
        spin.setStepType(QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        # Every committed value refetches the graph, so typing "4800" must
        # not reslice at 4, 48 and 480 on the way.
        spin.setKeyboardTracking(False)
        spin.setToolTip(tooltip)
        return spin

    def _show_all(self) -> None:
        for axis in self._editor.axes:
            self._show(axis)

    def _show(self, axis: int) -> None:
        """Push *axis*'s window and on/off state into its controls, silently."""
        controls = self._controls[axis]
        values = self._editor.state(axis)
        for name, control in controls.items():
            control.blockSignals(True)
            try:
                if name in ("enabled", "fade"):
                    control.setChecked(bool(values[name]))
                else:
                    control.setValue(float(values[name]))
            finally:
                control.blockSignals(False)
        self._set_inputs_enabled(axis, values["enabled"])

    def _set_inputs_enabled(self, axis: int, on: bool) -> None:
        for name in ("before", "after", "fade"):
            self._controls[axis][name].setEnabled(bool(on))
