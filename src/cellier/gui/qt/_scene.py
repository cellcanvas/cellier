"""Widgets for scene components.

The QtDimsControl and QtCanvasWidget classes are modified from
the _QDimsSliders and _QArrayViewer classes from ndv, respectively.
https://github.com/pyapp-kit/ndv/blob/main/src/ndv/views/_qt/_array_view.py

NDV license:
BSD 3-Clause License

Copyright (c) 2023, Talley Lambert

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

from psygnal import Signal
from qtpy.QtCore import QEvent, QObject, QSize, Qt, QTimer
from qtpy.QtGui import QFontMetrics
from qtpy.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from superqt import QLabeledDoubleSlider

from cellier.events import (
    DimsChangedEvent,
    DimsInteractionUpdateEvent,
    DimsUpdateEvent,
    SliderAxesChangedEvent,
    SubscriptionSpec,
)
from cellier.gui._axis_values import (
    DiscreteAxisValues,
    coerce_axis_values,
    nearest_value_index,
)
from cellier.gui._constants import DIMS_SLIDER_THROTTLE_MS
from cellier.gui._dims import DisplayedAxesMemory, scene_toggle_axes, thickness_axes
from cellier.gui._dims import initial_slice_indices as seed_slice_indices
from cellier.gui._image_controls import MIN_TRACK_WIDTH_PX

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from cellier.gui._axis_values import AxisValues

#: Decimals a thickness box shows on a discrete axis, which has no
#: ``decimals`` of its own.
THICKNESS_DECIMALS: int = 3

#: Room a readout needs around its digits: the line edit's margins and cursor.
READOUT_PADDING_PX: int = 12

#: Widest a thickness box gets.  Its range has no useful upper bound, and Qt
#: sizes a spin box to its widest value.
THICKNESS_BOX_WIDTH_PX: int = 90

#: Styles the continuous sliders only.  A styled groove stops Qt drawing
#: native tick marks, and a discrete axis's integer slider relies on those
#: ticks to show where its values are, so the rules are scoped to the
#: ``QLabeledDoubleSlider`` a continuous axis uses.
SLIDER_STYLE = """
QLabeledDoubleSlider QSlider::groove:horizontal {
    border: 1px solid #bbb;
    background: white;
    height: 10px;
    border-radius: 4px;
}

QLabeledDoubleSlider QSlider::handle:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #eee, stop:1 #ccc);
    border: 1px solid #777;
    width: 13px;
    margin-top: -7px;
    margin-bottom: -7px;
    border-radius: 4px;
}

QLabeledDoubleSlider QSlider::add-page:horizontal {
    background: #fff;
    border: 1px solid #777;
    height: 10px;
    border-radius: 4px;
}

QLabeledDoubleSlider QSlider::sub-page:horizontal {
    background: qlineargradient(x1: 0, y1: 0,    x2: 0, y2: 1,
        stop: 0 #66e, stop: 1 #bbf);
    background: qlineargradient(x1: 0, y1: 0.2, x2: 1, y2: 1,
        stop: 0 #bbf, stop: 1 #55f);
    border: 1px solid #777;
    height: 10px;
    border-radius: 4px;
}

QLabeledDoubleSlider QSlider::handle:horizontal:hover {
background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
    stop:0 #fff, stop:1 #ddd);
border: 1px solid #444;
border-radius: 4px;
}

QLabel { font-size: 12px; }
"""


#: How many ``step_size`` steps Page Up / Page Down moves a continuous axis.
KEY_PAGE_STEPS: int = 10

#: Signed step, in units of the single step, per arrow key.
_ARROW_KEY_DIRECTIONS = {
    Qt.Key.Key_Right: 1,
    Qt.Key.Key_Up: 1,
    Qt.Key.Key_Left: -1,
    Qt.Key.Key_Down: -1,
}
_PAGE_KEY_DIRECTIONS = {Qt.Key.Key_PageUp: 1, Qt.Key.Key_PageDown: -1}


def _fit_readout(slider: QLabeledDoubleSlider, decimals: int) -> None:
    """Size *slider*'s readout to the digits it shows.

    superqt sizes the readout to ``str(minimum)`` and ``str(maximum)``, not to
    the decimals it draws.  A measured extent such as ``1901.9959716796875``
    then takes the row and leaves no track to drag on, and ``33802.0`` leaves
    no room for ``33389.78``.  The track keeps `MIN_TRACK_WIDTH_PX`.
    """
    inner = slider.findChild(QSlider)
    inner.setMinimumWidth(MIN_TRACK_WIDTH_PX)
    label = getattr(slider, "_label", None)
    if not hasattr(label, "_get_size"):  # an older superqt sizes it to its text
        return
    ends = (slider.minimum(), slider.maximum())
    texts = [
        "".join("8" if c.isdigit() else c for c in f"{v:.{decimals}f}") for v in ends
    ]

    def size() -> QSize:
        metrics = QFontMetrics(label.font())
        width = max(metrics.horizontalAdvance(text) for text in texts)
        return QSize(width + READOUT_PADDING_PX, label.sizeHint().height())

    # superqt asks for the size again whenever the readout is shown, so a
    # fixed width set here would not last.
    label._get_size = size
    label._update_size()


class _ThicknessSpinBox(QDoubleSpinBox):
    """A half-thickness box whose stepped changes are ticks of a drag.

    ``stepBy`` serves the arrows, the arrow keys, the wheel and Page
    Up/Down; while it runs, `stepping` is true, and the change it
    makes is sent ``interactive=True``.  A typed value goes through
    ``valueChanged`` alone and is a jump.  A spin box has no press or
    release to close a scope on, so the drag ends on stillness
    (``dims_settle_s``).
    """

    stepping: bool = False

    def stepBy(self, steps: int) -> None:
        self.stepping = True
        try:
            super().stepBy(steps)
        finally:
            self.stepping = False


class _ContinuousSliderKeys(QObject):
    """Keyboard stepping for a continuous axis's ``QLabeledDoubleSlider``.

    superqt's float slider keeps its value in Python and does not override
    ``keyPressEvent``, so a key press falls through to ``QSlider``'s C++
    handler.  That steps the hidden integer value of the base class, which
    nothing reads: the float value does not move and no signal the control
    listens to fires.  This filter, installed on the inner slider (the widget
    that holds focus), takes the navigation keys instead and sets the float
    value, so a key step emits ``valueChanged`` exactly as a mouse move does.

    Arrow keys move by the slider's single step (the axis's ``step_size``),
    Page Up and Page Down by ``KEY_PAGE_STEPS`` of them, Home and End jump to
    the ends.

    Parameters
    ----------
    slider :
        The labeled slider to step.  Also the filter's Qt parent, which
        keeps the filter alive as long as the slider.
    """

    def __init__(self, slider: QLabeledDoubleSlider) -> None:
        super().__init__(slider)
        self._slider = slider

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() != QEvent.Type.KeyPress:
            return False
        target = self._target(event.key())
        if target is None:
            return False
        # Clamped by the slider; a no-op at either end.
        self._slider.setValue(target)
        return True

    def _target(self, key: int) -> float | None:
        """The value *key* moves the slider to, or ``None`` if not handled."""
        slider = self._slider
        if key == Qt.Key.Key_Home:
            return slider.minimum()
        if key == Qt.Key.Key_End:
            return slider.maximum()
        if key in _ARROW_KEY_DIRECTIONS:
            steps = _ARROW_KEY_DIRECTIONS[key]
        elif key in _PAGE_KEY_DIRECTIONS:
            steps = KEY_PAGE_STEPS * _PAGE_KEY_DIRECTIONS[key]
        else:
            return None
        return slider.value() + steps * slider.singleStep()


class QtDimsControl:
    """Bidirectional dims slider panel + 2D/3D toggle wired to the event bus.

    Composes a ``QWidget`` container (with a ``QFormLayout``) holding one
    slider per axis, plus (when *axes_2d*/*axes_3d* are given) a
    toggle button that switches the scene between its 2D and 3D axis sets.
    An axis shows a slider when it is one of the scene's ``slider_axes`` and
    is not displayed.

    Follows the bus-widget pattern:

    - One widget id shared by the sliders and the toggle.
    - Subscribed to ``DimsChangedEvent`` via ``controller.connect_widget``.
    - Echo-filters its own changes using ``source_id``.
    - Suppresses re-entrant slider signals with ``blockSignals`` when applying
      model-driven updates.
    - The toggle never relabels itself optimistically on click -- it waits
      for the echoed ``DimsChangedEvent``, same as the sliders, so there is a
      single source of truth for "what is currently displayed."

    Wire to the controller after construction:

        control = QtDimsControl(scene_id, axis_values=..., axis_labels=...)
        controller.connect_widget(
            control, subscription_specs=control.subscription_specs()
        )

    Parameters
    ----------
    scene_id :
        UUID of the scene whose slice indices this widget controls.
    axis_values :
        Mapping of axis index to that axis's slider values, in world units.
        A ``ContinuousAxisValues`` axis gets a double-valued slider over
        ``[min, max]`` -- a slice position is a world position, not a voxel
        index.  A ``DiscreteAxisValues`` axis gets an integer slider over
        the positions of its values, with a readout showing the value or
        its label; it emits the world value, never the position.
    axis_labels :
        Mapping of axis index to display label, e.g. ``{0: "z", 1: "y", 2: "x"}``.
    initial_slice_indices :
        Starting slider values; typically ``scene.dims.selection.slice_indices``.
    initial_displayed_axes :
        Axes to hide initially; typically ``scene.dims.selection.displayed_axes``.
    slider_axes :
        The world axes that get a slider when not displayed; typically
        ``scene.slider_axes``.  ``None`` (the default) gives every axis in
        *axis_values* one.  Kept current by ``SliderAxesChangedEvent``.
    thickness_axes :
        The axes whose slider row gets a half-thickness box ("+/-", world
        units, minimum 0), bound to the scene's per-axis thickness.  ``None``
        (the default) gives every axis in *axis_values* one; a scene passes
        its axes that are not channel axes.
    initial_thickness :
        Starting half-thicknesses; typically
        ``scene.dims.selection.thickness``.  An axis absent from it is 0.
    throttle_ms :
        The slider rate limit in milliseconds.  While a slider is dragged, the
        new position is sent at most once per interval, and the last position
        is always sent when the drag stops.  ``None`` (the default) is
        50 ms, the same as ``AnywidgetDimsPanel.throttle_ms``.
    axes_2d :
        Axis indices the toggle displays in 2D until the scene has shown a
        2D set; after that it returns to the last 2D set shown.  ``None``
        omits the toggle button entirely (e.g. a scene with fewer than 3
        axes).
    axes_3d :
        Axis indices the toggle displays in 3D until the scene has shown a
        3D set; after that it returns to the last 3D set shown.  ``None``
        omits the toggle button entirely.
    parent :
        Optional Qt parent widget for the internal container.
    """

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        scene_id,
        axis_values: Mapping[int, AxisValues],
        axis_labels: dict[int, str],
        *,
        initial_slice_indices: dict[int, float] | None = None,
        initial_displayed_axes: tuple[int, ...] = (),
        slider_axes: tuple[int, ...] | None = None,
        thickness_axes: Collection[int] | None = None,
        initial_thickness: Mapping[int, float] | None = None,
        throttle_ms: int | None = None,
        axes_2d: tuple[int, ...] | None = None,
        axes_3d: tuple[int, ...] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        # ── Cellier layer ────────────────────────────────────────────────────
        self.widget_id = uuid4()
        self._scene_id = scene_id
        self._slider_axes: tuple[int, ...] | None = (
            None if slider_axes is None else tuple(slider_axes)
        )
        # Axes moved since the last submit; only these are sent, because
        # ``update_slice_indices`` merges.
        self._dirty_axes: set[int] = set()
        # The displayed axes the model last reported while a toggle's emit was
        # in flight, or ``None`` if it reported none.  Decides whether a
        # raising toggle rolls the control back.
        self._model_displayed_during_toggle: tuple[int, ...] | None = None
        # What the toggle goes back to; ``None`` when there is no toggle.
        self._axes_memory: DisplayedAxesMemory | None = None
        if axes_2d is not None and axes_3d is not None:
            self._axes_memory = DisplayedAxesMemory(axes_2d, axes_3d)
            self._axes_memory.observe(initial_displayed_axes)

        # Single-shot QTimer for rate-limiting rapid slider moves.
        # Fires at most once per interval; a dirty flag ensures the final
        # position is always submitted even if it landed between ticks.
        self._rate_limit_timer = QTimer()
        self._rate_limit_timer.setSingleShot(True)
        self._rate_limit_timer.setInterval(
            DIMS_SLIDER_THROTTLE_MS if throttle_ms is None else throttle_ms
        )
        self._rate_limit_timer.timeout.connect(self._on_rate_limit_tick)
        self._slider_dirty = False
        # Whether this control holds a dims interaction scope: a slider is
        # pressed.  One flag for all sliders; a user presses one at a time.
        self._scope_open = False

        # ── Qt seam 1: build container and sliders ───────────────────────────
        self._container = QWidget(parent)
        self._container.setStyleSheet(SLIDER_STYLE)

        layout = QFormLayout(self._container)
        layout.setSpacing(2)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.setContentsMargins(0, 0, 0, 0)

        self._axis_values = coerce_axis_values(axis_values)
        # The slider itself, per axis.  A continuous axis's slider is also its
        # form row; a discrete axis's sits in a row widget beside its readout.
        self._sliders: dict[int, QLabeledDoubleSlider | QSlider] = {}
        self._rows: dict[int, QWidget] = {}
        self._readouts: dict[int, QLabel] = {}
        # The half-thickness box of each axis that has one.
        self._thickness_boxes: dict[int, QDoubleSpinBox] = {}
        self._displayed_axes: tuple[int, ...] = initial_displayed_axes
        _initial = initial_slice_indices or {}
        _thickness = initial_thickness or {}
        _thickness_axes = (
            set(self._axis_values) if thickness_axes is None else set(thickness_axes)
        )

        for axis, spec in self._axis_values.items():
            if isinstance(spec, DiscreteAxisValues):
                row = self._build_discrete_row(axis, spec)
                self._set_value(axis, _initial.get(axis, spec.values[0]))
                if axis in _thickness_axes:
                    self._add_thickness_box(
                        row.layout(),
                        axis,
                        THICKNESS_DECIMALS,
                        1.0,
                        _thickness.get(axis, 0.0),
                    )
            else:
                sld = QLabeledDoubleSlider(Qt.Orientation.Horizontal)
                # Display only; before setValue so the first position is not
                # rounded to the previous precision.
                sld.setDecimals(spec.decimals)
                sld.setRange(spec.min, spec.max)
                _fit_readout(sld, spec.decimals)
                sld.setValue(_initial.get(axis, spec.min))
                # One wheel notch scrolls 3 single steps, capped at the page
                # step; equal steps make a notch one step_size, as on a
                # discrete row.  The key filter reads the single step too.
                sld.setSingleStep(spec.step_size)
                sld.setPageStep(spec.step_size)
                # Capture `axis` by value in the default-argument closure.
                sld.valueChanged.connect(
                    lambda value, ax=axis: self._on_slider_changed(ax, value)
                )
                sld.sliderPressed.connect(self._on_slider_pressed)
                sld.sliderReleased.connect(self._on_slider_released)
                # The inner slider holds keyboard focus; see the filter.
                sld.findChild(QSlider).installEventFilter(_ContinuousSliderKeys(sld))
                self._sliders[axis] = sld
                row = sld
                if axis in _thickness_axes:
                    row = QWidget()
                    row_layout = QHBoxLayout(row)
                    row_layout.setContentsMargins(0, 0, 0, 0)
                    row_layout.addWidget(sld, stretch=1)
                    self._add_thickness_box(
                        row_layout,
                        axis,
                        spec.decimals,
                        spec.step_size,
                        _thickness.get(axis, 0.0),
                    )
            layout.addRow(axis_labels.get(axis, str(axis)), row)
            self._rows[axis] = row

        self._toggle_button: QPushButton | None = None
        if axes_2d is not None and axes_3d is not None:
            is_3d = len(initial_displayed_axes) == 3
            self._toggle_button = QPushButton(
                "Switch to 2D" if is_3d else "Switch to 3D"
            )
            self._toggle_button.clicked.connect(self._on_toggle_click)
            layout.addRow(self._toggle_button)

        self._update_visibility(initial_displayed_axes)

    # ── Public interface ─────────────────────────────────────────────────────

    @property
    def has_toggle(self) -> bool:
        """Whether this control offers a 2D/3D toggle.

        Named to match ``AnywidgetDimsPanel.has_toggle`` so a caller can ask
        either front end the same question.
        """
        return self._toggle_button is not None

    @property
    def widget(self) -> QWidget:
        """The Qt widget to insert into a layout.

        Qt seam 1: replace with the backend element for other toolkits.
        """
        return self._container

    @property
    def slider_axes(self) -> tuple[int, ...] | None:
        """The world axes that get a slider when not displayed.

        ``None`` means every axis this control was built with.
        """
        return self._slider_axes

    def current_index(self) -> dict[int, float]:
        """Return the current world value of every slider regardless of visibility.

        A discrete axis reports the world value at its slider position, not
        the position itself.
        """
        return {axis: self._world_value(axis) for axis in self._sliders}

    def close(self) -> None:
        """Emit ``closed`` to trigger bus unsubscription via the controller.

        A scope still open (a control closed mid-drag) is ended first.
        """
        self._end_scope()
        self.closed.emit()

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """Return the inbound subscriptions this widget requires.

        One for ``DimsChangedEvent`` and one for ``SliderAxesChangedEvent``,
        both routed by the scene id.

        Pass the result to ``CellierController.connect_widget``.
        """
        return [
            SubscriptionSpec(
                event_type=DimsChangedEvent,
                handler=self._on_dims_changed,
                entity_id=self._scene_id,
            ),
            SubscriptionSpec(
                event_type=SliderAxesChangedEvent,
                handler=self._on_slider_axes_changed,
                entity_id=self._scene_id,
            ),
        ]

    # ── Cellier layer: model → widget ────────────────────────────────────────

    def _on_dims_changed(self, event) -> None:
        sel = event.dims_state.selection
        self._model_displayed_during_toggle = tuple(sel.displayed_axes)

        # Slider values are skipped on our own echo: a drag has moved on
        # since it sent them.  The positions ride on the event rather than on
        # ``dims_state``: the render layer takes the region instead, but a
        # slider that something else moved still has to resync.
        if event.source_id != self.widget_id:
            for axis in self._sliders:
                value = event.slice_indices.get(axis)
                if value is not None:
                    self._set_value(axis, value)
            thickness = getattr(sel, "thickness", None) or {}
            for axis, box in self._thickness_boxes.items():
                box.blockSignals(True)
                box.setValue(float(thickness.get(axis, 0.0)))
                box.blockSignals(False)

        # The displayed axes are applied even from our own echo: the event is
        # the model's state, and applying it twice is harmless.
        self._apply_displayed(tuple(sel.displayed_axes))

    def _on_slider_axes_changed(self, event: SliderAxesChangedEvent) -> None:
        self._slider_axes = tuple(event.slider_axes)
        self._update_visibility(self._displayed_axes)

    # ── Cellier layer: widget → model ────────────────────────────────────────

    def _on_slider_changed(self, axis: int, value: float) -> None:
        self._slider_dirty = True
        self._dirty_axes.add(axis)
        if not self._rate_limit_timer.isActive():
            self._submit_slider_values()
            self._rate_limit_timer.start()

    def _on_slider_pressed(self) -> None:
        """Open a dims interaction scope: the scrub can then end on release.

        The press can come after the first tick (a press on a superqt slider
        nudges the value first, and a groove click jumps before it presses).
        Nothing depends on the order: slider ticks are interactive anyway.
        """
        if self._scope_open:
            return
        self._scope_open = True
        self.changed.emit(
            DimsInteractionUpdateEvent(
                source_id=self.widget_id, scene_id=self._scene_id, phase="begin"
            )
        )

    def _on_slider_released(self) -> None:
        """Flush the throttle, then close the scope.

        In that order: the end plans in full, and it must plan the final
        position.  A drag usually leaves that position waiting in the
        throttle; left there, it would land after the release and start a
        new scrub.
        """
        if self._slider_dirty:
            self._rate_limit_timer.stop()
            self._submit_slider_values()
        self._end_scope()

    def _end_scope(self) -> None:
        if not self._scope_open:
            return
        self._scope_open = False
        self.changed.emit(
            DimsInteractionUpdateEvent(
                source_id=self.widget_id, scene_id=self._scene_id, phase="end"
            )
        )

    def _on_rate_limit_tick(self) -> None:
        if self._slider_dirty:
            self._submit_slider_values()
            self._rate_limit_timer.start()

    def _submit_slider_values(self) -> None:
        """Submit the values of the sliders moved since the last submit."""
        self._slider_dirty = False
        updates = {axis: self._world_value(axis) for axis in sorted(self._dirty_axes)}
        self._dirty_axes.clear()
        if not updates:
            return
        self.changed.emit(
            DimsUpdateEvent(
                source_id=self.widget_id,
                scene_id=self._scene_id,
                slice_indices=updates,
                displayed_axes=None,
                # A slider move is a scrub tick (interaction tracker 4.8).
                interactive=True,
            )
        )

    # ── Thickness ────────────────────────────────────────────────────────────

    def _add_thickness_box(
        self, row_layout, axis: int, decimals: int, step: float, value: float
    ) -> None:
        """Append a "+/-" half-thickness box for *axis* to its slider row.

        World units, minimum 0.  The scene's thickness is the only thickness
        in the slicing path, so this box is how much depth every visual
        shows along the axis.
        """
        box = _ThicknessSpinBox()
        box.setDecimals(decimals)
        box.setRange(0.0, 1e9)
        box.setMaximumWidth(THICKNESS_BOX_WIDTH_PX)
        box.setSingleStep(step)
        box.setValue(float(value))
        # A value typed in is submitted once, when editing finishes.
        box.setKeyboardTracking(False)
        box.setToolTip(
            "Half-thickness of the slice along this axis, in world units. 0 is a plane."
        )
        box.valueChanged.connect(
            lambda value, ax=axis: self._on_thickness_changed(ax, value)
        )
        row_layout.addWidget(QLabel("+/-"))
        row_layout.addWidget(box)
        self._thickness_boxes[axis] = box

    def _on_thickness_changed(self, axis: int, value: float) -> None:
        box = self._thickness_boxes.get(axis)
        self.changed.emit(
            DimsUpdateEvent(
                source_id=self.widget_id,
                scene_id=self._scene_id,
                slice_indices=None,
                displayed_axes=None,
                # A step (arrow, wheel, spinner) is a tick of a drag; a typed
                # value is a jump.
                interactive=bool(getattr(box, "stepping", False)),
                thickness={axis: float(value)},
            )
        )

    def _on_toggle_click(self) -> None:
        if self._axes_memory is None:
            return
        previous = tuple(self._displayed_axes)
        target_displayed = self._axes_memory.toggle_target(previous)

        # Only ``displayed_axes`` is sent: every axis keeps its slice position
        # in the model whatever is displayed, so there is nothing to restore.
        # The control moves itself *before* the emit so it stays honest when a
        # handler downstream of the change fails.
        self._apply_displayed(tuple(target_displayed))
        self._model_displayed_during_toggle = None
        try:
            self.changed.emit(
                DimsUpdateEvent(
                    source_id=self.widget_id,
                    scene_id=self._scene_id,
                    slice_indices=None,
                    displayed_axes=tuple(target_displayed),
                )
            )
        except Exception:
            # Refused before the model changed (a composited axis cannot be
            # displayed): go back.  Changed and then a later
            # handler raised: keep what the model reported.
            reported = self._model_displayed_during_toggle
            self._apply_displayed(previous if reported is None else reported)
            raise

    def _apply_displayed(self, displayed_axes: tuple[int, ...]) -> None:
        """Hide *displayed_axes*' sliders and label the toggle for the other mode.

        Also records the set as the one the toggle returns to for its mode.
        """
        if self._axes_memory is not None:
            self._axes_memory.observe(displayed_axes)
        self._update_visibility(displayed_axes)
        if self._toggle_button is not None:
            is_3d = len(displayed_axes) == 3
            self._toggle_button.setText("Switch to 2D" if is_3d else "Switch to 3D")

    # ── Discrete axes ────────────────────────────────────────────────────────

    def _build_discrete_row(self, axis: int, spec: DiscreteAxisValues) -> QWidget:
        """Build an integer slider over *spec*'s positions plus a readout."""
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)

        sld = QSlider(Qt.Orientation.Horizontal)
        sld.setRange(0, len(spec.values) - 1)
        sld.setSingleStep(1)
        sld.setPageStep(1)
        # Only when the axis asks for them.  A tick per value is redrawn on
        # every value change -- once per mouse move while dragging -- and the
        # macOS style rebuilds each mark through AppKit, so a long axis costs
        # tens of milliseconds per move.  See TICK_WARNING_LIMIT.
        if spec.draw_ticks:
            sld.setTickPosition(QSlider.TickPosition.TicksBelow)
            sld.setTickInterval(1)
        else:
            sld.setTickPosition(QSlider.TickPosition.NoTicks)
        readout = QLabel()
        readout.setMinimumWidth(40)

        sld.valueChanged.connect(
            lambda _position, ax=axis: self._on_discrete_slider_changed(ax)
        )
        sld.sliderPressed.connect(self._on_slider_pressed)
        sld.sliderReleased.connect(self._on_slider_released)
        row_layout.addWidget(sld, stretch=1)
        row_layout.addWidget(readout)
        self._sliders[axis] = sld
        self._readouts[axis] = readout
        return row

    def _on_discrete_slider_changed(self, axis: int) -> None:
        self._update_readout(axis)
        self._on_slider_changed(axis, self._world_value(axis))

    def _update_readout(self, axis: int) -> None:
        spec = self._axis_values[axis]
        position = self._sliders[axis].value()
        if spec.labels is not None:
            text = spec.labels[position]
        else:
            text = f"{spec.values[position]:g}"
        self._readouts[axis].setText(text)

    def _world_value(self, axis: int) -> float:
        """The world position the slider for *axis* currently selects."""
        spec = self._axis_values[axis]
        if isinstance(spec, DiscreteAxisValues):
            return spec.values[self._sliders[axis].value()]
        return self._sliders[axis].value()

    # ── Qt seam 2: push value without re-firing valueChanged ─────────────────

    def _set_value(self, axis: int, value: float) -> None:
        """Show world position *value* on *axis*'s slider.

        A discrete axis shows the nearest listed value.  Nothing is written
        back when *value* falls between two: the renderer resolves it with
        the same rule, so the slider and the view already agree.
        """
        spec = self._axis_values[axis]
        sld = self._sliders[axis]
        sld.blockSignals(True)
        if isinstance(spec, DiscreteAxisValues):
            sld.setValue(nearest_value_index(spec.values, value))
        else:
            sld.setValue(value)
        sld.blockSignals(False)
        if isinstance(spec, DiscreteAxisValues):
            self._update_readout(axis)

    # ── Visibility helper ────────────────────────────────────────────────────

    def _update_visibility(self, displayed_axes: tuple[int, ...]) -> None:
        self._displayed_axes = tuple(displayed_axes)
        layout: QFormLayout = self._container.layout()
        for axis, row in self._rows.items():
            visible = axis not in displayed_axes and (
                self._slider_axes is None or axis in self._slider_axes
            )
            layout.setRowVisible(row, visible)


class QtCanvasWidget:
    """Wraps a render canvas above a ``QtDimsControl`` panel.

    Composes the two elements in a ``QVBoxLayout`` so that the canvas expands
    to fill available space while the dims control sits below it at a fixed
    height.  The dims control includes the 2D/3D toggle button when the
    scene can be shown both ways (see `from_scene_and_canvas`), so no
    separate toggle widget is needed.

    Prefer constructing via `from_scene_and_canvas` rather than calling
    ``__init__`` directly.

    Parameters
    ----------
    canvas_view :
        A ``CanvasView`` instance; its ``.widget`` property provides the render
        surface to embed.
    dims_control :
        An already-constructed ``QtDimsControl`` instance.
    parent :
        Optional Qt parent widget.
    """

    def __init__(
        self,
        canvas_view,
        dims_control: QtDimsControl,
        *,
        parent: QWidget | None = None,
    ) -> None:
        self._dims_control = dims_control

        self._container = QWidget(parent)
        self._container.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )

        layout = QVBoxLayout(self._container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        canvas_qt_widget = canvas_view.widget
        canvas_qt_widget.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(canvas_qt_widget, stretch=1)
        layout.addWidget(dims_control.widget)

    @classmethod
    def from_scene_and_canvas(
        cls,
        scene,
        canvas_view,
        axis_values: Mapping[int, AxisValues],
        *,
        parent: QWidget | None = None,
    ) -> QtCanvasWidget:
        """Construct from live scene and canvas objects.

        Derives axis labels and the initial dims state from *scene* so that
        callers only need to supply *axis_values* (which requires data-store
        knowledge not available on the dims model itself).  The 2D/3D toggle
        is included automatically when the scene renders both ways and has
        an axis to add to a 2D view.  It starts from the scene's displayed
        axes; the mode not shown yet gets a default.  From 2D, the
        3D set adds the last remaining ``"space"`` axis in world order (any
        remaining axis when no space axis is left); from 3D, the 2D set is
        the last two displayed axes in world order.  The default is replaced
        once the scene has shown that mode.

        Call ``controller.connect_widget`` on the returned widget's
        ``dims_control`` after construction to wire subscriptions.

        Parameters
        ----------
        scene :
            The live ``Scene`` object whose dims this panel controls.
        canvas_view :
            The ``CanvasView`` whose ``.widget`` is the render surface.
        axis_values :
            Mapping of axis index to that axis's slider values, e.g.
            ``{0: ContinuousAxisValues(min=0, max=99)}``.
        parent :
            Optional Qt parent widget.
        """
        axis_values = coerce_axis_values(axis_values)
        axis_labels_list = scene.dims.axis_labels
        axis_labels = dict(enumerate(axis_labels_list))

        selection = scene.dims.selection
        initial_slice_indices = seed_slice_indices(selection, axis_values)
        initial_displayed_axes = getattr(selection, "displayed_axes", ())

        axes_2d, axes_3d = scene_toggle_axes(scene)

        dims_control = QtDimsControl(
            scene_id=scene.id,
            axis_values=axis_values,
            axis_labels=axis_labels,
            initial_slice_indices=initial_slice_indices,
            initial_displayed_axes=initial_displayed_axes,
            slider_axes=scene.slider_axes,
            thickness_axes=thickness_axes(scene),
            initial_thickness=getattr(selection, "thickness", None),
            axes_2d=axes_2d,
            axes_3d=axes_3d,
            parent=parent,
        )
        return cls(canvas_view=canvas_view, dims_control=dims_control, parent=parent)

    # ── Public interface ─────────────────────────────────────────────────────

    def compose(self, host) -> object:
        """Hand this widget to *host* as a center leaf.

        Qt composes canvas-over-dims internally, so unlike
        ``AnywidgetCanvasView.compose`` there is nothing to arrange here.
        """
        return host.leaf(self)

    @property
    def widget(self) -> QWidget:
        """The outer ``QWidget`` to insert into a layout."""
        return self._container

    @property
    def dims_control(self) -> QtDimsControl:
        """The ``QtDimsControl`` panel embedded below the canvas."""
        return self._dims_control

    def close(self) -> None:
        """Unsubscribe the dims control from the bus."""
        self._dims_control.close()
