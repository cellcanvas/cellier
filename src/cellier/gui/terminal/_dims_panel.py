"""Dims control for the terminal: a slider per axis, and the 2D/3D toggle."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

from psygnal import Signal
from textual.containers import Horizontal, Vertical

from cellier.gui._axis_values import (
    DiscreteAxisValues,
    coerce_axis_values,
    nearest_value_index,
)
from cellier.gui._constants import DIMS_SLIDER_THROTTLE_MS
from cellier.gui._dims import (
    DimsEditor,
    initial_slice_indices,
    scene_toggle_axes,
    thickness_axes,
    toggle_label,
)
from cellier.gui.terminal._loop import viewer_loop
from cellier.gui.terminal._row import (
    ButtonRow,
    NumberRow,
    discard,
    format_number,
    label_width,
)
from cellier.gui.terminal._slider import SliderRow

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Collection, Mapping
    from uuid import UUID

    from cellier.events import (
        DimsChangedEvent,
        SliderAxesChangedEvent,
        SubscriptionSpec,
    )
    from cellier.gui._axis_values import AxisValues
    from cellier.scene.scene import Scene

#: Decimals of the half-thickness on a discrete axis, which names none itself.
THICKNESS_DECIMALS = 2
#: On the 2D/3D button, for the app's ``d`` key.
TOGGLE_CLASS = "dims-toggle"


class TerminalDimsControl:
    """Slice sliders with half-thicknesses, and the 2D/3D toggle.

    The terminal's twin of ``QtDimsControl`` and ``AnywidgetDimsPanel``; see
    the first for the parameters.

    Parameters
    ----------
    scene_id : UUID
        The scene whose slice it moves.
    axis_values : Mapping[int, AxisValues]
        Axis to the values that its slider can take.
    axis_labels : Mapping[int, str]
        Axis to its name.
    initial_slice_indices : Mapping[int, float] or None
        Where the sliders start.
    initial_displayed_axes : tuple of int
        Axes that have no slider now, as they are displayed.
    slider_axes : tuple of int or None
        Axes with a slider when not displayed; ``None`` is all.
    thickness_axes : Collection[int] or None
        Axes with a half-thickness; ``None`` is all.
    initial_thickness : Mapping[int, float] or None
        The half-thicknesses, 0 where missing.
    axes_2d, axes_3d : tuple of int or None
        What the toggle shows until the scene has shown that mode.  ``None``
        leaves the toggle out.
    """

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        scene_id: UUID,
        axis_values: Mapping[int, AxisValues],
        axis_labels: Mapping[int, str],
        *,
        initial_slice_indices: Mapping[int, float] | None = None,
        initial_displayed_axes: tuple[int, ...] = (),
        slider_axes: tuple[int, ...] | None = None,
        thickness_axes: Collection[int] | None = None,
        initial_thickness: Mapping[int, float] | None = None,
        axes_2d: tuple[int, ...] | None = None,
        axes_3d: tuple[int, ...] | None = None,
    ) -> None:
        self.widget_id = uuid4()
        self._editor = DimsEditor(
            scene_id,
            initial_displayed_axes,
            (axes_2d, axes_3d) if axes_2d is not None and axes_3d is not None else None,
            self.widget_id,
            self.changed.emit,
            self._show_positions,
            self._show_displayed,
            self._show_slider_axes,
        )
        self._axis_values = coerce_axis_values(axis_values)
        self._slider_axes = slider_axes
        # Axes moved since they were last sent, and the wait between two times.
        self._moved: set[int] = set()
        self._wait: asyncio.TimerHandle | None = None

        start, thickness = initial_slice_indices or {}, initial_thickness or {}
        boxed = self._axis_values if thickness_axes is None else thickness_axes
        self._sliders: dict[int, SliderRow] = {}
        self._thickness: dict[int, NumberRow] = {}
        self._rows: dict[int, Horizontal] = {}
        labels = {axis: axis_labels.get(axis, str(axis)) for axis in self._axis_values}
        # As wide as the longest name, and not as in a dock: below a picture in
        # half a window the sliders need the room.
        longest = max(map(len, labels.values()), default=0) + 2
        self._label_width = min(longest, label_width(*labels.values()))
        for axis, spec in self._axis_values.items():
            label = labels[axis]
            self._sliders[axis] = self._make_slider(axis, spec, label, start.get(axis))
            parts = [self._sliders[axis]]
            if axis in boxed:
                self._thickness[axis] = self._make_thickness(
                    axis, spec, thickness.get(axis, 0.0)
                )
                parts.append(self._thickness[axis])
            row = self._rows[axis] = Horizontal(*parts)
            row.styles.height = 1

        self._toggle = None
        children = list(self._rows.values())
        if self._editor.has_toggle:
            self._toggle = ButtonRow(
                toggle_label(initial_displayed_axes), self._editor.toggle
            )
            self._toggle.add_class(TOGGLE_CLASS)
            children.append(self._toggle)
        self._widget = Vertical(*children)
        self._widget.styles.height = "auto"
        self._show_rows()

    @classmethod
    def from_scene(
        cls,
        scene: Scene,
        axis_values: Mapping[int, AxisValues],
        *,
        toggle_axes: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    ) -> TerminalDimsControl:
        """Build it from a live scene, as ``AnywidgetDimsPanel.from_scene`` does.

        *toggle_axes*, from a control this one replaces, is used instead of the
        defaults.
        """
        axis_values = coerce_axis_values(axis_values)
        selection = scene.dims.selection
        axes_2d, axes_3d = toggle_axes or scene_toggle_axes(scene)
        return cls(
            scene.id,
            axis_values,
            dict(enumerate(scene.dims.axis_labels)),
            initial_slice_indices=initial_slice_indices(selection, axis_values),
            initial_displayed_axes=getattr(selection, "displayed_axes", ()),
            slider_axes=scene.slider_axes,
            thickness_axes=thickness_axes(scene),
            initial_thickness=getattr(selection, "thickness", None),
            axes_2d=axes_2d,
            axes_3d=axes_3d,
        )

    def _make_slider(
        self, axis: int, spec: AxisValues, label: str, value: float | None
    ) -> SliderRow:
        common = {
            "on_begin": self._editor.begin_drag,
            "on_end": self._end_drag,
            "wheel": True,
            "width": self._label_width,
        }

        def on_change(_value: float, axis: int = axis) -> None:
            self._on_moved(axis)

        if isinstance(spec, DiscreteAxisValues):
            # The slider moves over the positions of the values.
            def text(position: float) -> str:
                position = round(position)
                if spec.labels is not None:
                    return spec.labels[position]
                return f"{spec.values[position]:g}"

            def position_of(world: float) -> float:
                return nearest_value_index(spec.values, world)

            return SliderRow(
                label,
                position_of(spec.values[0] if value is None else value),
                0,
                len(spec.values) - 1,
                on_change,
                step=1,
                whole_steps=True,
                text=text,
                typed=position_of,
                **common,
            )
        return SliderRow(
            label,
            spec.min if value is None else value,
            spec.min,
            spec.max,
            on_change,
            step=spec.step_size,
            text=lambda world: format_number(world, spec.decimals),
            **common,
        )

    def _make_thickness(self, axis: int, spec: AxisValues, value: float) -> NumberRow:
        discrete = isinstance(spec, DiscreteAxisValues)
        decimals = THICKNESS_DECIMALS if discrete else spec.decimals

        def on_change(value: float, stepped: bool) -> None:
            self._editor.set_thickness({axis: value}, interactive=stepped)

        row = NumberRow(
            "+/-",
            value,
            on_change,
            low=0.0,
            step=1.0 if discrete else spec.step_size,
            text=lambda world: format_number(world, decimals),
            width=5,
        )
        row.styles.width = 18
        row.styles.margin = (0, 0, 0, 1)
        return row

    # -- the contract of a control -----------------------------------------------

    @property
    def widget(self) -> Vertical:
        """The Textual widget."""
        return self._widget

    @property
    def has_toggle(self) -> bool:
        """Whether it offers a 2D/3D toggle."""
        return self._toggle is not None

    @property
    def toggle_axes(self) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        """``(axes_2d, axes_3d)`` of the 2D/3D toggle, or ``None`` without one."""
        return self._editor.toggle_axes

    def current_index(self) -> dict[int, float]:
        """The world position of every slider, hidden ones too."""
        return {axis: self._world_value(axis) for axis in self._sliders}

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """One dims and one slider-axes subscription, both by scene."""
        return self._editor.subscription_specs(
            self._on_dims_changed, self._on_slider_axes_changed
        )

    def close(self) -> None:
        """Unsubscribe from the bus, and leave the app."""
        if self._wait is not None:
            self._wait.cancel()
            self._wait = None
        self._editor.end_drag()
        self.closed.emit()
        discard(self._widget)

    # -- model -> widget ---------------------------------------------------------

    def _on_dims_changed(self, event: DimsChangedEvent) -> None:
        self._editor.on_changed(event)

    def _on_slider_axes_changed(self, event: SliderAxesChangedEvent) -> None:
        self._editor.on_slider_axes_changed(event)

    def _show_positions(
        self, positions: Mapping[int, float], thickness: Mapping[int, float]
    ) -> None:
        for axis, slider in self._sliders.items():
            value = positions.get(axis)
            if value is None:
                continue
            spec = self._axis_values[axis]
            if isinstance(spec, DiscreteAxisValues):
                value = nearest_value_index(spec.values, value)
            slider.show(value)
        for axis, row in self._thickness.items():
            row.show(float(thickness.get(axis, 0.0)))

    def _show_displayed(self, displayed_axes: tuple[int, ...]) -> None:
        self._show_rows()
        if self._toggle is not None:
            self._toggle.show(toggle_label(displayed_axes))

    def _show_slider_axes(self, slider_axes: tuple[int, ...]) -> None:
        self._slider_axes = slider_axes
        self._show_rows()

    def _show_rows(self) -> None:
        for axis, row in self._rows.items():
            wanted = self._slider_axes is None or axis in self._slider_axes
            row.display = wanted and axis not in self._editor.displayed_axes

    # -- widget -> model ---------------------------------------------------------

    def _world_value(self, axis: int) -> float:
        spec, value = self._axis_values[axis], self._sliders[axis].value
        return spec.values[round(value)] if hasattr(spec, "values") else value

    def _on_moved(self, axis: int) -> None:
        """Send now, and then at most once per wait; the last one always."""
        self._moved.add(axis)
        if self._wait is None:
            self._send_moved()

    def _send_moved(self) -> None:
        self._wait = None
        if not self._moved:
            return
        # Armed first: an edit that fails must not stop the next ones.
        self._wait = viewer_loop().call_later(
            DIMS_SLIDER_THROTTLE_MS / 1000, self._send_moved
        )
        moved, self._moved = sorted(self._moved), set()
        self._editor.set_positions({axis: self._world_value(axis) for axis in moved})

    def _end_drag(self) -> None:
        # The final position first: the end plans in full, for that position.
        if self._moved:
            if self._wait is not None:
                self._wait.cancel()
            self._send_moved()
        self._editor.end_drag()
