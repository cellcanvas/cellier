"""Dims anywidget -- per-axis slice sliders plus an optional 2D/3D toggle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import traitlets
from psygnal import Signal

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
from cellier.gui._dims import (
    DisplayedAxesMemory,
    initial_slice_indices,
    scene_toggle_axes,
    thickness_axes,
)
from cellier.gui.anywidget._loop import CellierAnyWidget
from cellier.gui.anywidget._teardown import close_aux_widgets

if TYPE_CHECKING:
    from collections.abc import Mapping
    from uuid import UUID

    from cellier.gui._axis_values import AxisValues
    from cellier.scene.scene import Scene

_STATIC = Path(__file__).parent / "static"


class AnywidgetDimsPanel(CellierAnyWidget):
    """Renders per-axis slice sliders and an optional 2D/3D toggle button.

    ``CellierController.connect_widget`` wires it the same way as the Qt
    ``QtDimsControl``.
    The toggle button is included automatically when constructed with
    *axes_2d*/*axes_3d* (see `from_scene`), e.g. omitted for a scene
    with fewer than 3 axes.

    Construct via `from_scene`, then wire with:

        dims = AnywidgetDimsPanel.from_scene(scene, axis_values)
        controller.connect_widget(dims, subscription_specs=dims.subscription_specs())
    """

    _esm = _STATIC / "dims_panel.js"
    _css = _STATIC / "dims_panel.css"

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    slice_indices = traitlets.Dict().tag(sync=True)
    axis_labels = traitlets.Dict().tag(sync=True)
    axis_values = traitlets.Dict().tag(sync=True)
    """Axis index (str) to that axis's serialised ``AxisValues``."""

    discrete_index = traitlets.Dict().tag(sync=True)
    """Axis index (str) to the slider position of each discrete axis.

    Derived here from ``slice_indices`` whenever it changes, so the rule for
    which listed value a between-values position shows lives in Python
    (`nearest_value_index`) rather than being
    copied into ``dims_panel.js``.
    """

    displayed_axes = traitlets.List().tag(sync=True)
    slider_axes = traitlets.List(allow_none=True, default_value=None).tag(sync=True)
    """World axes that get a slider when not displayed; ``None`` means all.

    Read from ``scene.slider_axes`` and kept current by
    ``SliderAxesChangedEvent``.
    """

    thickness = traitlets.Dict().tag(sync=True)
    """Axis index (str) to that axis's half-thickness, in world units.

    One entry per axis that has a thickness box; 0 is a plane.  The scene's
    thickness is the only thickness in the slicing path.
    """

    thickness_axes = traitlets.List().tag(sync=True)
    """World axes whose slider row gets a "+/-" half-thickness box."""

    throttle_ms = traitlets.Int(DIMS_SLIDER_THROTTLE_MS).tag(sync=True)
    """How often a slider drag reaches the bus, in ms.

    Synced rather than hard-coded in the front end, so this panel and the
    Qt ``QtDimsControl`` coalesce drags at the same rate by default.
    """

    has_toggle = traitlets.Bool(False).tag(sync=True)
    label = traitlets.Unicode("").tag(sync=True)
    # Incremented by the JS click handler; observed on the Python side.
    _clicks = traitlets.Int(0).tag(sync=True)

    # Whether this panel holds a dims interaction scope: a slider is pressed
    # in the browser.  A class default, because ``close`` reads it and
    # ipywidgets closes a widget whose ``__init__`` raised.
    _scope_open = False

    def __init__(
        self,
        *,
        scene_id: UUID,
        axis_values: Mapping[int, AxisValues],
        axis_labels: dict,
        slice_indices: dict,
        displayed_axes: list | tuple = (),
        slider_axes: list | tuple | None = None,
        thickness_axes: list | tuple | None = None,
        thickness: Mapping[int, float] | None = None,
        axes_2d: tuple[int, ...] | None = None,
        axes_3d: tuple[int, ...] | None = None,
        **kwargs,
    ) -> None:
        has_toggle = axes_2d is not None and axes_3d is not None
        is_3d = len(displayed_axes) == 3
        coerced = coerce_axis_values(axis_values)
        slices = {str(k): float(v) for k, v in slice_indices.items()}
        # ``None`` gives every axis a box, as a panel built by hand expects.
        boxed = (
            [int(a) for a in coerced]
            if thickness_axes is None
            else [int(a) for a in thickness_axes if int(a) in coerced]
        )
        given = {int(k): float(v) for k, v in (thickness or {}).items()}
        super().__init__(
            thickness={str(a): given.get(a, 0.0) for a in boxed},
            thickness_axes=boxed,
            slice_indices=slices,
            axis_labels={str(k): str(v) for k, v in axis_labels.items()},
            axis_values={
                str(k): spec.model_dump(mode="json") for k, spec in coerced.items()
            },
            discrete_index=_discrete_positions(coerced, slices),
            displayed_axes=[int(a) for a in displayed_axes],
            slider_axes=None if slider_axes is None else [int(a) for a in slider_axes],
            has_toggle=has_toggle,
            label=("Switch to 2D" if is_3d else "Switch to 3D") if has_toggle else "",
            **kwargs,
        )
        self.widget_id = uuid4()
        self._scene_id = scene_id
        self._axis_values = coerced
        self._applying = False
        # What the toggle goes back to; ``None`` when there is no toggle.
        self._axes_memory: DisplayedAxesMemory | None = None
        if axes_2d is not None and axes_3d is not None:
            self._axes_memory = DisplayedAxesMemory(axes_2d, axes_3d)
            self._axes_memory.observe(displayed_axes)
        # The displayed axes the model last reported while a toggle's emit was
        # in flight, or ``None`` if it reported none; see ``_on_toggle_click``.
        self._model_displayed_during_toggle: tuple[int, ...] | None = None

        self.observe(self._on_slice_indices, names="slice_indices")
        self.observe(self._on_thickness, names="thickness")
        self.observe(self._on_toggle_click, names="_clicks")
        self.on_msg(self._on_custom_message)

    @classmethod
    def from_scene(
        cls,
        scene: Scene,
        axis_values: Mapping[int, AxisValues],
    ) -> AnywidgetDimsPanel:
        """Build a dims panel from a live scene.

        Includes the 2D/3D toggle when the scene declares both render modes
        *and* has an axis to add to a 2D view.  It starts from the scene's
        displayed axes; the mode not shown yet gets a default.  From 2D, the
        3D set adds the last remaining ``"space"`` axis in world order (any
        remaining axis when no space axis is left); from 3D, the 2D set is
        the last two displayed axes in world order.  The default is replaced
        once the scene has shown that mode.  A scene that
        renders only one way -- each panel of an ``OrthoViewer`` -- gets no
        toggle, because there is nothing to switch to.
        """
        axis_values = coerce_axis_values(axis_values)
        axis_labels_list = scene.dims.axis_labels
        axis_labels = dict(enumerate(axis_labels_list))
        selection = scene.dims.selection

        axes_2d, axes_3d = scene_toggle_axes(scene)

        return cls(
            scene_id=scene.id,
            axis_values=axis_values,
            axis_labels=axis_labels,
            slice_indices=initial_slice_indices(selection, axis_values),
            displayed_axes=getattr(selection, "displayed_axes", ()),
            slider_axes=scene.slider_axes,
            thickness_axes=thickness_axes(scene),
            thickness=getattr(selection, "thickness", None),
            axes_2d=axes_2d,
            axes_3d=axes_3d,
        )

    @property
    def widget(self) -> AnywidgetDimsPanel:
        return self

    def subscription_specs(self) -> list[SubscriptionSpec]:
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

    def close(self) -> None:
        """Unsubscribe from the bus and release the widget.

        ``closed`` tells the controller to drop this widget's subscriptions;
        the rest actually releases the widget.  Both are needed:
        ``ipywidgets`` holds every widget, and every widget's ``layout``, in a
        process-global table that only ``close()`` clears.
        """
        self._end_scope()
        self.closed.emit()
        close_aux_widgets(self)
        super().close()

    # ------------------------------------------------------------------
    # model -> widget
    # ------------------------------------------------------------------

    def _on_dims_changed(self, event: DimsChangedEvent) -> None:
        selection = event.dims_state.selection
        self._model_displayed_during_toggle = tuple(selection.displayed_axes)
        # Slider values are skipped on our own echo: a drag has moved on
        # since it sent them.  The positions ride on the event rather than on
        # ``dims_state``: the render layer takes the region instead, but a
        # slider that something else moved still has to resync.
        if event.source_id != self.widget_id:
            new_slices = dict(self.slice_indices)
            for axis, value in event.slice_indices.items():
                new_slices[str(axis)] = float(value)
            self._set_field("slice_indices", new_slices)
            model_thickness = getattr(selection, "thickness", None) or {}
            self._set_field(
                "thickness",
                {
                    str(axis): float(model_thickness.get(int(axis), 0.0))
                    for axis in self.thickness_axes
                },
            )
        # The displayed axes are applied even from our own echo: the event is
        # the model's state, and applying it twice is harmless.
        self._apply_displayed(tuple(selection.displayed_axes))

    def _on_slider_axes_changed(self, event: SliderAxesChangedEvent) -> None:
        self._set_field("slider_axes", [int(a) for a in event.slider_axes])

    def _apply_displayed(self, displayed_axes: tuple[int, ...]) -> None:
        """Hide *displayed_axes*' sliders and label the toggle for the other mode.

        Also records the set as the one the toggle returns to for its mode.
        """
        if self._axes_memory is not None:
            self._axes_memory.observe(displayed_axes)
        self._set_field("displayed_axes", [int(a) for a in displayed_axes])
        if self.has_toggle:
            is_3d = len(displayed_axes) == 3
            self.label = "Switch to 2D" if is_3d else "Switch to 3D"

    def _set_field(self, name: str, value) -> None:
        self._applying = True
        try:
            setattr(self, name, value)
        finally:
            self._applying = False

    # ------------------------------------------------------------------
    # widget -> model
    # ------------------------------------------------------------------

    def _on_slice_indices(self, change) -> None:
        # Refreshed for every change, from JS or from the bus, so a discrete
        # slider always shows the value nearest to the current position.
        self.discrete_index = _discrete_positions(self._axis_values, self.slice_indices)
        if self._applying:
            return
        old = change.get("old") or {}
        # Only the axes that moved: ``update_slice_indices`` merges.
        updates = {
            int(axis): float(value)
            for axis, value in (change.get("new") or {}).items()
            if axis not in old or float(old[axis]) != float(value)
        }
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

    def _on_thickness(self, change) -> None:
        """Submit the half-thicknesses a box in the browser changed."""
        if self._applying:
            return
        old = change.get("old") or {}
        # Only the axes that changed: the controller merges.
        updates = {
            int(axis): float(value)
            for axis, value in (change.get("new") or {}).items()
            if axis not in old or float(old[axis]) != float(value)
        }
        if not updates:
            return
        self.changed.emit(
            DimsUpdateEvent(
                source_id=self.widget_id,
                scene_id=self._scene_id,
                slice_indices=None,
                displayed_axes=None,
                thickness=updates,
            )
        )

    def _on_custom_message(self, _widget, content, _buffers) -> None:
        """Handle the slider press and release messages from the browser.

        ``{"type": "interaction", "phase": "begin"}`` opens this panel's dims
        interaction scope.  ``{"type": "interaction", "phase": "end",
        "slice_indices": {...}}`` applies the final position and then closes
        it, so the scrub ends, and plans in full, on that position.

        The end message carries the position because a custom message can
        overtake the ``slice_indices`` sync sent before it.  The sync that
        arrives afterwards finds the position already applied and moves
        nothing.  A ``begin`` that arrives after the first ticks is harmless:
        slider ticks are interactive with or without a scope.
        """
        if isinstance(content, dict) and content.get("type") == "thickness":
            self._on_thickness_step(content)
            return
        if not isinstance(content, dict) or content.get("type") != "interaction":
            return
        phase = content.get("phase")
        if phase == "begin":
            self._begin_scope()
        elif phase == "end":
            final = {
                str(axis): float(value)
                for axis, value in (content.get("slice_indices") or {}).items()
            }
            if final:
                # Through the trait, so the observer submits what moved as an
                # interactive tick and the browser's model agrees.
                self.slice_indices = {**self.slice_indices, **final}
            self._end_scope()

    def _on_thickness_step(self, content: dict) -> None:
        """A thickness box was stepped: an interactive tick.

        ``{"type": "thickness", "axis": a, "value": v}`` from the spinner,
        an arrow key or the wheel.  Applied to the trait without submitting
        it again, and sent as a tick of a drag, which ends on stillness.
        """
        try:
            axis = int(content["axis"])
            value = max(0.0, float(content["value"]))
        except (KeyError, TypeError, ValueError):
            return
        self._applying = True
        try:
            self.thickness = {**self.thickness, str(axis): value}
        finally:
            self._applying = False
        self.changed.emit(
            DimsUpdateEvent(
                source_id=self.widget_id,
                scene_id=self._scene_id,
                slice_indices=None,
                displayed_axes=None,
                interactive=True,
                thickness={axis: value},
            )
        )

    def _begin_scope(self) -> None:
        if self._scope_open:
            return
        self._scope_open = True
        self.changed.emit(
            DimsInteractionUpdateEvent(
                source_id=self.widget_id, scene_id=self._scene_id, phase="begin"
            )
        )

    def _end_scope(self) -> None:
        if not self._scope_open:
            return
        self._scope_open = False
        self.changed.emit(
            DimsInteractionUpdateEvent(
                source_id=self.widget_id, scene_id=self._scene_id, phase="end"
            )
        )

    def _on_toggle_click(self, change) -> None:
        if self._axes_memory is None:
            return
        previous = tuple(int(a) for a in self.displayed_axes)
        target_displayed = self._axes_memory.toggle_target(previous)

        # Only ``displayed_axes`` is sent: every axis keeps its slice position
        # in the model whatever is displayed.  The panel moves itself *before*
        # the emit: the controller echoes the change stamped with our own
        # source_id, and a handler downstream of the change can fail.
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

    def _shown_value(self, axis: int, value: float) -> float:
        """The world value the slider for *axis* shows for position *value*."""
        spec = self._axis_values.get(axis)
        if isinstance(spec, DiscreteAxisValues):
            return spec.values[nearest_value_index(spec.values, value)]
        return value


def _discrete_positions(
    axis_values: Mapping[int, AxisValues], slice_indices: Mapping[str, float]
) -> dict[str, int]:
    """Slider position of every discrete axis that has a slice value."""
    return {
        str(axis): nearest_value_index(spec.values, float(slice_indices[str(axis)]))
        for axis, spec in axis_values.items()
        if isinstance(spec, DiscreteAxisValues) and str(axis) in slice_indices
    }
