"""Dims anywidget -- per-axis slice sliders plus an optional 2D/3D toggle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import traitlets
from psygnal import Signal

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
from cellier.gui.anywidget._loop import CellierAnyWidget
from cellier.gui.anywidget._teardown import close_aux_widgets

if TYPE_CHECKING:
    from collections.abc import Mapping
    from uuid import UUID

    from cellier.events import (
        DimsChangedEvent,
        SliderAxesChangedEvent,
        SubscriptionSpec,
    )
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

    # A class default, because ``close`` reads it and ipywidgets closes a
    # widget whose ``__init__`` raised.
    _editor: DimsEditor | None = None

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
            label=toggle_label(displayed_axes) if has_toggle else "",
            **kwargs,
        )
        self.widget_id = uuid4()
        self._axis_values = coerced
        self._applying = False
        self._editor = DimsEditor(
            scene_id,
            [int(a) for a in displayed_axes],
            (axes_2d, axes_3d) if has_toggle else None,
            self.widget_id,
            self.changed.emit,
            self._show_positions,
            self._show_displayed,
            self._show_slider_axes,
        )

        self.observe(self._on_slice_indices, names="slice_indices")
        self.observe(self._on_thickness, names="thickness")
        self.observe(self._on_toggle_click, names="_clicks")
        self.on_msg(self._on_custom_message)

    @classmethod
    def from_scene(
        cls,
        scene: Scene,
        axis_values: Mapping[int, AxisValues],
        *,
        toggle_axes: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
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

        *toggle_axes*, from a panel this one replaces, is used instead of the
        defaults.
        """
        axis_values = coerce_axis_values(axis_values)
        axis_labels_list = scene.dims.axis_labels
        axis_labels = dict(enumerate(axis_labels_list))
        selection = scene.dims.selection

        axes_2d, axes_3d = toggle_axes or scene_toggle_axes(scene)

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

    @property
    def toggle_axes(self) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        """``(axes_2d, axes_3d)`` of the 2D/3D toggle, or ``None`` without one."""
        return self._editor.toggle_axes

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """One dims and one slider-axes subscription, both by scene."""
        return self._editor.subscription_specs(
            self._on_dims_changed, self._on_slider_axes_changed
        )

    def close(self) -> None:
        """Unsubscribe from the bus and release the widget.

        ``closed`` tells the controller to drop this widget's subscriptions;
        the rest actually releases the widget.  Both are needed:
        ``ipywidgets`` holds every widget, and every widget's ``layout``, in a
        process-global table that only ``close()`` clears.
        """
        if self._editor is not None:
            self._editor.end_drag()
        self.closed.emit()
        close_aux_widgets(self)
        super().close()

    # ------------------------------------------------------------------
    # model -> widget
    # ------------------------------------------------------------------

    def _on_dims_changed(self, event: DimsChangedEvent) -> None:
        self._editor.on_changed(event)

    def _on_slider_axes_changed(self, event: SliderAxesChangedEvent) -> None:
        self._editor.on_slider_axes_changed(event)

    def _show_positions(
        self, positions: Mapping[int, float], thickness: Mapping[int, float]
    ) -> None:
        moved = {str(axis): float(value) for axis, value in positions.items()}
        self._set_field("slice_indices", {**self.slice_indices, **moved})
        self._set_field(
            "thickness",
            {
                str(axis): float(thickness.get(int(axis), 0.0))
                for axis in self.thickness_axes
            },
        )

    def _show_displayed(self, displayed_axes: tuple[int, ...]) -> None:
        """Hide *displayed_axes*' sliders and label the toggle for the other mode."""
        self._set_field("displayed_axes", [int(a) for a in displayed_axes])
        if self.has_toggle:
            self.label = toggle_label(displayed_axes)

    def _show_slider_axes(self, slider_axes: tuple[int, ...]) -> None:
        self._set_field("slider_axes", [int(a) for a in slider_axes])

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
        self._editor.set_positions(_changed_axes(change))

    def _on_thickness(self, change) -> None:
        """Submit the half-thicknesses a box in the browser changed."""
        if self._applying:
            return
        self._editor.set_thickness(_changed_axes(change), interactive=False)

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
            self._editor.begin_drag()
        elif phase == "end":
            final = {
                str(axis): float(value)
                for axis, value in (content.get("slice_indices") or {}).items()
            }
            if final:
                # Through the trait, so the observer submits what moved as an
                # interactive tick and the browser's model agrees.
                self.slice_indices = {**self.slice_indices, **final}
            self._editor.end_drag()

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
        self._set_field("thickness", {**self.thickness, str(axis): value})
        self._editor.set_thickness({axis: value}, interactive=True)

    def _on_toggle_click(self, _change) -> None:
        self._editor.toggle()

    def _shown_value(self, axis: int, value: float) -> float:
        """The world value the slider for *axis* shows for position *value*."""
        spec = self._axis_values.get(axis)
        if isinstance(spec, DiscreteAxisValues):
            return spec.values[nearest_value_index(spec.values, value)]
        return value


def _changed_axes(change: Mapping[str, Mapping[str, float]]) -> dict[int, float]:
    """The entries of a per-axis dict trait that a change added or altered."""
    old = change.get("old") or {}
    return {
        int(axis): float(value)
        for axis, value in (change.get("new") or {}).items()
        if axis not in old or float(old[axis]) != float(value)
    }


def _discrete_positions(
    axis_values: Mapping[int, AxisValues], slice_indices: Mapping[str, float]
) -> dict[str, int]:
    """Slider position of every discrete axis that has a slice value."""
    return {
        str(axis): nearest_value_index(spec.values, float(slice_indices[str(axis)]))
        for axis, spec in axis_values.items()
        if isinstance(spec, DiscreteAxisValues) and str(axis) in slice_indices
    }
