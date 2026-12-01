# Writing a widget

A widget changes the model by sending a request, and keeps itself up to date
by subscribing to the event the change causes. It never holds the
controller: [`CellierController.connect_widget`](controller.md#cellier.CellierController.connect_widget)
wires it. Every built-in [Qt](gui_qt.md) and [anywidget](gui_anywidget.md)
control works this way, so a widget you write takes part like one of them.

## How a widget talks to the controller

A widget is any object with the members of
[`WidgetView`](#cellier.gui.WidgetView): an id, two psygnal signals, the
toolkit element to show, the list of events it wants, and `close()`.

1. **The user changes a value.** The widget emits a request, one of the
   [`*UpdateEvent` types](#requests), on its `changed` signal, with its
   `widget_id` as `source_id`.
2. **The controller makes the change.** `connect_widget` connected `changed`
   to [`incoming_events`](controller.md#cellier.CellierController.incoming_events),
   which hands the request to the matching controller method:
   `AppearanceUpdateEvent` to `update_appearance_field`, and so on (the
   table [below](#which-request-for-which-change)).
3. **The change comes back.** The controller emits the changed event, such as
   `AppearanceChangedEvent`, to every subscriber, the widget included. It
   carries the request's `source_id`, so the widget that made the edit can
   skip it. A change made anywhere else (in code, by another widget, by
   assigning the model) arrives the same way, with another id, and the
   widget shows it.
4. **The widget closes.** It emits `closed`, and the controller removes every
   subscription registered under its `widget_id`.

## Example

A spin box for the opacity of one visual, in Qt:

```python
from uuid import UUID, uuid4

from psygnal import Signal
from qtpy.QtWidgets import QDoubleSpinBox

from cellier.events import (
    AppearanceChangedEvent,
    AppearanceUpdateEvent,
    SubscriptionSpec,
)


class OpacitySpinBox:
    """A spin box that sets one visual's opacity."""

    changed = Signal(object)
    closed = Signal()

    def __init__(self, visual_id: UUID, opacity: float) -> None:
        self.widget_id = uuid4()
        self._visual_id = visual_id
        self._spin = QDoubleSpinBox()
        self._spin.setRange(0.0, 1.0)
        self._spin.setSingleStep(0.1)
        self._spin.setValue(opacity)
        self._spin.valueChanged.connect(self._on_user_edit)

    @property
    def widget(self) -> QDoubleSpinBox:
        return self._spin

    def subscription_specs(self) -> list[SubscriptionSpec]:
        return [
            SubscriptionSpec(
                AppearanceChangedEvent, self._on_model_changed, entity_id=self._visual_id
            )
        ]

    def close(self) -> None:
        self._spin.close()
        self.closed.emit()

    def _on_user_edit(self, value: float) -> None:
        self.changed.emit(
            AppearanceUpdateEvent(self.widget_id, self._visual_id, "opacity", value)
        )

    def _on_model_changed(self, event: AppearanceChangedEvent) -> None:
        if event.source_id == self.widget_id or event.field_name != "opacity":
            return
        self._spin.blockSignals(True)
        self._spin.setValue(event.new_value)
        self._spin.blockSignals(False)
```

Build it with the visual's current value and wire it:

```python
points = viewer.add_points(store)

opacity = OpacitySpinBox(points.id, points.appearance.opacity)
viewer.controller.connect_widget(
    opacity, subscription_specs=opacity.subscription_specs()
)
```

Then put `opacity.widget` in your window. The
[canvas builders](convenience.md#canvas-builders) give you the canvas to lay
out beside it.

Three things in the example matter for every widget:

- **Skip your own edits.** `_on_model_changed` returns when `source_id` is
  the widget's own id. The widget already shows the value it sent.
- **Do not send a request back.** Setting the spin box from a changed event
  would fire `valueChanged` and send the same value as a new request. Block
  the toolkit's signals while you set it (`blockSignals` in Qt; in an
  anywidget, set a flag that your observer checks).
- **Scope the subscription.** `entity_id` is the event's routing key (here
  the visual's id). Without it the widget receives every visual's
  appearance changes.

A widget that only sends requests has nothing to subscribe to: return an
empty list from `subscription_specs()`, or call `connect_widget(widget)`
without specs.

### In a notebook

Derive a notebook widget from
[`CellierAnyWidget`](gui_anywidget.md#cellier.gui.anywidget.CellierAnyWidget)
instead of `anywidget.AnyWidget`:

```python
import traitlets
from cellier.gui.anywidget import CellierAnyWidget


class OpacitySlider(CellierAnyWidget):
    _esm = "..."
    value = traitlets.Float(1.0).tag(sync=True)
```

A controller may only be used from the thread its viewer runs on, and
JupyterLab delivers a widget's messages on another one. `CellierAnyWidget`
handles them on the viewer's thread, so an observer may emit `changed`
straight away.

### When a request is refused

The controller method that handles a request validates it, so a bad value or
an unknown field raises. Through a widget's `changed.emit` the error arrives
as psygnal's `EmitLoopError`, with the original error (often a pydantic
`ValidationError`) as its cause. Nothing changes and no changed event is
emitted. Clamp values in the widget (the spin box's range above) so the user
cannot send one.

### Sending a request without a widget

Code that is not a widget can emit a request on `incoming_events` directly,
or call the controller method that handles it. Both are the same change:

```python
from cellier.events import AppearanceUpdateEvent

controller.incoming_events.emit(
    AppearanceUpdateEvent(my_id, visual.id, "opacity", 0.5)
)
controller.update_appearance_field(visual.id, "opacity", 0.5, source_id=my_id)
```

## Which request for which change

Subscribe to the changed event in the last column to keep a widget in step.

| Request | Controller method | Changed event |
|---------|-------------------|---------------|
| `AppearanceUpdateEvent` | `update_appearance_field` | `AppearanceChangedEvent` (`VisualVisibilityChangedEvent` for `visible`) |
| `SingleAppearanceUpdateEvent` | `update_single_appearance_field` | `SingleAppearanceChangedEvent` |
| `ChannelAppearanceUpdateEvent` | `update_channel_appearance_field` | `ChannelAppearanceChangedEvent` |
| `ImageCompositeUpdateEvent` | `set_image_composite` | `ImageCompositeChangedEvent` |
| `GaussianSplatHighlightUpdateEvent` | `set_gaussian_splat_highlight` | `GaussianSplatHighlightChangedEvent` |
| `GaussianSplatContrastFitUpdateEvent` | `fit_gaussian_splat_contrast` | `ChannelAppearanceChangedEvent`, `GaussianSplatHighlightChangedEvent` |
| `AABBUpdateEvent` | `update_aabb_field` | `AABBChangedEvent` |
| `VisualRenderUpdateEvent` | `update_visual_render_field` | `VisualRenderChangedEvent` |
| `LoadingConfigUpdateEvent` | `set_loading_config` | `LoadingConfigChangedEvent` |
| `LodConfigUpdateEvent` | `set_lod_config` | `LodConfigChangedEvent` |
| `MeshSectionUpdateEvent` | `update_section_field` | `MeshSectionChangedEvent` |
| `TrailUpdateEvent` | `update_visual_trail` | `TrailChangedEvent` |
| `ClippingPlanesUpdateEvent` | `set_clipping_planes` | `ClippingPlanesChangedEvent` |
| `RenderPlanesUpdateEvent` | `set_render_planes` | `RenderPlanesChangedEvent` |
| `PlaneGizmoUpdateEvent` | `add_clipping_plane_gizmo`, `add_render_plane_gizmo`, `remove_plane_gizmo` | `PlaneGizmoChangedEvent` |
| `DimsUpdateEvent` | `update_slice_indices`, `update_thickness`, `update_displayed_axes` | `DimsChangedEvent` |
| `DimsInteractionUpdateEvent` | `begin_dims_interaction`, `end_dims_interaction` | `DimsInteractionEvent` |
| `SliderOverrideUpdateEvent` | `set_slider_override` | `SliderAxesChangedEvent` |
| `BackgroundUpdateEvent` | `update_background_field` | `BackgroundChangedEvent` |
| `OverlayUpdateEvent` | `update_overlay_field` | `OverlayChangedEvent` |
| `RenderConfigUpdateEvent` | `update_render_config_field` | `RenderConfigChangedEvent` |

The methods are on [`CellierController`](controller.md) and the changed
events on the [events page](events.md).

## The widget contract

::: cellier.gui.WidgetView
::: cellier.events.SubscriptionSpec

## Requests

### Visuals

::: cellier.events.AppearanceUpdateEvent
::: cellier.events.SingleAppearanceUpdateEvent
::: cellier.events.ChannelAppearanceUpdateEvent
::: cellier.events.ImageCompositeUpdateEvent
::: cellier.events.GaussianSplatHighlightUpdateEvent
::: cellier.events.GaussianSplatContrastFitUpdateEvent
::: cellier.events.AABBUpdateEvent
::: cellier.events.VisualRenderUpdateEvent
::: cellier.events.LoadingConfigUpdateEvent
::: cellier.events.LodConfigUpdateEvent
::: cellier.events.MeshSectionUpdateEvent
::: cellier.events.TrailUpdateEvent

### Planes

::: cellier.events.ClippingPlanesUpdateEvent
::: cellier.events.RenderPlanesUpdateEvent
::: cellier.events.PlaneGizmoUpdateEvent

### Dims

::: cellier.events.DimsUpdateEvent
::: cellier.events.DimsInteractionUpdateEvent
::: cellier.events.SliderOverrideUpdateEvent

### Scenes, overlays and rendering

::: cellier.events.BackgroundUpdateEvent
::: cellier.events.OverlayUpdateEvent
::: cellier.events.RenderConfigUpdateEvent
