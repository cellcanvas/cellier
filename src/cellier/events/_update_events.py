"""Requests to change the model, sent to ``CellierController.incoming_events``.

Widgets emit these on their ``changed`` signal, which
``CellierController.connect_widget`` connects to ``incoming_events.emit``.
The controller hands each one to the matching ``update_*`` or ``set_*``
method, keeping ``source_id``, so the changed event that follows carries the
sender's id.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable
    from uuid import UUID


class AppearanceUpdateEvent(NamedTuple):
    """Request to set one field on a visual's ``appearance``.

    Handled by `CellierController.update_appearance_field`, which emits
    ``AppearanceChangedEvent`` (``VisualVisibilityChangedEvent`` for
    ``visible``).  An image visual's appearance is per channel: use
    ``SingleAppearanceUpdateEvent`` or ``ChannelAppearanceUpdateEvent``
    for it.  Setting ``render_mode`` to ``"plane"`` through this request
    also gives a visual with no render plane a centred one, so a control
    that picks the mode never blanks the visual; assigning the mode in
    code does not.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The visual to change.
    field : str
        The appearance field, e.g. ``"opacity"``.
    value : Any
        The new value.
    """

    source_id: UUID
    visual_id: UUID
    field: str
    value: Any


class DimsUpdateEvent(NamedTuple):
    """Request to move slice positions, change thickness or switch displayed axes.

    Set the fields you want to change and leave the others ``None``.
    ``slice_indices`` and ``thickness`` are **merged** into the scene's, so
    they name only the axes that changed.  Every axis keeps a position
    whatever is displayed, so a 2D/3D switch sends ``displayed_axes`` alone.
    Handled by `CellierController.update_slice_indices`,
    `CellierController.update_thickness` and
    `CellierController.update_displayed_axes`; each emits
    ``DimsChangedEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    scene_id : UUID
        The scene to change.
    slice_indices : dict[int, float] or None
        World axis index to world position, for the axes that moved, or
        ``None`` to leave every position unchanged.
    displayed_axes : tuple[int, ...] or None
        The world axis indices to display, or ``None`` to leave them
        unchanged.
    interactive : bool
        Whether the position or thickness change is a tick of a drag (a
        slider being moved, a thickness box stepped).  GUI sliders and
        thickness steps pass ``True``.  The default, ``False``, is a jump,
        which loads in full at once.
    thickness : dict[int, float] or None
        World axis index to half-thickness in world units, for the axes
        whose thickness changed, or ``None`` to leave every thickness
        unchanged.
    """

    source_id: UUID
    scene_id: UUID
    slice_indices: dict[int, float] | None
    displayed_axes: tuple[int, ...] | None
    interactive: bool = False
    thickness: dict[int, float] | None = None


class DimsInteractionUpdateEvent(NamedTuple):
    """Request to begin or end a dims interaction on a scene.

    A slider sends ``"begin"`` when it is pressed and ``"end"`` when it is
    released, so a scrub ends on release instead of waiting for the
    sliders to settle.  The press may arrive after the first tick; nothing
    depends on the order.  Handled by
    `CellierController.begin_dims_interaction` and
    `CellierController.end_dims_interaction`, which emit
    ``DimsInteractionEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
        One interaction is counted per sender.
    scene_id : UUID
        The scene being scrubbed.
    phase : "begin" or "end"
        Whether the interaction starts or ends.
    """

    source_id: UUID
    scene_id: UUID
    phase: Literal["begin", "end"]


class SliderOverrideUpdateEvent(NamedTuple):
    """Request to force a world axis's slider shown or hidden, or clear that.

    Handled by `CellierController.set_slider_override`, which emits
    ``SliderAxesChangedEvent`` when the axes with sliders change.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    scene_id : UUID
        The scene to change.
    axis : int
        The world axis index.
    value : bool or None
        ``True`` shows the axis's slider, ``False`` hides it, ``None``
        returns the axis to automatic.
    """

    source_id: UUID
    scene_id: UUID
    axis: int
    value: bool | None


class MeshSectionUpdateEvent(NamedTuple):
    """Request to set one field of a mesh visual's ``section`` config.

    Handled by `CellierController.update_section_field`, which emits
    ``MeshSectionChangedEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The mesh visual to change.
    field : str
        A ``MeshSectionConfig`` field, e.g. ``"outline"``.
    value : Any
        The new value.
    """

    source_id: UUID
    visual_id: UUID
    field: str
    value: Any


class AABBUpdateEvent(NamedTuple):
    """Request to set one field of a visual's bounding box (``aabb``).

    Handled by `CellierController.update_aabb_field`, which emits
    ``AABBChangedEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The visual to change.
    field : str
        An ``AABBParams`` field, e.g. ``"enabled"``.
    value : Any
        The new value.
    """

    source_id: UUID
    visual_id: UUID
    field: str
    value: Any


class OverlayUpdateEvent(NamedTuple):
    """Request to set one field on a canvas or scene overlay.

    The controller finds the overlay by id, whichever canvas or scene holds
    it.  Handled by `CellierController.update_overlay_field`, which emits
    ``OverlayChangedEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    overlay_id : UUID
        The overlay to change.
    field : str
        Dotted path on the overlay model, e.g. ``"visible"`` or
        ``"appearance.color"``.
    value : Any
        The new value.
    """

    source_id: UUID
    overlay_id: UUID
    field: str
    value: Any


class ChannelAppearanceUpdateEvent(NamedTuple):
    """Request to set one field on one channel of an image visual.

    Handled by `CellierController.update_channel_appearance_field`, which
    emits ``ChannelAppearanceChangedEvent``.  ``render_mode`` is shared by
    all channels, so setting it on one sets it on every channel.  Setting
    it to ``"plane"`` through this request also gives a visual with no
    render plane a centred one, as for ``AppearanceUpdateEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The image visual to change.
    channel_index : int
        The key of the channel in ``visual.channels``.
    field : str
        The channel appearance field, e.g. ``"clim"``.
    value : Any
        The new value.
    """

    source_id: UUID
    visual_id: UUID
    channel_index: int
    field: str
    value: Any


class SingleAppearanceUpdateEvent(NamedTuple):
    """Request to set one field on an image visual's single-channel appearance.

    Handled by `CellierController.update_single_appearance_field`, which
    emits ``SingleAppearanceChangedEvent``.  Setting ``render_mode`` to
    ``"plane"`` through this request also gives a visual with no render
    plane a centred one, as for ``AppearanceUpdateEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The image visual to change.
    field : str
        A field of ``visual.single``, e.g. ``"clim"``.
    value : Any
        The new value.
    """

    source_id: UUID
    visual_id: UUID
    field: str
    value: Any


class ImageCompositeUpdateEvent(NamedTuple):
    """Request to switch an image visual between single and composite mode.

    Handled by `CellierController.set_image_composite`, which emits
    ``ImageCompositeChangedEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The image visual to change.
    composite : bool
        ``True`` for composite mode, ``False`` for single mode.
    """

    source_id: UUID
    visual_id: UUID
    composite: bool


class BackgroundUpdateEvent(NamedTuple):
    """Request to set one field on a scene's background.

    Handled by `CellierController.update_background_field`, which emits
    ``BackgroundChangedEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    scene_id : UUID
        The scene to change.
    field : str
        A ``BackgroundAppearance`` field, e.g. ``"top_color"``.
    value : Any
        The new value.
    """

    source_id: UUID
    scene_id: UUID
    field: str
    value: Any


class RenderConfigUpdateEvent(NamedTuple):
    """Request to set one field of a section of the render configuration.

    Handled by `CellierController.update_render_config_field`, which
    emits ``RenderConfigChangedEvent``.  The controller decides whether
    the change is a uniform write or a shader recompile, so a widget never
    has to know which.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    section : str
        The section to change: ``"outline"``, ``"ambient_occlusion"``,
        ``"temporal"`` or ``"reduce_canvas_resolution_while_moving"``.
    field : str
        Dotted path within the section, e.g. ``"power"`` or
        ``"selection.inward_thickness"`` (``OutlineConfig`` nests two layer
        models).
    value : Any
        The new value.
    """

    source_id: UUID
    section: str
    field: str
    value: Any


class VisualRenderUpdateEvent(NamedTuple):
    """Request to set one screen-space render setting of a visual.

    Handled by `CellierController.update_visual_render_field`, which
    emits ``VisualRenderChangedEvent`` and lists the fields it accepts.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The visual to change.
    field : str
        The setting, such as ``"outline.slot"``, ``"ambient_occlusion"``
        or ``"outline_depth_range"``.
    value : Any
        The new value.
    """

    source_id: UUID
    visual_id: UUID
    field: str
    value: Any


class LoadingConfigUpdateEvent(NamedTuple):
    """Request to set one ``ProgressiveLoadingConfig`` field of a visual.

    Only image, labels and Gaussian splat visuals load progressively
    (``render_config.loading``).  Handled by
    `CellierController.set_loading_config`, which merges the field into the
    visual's config, validates the result and emits
    ``LoadingConfigChangedEvent``.  An invalid value
    (``backstop_level=0``) raises rather than being corrected.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The visual to change.
    field : str
        A ``ProgressiveLoadingConfig`` field, e.g. ``"backstop_level"``.
    value : Any
        The new value.
    """

    source_id: UUID
    visual_id: UUID
    field: str
    value: Any


class LodConfigUpdateEvent(NamedTuple):
    """Request to set one ``GeometryLodConfig`` field of a visual.

    Only a multiscale mesh has a level-of-detail config (``visual.lod``).
    Handled by `CellierController.set_lod_config`, which merges the field
    into the visual's config, validates the result and emits
    ``LodConfigChangedEvent``.  ``coarse_level`` is fixed when the visual
    is added, so a request to change it raises.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The visual to change.
    field : str
        A ``GeometryLodConfig`` field, e.g. ``"camera_motion"``.
    value : Any
        The new value.
    """

    source_id: UUID
    visual_id: UUID
    field: str
    value: Any


class ClippingPlanesUpdateEvent(NamedTuple):
    """Request to replace a visual's clipping planes.

    Handled by `CellierController.set_clipping_planes`, which emits
    ``ClippingPlanesChangedEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The visual to change.
    clipping_planes : tuple[ClippingPlane, ...]
        The complete new tuple, not one plane, so adding, removing, moving
        and toggling are one kind of request.
    """

    source_id: UUID
    visual_id: UUID
    clipping_planes: Any


class RenderPlanesUpdateEvent(NamedTuple):
    """Request to replace a visual's render planes.

    Handled by `CellierController.set_render_planes`, which emits
    ``RenderPlanesChangedEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The image or labels visual to change.
    render_planes : tuple[RenderPlane, ...]
        The complete new tuple, not one plane, so adding, removing, moving
        and toggling are one kind of request.
    """

    source_id: UUID
    visual_id: UUID
    render_planes: Any


class PlaneGizmoUpdateEvent(NamedTuple):
    """Request to put a canvas's plane gizmo on a plane, or close it.

    Handled by `CellierController.add_clipping_plane_gizmo`,
    `CellierController.add_render_plane_gizmo` and
    `CellierController.remove_plane_gizmo`, which emit
    ``PlaneGizmoChangedEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The visual the plane belongs to.
    plane_id : UUID
        The ``id`` of the ``ClippingPlane`` or ``RenderPlane``.
    canvas_id : UUID
        The 3D canvas to draw the gizmo in.
    kind : str
        ``"clipping"`` or ``"render"``: which of the visual's tuples the
        plane is in.  Anything else raises ``ValueError``.
    enabled : bool
        ``True`` (default) opens a gizmo on the plane, replacing the
        canvas's current one.  ``False`` closes the canvas's gizmo if it is
        on this plane, and does nothing otherwise.
    """

    source_id: UUID
    visual_id: UUID
    plane_id: UUID
    canvas_id: UUID
    kind: str
    enabled: bool = True


class TrailUpdateEvent(NamedTuple):
    """Request to set or clear the trail window on one axis of a graph visual.

    Handled by `CellierController.update_visual_trail`, which emits
    ``TrailChangedEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The graph visual to change.
    axis : int
        The data axis index that ``GraphVisual.trail`` keys the window by.
    config : TrailConfig or None
        The complete ``TrailConfig`` for *axis*, or ``None`` to remove the
        window on that axis.  A whole config rather than one field, so one
        request can both switch a window on and say what it looks like.
        Pass a config no other visual holds: the controller may adopt the
        object.
    """

    source_id: UUID
    visual_id: UUID
    axis: int
    config: Any


class GaussianSplatHighlightUpdateEvent(NamedTuple):
    """Request to replace a Gaussian splat visual's highlight.

    Handled by `CellierController.set_gaussian_splat_highlight`, which emits
    ``GaussianSplatHighlightChangedEvent``.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request: a widget passes its
        ``widget_id``.  The changed event the request causes carries it, so
        the sender can recognise its own edit and ignore it.
    visual_id : UUID
        The Gaussian splat visual to change.
    highlight : GaussianSplatHighlight or None
        The complete new highlight; ``None`` removes it.
    """

    source_id: UUID
    visual_id: UUID
    highlight: Any


class GaussianSplatContrastFitUpdateEvent(NamedTuple):
    """Request to set contrast limits from what is drawn now.

    Handled by `CellierController.fit_gaussian_splat_contrast`.  The changed
    events it causes carry the controller's id, not ``source_id``: the sender
    does not know the new limits and has to show them.

    Attributes
    ----------
    source_id : UUID
        The id of whoever makes the request.
    visual_ids : tuple[UUID, ...]
        Gaussian splat visuals that share their channels.  They get the same
        limits, measured over all their canvases together.
    percentile : float
        The percentile of the lit pixels that becomes the upper limit.
    """

    source_id: UUID
    visual_ids: tuple[UUID, ...]
    percentile: float


CellierUpdateEventTypes = (
    AppearanceUpdateEvent
    | DimsUpdateEvent
    | DimsInteractionUpdateEvent
    | SliderOverrideUpdateEvent
    | MeshSectionUpdateEvent
    | AABBUpdateEvent
    | OverlayUpdateEvent
    | ChannelAppearanceUpdateEvent
    | SingleAppearanceUpdateEvent
    | ImageCompositeUpdateEvent
    | BackgroundUpdateEvent
    | RenderConfigUpdateEvent
    | VisualRenderUpdateEvent
    | LoadingConfigUpdateEvent
    | LodConfigUpdateEvent
    | ClippingPlanesUpdateEvent
    | RenderPlanesUpdateEvent
    | PlaneGizmoUpdateEvent
    | TrailUpdateEvent
    | GaussianSplatHighlightUpdateEvent
    | GaussianSplatContrastFitUpdateEvent
)


class SubscriptionSpec(NamedTuple):
    """One changed event a widget wants to receive.

    A widget returns a list of these from ``subscription_specs()``, and
    `CellierController.connect_widget` subscribes each *handler* with the
    widget's ``widget_id`` as its owner, so the widget never holds the
    controller.

    Attributes
    ----------
    event_type : type
        The event class, e.g. ``AppearanceChangedEvent``.  Any event that
        `CellierController.subscribe` accepts.
    handler : Callable[..., None]
        Called with each event, usually a method of the widget.
    entity_id : UUID or None
        Receive only the events of this visual, scene, canvas or overlay
        (the event's routing key).  ``None`` (default) receives them all.
    weak : bool
        If ``True``, hold only a weak reference to *handler*, so the
        subscription does not keep the widget alive.  Not for lambdas.
        Default ``False``.
    """

    event_type: type
    handler: Callable[..., None]
    entity_id: UUID | None = None
    weak: bool = False
