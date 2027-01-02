"""Toolkit-neutral half of the unified image control.

Both front ends draw the same control -- a shared section, a mode switch, a
single-mode page and a composite page -- and have to answer the same questions
about it: what it starts with, which bus event a change to each field rides
on, and how a model value is shown.  Those answers live here once.

`ImageControlsEditor` is the half of the control that is the same in every
toolkit.  Nothing here imports a toolkit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cellier._weak_callback import weak_callback
from cellier.events import (
    AppearanceChangedEvent,
    AppearanceUpdateEvent,
    ChannelAppearanceChangedEvent,
    ChannelAppearanceUpdateEvent,
    DimsChangedEvent,
    ImageCompositeChangedEvent,
    ImageCompositeUpdateEvent,
    SingleAppearanceChangedEvent,
    SingleAppearanceUpdateEvent,
    VisualVisibilityChangedEvent,
)
from cellier.gui._appearance_fields import group_specs, selectable_field_values
from cellier.gui._colormap_util import colormap_to_str

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from uuid import UUID

    from cellier.events import SubscriptionSpec

#: Shared-section fields, in display order.  The depth row and the projection
#: rows are shown only when the field list names them.
SHARED_FIELDS: tuple[str, ...] = (
    "visible",
    "depth_write",
    "transparency_mode",
    "interpolation",
    "target_bricks",
    "attenuation",
    "slab_projection",
    "projection_axes",
)

#: The projection fields: rows of the shared section, beside the render mode.
PROJECTION_FIELDS: tuple[str, ...] = ("slab_projection", "projection_axes")

#: What the projection-axis row shows for "no axis".
NO_PROJECTION_AXIS: str = "(none)"

#: The projection operators, in display order.
PROJECTION_OPS: tuple[str, ...] = ("none", "mip", "minip", "mean")

#: A MaskedImage's surface rows: the thickness and placement in 2D and 3D,
#: the projection along the normal in 3D only.
SURFACE_FIELDS: tuple[str, ...] = (
    "surface_thickness",
    "surface_placement",
    "surface_projection",
)

#: A MaskedImage's 2D band rows: the minimum width and the contour search's
#: rays and cap.
BAND_FIELDS: tuple[str, ...] = ("surface_min_width_px", "band_rays", "band_cap")

#: Fields each mode page shows, in display order.  A channel row adds
#: ``visible`` in front.  The surface and band rows are a MaskedImage's: no
#: other model carries them, so no other control shows them.
MODE_FIELDS: tuple[str, ...] = (
    "color_map",
    "clim",
    "opacity",
    "render_mode",
    "iso_threshold",
    *SURFACE_FIELDS,
    *BAND_FIELDS,
)

#: The shared transparency modes, with ``"auto"`` standing for ``None``.
TRANSPARENCY_CHOICES: tuple[str, ...] = (
    "auto",
    "blend",
    "add",
    "multiply",
    "weighted_blend",
    "weighted_solid",
)

INTERPOLATION_CHOICES: tuple[str, ...] = ("nearest", "linear")

#: Decimal places for the fraction-like fields (opacity, attenuation), on both
#: front ends.  Fixed, unlike the data-unit fields, which follow the config's
#: ``decimals``.
FRACTION_DECIMALS: int = 2

#: The shortest the contrast-limits and iso-threshold slider tracks may be, in
#: logical pixels, on both front ends.  Their number labels take most of a
#: narrow dock's width; the dock grows to keep this much track instead.
MIN_TRACK_WIDTH_PX: int = 120

#: Render modes that use the iso threshold.  The threshold row is shown only
#: for these, and only in 3D.
THRESHOLD_MODES: tuple[str, ...] = ("iso", "smooth_iso")

#: Render modes that use the attenuation coefficient.  The attenuation row is
#: shown only for these, and only in 3D.
ATTENUATION_MODES: tuple[str, ...] = ("attenuated_mip",)

#: Fields whose rows are shown only when the scene displays three dimensions:
#: a 2D slice ignores them.
THREE_D_FIELDS: tuple[str, ...] = ("render_mode", "iso_threshold", "attenuation")

#: Fields whose rows are shown only in 2D: a 3D view does not project.
TWO_D_FIELDS: tuple[str, ...] = PROJECTION_FIELDS

#: A MaskedImage's rows shown only in 3D: a 2D pixel shows its own value, so
#: nothing is projected, and only a 3D plan filters its target bricks.
MASKED_THREE_D_FIELDS: tuple[str, ...] = ("surface_projection", "target_bricks")

#: A MaskedImage's rows shown only in 2D: the band's.
MASKED_TWO_D_FIELDS: tuple[str, ...] = BAND_FIELDS

#: Every field whose row can hide, on either kind of image.
HIDEABLE_FIELDS: tuple[str, ...] = (
    *THREE_D_FIELDS,
    *TWO_D_FIELDS,
    *MASKED_THREE_D_FIELDS,
    *MASKED_TWO_D_FIELDS,
)

#: The integer fields' bounds on the control, ``(min, max)``.  The model's
#: own lower bound with an upper one the prototype found enough.
INT_FIELD_RANGES: dict[str, tuple[int, int]] = {
    "band_rays": (1, 64),
    "band_cap": (1, 128),
}

#: The minimum band width's control: ``(min, max, step)``, screen pixels.
MIN_WIDTH_RANGE: tuple[float, float, float] = (0.0, 8.0, 0.5)

#: A MaskedImage's label overrides: the contrast limits and the threshold are
#: in different images' units, so the labels say which.
MASKED_FIELD_LABELS: dict[str, str] = {
    "clim": "Contrast (value)",
    "iso_threshold": "Threshold (mask)",
}

#: The display dimensionalities a scene can have.
DISPLAY_DIMENSIONS: tuple[int, ...] = (2, 3)

#: The inbound events the control listens to, per driven visual.
INBOUND_EVENT_TYPES: tuple[type, ...] = (
    AppearanceChangedEvent,
    VisualVisibilityChangedEvent,
    SingleAppearanceChangedEvent,
    ChannelAppearanceChangedEvent,
    ImageCompositeChangedEvent,
)

FIELD_LABELS: dict[str, str] = {
    "visible": "Visible",
    "depth_write": "Writes depth",
    "transparency_mode": "Blending",
    "interpolation": "Interpolation",
    "target_bricks": "Load bricks",
    "attenuation": "Attenuation",
    "color_map": "Colormap",
    "clim": "Contrast",
    "opacity": "Opacity",
    "render_mode": "Render mode",
    "iso_threshold": "Threshold",
    "slab_projection": "Projection",
    "projection_axes": "Project along",
    "surface_thickness": "Thickness",
    "surface_placement": "Placement",
    "surface_projection": "Projection",
    "surface_min_width_px": "Min width (px)",
    "band_rays": "Band rays",
    "band_cap": "Band cap",
}

DEFAULT_COLORMAP_NAMES: list[str] = [
    "gray",
    "viridis",
    "plasma",
    "magma",
    "inferno",
    "cividis",
    "red",
    "green",
    "blue",
    "magenta",
    "cyan",
]


def validate_n_displayed_dimensions(value: Any) -> int:
    """Return *value* if it is a display dimensionality (2 or 3).

    Raises
    ------
    TypeError
        If *value* is not an int (``bool`` included).
    ValueError
        If *value* is not 2 or 3.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"n_displayed_dimensions must be an int, got {type(value).__name__}."
        )
    if value not in DISPLAY_DIMENSIONS:
        raise ValueError(f"n_displayed_dimensions must be 2 or 3, got {value}.")
    return value


def row_visible(
    field: str,
    render_modes: Iterable[str],
    n_displayed_dimensions: int,
    *,
    masked: bool = False,
) -> bool:
    """Whether a row of the image control is shown.

    Both front ends call this for every row that can hide, each time anything
    it depends on changes, rather than adjusting rows one trigger at a time.

    Parameters
    ----------
    field : str
        The row's field.
    render_modes : iterable of str
        The render modes the row serves: its page's mode, or every channel's
        for the composite page's shared attenuation row.
    n_displayed_dimensions : int
        How many dimensions the scene displays (2 or 3).
    masked : bool
        Whether the control drives a MaskedImage, whose threshold applies in
        2D as well (it places the contour band), whose projection along the
        normal is 3D only and whose band rows are 2D only.

    Returns
    -------
    bool
        ``render_mode`` rows are shown in 3D; ``iso_threshold`` rows in 3D for
        a mode in `THRESHOLD_MODES`, and in both on a MaskedImage;
        ``attenuation`` rows in 3D for a mode in `ATTENUATION_MODES`.
        On a MaskedImage the `MASKED_THREE_D_FIELDS` rows are shown in
        3D and the `MASKED_TWO_D_FIELDS` rows in 2D.  Every other row
        is always shown.
    """
    if masked:
        if field in MASKED_TWO_D_FIELDS:
            return n_displayed_dimensions == 2
        if field in MASKED_THREE_D_FIELDS:
            return n_displayed_dimensions == 3
        if field == "iso_threshold":
            return True
    if field in TWO_D_FIELDS:
        return n_displayed_dimensions == 2
    if field not in THREE_D_FIELDS:
        return True
    if n_displayed_dimensions != 3:
        return False
    if field == "iso_threshold":
        return any(mode in THRESHOLD_MODES for mode in render_modes)
    if field == "attenuation":
        return any(mode in ATTENUATION_MODES for mode in render_modes)
    return True


def displayed_dimensions(dims_state: Any) -> int | None:
    """How many dimensions *dims_state* displays; ``None`` if it does not say.

    A selection with no ``displayed_axes`` gives ``None``, and the control
    keeps what it had.
    """
    axes = getattr(getattr(dims_state, "selection", None), "displayed_axes", None)
    return None if axes is None else len(axes)


def display_seed(
    controller: Any, visual_ids: Iterable[UUID]
) -> tuple[tuple[UUID, ...], int]:
    """The scenes an image control follows, and what they display now.

    ``DimsChangedEvent`` fires only on a change and ``connect_widget`` does
    not replay state, so a control is seeded with the current value at
    construction and then follows the events.

    Parameters
    ----------
    controller : CellierController or None
        The controller the control is wired to.  ``None`` gives no scenes
        and 3 (every row that can hide is shown).
    visual_ids : iterable of UUID
        The visuals the control drives.

    Returns
    -------
    tuple
        ``(scene_ids, n_displayed_dimensions)``: each driven visual's scene,
        in order and without repeats, and the first scene's display
        dimensionality.  A control assumes its visuals share one.
    """
    if controller is None:
        return (), 3
    scene_ids: list[UUID] = []
    for visual_id in visual_ids:
        try:
            scene_id = controller.get_visual_scene_id(visual_id)
        except KeyError:
            continue
        if scene_id not in scene_ids:
            scene_ids.append(scene_id)
    n = None
    if scene_ids:
        n = displayed_dimensions(controller.get_scene(scene_ids[0]).dims)
    return tuple(scene_ids), 3 if n is None else n


def to_widget_value(field: str, value: Any) -> Any:
    """Show a model value in a control's terms."""
    if field == "color_map":
        return colormap_to_str(value)
    if field == "clim":
        return [float(value[0]), float(value[1])]
    if field == "transparency_mode":
        return "auto" if value is None else str(value)
    if field in (
        "opacity",
        "iso_threshold",
        "attenuation",
        "surface_thickness",
        "surface_min_width_px",
    ):
        return float(value)
    if field in INT_FIELD_RANGES:
        return int(value)
    if field == "projection_axes":
        names = tuple(value or ())
        return names[0] if names else NO_PROJECTION_AXIS
    return value


def to_model_value(field: str, value: Any) -> Any:
    """Turn a control's value back into what the model field takes."""
    if field == "clim":
        return (float(value[0]), float(value[1]))
    if field == "transparency_mode":
        return None if value in (None, "auto") else str(value)
    if field == "projection_axes":
        return () if value in (None, "", NO_PROJECTION_AXIS) else (str(value),)
    if field in INT_FIELD_RANGES:
        return int(value)
    return value


def image_update_event(
    source_id: UUID,
    visual_id: UUID,
    page: str,
    field: str,
    value: Any,
    channel: int | None = None,
):
    """The update event that carries one edit of the image control.

    Parameters
    ----------
    source_id, visual_id : UUID
        The control's id and the visual being written.
    page : {"shared", "single", "channel"}
        Which model the field is on.
    field : str
        The field name.
    value : Any
        The control's value; converted with `to_model_value`.
    channel : int or None
        The channel index, for ``page="channel"``.

    Returns
    -------
    NamedTuple
        An ``AppearanceUpdateEvent``, ``SingleAppearanceUpdateEvent`` or
        ``ChannelAppearanceUpdateEvent``.
    """
    model_value = to_model_value(field, value)
    if page == "shared":
        return AppearanceUpdateEvent(source_id, visual_id, field, model_value)
    if page == "single":
        return SingleAppearanceUpdateEvent(source_id, visual_id, field, model_value)
    if page == "channel":
        return ChannelAppearanceUpdateEvent(
            source_id, visual_id, int(channel), field, model_value
        )
    raise ValueError(f"Unknown image control page {page!r}.")


def mode_values(appearance: Any) -> dict[str, Any]:
    """A single or channel appearance, in control terms.

    Only the `MODE_FIELDS` the appearance carries: the surface and band
    fields are a MaskedImage's alone.
    """
    values = {
        field: to_widget_value(field, getattr(appearance, field))
        for field in MODE_FIELDS
        if hasattr(appearance, field)
    }
    if hasattr(appearance, "visible"):
        values["visible"] = bool(appearance.visible)
    return values


def image_control_values(
    visual: Any,
    *,
    fields: list[str] | tuple[str, ...],
    colormap_names: list[str] | None = None,
    clim_range: tuple[float, float] | None = None,
    channel_labels: dict[int, str] | None = None,
    decimals: int = 2,
    axis_names: Iterable[str] | None = None,
    threshold_range: tuple[float, float] | None = None,
    thickness_range: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Everything either front end needs to build the image control.

    The result is the *values* argument of `QtImageControls` and of the
    anywidget image control.  The convenience viewers call this for every
    ``ImageControl`` in a ``controls=`` list; call it yourself only when
    building the widget directly.  The dict's layout is internal: pass it
    through unchanged.

    Parameters
    ----------
    visual : BaseImageVisual
        The representative visual.
    fields : sequence of str
        The appearance fields the config asked for.  The shared section's
        blending and interpolation rows and the mode switch are always shown.
    colormap_names : list[str] or None
        Colormap choices.  A curated default when ``None``.
    clim_range : tuple[float, float] or None
        Contrast slider bounds.  Inferred from the current limits when
        ``None``.
    channel_labels : dict[int, str] or None
        Per-channel names; ``"Channel {i}"`` when absent.
    decimals : int
        Decimal places for values in data units (the contrast limits and the
        iso threshold).  Fractions such as opacity always show 2.
    axis_names : iterable of str or None
        The axis names the projection-axis row offers (the store's, which
        name the world's), when *fields* asks for it.
    threshold_range : tuple[float, float] or None
        Iso-threshold slider bounds.  ``None``: the contrast slider's on an
        image, whose threshold is in the same units; on a MaskedImage, whose
        threshold is in the mask's units, a window of ``max(1, |t|)`` either
        side of the threshold ``t``.
    thickness_range : tuple[float, float] or None
        A MaskedImage's thickness slider bounds, world units.  ``None``:
        ``(0, max(10, 4 * thickness))``.  Ignored for other images.

    Returns
    -------
    dict
        Plain data, JSON-compatible apart from integer channel keys and
        ``"colormaps"``, which holds the models' own ``color_map`` values.
        A colormap built inline (``Colormap([...], name="white_green")``) is
        not in cmap's catalogue, so its name cannot be resolved back into a
        colormap; a toolkit that needs the real thing reads it from there,
        while the page dicts keep the JSON-safe name.
    """
    appearance = visual.appearance
    # In-memory appearances carry the brick route's LOD fields too; only
    # the multiscale family has ``attenuation``.
    multiscale = hasattr(appearance, "attenuation")
    shared = {
        "visible": bool(appearance.visible),
        "transparency_mode": to_widget_value(
            "transparency_mode", appearance.transparency_mode
        ),
        "interpolation": appearance.interpolation,
    }
    if "depth_write" in fields:
        # Only when asked for, so a control without the row is unchanged.
        shared["depth_write"] = bool(appearance.depth_write)
    if multiscale:
        shared["attenuation"] = float(appearance.attenuation)
    if hasattr(appearance, "target_bricks"):
        shared["target_bricks"] = str(appearance.target_bricks)
    projection = None
    if any(field in fields for field in PROJECTION_FIELDS):
        # Only when asked for, so a control without the rows is unchanged.
        for field in PROJECTION_FIELDS:
            shared[field] = to_widget_value(field, getattr(appearance, field))
        projection = {
            "ops": list(PROJECTION_OPS),
            "axes": [NO_PROJECTION_AXIS, *(axis_names or ())],
        }

    channels = {int(k): mode_values(v) for k, v in visual.channels.items()}
    if clim_range is None:
        limits = [visual.single.clim, *(c.clim for c in visual.channels.values())]
        clim_range = (
            min([0.0, *(float(c[0]) for c in limits)]),
            max([1.0, *(float(c[1]) for c in limits)]),
        )
    labels = dict(channel_labels or {})
    masked = _is_masked(visual)
    extra: dict[str, Any] = {}
    if projection is not None:
        extra["projection"] = projection
    if masked:
        extra.update(
            _masked_values(visual.single, clim_range, threshold_range, thickness_range)
        )
        extra["choices"]["target_bricks"] = list(
            selectable_field_values(appearance, "target_bricks")
        )
    elif threshold_range is not None:
        extra["threshold_range"] = [
            float(threshold_range[0]),
            float(threshold_range[1]),
        ]
    return {
        "storage": "multiscale" if multiscale else "memory",
        "colormaps": {
            "single": getattr(visual.single, "color_map", None),
            "channels": {
                int(k): getattr(v, "color_map", None)
                for k, v in visual.channels.items()
            },
        },
        "has_channel_axis": visual.channel_axis is not None,
        "composite": bool(visual.composite),
        "fields": [str(field) for field in fields],
        "shared": shared,
        "single": mode_values(visual.single),
        "channels": channels,
        "channel_labels": {k: labels.get(k, f"Channel {k}") for k in channels},
        "render_modes": list(selectable_field_values(visual.single, "render_mode")),
        "transparency_modes": list(TRANSPARENCY_CHOICES),
        "interpolations": list(INTERPOLATION_CHOICES),
        "colormap_names": list(colormap_names)
        if colormap_names is not None
        else list(DEFAULT_COLORMAP_NAMES),
        "clim_range": [float(clim_range[0]), float(clim_range[1])],
        "decimals": int(decimals),
        "threshold_modes": list(THRESHOLD_MODES),
        "attenuation_modes": list(ATTENUATION_MODES),
        **extra,
    }


def _is_masked(visual: Any) -> bool:
    """Whether *visual* is a MaskedImage model."""
    from cellier.visuals._masked_image import MaskedImageVisual

    return isinstance(visual, MaskedImageVisual)


def default_threshold_range(threshold: float) -> tuple[float, float]:
    """A MaskedImage's threshold slider bounds when none are given.

    A window of ``max(1, |t|)`` either side of the threshold ``t``: it holds 0
    for a positive threshold, both signs for a signed distance threshold of
    0, and 0 to 255 for a ``uint8`` binary mask's 127.5.  A fixed rule that
    reads no data; set ``ImageControl.threshold_range`` to suit the mask.
    """
    t = float(threshold)
    half = max(1.0, abs(t))
    return (t - half, t + half)


def default_thickness_range(thickness: float) -> tuple[float, float]:
    """A MaskedImage's thickness slider bounds when none are given, world units."""
    return (0.0, max(10.0, 4.0 * float(thickness)))


def _masked_values(
    single: Any,
    clim_range: tuple[float, float],
    threshold_range: tuple[float, float] | None,
    thickness_range: tuple[float, float] | None,
) -> dict[str, Any]:
    """The seed's MaskedImage keys.

    ``masked`` switches the row rule, ``labels`` names each slider's units,
    and the ranges and choices build the surface and band rows.
    """
    if threshold_range is None:
        threshold_range = default_threshold_range(single.iso_threshold)
    if thickness_range is None:
        thickness_range = default_thickness_range(single.surface_thickness)
    return {
        "masked": True,
        "labels": dict(MASKED_FIELD_LABELS),
        "threshold_range": [float(threshold_range[0]), float(threshold_range[1])],
        "thickness_range": [float(thickness_range[0]), float(thickness_range[1])],
        "min_width_range": list(MIN_WIDTH_RANGE),
        "int_ranges": {k: list(v) for k, v in INT_FIELD_RANGES.items()},
        "choices": {
            field: list(selectable_field_values(single, field))
            for field in ("surface_placement", "surface_projection")
        },
    }


def inbound_target(event: Any) -> tuple[str, int | None, str, Any] | None:
    """Where an inbound event lands on the control.

    Returns
    -------
    tuple or None
        ``(page, channel, field, widget value)``, with ``page`` one of
        ``"shared"``, ``"single"``, ``"channel"`` or ``"composite"``; ``None``
        for an event the control does not show.  A replaced ``single`` model
        (``field_name=None``) is reported as ``("single", None, None, model)``.
    """
    if isinstance(event, VisualVisibilityChangedEvent):
        return ("shared", None, "visible", bool(event.visible))
    if isinstance(event, ImageCompositeChangedEvent):
        return ("composite", None, "composite", bool(event.composite))
    if isinstance(event, SingleAppearanceChangedEvent):
        if event.field_name is None:
            return ("single", None, None, event.new_value)
        if event.field_name not in MODE_FIELDS:
            return None
        return (
            "single",
            None,
            event.field_name,
            to_widget_value(event.field_name, event.new_value),
        )
    if isinstance(event, ChannelAppearanceChangedEvent):
        if event.field_name not in (*MODE_FIELDS, "visible"):
            return None
        return (
            "channel",
            int(event.channel_index),
            event.field_name,
            to_widget_value(event.field_name, event.new_value),
        )
    if isinstance(event, AppearanceChangedEvent):
        if event.field_name not in SHARED_FIELDS:
            return None
        return (
            "shared",
            None,
            event.field_name,
            to_widget_value(event.field_name, event.new_value),
        )
    return None


class ImageControlsEditor:
    """The toolkit-neutral half of an image control.

    Sends the control's edits and tells it what to show: values, which of the
    two pages, and which rows.  A page is ``"shared"``, ``"single"`` or
    ``"channel"``; *channel* is the channel index on the last one and ``None``
    on the others.

    Parameters
    ----------
    visual_ids : Sequence[UUID]
        The visuals edited together.  One update is sent per visual.
    values : Mapping[str, Any]
        The control's starting state, from `image_control_values`.
    n_displayed_dimensions : int
        How many dimensions the scenes display now, 2 or 3.
    scene_ids : Sequence[UUID]
        The scenes followed to keep that number current.
    source_id : UUID
        The widget's id, stamped on each edit.
    emit : Callable[[Any], None]
        Sends an edit (the widget's ``changed.emit``).
    show : Callable[[str, int | None, Mapping[str, Any]], None]
        ``show(page, channel, values)``: puts the values of some fields, in
        control terms, into a page.  It may name fields and channels the
        control does not have.
    show_composite : Callable[[bool], None]
        Shows the composite page or the single one.
    show_rows : Callable[[], None]
        A render mode or `n_displayed_dimensions` was set: show the rows
        `row_shown` says.

    The three *show* callbacks are held weakly (see `FieldEditor`), and none
    of them may send anything back.
    """

    def __init__(
        self,
        visual_ids: Sequence[UUID],
        values: Mapping[str, Any],
        n_displayed_dimensions: int,
        scene_ids: Sequence[UUID],
        source_id: UUID,
        emit: Callable[[Any], None],
        show: Callable[[str, int | None, Mapping[str, Any]], None],
        show_composite: Callable[[bool], None],
        show_rows: Callable[[], None],
    ) -> None:
        self.visual_ids: tuple[UUID, ...] = tuple(visual_ids)
        # A MaskedImage's rows follow their own 2D/3D rule.
        self.masked = bool(values.get("masked", False))
        # Each page's render mode, by channel index; ``None`` is the single
        # page.
        self._render_modes: dict[int | None, str] = {
            None: str(values["single"].get("render_mode", "")),
            **{
                int(channel): str(mode.get("render_mode", ""))
                for channel, mode in values["channels"].items()
            },
        }
        self._n_displayed_dimensions = validate_n_displayed_dimensions(
            n_displayed_dimensions
        )
        self._scene_ids = tuple(scene_ids)
        self._source_id = source_id
        self._emit = emit
        self._show = weak_callback(show)
        self._show_composite = weak_callback(show_composite)
        self._show_rows = weak_callback(show_rows)

    @property
    def n_displayed_dimensions(self) -> int:
        """How many dimensions the scene displays, as the rows assume (2 or 3)."""
        return self._n_displayed_dimensions

    @n_displayed_dimensions.setter
    def n_displayed_dimensions(self, value: int) -> None:
        self._n_displayed_dimensions = validate_n_displayed_dimensions(value)
        self._show_rows()

    def row_shown(self, page: str, channel: int | None, field: str) -> bool:
        """Whether a row is shown now (the rule is `row_visible`).

        *page* may also be ``"composite"``: a row below the channels that
        serves all of them, such as the attenuation.
        """
        if page == "composite":
            modes = [m for index, m in self._render_modes.items() if index is not None]
        else:
            modes = [self._render_modes.get(channel, "")]
        return row_visible(
            field, modes, self._n_displayed_dimensions, masked=self.masked
        )

    def subscription_specs(
        self,
        on_changed: Callable[[Any], None],
        on_dims_changed: Callable[[DimsChangedEvent], None],
    ) -> list[SubscriptionSpec]:
        """One subscription per inbound event type per visual, one per scene.

        Both handlers are the widget's own methods that call the editor's
        method of the same name (see `FieldEditor.subscription_specs`).
        """
        specs: list[SubscriptionSpec] = []
        for event_type in INBOUND_EVENT_TYPES:
            specs.extend(group_specs(event_type, on_changed, self.visual_ids))
        specs.extend(group_specs(DimsChangedEvent, on_dims_changed, self._scene_ids))
        return specs

    # -- widget -> model ------------------------------------------------------

    def edit(
        self, page: str, field: str, value: Any, channel: int | None = None
    ) -> None:
        """Send *value*, in control terms: one update event per visual."""
        if field == "render_mode":
            self._set_render_mode(channel, value)
        for visual_id in self.visual_ids:
            self._emit(
                image_update_event(
                    self._source_id, visual_id, page, field, value, channel
                )
            )

    def set_composite(self, composite: bool) -> None:
        """Ask for the composite or the single mode; go back if it is refused."""
        composite = bool(composite)
        try:
            for visual_id in self.visual_ids:
                self._emit(
                    ImageCompositeUpdateEvent(self._source_id, visual_id, composite)
                )
        except Exception:
            self._show_composite(not composite)
            raise

    # -- model -> widget ------------------------------------------------------

    def on_changed(self, event: Any) -> None:
        """The model changed: show it, unless the change is this widget's own."""
        if event.source_id == self._source_id:
            return
        target = inbound_target(event)
        if target is None:
            return
        page, channel, field, value = target
        if page == "composite":
            self._show_composite(value)
            return
        if field is None:
            # The whole single model was replaced.
            values = mode_values(value)
            values.pop("visible", None)
        else:
            values = {field: value}
        self._show(page, channel, values)
        if "render_mode" in values and channel in self._render_modes:
            self._set_render_mode(channel, values["render_mode"])

    def on_dims_changed(self, event: DimsChangedEvent) -> None:
        """Follow a scene's switch between 2D and 3D display."""
        if not event.displayed_axes_changed:
            return
        n = displayed_dimensions(event.dims_state)
        if n is not None and n != self._n_displayed_dimensions:
            self.n_displayed_dimensions = n

    def _set_render_mode(self, channel: int | None, mode: str) -> None:
        self._render_modes[channel] = str(mode)
        self._show_rows()
