"""The controls of a Gaussian splat visual, decided once for both toolkits.

The Qt and anywidget controls (``QtGaussianSplatControls``,
``AnywidgetGaussianSplatControls``) draw one row per `GaussianSplatRow` and show
one value per row.  This module says which rows there are and which are shown
now, and carries edits to the bus and model changes back.

Nothing here imports a toolkit.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple

from cellier.events import (
    AppearanceChangedEvent,
    AppearanceUpdateEvent,
    ChannelAppearanceChangedEvent,
    ChannelAppearanceUpdateEvent,
    DimsChangedEvent,
    GaussianSplatChannelsChangedEvent,
    GaussianSplatContrastFitUpdateEvent,
    GaussianSplatHighlightChangedEvent,
    GaussianSplatHighlightUpdateEvent,
    SubscriptionSpec,
    VisualVisibilityChangedEvent,
)
from cellier.gui._image_controls import displayed_dimensions
from cellier.gui._loading import error_message

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from uuid import UUID

GAUSSIAN_SPLAT_TITLE = "Gaussian splats"
"""The control's name: its ``DEFAULT_TITLE`` on both toolkits."""

#: Fields of the appearance, in display order.
SHARED_FIELDS: tuple[str, ...] = (
    "visible",
    "color_mode",
    "transparency_mode",
    "depth_weight",
    "depth_projection",
    "extra_sigma",
    "depth_test",
    "depth_falloff",
    "camera_motion",
)

#: Fields of each channel, in display order.  ``channel_visible`` is a
#: channel's ``visible``.
CHANNEL_FIELDS: tuple[str, ...] = (
    "channel_visible",
    "color",
    "contrast_limits",
    "opacity",
)

#: Rows that are no field: the "Fit to current view" button and the highlight.
OTHER_FIELDS: tuple[str, ...] = ("fit_to_view", "highlight")

#: Every name a field list may hold.
GAUSSIAN_SPLAT_FIELDS: tuple[str, ...] = SHARED_FIELDS + CHANNEL_FIELDS + OTHER_FIELDS

#: Where colour may come from, in display order.
COLOR_MODES: tuple[str, ...] = ("uniform", "vertex")

#: How splats are put together, in display order.
TRANSPARENCY_MODES: tuple[str, ...] = ("add", "weighted_blend")

#: Appearance fields that decide which other rows mean something.
_DECIDING_FIELDS: tuple[str, ...] = ("color_mode", "transparency_mode")

#: What a depth projection may be, in display order.
DEPTH_PROJECTIONS: tuple[str, ...] = ("full", "slab")

#: What a moving camera may draw, in display order.
CAMERA_MOTIONS: tuple[str, ...] = ("half_resolution", "coarse", "full")

#: What a highlight's shape may be, in display order.
HIGHLIGHT_SHAPES: tuple[str, ...] = ("none", "sphere", "box")

#: What a highlight may do, in display order.
HIGHLIGHT_MODES: tuple[str, ...] = ("highlight", "keep")

FIT_LABEL = "Fit to current view"

#: The percentile a fit uses unless the control is given another.
FIT_PERCENTILE: float = 99.5

_FAR = 1e12

_TOOLTIPS: dict[str, str] = {
    "color_mode": (
        "uniform: every localization of a channel has the channel's colour. "
        "vertex: each has its own, from the data."
    ),
    "transparency_mode": (
        "add: localizations add light, so brightness is density. "
        "weighted_blend: they cover what is behind them, near ones first."
    ),
    "depth_weight": (
        "How much more near localizations count in the colour of a pixel. "
        "About 2 suits thin data, 8 dense surfaces."
    ),
    "depth_projection": (
        "What a 2D view adds up. full: every depth, whatever the slider says. "
        "slab: the scene's slab at the slider's position."
    ),
    "extra_sigma": (
        "Added in quadrature to every localization's sigma, per axis, in data units."
    ),
    "depth_test": "Hide localizations behind what was drawn before them.",
    "depth_falloff": (
        "Dims localizations that are farther than the point the camera looks "
        "at, under perspective. 0 is off."
    ),
    "camera_motion": (
        "What is drawn while the camera moves. half_resolution: half the "
        "pixels on each axis. coarse: the coarser levels already loaded. "
        "full: no change."
    ),
    "contrast_limits": (
        "Densities that give none and all of the colour, in localizations per "
        "square data unit."
    ),
    "fit_to_view": (
        "Set the limits of every visible channel, and of the highlight, from "
        "the pixels drawn now."
    ),
    "highlight": (
        "Localizations inside a sphere or a box, in data units. highlight: "
        "draw them in another colour. keep: draw only them."
    ),
}


class GaussianSplatRow(NamedTuple):
    """How one value is drawn.

    Attributes
    ----------
    id : str
        What the row edits, e.g. ``"depth_falloff"`` or ``"channel.0.color"``.
    section : str
        The heading it is under; "" for none.
    label : str
        The row label.
    kind : str
        ``"bool"``, ``"choice"``, ``"slider"`` (a number), ``"range"`` (two
        numbers), ``"numbers"`` (a number input per entry of *labels*),
        ``"color"`` (``"#rrggbb"``) or ``"button"``.
    choices : tuple[str, ...]
        The options of a ``"choice"``.
    labels : tuple[str, ...]
        The inputs of ``"numbers"``.
    low, high : float
        The range of a number.
    decimals : int
        Decimal places shown.
    dimensions : int
        Shown only where a scene displays this many dimensions; 0 always.
    tooltip : str
        Shown when the pointer rests on the row; "" for none.
    """

    id: str
    section: str
    label: str
    kind: str
    choices: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    low: float = 0.0
    high: float = 1.0
    decimals: int = 2
    dimensions: int = 0
    tooltip: str = ""


def decimals_for(scale: float) -> int:
    """Decimal places that show a thousandth of *scale*."""
    if not scale > 0:
        return 2
    return min(max(0, 3 - math.floor(math.log10(scale))), 12)


def limits_bounds(limits: Sequence[float]) -> tuple[float, float]:
    """The bounds of a contrast slider that holds *limits*."""
    low, high = limits
    return min(0.0, low), 2.0 * high if high > 0 else 0.0


def color_to_hex(color: str) -> str:
    """A colour as ``"#rrggbb"``."""
    import pygfx as gfx

    return gfx.Color(color).hex[:7]


def color_alpha(color: str) -> str:
    """The alpha of a colour as two hex digits; "" where it is opaque."""
    import pygfx as gfx

    alpha = round(gfx.Color(color).a * 255)
    return "" if alpha == 255 else f"{alpha:02x}"


class GaussianSplatControlsModel:
    """The rows of a Gaussian splat control and their values.

    Parameters
    ----------
    visual : MultiscaleGaussianSplatVisual
        The visual, or the first of a group.
    store : BaseMultiscaleGaussianSplatStore
        What it reads.
    fields : Sequence[str]
        The names of `GAUSSIAN_SPLAT_FIELDS` to show.  Their order does not
        matter.
    limits_range : tuple[float, float] or None
        The bounds of the contrast sliders.  ``None``: 0 to twice the upper
        limit, and again whenever the limits are set from outside.
    channel_labels : dict[int, str] or None
        Channel names; ``None`` uses the store's.
    decimals : int or None
        Decimal places of the contrast limits; ``None`` shows a thousandth of
        the bounds.
    fit_percentile : float
        Of the "Fit to current view" button.
    """

    def __init__(
        self,
        visual: Any,
        store: Any,
        *,
        fields: Sequence[str],
        limits_range: tuple[float, float] | None = None,
        channel_labels: Mapping[int, str] | None = None,
        decimals: int | None = None,
        fit_percentile: float = FIT_PERCENTILE,
    ) -> None:
        unknown = [name for name in fields if name not in GAUSSIAN_SPLAT_FIELDS]
        if unknown:
            raise ValueError(
                f"{unknown[0]!r} is not a field of a Gaussian splat control; "
                f"valid: {list(GAUSSIAN_SPLAT_FIELDS)}."
            )
        self.fields = tuple(fields)
        self.limits_range = limits_range
        self.decimals = decimals
        self.fit_percentile = float(fit_percentile)
        names = dict(enumerate(store.channel_names))
        self.channel_labels = {**names, **(channel_labels or {})}
        self.axis_names = [store.axes[i].axis.name for i in store.downsampled_axes]
        self.cells = [store.axes[i].first_cell for i in store.downsampled_axes]
        extents = store.axis_extents
        self.extents = [
            (0.0, 1.0) if extents is None else tuple(map(float, extents[i]))
            for i in store.downsampled_axes
        ]
        self.has_colors: bool = store.has_colors
        self.values: dict[str, Any] = {}
        # The alphas of colour rows: a colour input has none, so they are kept
        # here and put back on an edit.
        self.alphas: dict[str, str] = {}
        appearance = visual.appearance
        #: The visual's, whether or not they have a row: they hide others.
        self.modes: dict[str, str] = {
            name: getattr(appearance, name) for name in _DECIDING_FIELDS
        }
        for name in SHARED_FIELDS:
            if name == "color_mode" and not self.has_colors:
                continue
            if name in self.fields:
                self.values[name] = self.shared_value(name, getattr(appearance, name))
        self.set_channels(visual.channels)
        self.set_highlight(visual.highlight)

    # -- values --------------------------------------------------------------

    def shared_value(self, name: str, value: Any) -> Any:
        """An appearance value as its row holds it."""
        if name == "extra_sigma":
            return [0.0] * len(self.axis_names) if value is None else list(value)
        return value

    def set_shared(self, name: str, value: Any) -> bool:
        """Take one appearance value of the model; whether a row depends on it."""
        if name in self.modes:
            self.modes[name] = value
        if name in self.values:
            self.values[name] = self.shared_value(name, value)
        return name in self.values or name in self.modes

    def _set_color(self, row: str, color: str) -> None:
        self.values[row] = color_to_hex(color)
        self.alphas[row] = color_alpha(color)

    def color(self, row: str) -> str:
        """The colour of a row, with the alpha that the row does not show."""
        return self.values[row] + self.alphas.get(row, "")

    def set_channels(self, channels: Mapping[int, Any]) -> None:
        """Take the channels of the model."""
        for name in [k for k in self.values if k.startswith("channel.")]:
            del self.values[name]
        self.bounds: dict[str, tuple[float, float]] = {}
        self.channel_numbers = sorted(channels)
        for number in self.channel_numbers:
            for name in CHANNEL_FIELDS:
                if name in self.fields:
                    field = "visible" if name == "channel_visible" else name
                    self.set_channel(number, field, getattr(channels[number], field))

    def set_channel(self, number: int, field: str, value: Any) -> None:
        """Take one value of a channel of the model."""
        name = "channel_visible" if field == "visible" else field
        if name not in self.fields or number not in self.channel_numbers:
            return
        row = f"channel.{number}.{field}"
        if field == "color":
            self._set_color(row, value)
            return
        if field == "contrast_limits":
            value = [float(v) for v in value]
            self._set_bounds(row, value)
        self.values[row] = value

    def _set_bounds(self, row: str, limits: Sequence[float]) -> None:
        if self.limits_range is None:
            self.bounds[row] = limits_bounds(limits)
            return
        low, high = self.limits_range
        self.bounds[row] = (min(low, limits[0]), max(high, limits[1]))

    def set_highlight(self, highlight: Any) -> None:
        """Take the highlight of the model; ``None`` keeps the last values."""
        if "highlight" not in self.fields:
            return
        values = self.values
        if "highlight.shape" not in values:
            middle = [(a + b) / 2 for a, b in self.extents]
            size = min(b - a for a, b in self.extents) / 4 or 1.0
            limits = [0.0, 1.0]
            for number in self.channel_numbers:
                limits = list(values.get(f"channel.{number}.contrast_limits") or limits)
                break
            values["highlight.mode"] = "highlight"
            values["highlight.color"] = "#ffffff"
            values["highlight.contrast_limits"] = limits
            values["highlight.center"] = middle
            values["highlight.radius"] = [size]
            values["highlight.half_size"] = [size] * len(middle)
            self._set_bounds("highlight.contrast_limits", limits)
        if highlight is None:
            values["highlight.shape"] = "none"
            return
        shape = highlight.shape
        values["highlight.shape"] = shape.kind
        values["highlight.mode"] = highlight.mode
        values["highlight.center"] = [float(v) for v in shape.center]
        if shape.kind == "sphere":
            values["highlight.radius"] = [float(shape.radius)]
        else:
            values["highlight.half_size"] = [
                (b - a) / 2 for a, b in zip(shape.low, shape.high, strict=True)
            ]
        if highlight.color is not None:
            self._set_color("highlight.color", highlight.color)
            limits = [float(v) for v in highlight.contrast_limits]
            values["highlight.contrast_limits"] = limits
            self._set_bounds("highlight.contrast_limits", limits)

    def highlight(self) -> Any:
        """The highlight the rows describe."""
        from cellier.visuals import (
            GaussianSplatBox,
            GaussianSplatHighlight,
            GaussianSplatSphere,
        )

        values = self.values
        center = values["highlight.center"]
        if values["highlight.shape"] == "none":
            return None
        if values["highlight.shape"] == "sphere":
            shape: Any = GaussianSplatSphere(
                center=tuple(center), radius=values["highlight.radius"][0]
            )
        else:
            half = values["highlight.half_size"]
            shape = GaussianSplatBox(
                low=tuple(c - h for c, h in zip(center, half, strict=True)),
                high=tuple(c + h for c, h in zip(center, half, strict=True)),
            )
        if values["highlight.mode"] == "keep":
            return GaussianSplatHighlight(shape=shape, mode="keep")
        return GaussianSplatHighlight(
            shape=shape,
            color=self.color("highlight.color"),
            contrast_limits=tuple(values["highlight.contrast_limits"]),
        )

    # -- rows ----------------------------------------------------------------

    def rows(self) -> list[GaussianSplatRow]:
        """Every row, in display order."""
        return [
            *self._shared_rows(),
            *self._channel_rows(),
            *self._highlight_rows(),
        ]

    def _shared_rows(self) -> list[GaussianSplatRow]:
        rows = []

        def add(name: str, label: str, kind: str, **kwargs: Any) -> None:
            if name in self.fields:
                rows.append(
                    GaussianSplatRow(
                        name,
                        "",
                        label,
                        kind,
                        tooltip=_TOOLTIPS.get(name, ""),
                        **kwargs,
                    )
                )

        add("visible", "Visible", "bool")
        if self.has_colors:
            add("color_mode", "Color mode", "choice", choices=COLOR_MODES)
        add(
            "transparency_mode",
            "Transparency",
            "choice",
            choices=TRANSPARENCY_MODES,
            dimensions=3,
        )
        add("depth_weight", "Depth weight", "slider", high=8.0, dimensions=3)
        if len(self.axis_names) == 3:
            add(
                "depth_projection",
                "Depth",
                "choice",
                choices=DEPTH_PROJECTIONS,
                dimensions=2,
            )
        add(
            "extra_sigma",
            "Extra sigma",
            "numbers",
            labels=tuple(self.axis_names),
            high=_FAR,
            decimals=max(map(decimals_for, self.cells)),
        )
        add("depth_test", "Depth test", "bool", dimensions=3)
        add("depth_falloff", "Falloff", "slider", high=2.0, dimensions=3)
        add(
            "camera_motion",
            "While moving",
            "choice",
            choices=CAMERA_MOTIONS,
            dimensions=3,
        )
        return rows

    def _limits_row(self, name: str, section: str, label: str) -> GaussianSplatRow:
        low, high = self.bounds[name]
        decimals = self.decimals
        if decimals is None:
            decimals = decimals_for(high - low)
        return GaussianSplatRow(
            name,
            section,
            label,
            "range",
            low=low,
            high=high,
            decimals=decimals,
            tooltip=_TOOLTIPS["contrast_limits"],
        )

    def _channel_rows(self) -> list[GaussianSplatRow]:
        rows = []
        for number in self.channel_numbers:
            section = self.channel_labels.get(number, f"Channel {number}")
            head = f"channel.{number}."
            if "channel_visible" in self.fields:
                rows.append(
                    GaussianSplatRow(head + "visible", section, "Visible", "bool")
                )
            if "color" in self.fields:
                rows.append(GaussianSplatRow(head + "color", section, "Color", "color"))
            if "contrast_limits" in self.fields:
                rows.append(
                    self._limits_row(head + "contrast_limits", section, "Contrast")
                )
            if "opacity" in self.fields:
                rows.append(
                    GaussianSplatRow(head + "opacity", section, "Opacity", "slider")
                )
        if "fit_to_view" in self.fields:
            rows.append(
                GaussianSplatRow(
                    "fit_to_view",
                    "Contrast",
                    FIT_LABEL,
                    "button",
                    tooltip=_TOOLTIPS["fit_to_view"],
                )
            )
        return rows

    def _highlight_rows(self) -> list[GaussianSplatRow]:
        if "highlight" not in self.fields:
            return []
        section = "Highlight"
        span = max(b - a for a, b in self.extents)
        decimals = decimals_for(span)
        axes = tuple(self.axis_names)
        size = {"low": 10.0**-decimals, "high": _FAR, "decimals": decimals}
        return [
            GaussianSplatRow(
                "highlight.shape",
                section,
                "Shape",
                "choice",
                choices=HIGHLIGHT_SHAPES,
                tooltip=_TOOLTIPS["highlight"],
            ),
            GaussianSplatRow(
                "highlight.mode", section, "Mode", "choice", choices=HIGHLIGHT_MODES
            ),
            GaussianSplatRow("highlight.color", section, "Color", "color"),
            self._limits_row("highlight.contrast_limits", section, "Contrast"),
            GaussianSplatRow(
                "highlight.center",
                section,
                "Center",
                "numbers",
                labels=axes,
                low=-_FAR,
                high=_FAR,
                decimals=decimals,
            ),
            GaussianSplatRow(
                "highlight.radius", section, "Radius", "numbers", labels=("",), **size
            ),
            GaussianSplatRow(
                "highlight.half_size",
                section,
                "Half size",
                "numbers",
                labels=axes,
                **size,
            ),
        ]

    def hidden(self, displayed: Iterable[int]) -> list[str]:
        """The rows that mean nothing now.

        Parameters
        ----------
        displayed : Iterable[int]
            How many dimensions each scene displays; empty shows every row.
        """
        displayed = set(displayed)
        out = [
            row.id
            for row in self.rows()
            if row.dimensions and displayed and row.dimensions not in displayed
        ]
        if self.modes["transparency_mode"] == "add" and "depth_weight" in self.fields:
            out.append("depth_weight")
        if self.modes["color_mode"] == "vertex" and "color" in self.fields:
            out += [f"channel.{number}.color" for number in self.channel_numbers]
        if "highlight" in self.fields:
            shape = self.values["highlight.shape"]
            unused = {
                "none": ("mode", "color", "contrast_limits", "center", "radius"),
                "sphere": ("half_size",),
                "box": ("radius",),
            }[shape]
            out += [f"highlight.{name}" for name in unused]
            if shape == "none":
                out.append("highlight.half_size")
            elif self.values["highlight.mode"] == "keep":
                out += ["highlight.color", "highlight.contrast_limits"]
        return out


class GaussianSplatEditor:
    """The toolkit-neutral half of a Gaussian splat control.

    An edit is one update event per visual.  If the controller refuses it,
    the widget is told to show the old value again, with the error.

    Parameters
    ----------
    visual_ids : Iterable[UUID]
        The visuals edited together (an ``OrthoViewer`` panel group).
    model : GaussianSplatControlsModel
        The rows and values.
    source_id : UUID
        The widget's id, stamped on each edit.
    emit : Callable[[Any], None]
        Sends an edit (the widget's ``changed.emit``).
    show : Callable[[str], None]
        Draws the rows again, with an error message ("" for none).
    displayed : Mapping[UUID, int] or None
        How many dimensions each followed scene displays now.
    """

    def __init__(
        self,
        visual_ids: Iterable[UUID],
        model: GaussianSplatControlsModel,
        source_id: UUID,
        emit: Callable[[Any], None],
        show: Callable[[str], None],
        displayed: Mapping[UUID, int] | None = None,
    ) -> None:
        self._visual_ids = tuple(visual_ids)
        self.model = model
        self._source_id = source_id
        self._emit = emit
        self._show = show
        self._displayed = dict(displayed or {})

    @property
    def rows(self) -> list[GaussianSplatRow]:
        """Every row."""
        return self.model.rows()

    @property
    def values(self) -> dict[str, Any]:
        """The value of each row."""
        return self.model.values

    @property
    def hidden(self) -> list[str]:
        """The rows that are not shown now."""
        return self.model.hidden(self._displayed.values())

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """Every event that changes what the control shows."""
        specs = [
            SubscriptionSpec(event_type, self.on_changed, entity_id=visual_id)
            for event_type in (
                VisualVisibilityChangedEvent,
                AppearanceChangedEvent,
                ChannelAppearanceChangedEvent,
                GaussianSplatChannelsChangedEvent,
                GaussianSplatHighlightChangedEvent,
            )
            for visual_id in self._visual_ids
        ]
        specs += [
            SubscriptionSpec(DimsChangedEvent, self.on_dims_changed, entity_id=scene_id)
            for scene_id in self._displayed
        ]
        return specs

    # -- widget -> model -----------------------------------------------------

    def edit(self, row: str, value: Any = None) -> None:
        """Send an edit of a row; on refusal, show the old value and why."""
        if row == "fit_to_view":
            self._send(
                [
                    GaussianSplatContrastFitUpdateEvent(
                        self._source_id, self._visual_ids, self.model.fit_percentile
                    )
                ]
            )
            return
        values = self.model.values
        if row not in values or values[row] == value:
            return
        if row.endswith("contrast_limits") and not value[0] < value[1]:
            # The handles have met: nothing to draw between them.
            self._show("")
            return
        before = values[row]
        values[row] = value
        try:
            self._send_row(row, value)
        except Exception as error:
            values[row] = before
            self._show(error_message(error))
        else:
            if row in self.model.modes:
                self.model.modes[row] = value
            self._show("")

    def _send_row(self, row: str, value: Any) -> None:
        events: list[Any]
        head, _, rest = row.partition(".")
        me = self._source_id
        if head == "highlight":
            highlight = self.model.highlight()
            events = [
                GaussianSplatHighlightUpdateEvent(me, i, highlight)
                for i in self._visual_ids
            ]
        elif head == "channel":
            number, _, field = rest.partition(".")
            if field == "color":
                value = self.model.color(row)
            elif isinstance(value, list):
                value = tuple(value)
            events = [
                ChannelAppearanceUpdateEvent(me, i, int(number), field, value)
                for i in self._visual_ids
            ]
        else:
            if row == "extra_sigma":
                value = tuple(value) if any(value) else None
            events = [
                AppearanceUpdateEvent(me, i, row, value) for i in self._visual_ids
            ]
        for event in events:
            self._emit(event)

    def _send(self, events: Sequence[Any]) -> None:
        try:
            for event in events:
                self._emit(event)
        except Exception as error:
            self._show(error_message(error))

    # -- model -> widget -----------------------------------------------------

    def on_changed(self, event: Any) -> None:
        """The model changed: show it."""
        if event.source_id == self._source_id:
            return
        model = self.model
        if isinstance(event, VisualVisibilityChangedEvent):
            if "visible" not in model.values:
                return
            model.values["visible"] = event.visible
        elif isinstance(event, AppearanceChangedEvent):
            if not model.set_shared(event.field_name, event.new_value):
                return
        elif isinstance(event, ChannelAppearanceChangedEvent):
            model.set_channel(event.channel_index, event.field_name, event.new_value)
        elif isinstance(event, GaussianSplatChannelsChangedEvent):
            model.set_channels(event.channels)
        elif isinstance(event, GaussianSplatHighlightChangedEvent):
            model.set_highlight(event.highlight)
        self._show("")

    def on_dims_changed(self, event: DimsChangedEvent) -> None:
        """Follow a scene's switch between 2D and 3D display."""
        if not event.displayed_axes_changed:
            return
        n = displayed_dimensions(event.dims_state)
        if n is None or event.scene_id not in self._displayed:
            return
        self._displayed[event.scene_id] = n
        self._show("")
