"""The unified image control for anywidget.

The twin of ``QtImageControls``.  State is synced as a few dict traits --
``shared``, ``single`` and ``channels`` -- plus ``composite``.  The front end
writes a whole dict back; the Python side diffs it against the previous value
and emits one update event per changed field.

Which rows show follows the same rule as Qt
(`cellier.gui._image_controls.row_visible`), applied in the front end
from ``n_displayed_dimensions`` and the mode lists, which the Python side
sets and the front end only reads.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import traitlets
from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._image_controls import (
    ATTENUATION_MODES,
    MIN_WIDTH_RANGE,
    THRESHOLD_MODES,
    ImageControlsEditor,
    validate_n_displayed_dimensions,
)
from cellier.gui.anywidget._loop import CellierAnyWidget
from cellier.gui.anywidget._teardown import close_aux_widgets

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

    from cellier.events import DimsChangedEvent, SubscriptionSpec

_STATIC = Path(__file__).parent / "static"


class AnywidgetImageControls(CellierAnyWidget):
    """Bidirectional image appearance control for the anywidget GUI.

    One control per image visual (or per group of ``OrthoViewer`` panel
    siblings).  From the top:

    - a shared section: visibility, blending and interpolation;
    - a "Composite channels" switch, shown only when the visual has a
      channel axis;
    - one page per mode: the single appearance's rows, or, when
      compositing, one group of rows per channel.

    Each page shows the rows its *values* ask for (colormap, contrast,
    opacity, render mode, ...).  A row that only means something for some
    render modes, or only in 3D, hides itself; *n_displayed_dimensions* and
    *scene_ids* keep the 3D rule current.  A MaskedImage adds its surface
    and 2D band rows to the single page.

    Build the starting state with `cellier.gui.image_control_values`, then
    wire to the controller after construction:

        values = image_control_values(visual, fields=["color_map", "clim"])
        control = AnywidgetImageControls(visual.id, values, scene_ids=[scene.id])
        controller.connect_widget(
            control, subscription_specs=control.subscription_specs()
        )

    Parameters
    ----------
    visual_id :
        The visual, or an ``OrthoViewer``'s panel siblings, driven together.
    values :
        The control's starting state: a dict of the visual's current
        appearance values, page by page (``"shared"``, ``"single"`` and
        ``"channels"``), the ``"fields"`` to show, and the widgets' ranges
        and choices.  Its layout is internal.  The
        convenience viewers build it when an ``ImageControl`` is in a
        visual's ``controls=`` list; code that builds this widget directly
        gets it from `cellier.gui.image_control_values` and passes it
        through unchanged.
    title :
        The heading.  Defaults to `DEFAULT_TITLE`.
    n_displayed_dimensions :
        How many dimensions the driven visuals' scenes display now, 2 or 3.
        Seeds the rows that are shown only in 3D.  Default 3, which shows
        them.
    scene_ids :
        The scenes to follow: after construction the control takes
        ``n_displayed_dimensions`` from their ``DimsChangedEvent``.  The
        visuals are assumed to share one display dimensionality; if they do
        not, the last change wins.
    """

    _esm = _STATIC / "image_controls.js"
    _css = _STATIC / "image_controls.css"

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    DEFAULT_TITLE = "Image"

    title = traitlets.Unicode(DEFAULT_TITLE).tag(sync=True)
    storage = traitlets.Unicode("memory").tag(sync=True)
    has_channel_axis = traitlets.Bool(False).tag(sync=True)
    composite = traitlets.Bool(False).tag(sync=True)
    fields = traitlets.List([]).tag(sync=True)
    shared = traitlets.Dict({}).tag(sync=True)
    single = traitlets.Dict({}).tag(sync=True)
    channels = traitlets.Dict({}).tag(sync=True)
    """Channel index (str) to that channel's values."""
    channel_labels = traitlets.Dict({}).tag(sync=True)
    render_modes = traitlets.List([]).tag(sync=True)
    transparency_modes = traitlets.List([]).tag(sync=True)
    interpolations = traitlets.List([]).tag(sync=True)
    colormap_names = traitlets.List([]).tag(sync=True)
    clim_range = traitlets.List([0.0, 1.0]).tag(sync=True)
    decimals = traitlets.Int(2).tag(sync=True)
    """Decimal places for the contrast limits and the iso threshold."""
    threshold_modes = traitlets.List(list(THRESHOLD_MODES)).tag(sync=True)
    """Render modes that show the threshold row (in 3D)."""
    attenuation_modes = traitlets.List(list(ATTENUATION_MODES)).tag(sync=True)
    """Render modes that show the attenuation row (in 3D)."""
    n_displayed_dimensions = traitlets.Int(3).tag(sync=True)
    #: The projection rows' options, ``{"ops": [...], "axes": [...]}``, when
    #: the field list asks for them.
    projection = traitlets.Dict({}).tag(sync=True)
    """How many dimensions the scene displays (2 or 3).  Python to JS only."""
    masked = traitlets.Bool(False).tag(sync=True)
    """Whether the control drives a MaskedImage (its own row rule)."""
    labels = traitlets.Dict({}).tag(sync=True)
    """Row label overrides, field to label (a MaskedImage's units)."""
    threshold_range = traitlets.List([]).tag(sync=True)
    """Threshold slider bounds; empty uses ``clim_range``."""
    thickness_range = traitlets.List([0.0, 10.0]).tag(sync=True)
    """A MaskedImage's thickness slider bounds, world units."""
    min_width_range = traitlets.List(list(MIN_WIDTH_RANGE)).tag(sync=True)
    """A MaskedImage's minimum band width bounds and step, pixels."""
    int_ranges = traitlets.Dict({}).tag(sync=True)
    """A MaskedImage's integer rows' bounds, field to ``[min, max]``."""
    choices = traitlets.Dict({}).tag(sync=True)
    """A MaskedImage's choice rows' options, field to list."""

    @traitlets.validate("n_displayed_dimensions")
    def _validate_n_displayed_dimensions(self, proposal):
        return validate_n_displayed_dimensions(proposal["value"])

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        values: dict[str, Any],
        *,
        title: str | None = None,
        n_displayed_dimensions: int = 3,
        scene_ids: Sequence[UUID] = (),
        **kwargs,
    ) -> None:
        super().__init__(
            title=self.DEFAULT_TITLE if title is None else title,
            storage=values["storage"],
            has_channel_axis=bool(values["has_channel_axis"]),
            composite=bool(values["composite"]),
            fields=list(values["fields"]),
            shared=dict(values["shared"]),
            single=dict(values["single"]),
            channels={str(k): dict(v) for k, v in values["channels"].items()},
            channel_labels={str(k): v for k, v in values["channel_labels"].items()},
            render_modes=list(values["render_modes"]),
            transparency_modes=list(values["transparency_modes"]),
            interpolations=list(values["interpolations"]),
            colormap_names=list(values["colormap_names"]),
            clim_range=list(values["clim_range"]),
            decimals=int(values["decimals"]),
            threshold_modes=list(values.get("threshold_modes", THRESHOLD_MODES)),
            attenuation_modes=list(values.get("attenuation_modes", ATTENUATION_MODES)),
            n_displayed_dimensions=n_displayed_dimensions,
            projection=dict(values.get("projection") or {}),
            masked=bool(values.get("masked", False)),
            labels=dict(values.get("labels") or {}),
            threshold_range=list(values.get("threshold_range") or []),
            thickness_range=list(values.get("thickness_range") or [0.0, 10.0]),
            min_width_range=list(values.get("min_width_range") or MIN_WIDTH_RANGE),
            int_ranges=dict(values.get("int_ranges") or {}),
            choices=dict(values.get("choices") or {}),
            **kwargs,
        )
        self.widget_id = uuid4()
        self._editor = ImageControlsEditor(
            normalize_visual_ids(visual_id),
            values,
            n_displayed_dimensions,
            scene_ids,
            self.widget_id,
            self.changed.emit,
            self._show,
            self._show_composite,
            self._show_dimensions,
        )
        self._applying = False
        self.observe(self._on_dict_change, names=["shared", "single", "channels"])
        self.observe(self._on_composite_change, names="composite")
        self.observe(self._on_dimensions_set, names="n_displayed_dimensions")

    @property
    def widget(self) -> AnywidgetImageControls:
        """An ``AnyWidget`` is itself the embeddable element."""
        return self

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
        """One subscription per inbound event type per driven visual.

        Plus one ``DimsChangedEvent`` subscription per followed scene.
        """
        return self._editor.subscription_specs(self._on_event, self._on_dims_changed)

    # ── widget -> model ─────────────────────────────────────────────────

    def _on_dict_change(self, change) -> None:
        if self._applying:
            return
        old = change["old"] or {}
        new = change["new"] or {}
        if change["name"] == "channels":
            for key, fields in new.items():
                previous = old.get(key, {})
                for field, value in fields.items():
                    if previous.get(field) != value:
                        self._editor.edit("channel", field, value, int(key))
            return
        for field, value in new.items():
            if old.get(field) != value:
                self._editor.edit(change["name"], field, value)

    def _on_composite_change(self, change) -> None:
        if self._applying:
            return
        self._editor.set_composite(change["new"])

    # ── model -> widget ─────────────────────────────────────────────────

    def _set_trait(self, name: str, value: Any) -> None:
        self._applying = True
        try:
            setattr(self, name, value)
        finally:
            self._applying = False

    def _on_dims_changed(self, event: DimsChangedEvent) -> None:
        self._editor.on_dims_changed(event)

    def _show_dimensions(self) -> None:
        self.n_displayed_dimensions = self._editor.n_displayed_dimensions

    def _on_dimensions_set(self, change) -> None:
        """Keep the editor on the trait, which anyone may set."""
        if change["new"] != self._editor.n_displayed_dimensions:
            self._editor.n_displayed_dimensions = change["new"]

    def _on_event(self, event) -> None:
        self._editor.on_changed(event)

    def _show_composite(self, composite: bool) -> None:
        self._set_trait("composite", composite)

    def _show(self, page: str, channel: int | None, values: Mapping[str, Any]) -> None:
        if page == "channel":
            key = str(channel)
            if key in self.channels:
                merged = {**self.channels[key], **values}
                self._set_trait("channels", {**self.channels, key: merged})
            return
        current = getattr(self, page)
        if page == "shared":
            # Only the rows this control was built with.
            values = {k: v for k, v in values.items() if k in current}
        if values:
            self._set_trait(page, {**current, **values})
