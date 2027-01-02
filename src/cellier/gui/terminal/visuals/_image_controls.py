"""The unified image control for the terminal.

The terminal's twin of ``cellier.gui.qt.visuals._image_controls``: the same
pages and rows over the same `ImageControlsEditor`, with every row one line.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from psygnal import Signal
from textual.widgets import Static

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._image_controls import (
    FIELD_LABELS,
    FRACTION_DECIMALS,
    HIDEABLE_FIELDS,
    INT_FIELD_RANGES,
    MIN_WIDTH_RANGE,
    MODE_FIELDS,
    PROJECTION_FIELDS,
    ImageControlsEditor,
)
from cellier.gui.terminal._choices import ChoiceRow, ColormapRow, ToggleRow
from cellier.gui.terminal._row import (
    NumberRow,
    column,
    discard,
    format_number,
    heading,
    label_width,
    titled,
)
from cellier.gui.terminal._slider import RangeRow, SliderRow

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from uuid import UUID

    from textual.containers import Vertical
    from textual.widget import Widget

    from cellier.events import DimsChangedEvent, SubscriptionSpec
    from cellier.gui.terminal._row import Row

COMPOSITE_LABEL = "Composite channels"
#: The bounds of the attenuation slider.
ATTENUATION_RANGE = (0.0, 10.0)
#: Figures of a number in data units: a dock has no room for 65535.00.
_FIGURES = 5


def _data_text(bounds: Sequence[float], decimals: int) -> Callable[[float], str]:
    """Formats numbers in data units, with fewer decimals where they are large."""
    before = max(len(str(int(abs(bound)))) for bound in bounds)
    decimals = min(decimals, max(0, _FIGURES - before))
    return lambda value: format_number(value, decimals)


class TerminalImageControls:
    """Bidirectional image appearance control on the cellier bus.

    One control per image visual, or per group of ``OrthoViewer`` panel
    siblings.  For its pages and rows, and for where *values* comes from, see
    ``QtImageControls``.

        values = image_control_values(visual, fields=["color_map", "clim"])
        control = TerminalImageControls(visual.id, values, scene_ids=[scene.id])
        controller.connect_widget(
            control, subscription_specs=control.subscription_specs()
        )

    Parameters
    ----------
    visual_id : UUID or Sequence[UUID]
        The visual, or the visuals driven together.
    values : dict[str, Any]
        The starting state, from ``image_control_values``.
    title : str or None
        The name above the rows.  Defaults to `DEFAULT_TITLE`.
    n_displayed_dimensions : int
        How many dimensions the scenes display now, 2 or 3.
    scene_ids : Sequence[UUID]
        The scenes followed to keep that number current.
    """

    DEFAULT_TITLE = "Image"

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        values: dict[str, Any],
        *,
        title: str | None = None,
        n_displayed_dimensions: int = 3,
        scene_ids: Sequence[UUID] = (),
    ) -> None:
        self.widget_id = uuid4()
        self._editor = ImageControlsEditor(
            normalize_visual_ids(visual_id),
            values,
            n_displayed_dimensions,
            scene_ids,
            self.widget_id,
            self.changed.emit,
            self._show,
            self._set_composite,
            self._show_rows,
        )
        self._values = values
        self._fields = set(values["fields"])
        self._labels = {**FIELD_LABELS, **(values.get("labels") or {})}
        used = [self._labels[field] for field in self._fields if field in self._labels]
        self._label_width = label_width("", *used)
        #: The row of each field: (page, channel, field) -> row.  The one
        #: attenuation has a row on the single and one on the composite page.
        self.rows: dict[tuple[str, int | None, str], Row] = {}

        # The page's switch has the longest label; it alone goes past the others.
        self._composite_row = ToggleRow(
            COMPOSITE_LABEL, bool(values["composite"]), self._on_composite
        )
        self._composite_row.display = bool(values["has_channel_axis"])
        self._single_page = column(*self._mode_rows("single", None))
        self._composite_page = self._make_composite_page()
        self._widget = titled(
            self.DEFAULT_TITLE if title is None else title,
            *self._shared_rows(),
            self._composite_row,
            self._single_page,
            self._composite_page,
        )
        self._set_composite(bool(values["composite"]))
        self._show_rows()

    # -- public interface --------------------------------------------------------

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._widget

    @property
    def composite(self) -> bool:
        """Whether the control shows the composite page."""
        return bool(self._composite_row.value)

    @property
    def n_displayed_dimensions(self) -> int:
        """How many dimensions the scene displays, as the rows assume (2 or 3)."""
        return self._editor.n_displayed_dimensions

    @n_displayed_dimensions.setter
    def n_displayed_dimensions(self, value: int) -> None:
        self._editor.n_displayed_dimensions = value

    @property
    def visual_ids(self) -> tuple[UUID, ...]:
        """The visual ids this widget drives, always as a tuple."""
        return self._editor.visual_ids

    def close(self) -> None:
        """Leave the bus, and the app."""
        self.closed.emit()
        discard(self._widget)

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """One subscription per event type per visual, and one per scene."""
        return self._editor.subscription_specs(self._on_event, self._on_dims_changed)

    # -- rows --------------------------------------------------------------------

    def _shared_rows(self) -> list[Row]:
        values, shared = self._values, self._values["shared"]
        rows = [
            self._row("shared", None, field, shared[field])
            for field in ("visible", "depth_write")
            if field in self._fields
        ]
        for field in ("transparency_mode", "interpolation"):
            rows.append(self._row("shared", None, field, shared[field]))
        for field in (*PROJECTION_FIELDS, "target_bricks"):
            if field in self._fields and field in shared:
                if field != "target_bricks" and not values.get("projection"):
                    continue
                rows.append(self._row("shared", None, field, shared[field]))
        return rows

    def _mode_rows(self, page: str, channel: int | None) -> list[Row]:
        values = self._values
        mode = values["channels"][channel] if page == "channel" else values["single"]
        rows = []
        if page == "channel":
            rows.append(self._row(page, channel, "visible", mode["visible"]))
        for field in MODE_FIELDS:
            if field not in self._fields:
                continue
            rows.append(self._row(page, channel, field, mode[field]))
            if field == "render_mode" and page == "single":
                rows += self._attenuation_rows(page)
        return rows

    def _make_composite_page(self) -> Vertical:
        values = self._values
        parts: list[Widget] = []
        if not values["channels"]:
            parts.append(Static("No channels", markup=False))
        for index in sorted(values["channels"]):
            name = values["channel_labels"].get(index, f"Channel {index}")
            parts += [heading(name), *self._mode_rows("channel", index)]
        # One value for every channel, so one row below them all.
        return column(*parts, *self._attenuation_rows("composite"))

    def _attenuation_rows(self, page: str) -> list[Row]:
        shared = self._values["shared"]
        if "attenuation" not in shared or "attenuation" not in self._fields:
            return []
        return [self._row(page, None, "attenuation", shared["attenuation"])]

    def _row(self, page: str, channel: int | None, field: str, value: Any) -> Row:
        """Make the row of one field."""
        edit, values = self._editor.edit, self._values
        label, width = self._labels[field], self._label_width
        target = "shared" if field == "attenuation" else page

        def send(new: Any) -> None:
            edit(target, field, new, channel)

        choices = self._choices(field)
        if field in ("visible", "depth_write"):
            row: Row = ToggleRow(label, value, send, width=width)
        elif field == "color_map":
            row = ColormapRow(
                label,
                value,
                values["colormap_names"],
                send,
                colormaps=self._own_colormaps(),
                width=width,
            )
        elif choices is not None:
            row = ChoiceRow(label, value, choices, send, width=width)
        elif field == "clim":
            row = RangeRow(
                label,
                tuple(value),
                *values["clim_range"],
                send,
                text=_data_text(values["clim_range"], values["decimals"]),
                width=width,
            )
        elif field in INT_FIELD_RANGES:
            low, high = values["int_ranges"][field]
            row = NumberRow(
                label,
                value,
                lambda new, _stepped: send(round(new)),
                low=low,
                high=high,
                text=lambda new: str(round(new)),
                width=width,
            )
        elif field == "surface_min_width_px":
            low, high, step = values.get("min_width_range", MIN_WIDTH_RANGE)
            row = NumberRow(
                label,
                value,
                lambda new, _stepped: send(new),
                low=low,
                high=high,
                step=step,
                text=lambda new: format_number(new, FRACTION_DECIMALS),
                width=width,
            )
        else:
            (low, high), text = self._slider_range(field)
            row = SliderRow(label, value, low, high, send, text=text, width=width)
        self.rows[(page, channel, field)] = row
        return row

    def _choices(self, field: str) -> Sequence[str] | None:
        """What can be chosen for *field*; ``None`` if it is not a choice."""
        values = self._values
        projection = values.get("projection") or {}
        lists = {
            "transparency_mode": values["transparency_modes"],
            "interpolation": values["interpolations"],
            "render_mode": values["render_modes"],
            "slab_projection": projection.get("ops"),
            "projection_axes": projection.get("axes"),
            **(values.get("choices") or {}),
        }
        return lists.get(field)

    def _slider_range(
        self, field: str
    ) -> tuple[tuple[float, float], Callable[[float], str]]:
        """The bounds of a slider, and how its value is written."""
        values = self._values
        if field == "iso_threshold":
            bounds = values.get("threshold_range", values["clim_range"])
            return tuple(bounds), _data_text(bounds, values["decimals"])
        if field == "surface_thickness":
            bounds = tuple(values["thickness_range"])
            return bounds, _data_text(bounds, values["decimals"])
        bounds = ATTENUATION_RANGE if field == "attenuation" else (0.0, 1.0)
        return bounds, lambda value: format_number(value, FRACTION_DECIMALS)

    def _own_colormaps(self) -> dict[str, Any]:
        """The model's own colormaps by name: one made inline is in no catalog."""
        colormaps, values = self._values.get("colormaps") or {}, self._values
        found = {values["single"].get("color_map"): colormaps.get("single")}
        for index, colormap in (colormaps.get("channels") or {}).items():
            found[values["channels"][index].get("color_map")] = colormap
        return {name: value for name, value in found.items() if value is not None}

    # -- widget -> model ---------------------------------------------------------

    def _on_composite(self, composite: bool) -> None:
        self._set_composite(composite)
        self._editor.set_composite(composite)  # goes back if it is refused

    # -- model -> widget ---------------------------------------------------------

    def _set_composite(self, composite: bool) -> None:
        self._composite_row.show(composite)
        self._single_page.display = not composite
        self._composite_page.display = composite

    def _show_rows(self) -> None:
        for (page, channel, field), row in self.rows.items():
            if field in HIDEABLE_FIELDS:
                row.display = self._editor.row_shown(page, channel, field)

    def _show(self, page: str, channel: int | None, values: Mapping[str, Any]) -> None:
        for field, value in values.items():
            # The attenuation is shared, and shown on both pages.
            shared = field == "attenuation"
            for where in ("single", "composite") if shared else (page,):
                row = self.rows.get((where, channel, field))
                if row is not None:
                    row.show(tuple(value) if field == "clim" else value)

    def _on_event(self, event: Any) -> None:
        self._editor.on_changed(event)

    def _on_dims_changed(self, event: DimsChangedEvent) -> None:
        self._editor.on_dims_changed(event)
