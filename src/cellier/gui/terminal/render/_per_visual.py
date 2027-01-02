"""One visual's screen-space render settings, in a terminal.

Three controls and one for picking, for the reasons given in
``cellier.gui.qt.render._per_visual``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar
from uuid import uuid4

from psygnal import Signal

from cellier.events import (
    PickWriteChangedEvent,
    RenderConfigChangedEvent,
    SubscriptionSpec,
    VisualRenderChangedEvent,
    VisualRenderUpdateEvent,
)
from cellier.gui._render_controls import (
    AMBIENT_OCCLUSION_CHOICES,
    DEPTH_RANGE_LABELS,
    DEPTH_RANGE_MODES,
    DEPTH_RANGE_SOLID_MAXIMUM,
    DEPTH_RANGE_STEP,
    OUTLINE_MODE_CHOICES,
    PLACEMENT_CHOICES,
    SLOT_IS_COLOUR_MODES,
    VISUAL_RENDER_CONTROLS,
    VISUAL_RENDER_TITLES,
    coerce_depth_range,
    visual_path,
    with_api_path,
)
from cellier.gui.terminal._choices import ChoiceRow, SlotRow, ToggleRow
from cellier.gui.terminal._row import (
    ButtonRow,
    GrowingColumn,
    NumberEntry,
    NumberRow,
    column,
    discard,
    format_number,
    label_width,
    titled,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from uuid import UUID

    from rich.segment import Segment
    from textual import events
    from textual.widget import Widget

    from cellier.gui._render_controls import RenderControl
    from cellier.gui.terminal._row import RowStyles


class TerminalVisualRenderPanel:
    """Base of the controls of one visual's screen-space settings.

    Parameters
    ----------
    visual_ids : Sequence[UUID]
        Every visual this control writes to.
    values : dict[str, Any]
        Current field values, read off the model by the caller.
    """

    #: Key into `VISUAL_RENDER_CONTROLS`.
    section: ClassVar[str] = ""

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(self, visual_ids: Sequence[UUID], values: dict[str, Any]) -> None:
        self.widget_id = uuid4()
        self._visual_ids = list(visual_ids)
        self._values = dict(values)
        specs = VISUAL_RENDER_CONTROLS[self.section]
        self._specs = {spec.field: spec for spec in specs}
        self._label_width = label_width(*(spec.label for spec in specs))
        #: Field -> what puts a value of the model into its rows.
        self._appliers: dict[str, Callable[[Any], None]] = {}
        self._widget = titled(VISUAL_RENDER_TITLES[self.section], *self._build())

    def _build(self) -> list[Widget]:
        """Make this control's rows."""
        raise NotImplementedError

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._widget

    def close(self) -> None:
        """Leave the bus, and the app."""
        self.closed.emit()
        discard(self._widget)

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """One inbound subscription per visual."""
        return [
            SubscriptionSpec(
                VisualRenderChangedEvent,
                self._on_visual_render_changed,
                entity_id=visual_id,
            )
            for visual_id in self._visual_ids
        ]

    def _emit(self, field: str, value: Any) -> None:
        # Taken over only once every visual has it: a refusal leaves the row
        # with the old value, and this with it.
        for visual_id in self._visual_ids:
            self.changed.emit(
                VisualRenderUpdateEvent(
                    source_id=self.widget_id,
                    visual_id=visual_id,
                    field=field,
                    value=value,
                )
            )
        self._values[field] = value

    def _on_visual_render_changed(self, event: VisualRenderChangedEvent) -> None:
        if event.source_id == self.widget_id:
            return
        if event.field_name not in self._appliers:
            return
        self._values[event.field_name] = event.new_value
        self._appliers[event.field_name](event.new_value)

    # -- rows --------------------------------------------------------------------

    def _tooltip(self, spec: RenderControl) -> str:
        return with_api_path(spec.tooltip, visual_path(spec.field))

    def _choice(self, field: str, choices: Sequence, *, auto: str = "") -> ChoiceRow:
        """A row for a small closed set.  *auto* says what "Auto" comes to."""
        spec = self._specs[field]
        names = [
            f"{name} ({auto})" if name == "Auto" and auto else name
            for name, _value in choices
        ]
        values = [value for _name, value in choices]

        def name_of(value: Any) -> str:
            return names[values.index(value) if value in values else 0]

        row = ChoiceRow(
            spec.label,
            name_of(self._values.get(field)),
            names,
            lambda name: self._emit(field, values[names.index(name)]),
            width=self._label_width,
        )
        row.tooltip = self._tooltip(spec)
        self._appliers[field] = lambda value: row.show(name_of(value))
        return row

    def _toggle(self, field: str, to_model: Callable[[bool], Any] = bool) -> ToggleRow:
        """A row that is on or off.  *to_model* makes the field's value of it."""
        spec = self._specs[field]
        row = ToggleRow(
            spec.label,
            bool(self._values.get(field)),
            lambda on: self._emit(field, to_model(on)),
            width=self._label_width,
        )
        row.tooltip = self._tooltip(spec)
        self._appliers[field] = lambda value: row.show(bool(value))
        return row


class _PaletteFollowingPanel(TerminalVisualRenderPanel):
    """Base of the two outline controls, which offer the palette's colours.

    Parameters
    ----------
    visual_ids, values
        See `TerminalVisualRenderPanel`.
    palette : Sequence[Sequence[float]]
        The current ``render_config.outline.palette``.  Followed live.
    """

    def __init__(
        self,
        visual_ids: Sequence[UUID],
        values: dict[str, Any],
        *,
        palette: Sequence[Sequence[float]] = (),
    ) -> None:
        self._palette = [tuple(entry) for entry in palette]
        super().__init__(visual_ids, values)

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """Also follow the palette, which has no entity id."""
        return [
            *super().subscription_specs(),
            SubscriptionSpec(RenderConfigChangedEvent, self._on_render_config_changed),
        ]

    def _on_render_config_changed(self, event: RenderConfigChangedEvent) -> None:
        palette = getattr(event.config, "palette", None)
        if event.section != "outline" or palette is None:
            return
        self._palette = [tuple(entry) for entry in palette]
        self._on_palette_changed()

    def _slot(self) -> int:
        return int(self._values.get("outline.slot") or 0)

    def _on_palette_changed(self) -> None:
        self.slot_row.set_palette(self._palette, self._slot())

    def _make_slot_row(self) -> SlotRow:
        """The colour of the whole visual, as `slot_row`."""
        spec = self._specs["outline.slot"]
        self.slot_row = SlotRow(
            spec.label,
            self._slot(),
            self._palette,
            lambda slot: self._emit("outline.slot", slot),
            width=self._label_width,
        )
        self.slot_row.tooltip = self._tooltip(spec)
        return self.slot_row

    def _placement(self) -> ChoiceRow:
        auto = str(self._values.get("default_placement", ""))
        return self._choice("outline.placement", PLACEMENT_CHOICES, auto=auto)


class TerminalVisualOutlineControls(_PaletteFollowingPanel):
    """Outline colour and placement of one visual that is not labels.

    The terminal's twin of ``QtVisualOutlineControls``.

    Parameters
    ----------
    visual_ids : Sequence[UUID]
        The visuals to drive.
    values : dict[str, Any]
        ``outline.slot``, ``outline.placement`` and ``default_placement``,
        what "Auto" comes to for this type of visual.
    palette : Sequence[Sequence[float]]
        The current ``render_config.outline.palette``.  Followed live.
    """

    section: ClassVar[str] = "visual_outline"
    DEFAULT_TITLE: ClassVar[str] = VISUAL_RENDER_TITLES["visual_outline"]

    def _build(self) -> list[Widget]:
        row = self._make_slot_row()
        self._appliers["outline.slot"] = lambda value: row.show_slot(int(value or 0))
        return [row, self._placement()]


class LabelSlotRow(SlotRow):
    """One outlined label: its number, its colour, and a cross to remove it.

    A typed number is another label.  Delete and a click on the cross remove
    it.

    Parameters
    ----------
    panel : TerminalLabelsOutlineControls
        What it edits.
    width : int
        Columns for the label.
    """

    def __init__(self, panel: TerminalLabelsOutlineControls, width: int) -> None:
        self.label_value = 0
        self._panel = panel
        self.entry = NumberEntry()
        super().__init__(
            "",
            1,
            panel._palette,
            lambda slot: panel.set_label_slot(self.label_value, slot),
            optional=False,
            width=width,
        )

    def show_label(self, value: int, slot: int) -> None:
        """Show another label and its slot."""
        self.label_value = value
        self.label = f"  Label {value}"
        self.set_palette(self._panel._palette, slot)

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        from rich.segment import Segment

        if self.entry.text is not None:
            return [Segment(f"label {self.entry.text}\u2581"[:width], styles.bright)]
        return [*super().control(width, styles), Segment("  \u2715", styles.dim)]

    def _cross(self) -> int:
        """The column of the cross."""
        room = max(0, self.size.width - self.label_width)
        return self._name_width(room) + 8

    def on_mouse_down(self, event: events.MouseDown) -> None:
        if abs(int(event.x - self.label_width) - self._cross()) <= 1:
            event.stop()
            self._remove()
        else:
            super().on_mouse_down(event)
            # Textual calls a handler of each class itself.
            event.prevent_default()

    def on_key(self, event: events.Key) -> None:
        if event.key == "delete" and self.entry.text is None:
            event.stop()
            self._remove()
            return
        number = self.entry.key(event)
        if number is not None:
            self.send(self._panel.rename_label, self.label_value, int(number))
        self.redraw()

    def on_blur(self) -> None:
        self.entry.text = None
        self.redraw()

    def _remove(self) -> None:
        self.send(self._panel.remove_label, self.label_value)


class TerminalLabelsOutlineControls(_PaletteFollowingPanel):
    """Outline mode, colour and selected labels of a labels visual.

    The terminal's twin of ``QtLabelsOutlineControls``, where the modes are
    explained.  Every row is made once, and those that mean nothing in a mode
    are hidden.

    Parameters
    ----------
    visual_ids : Sequence[UUID]
        The visuals to drive.
    values : dict[str, Any]
        ``outline.slot``, ``outline.placement``, ``outline_mode``,
        ``outline_selected_labels``, ``outline_depth_range`` and
        ``default_placement``.
    palette : Sequence[Sequence[float]]
        The current outline palette.  Followed live.
    """

    section: ClassVar[str] = "labels_outline"
    DEFAULT_TITLE: ClassVar[str] = VISUAL_RENDER_TITLES["labels_outline"]

    def _build(self) -> list[Widget]:
        mode = self._choice("outline_mode", OUTLINE_MODE_CHOICES)
        slot = self._make_slot_row()
        self.participates_row = self._toggle("outline.slot", int)
        placement = self._placement()
        self.depth_rows = self._make_depth_rows()
        self.label_rows = GrowingColumn(
            lambda _at: LabelSlotRow(self, self._label_width)
        )
        self.add_row = ButtonRow("Add label", self.add_label)
        self.add_row.tooltip = self._tooltip(self._specs["outline_selected_labels"])
        self._labels_part = column(self.label_rows, self.add_row)

        show_mode, show_toggle = (
            self._appliers[field] for field in ("outline_mode", "outline.slot")
        )
        self._appliers |= {
            "outline_mode": lambda value: (show_mode(value), self._show_mode()),
            "outline.slot": lambda value: (
                show_toggle(value),
                slot.show_slot(int(value or 0)),
            ),
            "outline_selected_labels": lambda _value: self._show_labels(),
        }
        self._show_mode()
        self._show_labels()
        return [
            mode,
            slot,
            self.participates_row,
            *self.depth_rows,
            placement,
            self._labels_part,
        ]

    def _emit(self, field: str, value: Any) -> None:
        super()._emit(field, value)
        if field == "outline_mode":
            self._show_mode()

    @property
    def mode(self) -> str:
        """The outline mode."""
        return self._values.get("outline_mode") or "per_label"

    def _show_mode(self) -> None:
        """Show the rows that mean something in the mode."""
        by_slot = self.mode in SLOT_IS_COLOUR_MODES
        self.slot_row.display = by_slot
        self.slot_row.show_slot(self._slot())
        self.participates_row.display = not by_slot
        self.participates_row.show(bool(self._slot()))
        self._labels_part.display = not by_slot
        for row in self.depth_rows:
            row.display = self.mode in DEPTH_RANGE_MODES

    def _on_palette_changed(self) -> None:
        super()._on_palette_changed()
        self._show_labels()

    # -- the depth range ---------------------------------------------------------

    def _make_depth_rows(self) -> tuple[NumberRow, NumberRow]:
        """Two numbers that the model always gets as one value."""
        from cellier.visuals._label_memory import DEFAULT_OUTLINE_DEPTH_RANGE

        spec = self._specs["outline_depth_range"]
        field = spec.field
        pair = self._values.get(field) or DEFAULT_OUTLINE_DEPTH_RANGE
        rows: list[NumberRow] = []

        def send(at: int, value: float) -> None:
            pair = [row.value for row in rows]
            pair[at] = value
            pair = coerce_depth_range(*pair)
            self._emit(field, pair)
            show(pair)

        def show(pair: Sequence[float]) -> None:
            for row, value in zip(rows, pair, strict=True):
                row.show(float(value))

        for at, high in enumerate((1.0, DEPTH_RANGE_SOLID_MAXIMUM)):
            row = NumberRow(
                f"Depth {DEPTH_RANGE_LABELS[at].lower()}",
                float(pair[at]),
                lambda value, _stepped, at=at: send(at, value),
                low=spec.minimum,
                high=high,
                step=DEPTH_RANGE_STEP,
                text=lambda value: format_number(value, spec.decimals),
                width=self._label_width,
            )
            row.tooltip = self._tooltip(spec)
            rows.append(row)
        self._appliers[field] = show
        return rows[0], rows[1]

    # -- the selected labels -----------------------------------------------------

    def _selection(self) -> dict[int, int]:
        return dict(self._values.get("outline_selected_labels") or {})

    def _show_labels(self) -> None:
        selection = sorted(self._selection().items())
        self.label_rows.set_count(len(selection))
        for row, (value, slot) in zip(self.label_rows.items, selection, strict=True):
            row.show_label(value, slot)

    def _select(self, selection: dict[int, int]) -> None:
        self._emit("outline_selected_labels", selection)
        self._show_labels()

    def add_label(self) -> None:
        """Select the label after the highest one."""
        selection = self._selection()
        selection[max(selection, default=0) + 1] = 1
        self._select(selection)

    def set_label_slot(self, value: int, slot: int) -> None:
        """Give a selected label another colour."""
        self._select({**self._selection(), value: slot})

    def rename_label(self, old: int, new: int) -> None:
        """Select the label *new* in place of *old*, if it is not one already."""
        selection = self._selection()
        if new in selection or new < 0:
            return
        selection[new] = selection.pop(old)
        self._select(selection)

    def remove_label(self, value: int) -> None:
        """Stop outlining a label."""
        selection = self._selection()
        selection.pop(value, None)
        self._select(selection)


class TerminalVisualOcclusionControls(TerminalVisualRenderPanel):
    """Whether one visual receives ambient occlusion."""

    section: ClassVar[str] = "visual_occlusion"
    DEFAULT_TITLE: ClassVar[str] = VISUAL_RENDER_TITLES["visual_occlusion"]

    def _build(self) -> list[Widget]:
        return [self._choice("ambient_occlusion", AMBIENT_OCCLUSION_CHOICES)]


class TerminalVisualPickingControls(TerminalVisualRenderPanel):
    """Whether one visual writes to the pick buffer.

    It writes like the others, and follows ``PickWriteChangedEvent``.
    """

    section: ClassVar[str] = "visual_picking"
    DEFAULT_TITLE: ClassVar[str] = VISUAL_RENDER_TITLES["visual_picking"]

    def _build(self) -> list[Widget]:
        return [self._toggle("pick_write")]

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """One ``PickWriteChangedEvent`` subscription per visual."""
        return [
            SubscriptionSpec(
                PickWriteChangedEvent,
                self._on_pick_write_changed,
                entity_id=visual_id,
            )
            for visual_id in self._visual_ids
        ]

    def _on_pick_write_changed(self, event: PickWriteChangedEvent) -> None:
        if event.source_id != self.widget_id:
            self._values["pick_write"] = event.pick_write
            self._appliers["pick_write"](event.pick_write)
