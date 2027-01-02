"""The render-settings panels, in a terminal.  One per section of the config."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar
from uuid import uuid4

from psygnal import Signal

from cellier.events import (
    RenderConfigChangedEvent,
    RenderConfigUpdateEvent,
    SubscriptionSpec,
)
from cellier.gui._render_controls import (
    RADIUS_SLIDER_HEADROOM,
    RENDER_CONTROLS,
    RENDER_SECTION_TITLES,
    render_config_path,
    with_api_path,
)
from cellier.gui.terminal._choices import ToggleRow
from cellier.gui.terminal._dataset_info import InfoLine
from cellier.gui.terminal._row import (
    ButtonRow,
    NumberRow,
    discard,
    format_number,
    heading,
    label_width,
    titled,
)
from cellier.gui.terminal._slider import SliderRow

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from uuid import UUID

    from textual.widget import Widget

    from cellier.gui._render_controls import RenderControl
    from cellier.gui.terminal._row import Row
    from cellier.render._config import (
        AmbientOcclusionConfig,
        ReduceCanvasResolutionConfig,
        TemporalAccumulationConfig,
    )

#: Seconds between two looks at the values that no event announces.
READOUT_S = 0.5


class Readout(InfoLine):
    """A value that is derived, and read again and again.

    Parameters
    ----------
    label : str
        Shown on the left.
    read : Callable[[], str]
        Gives the value.
    width : int
        Columns for the label.
    """

    def __init__(self, label: str, read: Callable[[], str], width: int) -> None:
        self._read = read
        super().__init__(f" {label}", read(), width - 1)

    def on_mount(self) -> None:
        self.set_interval(READOUT_S, self.read)

    def read(self) -> None:
        """Read it, and draw it if it is another."""
        value = self._read()
        if value != self.value:
            self.value = value
            self.refresh()


class TerminalRenderConfigPanel:
    """Base of the panels: the rows that the shared table lists for a section.

    Parameters
    ----------
    config : Any
        The live config of the section, to read the first values from.
    """

    #: Which section this panel drives.
    section: ClassVar[str] = ""

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(self, config: Any) -> None:
        self.widget_id: UUID = uuid4()
        controls = RENDER_CONTROLS[self.section]
        # The switches have long names and need no room beside them.
        self._label_width = label_width(
            *(spec.label for spec in controls if spec.kind != "bool")
        )
        #: Field -> its row.
        self.rows: dict[str, Row] = {}
        #: Field -> what puts a value of the model into it.
        self._appliers: dict[str, Callable[[Any], None]] = {}
        self._readouts: list[Readout] = []
        parts = self._build(config)
        self._widget = titled(RENDER_SECTION_TITLES[self.section], *parts)

    def _build(self, config: Any) -> list[Widget]:
        """Make the rows, with the name of each group above it."""
        return self._spec_rows(config, RENDER_CONTROLS[self.section])

    def _spec_rows(self, config: Any, specs: Iterable[RenderControl]) -> list[Widget]:
        parts: list[Widget] = []
        group = None
        for spec in specs:
            if spec.group != group:
                group = spec.group
                parts.append(heading(f" {group}"))
            parts += self._spec_parts(spec, _read(config, spec.field))
        return parts

    def _spec_parts(self, spec: RenderControl, value: Any) -> list[Widget]:
        """Make the rows of one field."""
        return [self._spec_row(spec, value)]

    # -- the contract of a control ------------------------------------------------

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._widget

    def close(self) -> None:
        """Leave the bus, and the app."""
        self.closed.emit()
        discard(self._widget)

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """Every change of the render config, which has no entity id."""
        return [
            SubscriptionSpec(RenderConfigChangedEvent, self._on_render_config_changed)
        ]

    def refresh_readouts(self) -> None:
        """Read the derived values again.  On a screen that happens by itself."""
        for readout in self._readouts:
            readout.read()

    # -- events --------------------------------------------------------------------

    def _emit(self, field: str, value: Any) -> None:
        self.changed.emit(
            RenderConfigUpdateEvent(
                source_id=self.widget_id,
                section=self.section,
                field=field,
                value=value,
            )
        )

    def _on_render_config_changed(self, event: RenderConfigChangedEvent) -> None:
        if event.source_id == self.widget_id or event.section != self.section:
            return
        if event.field_name is None:  # the whole section was replaced
            for field, apply in self._appliers.items():
                apply(_read(event.config, field))
        elif event.field_name in self._appliers:
            self._appliers[event.field_name](event.new_value)
        self.refresh_readouts()

    # -- rows ------------------------------------------------------------------------

    def _spec_row(
        self, spec: RenderControl, value: Any, *, high: float | None = None
    ) -> Row:
        """Make the row of one field.  *high* is for one without a maximum."""
        field, width = spec.field, self._label_width

        def send(value: Any) -> None:
            self._emit(field, value)

        if spec.kind == "bool":
            own = max(width, len(spec.label) + 2)
            row: Row = ToggleRow(spec.label, value, send, width=own)
        elif spec.kind == "int":
            row = NumberRow(
                spec.label,
                value,
                lambda value, _stepped: send(round(value)),
                low=spec.minimum,
                high=spec.maximum,
                text=lambda value: str(round(value)),
                width=width,
            )
        elif spec.kind == "float":
            row = SliderRow(
                spec.label,
                value,
                spec.minimum,
                spec.maximum if high is None else high,
                send,
                text=lambda value: format_number(value, spec.decimals),
                width=width,
            )
        else:
            raise ValueError(f"unknown render control kind: {spec.kind!r}")
        row.tooltip = with_api_path(
            spec.tooltip, render_config_path(self.section, field)
        )
        self.rows[field], self._appliers[field] = row, row.show
        return row

    def _readout(self, label: str, read: Callable[[], str]) -> Readout:
        readout = Readout(label, read, self._label_width)
        self._readouts.append(readout)
        return readout


class TerminalAmbientOcclusionControls(TerminalRenderConfigPanel):
    """Ambient occlusion settings.

    The terminal's twin of ``QtAmbientOcclusionControls``.

    Parameters
    ----------
    config : AmbientOcclusionConfig
        The live config, ``controller.render_config.ambient_occlusion``.
    effective_radius : Callable[[], float | None] or None
        Gives the radius in use, in scene units.  ``None`` leaves that line
        out.
    """

    section: ClassVar[str] = "ambient_occlusion"

    def __init__(
        self,
        config: AmbientOcclusionConfig,
        *,
        effective_radius: Callable[[], float | None] | None = None,
    ) -> None:
        self._effective_radius = effective_radius
        super().__init__(config)

    def _build(self, config: AmbientOcclusionConfig) -> list[Widget]:
        specs = {spec.field: spec for spec in RENDER_CONTROLS[self.section]}
        fraction_spec = specs.pop("auto_radius_fraction")
        radius_spec = specs.pop("radius")
        in_use = self._effective_radius() if self._effective_radius else None
        radius = float(config.radius or in_use or 1.0)

        # No radius *is* the automatic one; there is no field for it.
        self.auto_row = ToggleRow(
            "Derive from scene size", config.radius is None, self._on_auto, width=24
        )
        self.auto_row.tooltip = (
            "A radius is in scene units, and a fixed default means nothing across "
            "coordinate systems: a bounding box may be 96 units or 0.0003."
        )
        fraction = self._spec_row(fraction_spec, config.auto_radius_fraction)
        explicit = self._spec_row(
            radius_spec,
            radius,
            high=max((in_use or radius) * RADIUS_SLIDER_HEADROOM, 1.0),
        )
        self._appliers["radius"] = self._show_radius
        self._show_auto()
        parts = [heading(" Radius"), self.auto_row, fraction, explicit]
        if self._effective_radius is not None:
            read = self._effective_radius
            parts.append(self._readout("In use", lambda: _radius_text(read())))
        return [*self._spec_rows(config, specs.values()), *parts]

    def _show_auto(self) -> None:
        auto = self.auto_row.value
        self.rows["auto_radius_fraction"].disabled = not auto
        self.rows["radius"].disabled = auto

    def _on_auto(self, auto: bool) -> None:
        self._emit("radius", None if auto else self.rows["radius"].value)
        self._show_auto()

    def _show_radius(self, value: float | None) -> None:
        self.auto_row.show(value is None)
        self._show_auto()
        if value is not None:
            self.rows["radius"].show(value)


class TerminalTemporalControls(TerminalRenderConfigPanel):
    """Temporal accumulation settings.

    The terminal's twin of ``QtTemporalControls``.

    Parameters
    ----------
    config : TemporalAccumulationConfig
        The live config, ``controller.render_config.temporal``.
    frame_count : Callable[[], int | None] or None
        Gives how many frames are in the average.  ``None`` leaves that line
        out.
    on_reset : Callable[[], None] or None
        Throws the average away.  ``None`` leaves the button out.
    """

    section: ClassVar[str] = "temporal"

    def __init__(
        self,
        config: TemporalAccumulationConfig,
        *,
        frame_count: Callable[[], int | None] | None = None,
        on_reset: Callable[[], None] | None = None,
    ) -> None:
        self._frame_count, self._on_reset = frame_count, on_reset
        super().__init__(config)

    def _build(self, config: TemporalAccumulationConfig) -> list[Widget]:
        parts = super()._build(config)
        if self._frame_count is not None:
            read = self._frame_count
            parts.append(self._readout("State", lambda: convergence_text(read())))
        if self._on_reset is not None:
            button = ButtonRow("Reset history", self._reset)
            button.tooltip = (
                "Discard the average and start again from the next frame. "
                "Every camera and content change does this already."
            )
            parts.append(button)
        return parts

    def _reset(self) -> None:
        self._on_reset()
        self.refresh_readouts()


class TerminalReduceResolutionControls(TerminalRenderConfigPanel):
    """Which motions draw the canvas with fewer pixels, and with how many.

    The pixels of the canvas, not the resolution of the data.

    Parameters
    ----------
    config : ReduceCanvasResolutionConfig
        The live config,
        ``controller.render_config.reduce_canvas_resolution_while_moving``.
    """

    section: ClassVar[str] = "reduce_canvas_resolution_while_moving"

    def __init__(self, config: ReduceCanvasResolutionConfig) -> None:
        super().__init__(config)


def _radius_text(value: float | None) -> str:
    return f"{value:.4g} scene units" if value else "no canvas yet"


#: Frames after which the average has all but converged at the default weight.
_SETTLED_FRAMES = 10


def convergence_text(count: int | None) -> str:
    """Whether the average of *count* frames has settled, in words."""
    if count is None:
        return "not accumulating"
    if count == 0:
        return "restarting"
    word = "settling" if count < _SETTLED_FRAMES else "settled"
    return f"{word} ({count} frames)"


def _read(config: Any, field: str) -> Any:
    """Read a dotted path off a config."""
    for name in field.split("."):
        config = getattr(config, name)
    return config
