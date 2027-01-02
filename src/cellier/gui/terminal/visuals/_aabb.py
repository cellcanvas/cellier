"""The bounding box of a visual, in a terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from psygnal import Signal

from cellier.gui._aabb import AABBEditor
from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._gaussian_splat_controls import color_to_hex
from cellier.gui.terminal._choices import ToggleRow
from cellier.gui.terminal._color import ColorRow
from cellier.gui.terminal._row import NumberRow, discard, titled

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    from textual.widget import Widget

    from cellier.events import AABBChangedEvent, SubscriptionSpec
    from cellier.gui.terminal._row import Row


class TerminalAABBWidget:
    """Whether a visual's bounding box is drawn, how wide, and in which color.

    The terminal's twin of ``QtAABBWidget``.

    Parameters
    ----------
    visual_id : UUID or Sequence[UUID]
        The visual, or the visuals edited together.
    initial_enabled : bool
        Whether the box is drawn.
    initial_line_width : float
        The width of its lines, in pixels.
    initial_color : str
        The color of its lines, as CSS writes it.
    title : str or None
        The name above the rows.  Defaults to `DEFAULT_TITLE`.
    """

    DEFAULT_TITLE = "Bounding box"

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        *,
        initial_enabled: bool = False,
        initial_line_width: float = 2.0,
        initial_color: str = "#ffffff",
        title: str | None = None,
    ) -> None:
        self.widget_id = uuid4()
        self._editor = AABBEditor(
            normalize_visual_ids(visual_id),
            self.widget_id,
            self.changed.emit,
            self._show,
        )
        edit = self._editor.edit
        #: Field -> its row.
        self.rows: dict[str, Row] = {
            "enabled": ToggleRow(
                "Show", initial_enabled, lambda value: edit("enabled", value)
            ),
            "line_width": NumberRow(
                "Width (px)",
                initial_line_width,
                lambda value, _stepped: edit("line_width", value),
                low=0.5,
                high=20.0,
                step=0.5,
                text="{:.1f}".format,
            ),
            "color": ColorRow(
                "Color",
                color_to_hex(initial_color),
                lambda value: edit("color", value),
            ),
        }
        self._widget = titled(
            self.DEFAULT_TITLE if title is None else title, *self.rows.values()
        )

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._widget

    @property
    def visual_ids(self) -> tuple[UUID, ...]:
        """The visual ids this widget drives, always as a tuple."""
        return self._editor.visual_ids

    def close(self) -> None:
        """Leave the bus, and the app."""
        self.closed.emit()
        discard(self._widget)

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """One ``AABBChangedEvent`` subscription per visual."""
        return self._editor.subscription_specs(self._on_aabb_changed)

    def _on_aabb_changed(self, event: AABBChangedEvent) -> None:
        self._editor.on_changed(event)

    def _show(self, field: str, value: Any) -> None:
        self.rows[field].show(color_to_hex(value) if field == "color" else value)
