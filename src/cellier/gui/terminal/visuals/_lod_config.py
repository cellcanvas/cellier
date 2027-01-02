"""The level-of-detail settings of a multiscale mesh, in a terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._lod import LOD_CONFIG_TITLE, LodConfigEditor, lod_config_fields
from cellier.gui.terminal._row import discard
from cellier.gui.terminal.visuals._config_rows import ConfigRows

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

    from textual.widget import Widget

    from cellier.events import SubscriptionSpec
    from cellier.gui.terminal._row import Row


class TerminalLodConfigControls:
    """The level-of-detail settings of a multiscale mesh, one row each.

    The terminal's twin of ``QtLodConfigControls``, where the rows and
    the wiring are explained.

    Parameters
    ----------
    visual_id : UUID or Sequence[UUID]
        The visual, or the visuals edited together.
    lod : Mapping[str, Any]
        The current config, as ``GeometryLodConfig.model_dump()``.
    title : str or None
        The name above the rows.  Defaults to `DEFAULT_TITLE`.
    """

    DEFAULT_TITLE = LOD_CONFIG_TITLE

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        *,
        lod: Mapping[str, Any],
        title: str | None = None,
    ) -> None:
        self.widget_id = uuid4()
        self._editor = LodConfigEditor(
            normalize_visual_ids(visual_id),
            lod,
            self.widget_id,
            self.changed.emit,
            self._show,
        )
        self._rows = ConfigRows(
            self.DEFAULT_TITLE if title is None else title,
            lod_config_fields(),
            self._editor.edit,
        )
        self._show(dict(lod), "")

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._rows.widget

    @property
    def config(self) -> dict[str, Any]:
        """The settings as last reported by the model."""
        return dict(self._editor.config)

    @property
    def error(self) -> str:
        """The reason the last edit was refused, or ""."""
        return self._rows.error.text

    def input(self, field: str) -> Row:
        """The row of one field (for tests and scripting)."""
        return self._rows.rows[field]

    @property
    def visual_ids(self) -> tuple[UUID, ...]:
        """The visual ids this widget drives, always as a tuple."""
        return self._editor.visual_ids

    def close(self) -> None:
        """Leave the bus, and the app."""
        self.closed.emit()
        discard(self.widget)

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """One ``LodConfigChangedEvent`` subscription per visual."""
        return self._editor.subscription_specs()

    def _show(self, config: dict[str, Any], error: str) -> None:
        self._rows.show(config, error)
