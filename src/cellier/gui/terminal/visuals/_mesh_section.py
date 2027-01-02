"""How a mesh is drawn in a 2D view, in a terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._mesh_section import (
    MESH_SECTION_TITLE,
    MeshSectionEditor,
    SectionVisibility,
    mesh_section_fields,
)
from cellier.gui.terminal._row import discard
from cellier.gui.terminal.visuals._config_rows import ConfigRows

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

    from textual.widget import Widget

    from cellier.events import SubscriptionSpec
    from cellier.gui.terminal._row import Row


class TerminalMeshSectionControls:
    """How a mesh is drawn in a 2D view: every ``MeshSectionConfig`` field.

    The terminal's twin of ``QtMeshSectionControls``, where the rows and the
    wiring are explained.

    Parameters
    ----------
    visual_id : UUID or Sequence[UUID]
        The mesh visual, or the visuals edited together.
    section : Mapping[str, Any]
        The current config, as ``MeshSectionConfig.model_dump()``.
    title : str or None
        The name above the rows.  Defaults to `DEFAULT_TITLE`.
    displayed_dimensions : Mapping[UUID, int] or None
        Scene id to how many dimensions it displays now.  The rows are shown
        while one of them displays two.  Empty keeps them always shown.
    """

    DEFAULT_TITLE = MESH_SECTION_TITLE

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        *,
        section: Mapping[str, Any],
        title: str | None = None,
        displayed_dimensions: Mapping[UUID, int] | None = None,
    ) -> None:
        self.widget_id = uuid4()
        self._editor = MeshSectionEditor(
            normalize_visual_ids(visual_id),
            section,
            self.widget_id,
            self.changed.emit,
            self._show,
        )
        self._rows = ConfigRows(
            self.DEFAULT_TITLE if title is None else title,
            mesh_section_fields(),
            self._editor.edit,
        )
        self._show(dict(section), "")
        self._visibility = SectionVisibility(displayed_dimensions, self._set_shown)
        self._set_shown(self._visibility.visible)

    @property
    def widget(self) -> Widget:
        """The Textual widget to put into a layout."""
        return self._rows.widget

    @property
    def shown(self) -> bool:
        """Whether the rows are shown: a followed scene displays 2D."""
        return self._visibility.visible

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
        """One ``MeshSectionChangedEvent`` per visual, one dims per scene."""
        return [
            *self._editor.subscription_specs(),
            *self._visibility.subscription_specs(),
        ]

    def _show(self, config: dict[str, Any], error: str) -> None:
        self._rows.show(config, error)

    def _set_shown(self, shown: bool) -> None:
        self.widget.display = shown
