"""The loading settings of a multiscale visual, in a terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._loading import (
    LOADING_CONFIG_TITLE,
    LoadingConfigEditor,
    loading_config_fields,
    to_control_value,
)
from cellier.gui.terminal._row import discard
from cellier.gui.terminal.visuals._config_rows import ConfigRows

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

    from textual.widget import Widget

    from cellier.events import SubscriptionSpec
    from cellier.gui.terminal._row import Row


class TerminalLoadingConfigControls:
    """Every ``ProgressiveLoadingConfig`` field of a multiscale visual.

    The terminal's twin of ``QtLoadingConfigControls``, where the rows and
    the wiring are explained.

    Parameters
    ----------
    visual_id : UUID or Sequence[UUID]
        The visual, or the visuals edited together.
    loading : Mapping[str, Any]
        The current config, as ``ProgressiveLoadingConfig.model_dump()``.
    n_levels : int or None
        The visual's level count, the most "Backstop level" offers.
    title : str or None
        The name above the rows.  Defaults to `DEFAULT_TITLE`.
    """

    DEFAULT_TITLE = LOADING_CONFIG_TITLE

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        *,
        loading: Mapping[str, Any],
        n_levels: int | None = None,
        title: str | None = None,
    ) -> None:
        self.widget_id = uuid4()
        self._editor = LoadingConfigEditor(
            normalize_visual_ids(visual_id),
            loading,
            self.widget_id,
            self.changed.emit,
            self._show,
        )
        self._rows = ConfigRows(
            self.DEFAULT_TITLE if title is None else title,
            loading_config_fields(n_levels),
            self._editor.edit,
        )
        self._show(dict(loading), "")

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
        """One ``LoadingConfigChangedEvent`` subscription per visual."""
        return self._editor.subscription_specs()

    def _show(self, config: dict[str, Any], error: str) -> None:
        values = {name: to_control_value(name, value) for name, value in config.items()}
        self._rows.show(values, error)
