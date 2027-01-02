"""The Gaussian splat control for anywidget."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import traitlets
from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._gaussian_splat_controls import (
    GAUSSIAN_SPLAT_TITLE,
    GaussianSplatControlsModel,
    GaussianSplatEditor,
)
from cellier.gui.anywidget._loop import CellierAnyWidget
from cellier.gui.anywidget._teardown import close_aux_widgets

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

    from cellier.events import SubscriptionSpec

_STATIC = Path(__file__).parent / "static"


class AnywidgetGaussianSplatControls(CellierAnyWidget):
    """Every setting of a Gaussian splat visual, in one control.

    The notebook counterpart of
    `cellier.gui.qt.visuals.QtGaussianSplatControls`.

    Parameters
    ----------
    visual_id :
        The visual, or a group of them (an ``OrthoViewer``'s panel
        siblings), edited together.
    model :
        The rows and their starting values.
    displayed_dimensions :
        Scene id to how many dimensions it displays now (2 or 3), for each
        scene the visuals are in.  The control follows these scenes'
        ``DimsChangedEvent``.  Empty (the default) shows every row.
    """

    _esm = _STATIC / "gaussian_splat.js"
    _css = _STATIC / "gaussian_splat.css"

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    DEFAULT_TITLE = GAUSSIAN_SPLAT_TITLE
    """Name shown when no ``title=`` is given."""

    title = traitlets.Unicode(DEFAULT_TITLE).tag(sync=True)
    #: What is shown: ``{"rows", "values", "hidden", "error"}``.  One trait,
    #: so that a front end never draws new rows with old values.
    state = traitlets.Dict({}).tag(sync=True)
    #: Set by the front end: ``{"row", "value", "serial"}``.
    edit = traitlets.Dict({}).tag(sync=True)

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        model: GaussianSplatControlsModel,
        *,
        title: str | None = None,
        displayed_dimensions: Mapping[UUID, int] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(title=self.DEFAULT_TITLE if title is None else title, **kwargs)
        self.widget_id = uuid4()
        self._editor = GaussianSplatEditor(
            normalize_visual_ids(visual_id),
            model,
            self.widget_id,
            self.changed.emit,
            self._show,
            displayed_dimensions,
        )
        self._shown: dict[str, Any] = {}
        self._show("")
        self.observe(self._on_edit, names="edit")
        self.observe(self._keep_shown, names="state")

    # -- Public interface ------------------------------------------------------

    @property
    def widget(self) -> AnywidgetGaussianSplatControls:
        """An ``AnyWidget`` is itself the embeddable element."""
        return self

    @property
    def editor(self) -> GaussianSplatEditor:
        """The toolkit-neutral half (for tests and scripting)."""
        return self._editor

    @property
    def error(self) -> str:
        """The reason the last edit was refused, or ""."""
        return self._shown["error"]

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
        """Every event that changes what the control shows."""
        return self._editor.subscription_specs()

    # -- widget -> model -------------------------------------------------------

    def _on_edit(self, change) -> None:
        edit = change["new"] or {}
        if "row" in edit:
            self._editor.edit(edit["row"], edit.get("value"))

    # -- model -> widget -------------------------------------------------------

    def _show(self, error: str) -> None:
        editor = self._editor
        self._shown = {
            # Lists, as they come back from a front end.
            "rows": [
                {
                    k: list(v) if isinstance(v, tuple) else v
                    for k, v in r._asdict().items()
                }
                for r in editor.rows
            ],
            "values": {
                k: list(v) if isinstance(v, (list, tuple)) else v
                for k, v in editor.values.items()
            },
            "hidden": editor.hidden,
            "error": error,
        }
        self.state = self._shown

    def _keep_shown(self, change) -> None:
        """Put back ``state`` when a host overwrites it.

        It is written by this side only.  marimo sends a widget's whole state
        with every front-end edit, so the front end's copy, which is the one
        from before the edit, arrives with the edit and would replace what
        the edit just produced.
        """
        if change["new"] != self._shown:
            self.state = self._shown


__all__ = ["AnywidgetGaussianSplatControls"]
