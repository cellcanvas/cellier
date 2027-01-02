"""The "Level of detail" control wired to the event bus (anywidget)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import traitlets
from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._image_controls import validate_n_displayed_dimensions
from cellier.gui._level_of_detail import (
    COARSEST_LABEL,
    LEVEL_OF_DETAIL_FIELDS,
    LEVEL_OF_DETAIL_TITLE,
    SETTLED_BIAS_LABEL,
    SETTLED_BIAS_RANGE,
    LevelOfDetailEditor,
    control_values,
)
from cellier.gui.anywidget._loop import CellierAnyWidget
from cellier.gui.anywidget._teardown import close_aux_widgets

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

    from cellier.events import (
        AppearanceChangedEvent,
        DimsChangedEvent,
        SubscriptionSpec,
    )

_STATIC = Path(__file__).parent / "static"


class AnywidgetLevelOfDetailControls(CellierAnyWidget):
    """Settled bias slider and "coarsest while moving" checkbox.

    Mirrors ``QtLevelOfDetailControls``.  The front end shows one checkbox,
    bound to ``coarsest_while_moving_3d`` while ``n_displayed_dimensions`` is
    3 and to ``coarsest_while_moving_2d`` otherwise.  The bias is sent on a
    settled ``change`` of the slider, not while it is dragged, because a
    bias change reslices.

    Parameters
    ----------
    visual_id :
        The visual the control drives, or a sequence driven in lock-step.
    values :
        The appearance's current values, keyed by field name:
        ``settled_lod_bias`` (float), ``coarsest_while_moving_3d`` and
        ``coarsest_while_moving_2d`` (bool), and ``has_moving_3d: False``
        for an appearance without the 3D setting, which hides that
        checkbox in 3D.  Missing keys take the model's defaults.
    n_displayed_dimensions :
        What the view displays now, 2 or 3.
    scene_ids :
        Scenes whose ``DimsChangedEvent`` the control follows.
    """

    _esm = _STATIC / "level_of_detail.js"
    _css = _STATIC / "level_of_detail.css"

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    DEFAULT_TITLE = LEVEL_OF_DETAIL_TITLE

    title = traitlets.Unicode(DEFAULT_TITLE).tag(sync=True)
    labels = traitlets.Dict().tag(sync=True)
    bias_range = traitlets.List(traitlets.Float()).tag(sync=True)

    settled_lod_bias = traitlets.Float(1.0).tag(sync=True)
    coarsest_while_moving_3d = traitlets.Bool(True).tag(sync=True)
    coarsest_while_moving_2d = traitlets.Bool(False).tag(sync=True)
    #: Whether the appearance has the 3D setting; the checkbox hides in 3D
    #: when it does not (an in-memory visual).
    has_moving_3d = traitlets.Bool(True).tag(sync=True)
    n_displayed_dimensions = traitlets.Int(3).tag(sync=True)

    @traitlets.validate("n_displayed_dimensions")
    def _validate_n_displayed_dimensions(self, proposal):
        return validate_n_displayed_dimensions(proposal["value"])

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        values: Mapping[str, Any] | None = None,
        *,
        n_displayed_dimensions: int = 3,
        scene_ids: Sequence[UUID] = (),
        **kwargs,
    ) -> None:
        super().__init__(
            **control_values(values),
            has_moving_3d=bool((values or {}).get("has_moving_3d", True)),
            n_displayed_dimensions=n_displayed_dimensions,
            labels={"bias": SETTLED_BIAS_LABEL, "moving": COARSEST_LABEL},
            bias_range=list(SETTLED_BIAS_RANGE),
            **kwargs,
        )
        self.widget_id = uuid4()
        self._editor = LevelOfDetailEditor(
            normalize_visual_ids(visual_id),
            values,
            n_displayed_dimensions,
            scene_ids,
            self.widget_id,
            self.changed.emit,
            self._set_field,
            self._show_dimensions,
        )
        self._applying = False
        self.observe(self._on_trait_change, names=list(LEVEL_OF_DETAIL_FIELDS))
        self.observe(self._on_dimensions_set, names="n_displayed_dimensions")

    # -- public interface -----------------------------------------------------

    @property
    def widget(self) -> AnywidgetLevelOfDetailControls:
        """An ``AnyWidget`` is itself the embeddable element."""
        return self

    @property
    def moving_field(self) -> str:
        """The appearance field the checkbox edits now."""
        return self._editor.moving_field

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
        """One appearance subscription per visual, one dims one per scene."""
        return self._editor.subscription_specs(
            self._on_appearance_changed, self._on_dims_changed
        )

    # -- model -> widget ------------------------------------------------------

    def _on_appearance_changed(self, event: AppearanceChangedEvent) -> None:
        self._editor.on_changed(event)

    def _on_dims_changed(self, event: DimsChangedEvent) -> None:
        self._editor.on_dims_changed(event)

    def _show_dimensions(self) -> None:
        self.n_displayed_dimensions = self._editor.n_displayed_dimensions

    def _on_dimensions_set(self, change) -> None:
        """Keep the editor on the trait, which anyone may set."""
        if change["new"] != self._editor.n_displayed_dimensions:
            self._editor.n_displayed_dimensions = change["new"]

    def _set_field(self, name: str, value) -> None:
        self._applying = True
        try:
            setattr(self, name, value)
        finally:
            self._applying = False

    # -- widget -> model ------------------------------------------------------

    def _on_trait_change(self, change) -> None:
        if self._applying:
            return
        self._editor.edit(change["name"], change["new"])
