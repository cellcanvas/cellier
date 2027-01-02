"""The "Level of detail" control: toolkit-neutral logic.

One control per multiscale image or labels visual: a slider for
``appearance.settled_lod_bias`` and a checkbox for "coarsest while
moving".  The checkbox edits the setting of the view the control is shown
in: ``coarsest_while_moving_3d`` in a 3D view and
``coarsest_while_moving_2d`` in a 2D one.

The Qt and anywidget controls import everything that is not toolkit from
here, so the two cannot drift.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cellier._weak_callback import weak_callback
from cellier.events import (
    AppearanceChangedEvent,
    AppearanceUpdateEvent,
    DimsChangedEvent,
)
from cellier.gui._appearance_fields import group_specs
from cellier.gui._image_controls import (
    displayed_dimensions,
    validate_n_displayed_dimensions,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from uuid import UUID

    from cellier.events import SubscriptionSpec

LEVEL_OF_DETAIL_TITLE = "Level of detail"

SETTLED_BIAS_LABEL = "Settled bias"
COARSEST_LABEL = "Coarsest while moving"

#: Slider bounds for ``settled_lod_bias``.  Higher is coarser.
SETTLED_BIAS_RANGE: tuple[float, float] = (0.001, 5.0)

#: The appearance fields the control drives.
LEVEL_OF_DETAIL_FIELDS: tuple[str, ...] = (
    "settled_lod_bias",
    "coarsest_while_moving_3d",
    "coarsest_while_moving_2d",
)


#: What a control shows for a value it was not given: the model's defaults.
DEFAULT_VALUES: dict[str, Any] = {
    "settled_lod_bias": 1.0,
    "coarsest_while_moving_3d": True,
    "coarsest_while_moving_2d": False,
}


def moving_field(n_displayed_dimensions: int) -> str:
    """The "coarsest while moving" field of a view.

    Parameters
    ----------
    n_displayed_dimensions : int
        2 or 3: what the view the control is shown in displays.

    Returns
    -------
    str
        ``"coarsest_while_moving_3d"`` for 3, ``"coarsest_while_moving_2d"``
        otherwise.
    """
    if n_displayed_dimensions == 3:
        return "coarsest_while_moving_3d"
    return "coarsest_while_moving_2d"


def level_of_detail_values(appearance: Any) -> dict[str, Any]:
    """Read the control's construction values off an appearance with levels.

    Parameters
    ----------
    appearance : appearance model
        A multiscale image or labels appearance, or an in-memory one (whose
        levels are its brick route's).

    Returns
    -------
    dict
        ``settled_lod_bias`` (float) and the two ``coarsest_while_moving``
        booleans keyed by field name.  An appearance without the 3D setting
        (an in-memory one: a 3D view of it loads the whole volume) also has
        ``has_moving_3d: False``, and the checkbox is hidden in 3D.
    """
    values = {
        "settled_lod_bias": float(appearance.settled_lod_bias),
        "coarsest_while_moving_3d": bool(
            getattr(appearance, "coarsest_while_moving_3d", False)
        ),
        "coarsest_while_moving_2d": bool(appearance.coarsest_while_moving_2d),
    }
    if not hasattr(appearance, "coarsest_while_moving_3d"):
        values["has_moving_3d"] = False
    return values


def from_control_value(field: str, value: Any) -> Any:
    """Coerce a control's value to the model's type for *field*."""
    if field == "settled_lod_bias":
        return float(value)
    return bool(value)


def control_values(values: Mapping[str, Any] | None) -> dict[str, Any]:
    """The value of every field of the control, with defaults for missing ones."""
    given = {**DEFAULT_VALUES, **(values or {})}
    return {
        field: from_control_value(field, given[field])
        for field in LEVEL_OF_DETAIL_FIELDS
    }


class LevelOfDetailEditor:
    """The toolkit-neutral half of a level-of-detail control.

    Parameters
    ----------
    visual_ids : Sequence[UUID]
        The visuals edited together.  One update is sent per visual.
    values : Mapping[str, Any] or None
        Their current values, from `level_of_detail_values`.
    n_displayed_dimensions : int
        What the view displays now, 2 or 3.
    scene_ids : Sequence[UUID]
        The scenes followed to keep that number current.
    source_id : UUID
        The widget's id, stamped on each edit.
    emit : Callable[[AppearanceUpdateEvent], None]
        Sends an edit (the widget's ``changed.emit``).
    show : Callable[[str, Any], None]
        Takes the new value of a field, without sending it back.
    show_dimensions : Callable[[], None]
        `n_displayed_dimensions` was set: show the checkbox of `moving_field`,
        or hide it (`moving_shown`).

    Both *show* callbacks are held weakly (see `FieldEditor`).
    """

    def __init__(
        self,
        visual_ids: Sequence[UUID],
        values: Mapping[str, Any] | None,
        n_displayed_dimensions: int,
        scene_ids: Sequence[UUID],
        source_id: UUID,
        emit: Callable[[AppearanceUpdateEvent], None],
        show: Callable[[str, Any], None],
        show_dimensions: Callable[[], None],
    ) -> None:
        self.visual_ids: tuple[UUID, ...] = tuple(visual_ids)
        self.values = control_values(values)
        # An in-memory appearance has no 3D setting: no checkbox in 3D.
        self.has_moving_3d = bool((values or {}).get("has_moving_3d", True))
        self._n_displayed_dimensions = validate_n_displayed_dimensions(
            n_displayed_dimensions
        )
        self._scene_ids = tuple(scene_ids)
        self._source_id = source_id
        self._emit = emit
        self._show = weak_callback(show)
        self._show_dimensions = weak_callback(show_dimensions)

    @property
    def n_displayed_dimensions(self) -> int:
        """What the view displays, 2 or 3; picks the checkbox's field."""
        return self._n_displayed_dimensions

    @n_displayed_dimensions.setter
    def n_displayed_dimensions(self, value: int) -> None:
        self._n_displayed_dimensions = validate_n_displayed_dimensions(value)
        self._show_dimensions()

    @property
    def moving_field(self) -> str:
        """The appearance field the checkbox edits now."""
        return moving_field(self._n_displayed_dimensions)

    @property
    def moving_shown(self) -> bool:
        """Whether the checkbox is shown now."""
        return self.has_moving_3d or self._n_displayed_dimensions != 3

    def subscription_specs(
        self,
        on_changed: Callable[[AppearanceChangedEvent], None],
        on_dims_changed: Callable[[DimsChangedEvent], None],
    ) -> list[SubscriptionSpec]:
        """One appearance subscription per visual, one dims one per scene.

        Both handlers are the widget's own methods that call the editor's
        method of the same name (see `FieldEditor.subscription_specs`).
        """
        return [
            *group_specs(AppearanceChangedEvent, on_changed, self.visual_ids),
            *group_specs(DimsChangedEvent, on_dims_changed, self._scene_ids),
        ]

    def edit(self, field: str, value: Any) -> None:
        """Send *value* for *field*: one update event per visual."""
        if field == "coarsest_while_moving_3d" and not self.has_moving_3d:
            return
        value = from_control_value(field, value)
        self.values[field] = value
        for visual_id in self.visual_ids:
            self._emit(
                AppearanceUpdateEvent(
                    source_id=self._source_id,
                    visual_id=visual_id,
                    field=field,
                    value=value,
                )
            )

    def on_changed(self, event: AppearanceChangedEvent) -> None:
        """The model changed: show it, unless the change is this widget's own."""
        field = event.field_name
        if event.source_id == self._source_id or field not in LEVEL_OF_DETAIL_FIELDS:
            return
        self.values[field] = from_control_value(field, event.new_value)
        self._show(field, self.values[field])

    def on_dims_changed(self, event: DimsChangedEvent) -> None:
        """Follow a scene's switch between 2D and 3D display."""
        if not event.displayed_axes_changed:
            return
        n = displayed_dimensions(event.dims_state)
        if n is not None and n != self._n_displayed_dimensions:
            self.n_displayed_dimensions = n
