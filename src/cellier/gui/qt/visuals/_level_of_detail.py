"""The "Level of detail" control wired to the event bus (Qt)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from psygnal import Signal

from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._level_of_detail import (
    COARSEST_LABEL,
    LEVEL_OF_DETAIL_TITLE,
    SETTLED_BIAS_LABEL,
    SETTLED_BIAS_RANGE,
    LevelOfDetailEditor,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

    from cellier.events import (
        AppearanceChangedEvent,
        DimsChangedEvent,
        SubscriptionSpec,
    )


class QtLevelOfDetailControls:
    """Settled bias slider and "coarsest while moving" checkbox.

    Drives ``settled_lod_bias``, ``coarsest_while_moving_3d`` and
    ``coarsest_while_moving_2d`` on a multiscale image or labels
    appearance.  The checkbox shows and edits the setting of the view the
    control is in: the 3D one while `n_displayed_dimensions` is 3,
    the 2D one otherwise.

    Changing ``settled_lod_bias`` reslices, so its ``AppearanceUpdateEvent``
    is emitted when the slider is released, not on every tick.

    Wire to the controller after construction:

        control = QtLevelOfDetailControls(visual_id, values)
        controller.connect_widget(
            control, subscription_specs=control.subscription_specs()
        )

    Parameters
    ----------
    visual_id :
        The visual the control drives.  A sequence drives every listed
        visual in lock-step (the ``OrthoViewer``'s panel siblings).
    values :
        The appearance's current values, keyed by field name:
        ``settled_lod_bias`` (float), ``coarsest_while_moving_3d`` and
        ``coarsest_while_moving_2d`` (bool), and ``has_moving_3d: False``
        for an appearance without the 3D setting, which hides that
        checkbox in 3D.  Missing keys take the model's defaults.
    n_displayed_dimensions :
        What the view displays now, 2 or 3.
    scene_ids :
        Scenes whose ``DimsChangedEvent`` the control follows to keep
        `n_displayed_dimensions` current.
    lod_range :
        ``(min, max)`` of the slider.
    decimals :
        Decimal places shown beside the slider.
    title :
        The group's name.  Defaults to `DEFAULT_TITLE`.
    parent :
        Optional Qt parent widget.
    """

    DEFAULT_TITLE = LEVEL_OF_DETAIL_TITLE

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        values: Mapping[str, Any] | None = None,
        *,
        n_displayed_dimensions: int = 3,
        scene_ids: Sequence[UUID] = (),
        lod_range: tuple[float, float] = SETTLED_BIAS_RANGE,
        decimals: int = 2,
        title: str | None = None,
        parent=None,
    ) -> None:
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QCheckBox, QVBoxLayout, QWidget
        from superqt import QLabeledDoubleSlider

        from cellier.gui.qt.visuals._chrome import labelled_row, titled_group

        self.widget_id = uuid4()
        self._editor = LevelOfDetailEditor(
            normalize_visual_ids(visual_id),
            values,
            n_displayed_dimensions,
            scene_ids,
            self.widget_id,
            self.changed.emit,
            self._show,
            self._show_moving_check,
        )

        self._container = QWidget(parent)
        layout = QVBoxLayout(self._container)
        layout.setContentsMargins(0, 0, 0, 0)

        self._slider = QLabeledDoubleSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(*lod_range)
        self._slider.setDecimals(decimals)
        self._slider.setValue(self._editor.values["settled_lod_bias"])
        # On release only: a bias change reslices.
        self._slider.sliderReleased.connect(self._on_slider_released)
        layout.addWidget(labelled_row(SETTLED_BIAS_LABEL, self._slider))

        self._moving_check = QCheckBox(COARSEST_LABEL)
        self._moving_check.toggled.connect(self._on_moving_toggled)
        layout.addWidget(self._moving_check)
        self._show_moving_check()

        self._group = titled_group(
            self.DEFAULT_TITLE if title is None else title, self._container, parent
        )

    # -- public interface -----------------------------------------------------

    @property
    def widget(self):
        """The titled group to insert into a layout."""
        return self._group

    @property
    def control(self):
        """The bare row container inside the group."""
        return self._container

    @property
    def n_displayed_dimensions(self) -> int:
        """What the view displays, 2 or 3; picks the checkbox's field."""
        return self._editor.n_displayed_dimensions

    @n_displayed_dimensions.setter
    def n_displayed_dimensions(self, value: int) -> None:
        self._editor.n_displayed_dimensions = value

    @property
    def moving_field(self) -> str:
        """The appearance field the checkbox edits now."""
        return self._editor.moving_field

    @property
    def visual_ids(self) -> tuple[UUID, ...]:
        """The visual ids this widget drives, always as a tuple."""
        return self._editor.visual_ids

    def close(self) -> None:
        """Emit ``closed`` to trigger bus unsubscription via the controller."""
        self.closed.emit()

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

    def _show(self, field: str, value: Any) -> None:
        if field == "settled_lod_bias":
            self._slider.blockSignals(True)
            self._slider.setValue(value)
            self._slider.blockSignals(False)
        elif field == self.moving_field:
            self._set_checked(value)

    def _show_moving_check(self) -> None:
        """Show the setting of the view's dimensionality, if it has one."""
        self._set_checked(self._editor.values[self.moving_field])
        self._moving_check.setVisible(self._editor.moving_shown)

    def _set_checked(self, checked: bool) -> None:
        self._moving_check.blockSignals(True)
        self._moving_check.setChecked(checked)
        self._moving_check.blockSignals(False)

    # -- widget -> model ------------------------------------------------------

    def _on_slider_released(self) -> None:
        self._editor.edit("settled_lod_bias", self._slider.value())

    def _on_moving_toggled(self, checked: bool) -> None:
        self._editor.edit(self.moving_field, checked)
