"""The Gaussian splat control for Qt."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from psygnal import Signal

from cellier._weak_callback import weak_callback
from cellier.gui._appearance_fields import normalize_visual_ids
from cellier.gui._gaussian_splat_controls import (
    GAUSSIAN_SPLAT_TITLE,
    GaussianSplatControlsModel,
    GaussianSplatEditor,
    GaussianSplatRow,
)
from cellier.gui._image_controls import MIN_TRACK_WIDTH_PX

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from uuid import UUID

    from cellier.events import SubscriptionSpec


class QtGaussianSplatControls:
    """Every setting of a Gaussian splat visual, in one control.

    The shared settings, a group per channel, the "Fit to current view"
    button and the highlight; *model* says which.  Rows that mean something
    in 2D or in 3D only are shown there only.  An edit the visual refuses is
    shown as an error, and the row keeps its value.

        model = GaussianSplatControlsModel(visual, store, fields=["contrast_limits"])
        control = QtGaussianSplatControls(visual.id, model)
        controller.connect_widget(
            control, subscription_specs=control.subscription_specs()
        )

    Parameters
    ----------
    visual_id :
        The visual, or a group of them (an ``OrthoViewer``'s panel
        siblings), edited together.
    model :
        The rows and their starting values.
    title :
        The group's name.  Defaults to `DEFAULT_TITLE`.
    displayed_dimensions :
        Scene id to how many dimensions it displays now (2 or 3), for each
        scene the visuals are in.  The control follows these scenes'
        ``DimsChangedEvent``.  Empty (the default) shows every row.
    parent :
        Optional Qt parent widget.
    """

    DEFAULT_TITLE = GAUSSIAN_SPLAT_TITLE
    """Name shown when no ``title=`` is given."""

    changed: Signal = Signal(object)
    closed: Signal = Signal()

    def __init__(
        self,
        visual_id: UUID | Sequence[UUID],
        model: GaussianSplatControlsModel,
        *,
        title: str | None = None,
        displayed_dimensions: Mapping[UUID, int] | None = None,
        parent=None,
    ) -> None:
        from qtpy.QtWidgets import QLabel, QVBoxLayout, QWidget

        from cellier.gui.qt.visuals._chrome import titled_group

        self.widget_id = uuid4()
        self._editor = GaussianSplatEditor(
            normalize_visual_ids(visual_id),
            model,
            self.widget_id,
            self.changed.emit,
            self._show,
            displayed_dimensions,
        )
        content = QWidget(parent)
        column = QVBoxLayout(content)
        column.setContentsMargins(0, 0, 0, 0)
        self._body = QVBoxLayout()
        column.addLayout(self._body)
        self._error = QLabel(content)
        self._error.setWordWrap(True)
        self._error.setStyleSheet("color: #d04040")
        column.addWidget(self._error)
        self._group = titled_group(
            self.DEFAULT_TITLE if title is None else title, content, parent
        )
        self._rows: list[GaussianSplatRow] = []
        self._inputs: dict[str, Any] = {}
        self._appliers: dict[str, Callable[[Any], None]] = {}
        self._forms: dict[str, Any] = {}
        self._show("")

    # -- Public interface ------------------------------------------------------

    @property
    def widget(self):
        """The titled group to insert into a layout."""
        return self._group

    @property
    def editor(self) -> GaussianSplatEditor:
        """The toolkit-neutral half (for tests and scripting)."""
        return self._editor

    @property
    def error(self) -> str:
        """The reason the last edit was refused, or ""."""
        return self._error.text()

    def input(self, row: str):
        """The control of one row (for tests and scripting)."""
        return self._inputs[row]

    def row_shown(self, row: str) -> bool:
        """Whether a row is shown."""
        return row in self._inputs and not self._inputs[row].isHidden()

    @property
    def visual_ids(self) -> tuple[UUID, ...]:
        """The visual ids this widget drives, always as a tuple."""
        return self._editor.visual_ids

    def close(self) -> None:
        """Emit ``closed`` to trigger bus unsubscription via the controller."""
        self.closed.emit()

    def subscription_specs(self) -> list[SubscriptionSpec]:
        """Every event that changes what the control shows."""
        return self._editor.subscription_specs()

    # -- model -> widget -------------------------------------------------------

    def _show(self, error: str) -> None:
        rows = self._editor.rows
        if [_shape(row) for row in rows] != [_shape(row) for row in self._rows]:
            self._build(rows)
        elif rows != self._rows:
            for row in rows:
                if row.kind == "range":
                    _set_range(self._inputs[row.id], row)
        self._rows = rows
        values = self._editor.values
        hidden = set(self._editor.hidden)
        for row in rows:
            if row.kind != "button":
                self._appliers[row.id](values[row.id])
            form = self._forms[row.id]
            if form is not None:
                _set_row_visible(form, self._inputs[row.id], row.id not in hidden)
        self._error.setText(error)
        self._error.setVisible(bool(error))

    def _build(self, rows: list[GaussianSplatRow]) -> None:
        from qtpy.QtWidgets import QFormLayout, QGroupBox, QPushButton, QWidget

        while self._body.count():
            widget = self._body.takeAt(0).widget()
            widget.setParent(None)
            widget.deleteLater()
        self._inputs, self._appliers, self._forms = {}, {}, {}
        # The slots are lambdas that hold the editor weakly: Qt keeps a lambda
        # out of the garbage collector's sight, and through the editor it
        # would keep this control for good.
        edit = weak_callback(self._editor.edit)
        section, form = None, None
        for row in rows:
            if row.kind == "button":
                button = QPushButton(row.label)
                button.clicked.connect(lambda _=False, r=row.id: edit(r))
                button.setToolTip(row.tooltip)
                self._body.addWidget(button)
                self._inputs[row.id] = button
                self._forms[row.id] = None
                section = None
                continue
            if row.section != section or form is None:
                section = row.section
                box = QGroupBox(section) if section else QWidget()
                form = QFormLayout(box)
                form.setContentsMargins(*((8, 4, 8, 4) if section else (0, 0, 0, 0)))
                self._body.addWidget(box)
            control, apply = _control(row, edit)
            self._inputs[row.id] = control
            self._appliers[row.id] = apply
            self._forms[row.id] = form
            form.addRow(row.label, control)
            control.setToolTip(row.tooltip)
            form.labelForField(control).setToolTip(row.tooltip)


def _shape(row: GaussianSplatRow) -> GaussianSplatRow:
    """A row without what changes in place."""
    if row.kind == "range":
        return row._replace(low=0.0, high=0.0, decimals=0)
    return row


def _set_row_visible(form, control, visible: bool) -> None:
    control.setVisible(visible)
    label = form.labelForField(control)
    if label is not None:
        label.setVisible(visible)


def _set_range(control, row: GaussianSplatRow) -> None:
    from cellier.gui.qt.visuals._chrome import set_slider_range

    control.blockSignals(True)
    try:
        # Before the range, which is rounded to them.
        control.setDecimals(row.decimals)
        set_slider_range(control, row.low, row.high)
    finally:
        control.blockSignals(False)


def _quietly(control, setter: Callable[[Any], None], convert: Callable[[Any], Any]):
    def apply(value: Any) -> None:
        control.blockSignals(True)
        try:
            setter(convert(value))
        finally:
            control.blockSignals(False)

    return apply


def _control(row: GaussianSplatRow, edit: Callable[[str, Any], None]):
    """``(widget, apply)`` of a row."""
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QCheckBox, QComboBox
    from superqt import QLabeledDoubleRangeSlider, QLabeledDoubleSlider

    if row.kind == "bool":
        control = QCheckBox()
        control.toggled.connect(lambda v: edit(row.id, bool(v)))
        return control, _quietly(control, control.setChecked, bool)
    if row.kind == "choice":
        control = QComboBox()
        control.addItems(list(row.choices))
        control.currentTextChanged.connect(lambda v: edit(row.id, v))
        return control, _quietly(control, control.setCurrentText, str)
    if row.kind == "slider":
        control = QLabeledDoubleSlider(Qt.Orientation.Horizontal)
        control.setDecimals(row.decimals)
        control.setRange(row.low, row.high)
        control.valueChanged.connect(lambda v: edit(row.id, float(v)))
        return control, _quietly(control, control.setValue, float)
    if row.kind == "range":
        control = QLabeledDoubleRangeSlider(Qt.Orientation.Horizontal)
        _set_range(control, row)
        getattr(control, "_slider", control).setMinimumWidth(MIN_TRACK_WIDTH_PX)
        control.valueChanged.connect(lambda v: edit(row.id, [float(x) for x in v]))
        return control, _quietly(control, control.setValue, tuple)
    if row.kind == "numbers":
        return _numbers(row, edit)
    return _color(row, edit)


def _numbers(row: GaussianSplatRow, edit: Callable[[str, Any], None]):
    from qtpy.QtWidgets import QDoubleSpinBox, QGridLayout, QLabel, QWidget

    control = QWidget()
    grid = QGridLayout(control)
    grid.setContentsMargins(0, 0, 0, 0)
    spins = []
    for i, text in enumerate(row.labels):
        spin = QDoubleSpinBox()
        spin.setDecimals(row.decimals)
        spin.setRange(row.low, row.high)
        spin.setSingleStep(10.0 ** (1 - row.decimals))
        # A spin box sizes itself to its widest value.
        spin.setMaximumWidth(140)
        # Typed digits are one edit, when it is done.
        spin.setKeyboardTracking(False)
        spins.append(spin)
        if text:
            grid.addWidget(QLabel(text), i, 0)
        grid.addWidget(spin, i, 1)
    for spin in spins:
        spin.valueChanged.connect(
            lambda _: edit(row.id, [float(s.value()) for s in spins])
        )
    control.spins = spins

    def apply(value: Any) -> None:
        for spin, v in zip(spins, value, strict=True):
            spin.blockSignals(True)
            try:
                spin.setValue(float(v))
            finally:
                spin.blockSignals(False)

    return control, apply


def _color(row: GaussianSplatRow, edit: Callable[[str, Any], None]):
    from qtpy.QtWidgets import QPushButton

    control = QPushButton()
    shown = {"value": "#ffffff"}

    def apply(value: Any) -> None:
        shown["value"] = value
        control.setText(value)
        control.setStyleSheet(
            f"QPushButton {{ border: 1px solid #888; border-left: 24px solid {value}; "
            f"padding: 3px; }}"
        )

    def choose() -> None:
        from qtpy.QtGui import QColor
        from qtpy.QtWidgets import QColorDialog

        chosen = QColorDialog.getColor(
            QColor(shown["value"]), control, f"{row.section} color"
        )
        if chosen.isValid():
            edit(row.id, chosen.name())

    control.clicked.connect(lambda _=False: choose())
    return control, apply


__all__ = ["QtGaussianSplatControls"]
