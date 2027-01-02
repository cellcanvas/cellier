"""Dragging a contrast limits slider with the mouse.

Setting the slider's value from code does not show what a drag does: superqt
keeps the handles a step apart, and only a drag goes through that.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from cellier.gui._image_controls import image_control_values
from cellier.visuals import ImageVisual

pytest.importorskip("superqt")


def _image_slider(high):
    from cellier.gui.qt.visuals import QtImageControls

    visual = ImageVisual(name="image", data_store_id="store")
    visual.single.clim = (0.0, high / 2)
    values = image_control_values(
        visual, fields=["clim"], clim_range=(0.0, high), decimals=6
    )
    control = QtImageControls(uuid4(), values)
    return control, control._controls[("single", None, "clim")]


def _splat_slider(high):
    from cellier.gui._gaussian_splat_controls import GaussianSplatControlsModel
    from cellier.gui.qt.visuals import QtGaussianSplatControls
    from cellier.visuals import (
        GaussianSplatChannelAppearance,
        MultiscaleGaussianSplatVisual,
    )
    from tests.gui.test_gaussian_splat_controls import _store

    store = _store()
    visual = MultiscaleGaussianSplatVisual(
        name="splats",
        data_store_id=str(store.id),
        channels={
            0: GaussianSplatChannelAppearance(
                color="red", contrast_limits=(0.0, high / 2)
            ),
            1: GaussianSplatChannelAppearance(
                color="red", contrast_limits=(0.0, high / 2)
            ),
        },
    )
    model = GaussianSplatControlsModel(visual, store, fields=["contrast_limits"])
    control = QtGaussianSplatControls(uuid4(), model)
    return control, control.input("channel.0.contrast_limits")


@pytest.mark.parametrize("high", [0.008, 1.0, 60000.0])
@pytest.mark.parametrize("build", [_image_slider, _splat_slider])
def test_a_dragged_handle_follows_the_mouse(qtbot, build, high):
    from qtpy.QtCore import QEvent, QPointF, Qt
    from qtpy.QtGui import QMouseEvent
    from qtpy.QtWidgets import QApplication

    control, slider = build(high)
    qtbot.addWidget(control.widget)
    sent = []
    control.changed.connect(sent.append)
    control.widget.resize(400, 200)
    control.widget.show()
    QApplication.processEvents()
    track = slider._slider
    start = QPointF(track._handleRect(1).center())
    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton

    def send(kind, dx, button, held):
        at = QPointF(start.x() + dx, start.y())
        QApplication.sendEvent(
            track,
            QMouseEvent(
                kind,
                at,
                QPointF(track.mapToGlobal(at)),
                button,
                held,
                Qt.KeyboardModifier.NoModifier,
            ),
        )

    send(QEvent.Type.MouseButtonPress, 0, left, left)
    uppers = []
    for dx in (-10, -20, -30):
        send(QEvent.Type.MouseMove, dx, none, left)
        uppers.append(slider.value()[1])
    send(QEvent.Type.MouseButtonRelease, -30, left, none)

    assert high / 2 > uppers[0] > uppers[1] > uppers[2] > 0.0
    assert slider.value()[0] == 0.0
    assert sent[-1].value[1] == pytest.approx(uppers[2])
