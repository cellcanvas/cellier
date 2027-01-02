"""The same brush stroke paints the same voxels in Qt and in a notebook.

`tests/gui/terminal/test_painting.py` does it in a terminal.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.gui._painted_stroke import RATIO, SIZE, STROKE, expected, make_viewer

pytest.importorskip("superqt")
pytest.importorskip("anywidget")


def _resize(canvas, center, gui, qtbot) -> None:
    if gui == "qt":
        qtbot.addWidget(center.widget)
        center.widget.show()
        canvas.setFixedSize(*SIZE)
    else:
        physical = {"pwidth": SIZE[0] * RATIO, "pheight": SIZE[1] * RATIO}
        message = {"type": "resize", "ratio": RATIO, **physical}
        canvas._rfb_handle_msg(canvas, message, [])
    qtbot.waitUntil(lambda: canvas.get_logical_size() == SIZE, timeout=5000)


@pytest.mark.parametrize("gui", ["qt", "anywidget"])
def test_a_stroke_paints_the_stored_voxels(gui, qtbot):
    viewer, center, store = make_viewer(gui)
    canvas_id = viewer.controller.get_canvas_ids(viewer.scene.id)[0]
    canvas = viewer.controller.get_canvas_view(canvas_id).widget
    _resize(canvas, center, gui, qtbot)
    viewer.fit_camera()
    canvas.force_draw()

    def send(kind: str, at, buttons) -> None:
        canvas.submit_event(
            {
                "event_type": kind,
                "x": at[0],
                "y": at[1],
                "button": 1,
                "buttons": buttons,
                "modifiers": (),
                "ntouches": 0,
                "touches": {},
            }
        )
        canvas._process_events()  # or moves before the next frame become one

    send("pointer_down", STROKE[0], (1,))
    for at in STROKE[1:]:
        send("pointer_move", at, (1,))
    send("pointer_up", STROKE[-1], ())
    painted = np.asarray(store.data) == 3
    viewer.controller.close()
    np.testing.assert_array_equal(painted, expected())
