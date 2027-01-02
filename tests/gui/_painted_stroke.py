"""A recorded brush stroke, and the voxels that it paints in every toolkit.

Run as a program, it shows the labels in the terminal that it is started in,
and writes what was painted to the file named in its argument.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from cellier.convenience import Layout, Viewer, axis_values_from_viewer, run_terminal
from cellier.convenience.gui import build_canvas_widget
from cellier.data.label import LabelMemoryStore
from cellier.scene.dims import spatial_axes

SHAPE = (4, 120, 160)
#: Of the canvas, in logical pixels, and the screen pixels in each of them.
SIZE, RATIO = (500, 270), 2
#: A curve across the image, in logical pixels of the canvas.  On whole pixels
#: of the screen, as a terminal tells them.
STROKE = [
    (170 + 2.5 * i, round((130 + 50 * math.sin(i / 8)) * RATIO) / RATIO)
    for i in range(64)
]


def expected() -> np.ndarray:
    """The stored result: rows of z, y, first x and last x."""
    path = Path(__file__).with_name("data") / "painted_stroke.json"
    mask = np.zeros(SHAPE, bool)
    for z, y, first, last in json.loads(path.read_text()):
        mask[z, y, first : last + 1] = True
    return mask


def make_viewer(gui: str) -> tuple:
    """A viewer of empty labels with a brush, its canvas widget and the labels."""
    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui=gui)
    store = LabelMemoryStore(data=np.zeros(SHAPE, np.int32), name="labels")
    viewer.controller.add_data_store(store)
    visual = viewer.add_labels(store)
    center = build_canvas_widget(viewer, axis_values_from_viewer(viewer))
    canvas_id = viewer.controller.get_canvas_ids(viewer.scene.id)[0]
    viewer.controller.add_paint_controller(
        visual.id, canvas_id, brush_value=3, brush_radius_voxels=2.0
    )
    return viewer, center, store


if __name__ == "__main__":
    viewer, center, store = make_viewer("terminal")
    run_terminal(viewer, Layout.single(center))
    size = center.canvas_view.widget.get_logical_size()
    painted = np.argwhere(np.asarray(store.data) == 3).tolist()
    Path(sys.argv[1]).write_text(json.dumps({"painted": painted, "size": size}))
