"""The program that `test_run_terminal.py` runs: a small image in a viewer."""

import gc
import os
import sys
import weakref

import numpy as np

from cellier.convenience import Layout, Viewer, axis_values_from_viewer, run_terminal
from cellier.convenience.gui import build_canvas_widget
from cellier.data.image import ImageMemoryStore
from cellier.scene.dims import spatial_axes
from cellier.visuals import InMemoryImageSingleAppearance

mode = sys.argv[1] if len(sys.argv) > 1 else ""
viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="terminal")
data = np.random.default_rng(0).random((32, 48, 64), np.float32)
store = ImageMemoryStore(data=data, name="noise")
viewer.controller.add_data_store(store)
viewer.add_image(
    store, single=InMemoryImageSingleAppearance(color_map="viridis", clim=(0.0, 1.0))
)
center = build_canvas_widget(viewer, axis_values_from_viewer(viewer))
layout = Layout.single(object() if mode == "fails" else center)


def position():
    return viewer.scene.dims.selection.slice_indices[0]


def ready():
    if mode == "prints":
        print("printed while open")


print(f"PID {os.getpid()}", flush=True)
try:
    run_terminal(viewer, layout, on_ready=ready)
except KeyboardInterrupt:
    print("INTERRUPTED")
print(f"CLOSED z={position():g} axes={viewer.scene.dims.selection.displayed_axes}")
if mode == "twice":
    viewer.controller.update_slice_indices(viewer.scene.id, {0: 3.0})
    run_terminal(viewer, layout)
    print(f"CLOSED AGAIN z={position():g}")
if mode == "freed":
    watched = {
        "viewer": weakref.ref(viewer),
        "controller": weakref.ref(viewer.controller),
        "canvas view": weakref.ref(center.canvas_view),
        "canvas": weakref.ref(center.canvas_view.widget),
        "dims panel": weakref.ref(center),
        "store": weakref.ref(store),
    }
    viewer.controller.close()
    del viewer, center, layout, store
    gc.collect()
    print("ALIVE", [name for name, ref in watched.items() if ref() is not None])
