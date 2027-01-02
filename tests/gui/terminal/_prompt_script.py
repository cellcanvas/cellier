"""What `test_show_terminal.py` runs at an IPython prompt: a viewer and its parts."""

import numpy as np

from cellier.convenience import (
    Layout,
    Viewer,
    axis_values_from_viewer,
    run_terminal,
    show_terminal,
)
from cellier.convenience.gui import build_canvas_widget
from cellier.convenience.gui._controls_config import ImageControl
from cellier.data.image import ImageMemoryStore
from cellier.scene.dims import spatial_axes
from cellier.visuals import InMemoryImageSingleAppearance

__all__ = ["run_terminal", "show_terminal"]


def make(seed=0):
    """A viewer of a small image, its visual and a layout."""
    viewer = Viewer(
        spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="terminal"
    )
    data = np.random.default_rng(seed).random((32, 48, 64), np.float32)
    store = ImageMemoryStore(data=data, name="noise")
    viewer.controller.add_data_store(store)
    image = viewer.add_image(
        store,
        single=InMemoryImageSingleAppearance(color_map="viridis", clim=(0.0, 1.0)),
        controls=[ImageControl(fields=["color_map", "opacity"])],
    )
    center = build_canvas_widget(viewer, axis_values_from_viewer(viewer))
    return viewer, image, Layout.single(center, appearance="right")


def position():
    return viewer.scene.dims.selection.slice_indices[0]


def scrub(handle, steps):
    """Move the slice in a loop, and let the viewer show each step."""
    for z in range(steps):
        viewer.controller.update_slice_indices(viewer.scene.id, {0: float(z)})
        handle.update(0.1)


viewer, image, layout = make()
