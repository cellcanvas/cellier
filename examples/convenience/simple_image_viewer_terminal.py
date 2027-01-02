# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "cellier[terminal]",
#     "scikit-image",
# ]
# ///

"""Simple 3-D blob viewer in a terminal.

Needs a terminal that implements the Kitty Terminal Graphics Protocol.
We recommend Ghostty.

Controls
--------
d       : switch between 2D and 3D
f       : fit the image in the view
q       : close
"""

from __future__ import annotations

import numpy as np
from skimage.data import binary_blobs

from cellier.convenience import (
    Layout,
    Viewer,
    axis_values_from_viewer,
    run_terminal,
)
from cellier.convenience.gui import build_canvas_widget
from cellier.data.image import ImageMemoryStore
from cellier.scene.dims import spatial_axes
from cellier.visuals import InMemoryImageSingleAppearance

blobs = binary_blobs(length=200, n_dim=3, rng=0).astype(np.float32)

viewer = Viewer(
    spatial_axes("z", "y", "x"), displayed_axes=("z", "y", "x"), gui="terminal"
)
store = ImageMemoryStore(data=blobs, name="blobs")
viewer.controller.add_data_store(store)
viewer.add_image(
    store,
    single=InMemoryImageSingleAppearance(
        color_map="viridis", clim=(0.0, 1.0), render_mode="iso", iso_threshold=0.5
    ),
    name="blobs",
)

canvas = build_canvas_widget(viewer, axis_values_from_viewer(viewer))
run_terminal(viewer, Layout.single(canvas))
