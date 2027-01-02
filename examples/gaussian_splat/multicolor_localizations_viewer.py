# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "cellier[pyside]",
# ]
# ///

"""Localizations with a colour each, in a 3D viewer.

Made-up clusters around a cell, each with one of eight colours, as from a
clustering of the localizations.  The alpha of a localization is its confidence,
so uncertain ones are dimmer, and those with none (the noise between the
clusters) are not drawn.

"Color mode" switches between the localizations' colours (vertex) and the
channel's one colour (uniform).  Switching loads nothing.  In uniform mode the
noise is drawn too: alpha belongs to the localizations' colours.

"Transparency" switches between adding light (add) and covering what is behind
(weighted_blend).  Turn the view then: the clusters in front show.  "Depth
weight" says how strongly.

Zoomed out, a pixel is the mean colour of the localizations in it.

Run::

    uv run examples/gaussian_splat/multicolor_localizations_viewer.py
"""

from __future__ import annotations

import numpy as np

from cellier.convenience import (
    AppearanceControls,
    GaussianSplatControl,
    Layout,
    LoadingIndicator,
    Viewer,
    axis_values_from_viewer,
    run_qt,
)
from cellier.convenience.gui import build_canvas_widget
from cellier.data import ColorColumns, DownsampledAxis, build_levels
from cellier.scene.dims import spatial_axes
from cellier.transform import Axis
from cellier.visuals import (
    GaussianSplatChannelAppearance,
    MultiscaleGaussianSplatAppearance,
)

#: sRGB, one per kind of cluster.
PALETTE = np.array(
    [
        (230, 75, 60),
        (245, 150, 40),
        (240, 220, 70),
        (90, 200, 90),
        (60, 200, 210),
        (80, 130, 250),
        (170, 100, 240),
        (240, 110, 190),
    ],
    np.uint8,
)


def make_localizations() -> dict[str, np.ndarray]:
    """A table of localizations, one array per column, in nanometres."""
    rng = np.random.default_rng(0)
    n_clusters, per_cluster, n_noise = 3_000, 100, 100_000

    # Clusters 80 nm wide on a shell, and noise all through the volume.
    normal = rng.normal(size=(n_clusters, 1, 3))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    centres = normal * rng.uniform(3_000, 6_000, (n_clusters, 1, 1))
    clusters = centres + rng.normal(0, 80, (n_clusters, per_cluster, 3))
    noise = rng.uniform(-6_000, 6_000, (n_noise, 3))

    truth = np.concatenate([clusters.reshape(-1, 3), noise])
    sigma = rng.gamma(9.0, 1.0, (len(truth), 1)) * [2.5, 1.0, 1.0]
    found = truth + rng.normal(size=truth.shape) * sigma

    kind = np.repeat(rng.integers(0, len(PALETTE), n_clusters), per_cluster)
    color = np.concatenate([PALETTE[kind], np.zeros((n_noise, 3), np.uint8)])
    confidence = np.concatenate([rng.uniform(0.3, 1.0, len(kind)), np.zeros(n_noise)])

    table = {name: found[:, i] for i, name in enumerate("zyx")}
    table |= {f"sigma_{name}": sigma[:, i] for i, name in enumerate("zyx")}
    table |= {name: color[:, i] for i, name in enumerate(("red", "green", "blue"))}
    table["confidence"] = confidence
    return table


def build() -> Viewer:
    """The viewer, with the localizations in it."""
    store = build_levels(
        make_localizations(),
        None,  # keep the levels in memory
        axes=[
            DownsampledAxis(
                Axis(name=name, axis_type="space", unit="nanometer"),
                column=name,
                sigma=f"sigma_{name}",
                first_cell=32.0,
            )
            for name in "zyx"
        ],
        channel=None,
        color=ColorColumns(red="red", green="green", blue="blue", alpha="confidence"),
    )
    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("z", "y", "x"))
    viewer.add_gaussian_splat_multiscale(
        store,
        {0: GaussianSplatChannelAppearance(contrast_limits=(0.0, 0.004), color="#bbb")},
        MultiscaleGaussianSplatAppearance(color_mode="vertex"),
        controls=[
            GaussianSplatControl(
                fields=[
                    "color_mode",
                    "transparency_mode",
                    "depth_weight",
                    "color",
                    "contrast_limits",
                    "fit_to_view",
                ]
            ),
            LoadingIndicator(),
        ],
    )
    return viewer


def main() -> None:
    """Build the viewer and run it."""
    viewer = build()
    sliders = axis_values_from_viewer(viewer, step_size={"z": 50.0})
    layout = Layout(
        center=build_canvas_widget(viewer, sliders),
        right_dock=AppearanceControls(),
    )
    run_qt(viewer, layout, fit="ready")


if __name__ == "__main__":
    main()
