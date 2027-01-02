# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "cellier[pyside]",
# ]
# ///

"""Single-molecule localizations in an orthoviewer.

Two channels of made-up molecules: rings on a round nucleus, and clusters
around it.  The 2D panels draw the slab at their slider, 250 nm to each
side.

Run::

    uv run examples/gaussian_splat/localizations_ortho_viewer.py
"""

from __future__ import annotations

import numpy as np

from cellier.convenience import (
    AppearanceControls,
    GaussianSplatControl,
    Layout,
    LoadingIndicator,
    OrthoViewer,
    axis_values_from_ortho,
    run_qt,
)
from cellier.convenience.gui import build_ortho_grid_widget
from cellier.data import ChannelColumn, DownsampledAxis, build_levels
from cellier.scene.dims import spatial_axes
from cellier.transform import Axis
from cellier.visuals import (
    GaussianSplatChannelAppearance,
    MultiscaleGaussianSplatAppearance,
)


def make_localizations() -> dict[str, np.ndarray]:
    """A table of localizations, one array per column, in nanometres."""
    rng = np.random.default_rng(0)

    # Rings 55 nm in radius, on a sphere of 4000 nm.
    normal = rng.normal(size=(2_000, 1, 3))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    u = np.cross(normal, [0.3, 0.5, 0.8])
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    v = np.cross(normal, u)
    angle = rng.uniform(0, 2 * np.pi, (2_000, 100, 1))
    rings = 4_000 * normal + 55 * (np.cos(angle) * u + np.sin(angle) * v)

    # Clusters 60 nm wide, between 4500 and 8000 nm from the centre.
    normal = rng.normal(size=(2_000, 1, 3))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    clusters = normal * rng.uniform(4_500, 8_000, (2_000, 1, 1))
    clusters = clusters + rng.normal(0, 60, (2_000, 100, 3))

    truth = np.concatenate([rings.reshape(-1, 3), clusters.reshape(-1, 3)])
    sigma = rng.gamma(9.0, 1.0, (len(truth), 1)) * [2.5, 1.0, 1.0]
    found = truth + rng.normal(size=truth.shape) * sigma

    table = {name: found[:, i] for i, name in enumerate("zyx")}
    table |= {f"sigma_{name}": sigma[:, i] for i, name in enumerate("zyx")}
    table["channel"] = np.repeat([0, 1], len(truth) // 2)
    return table


def main() -> None:
    """Build the viewer and run it."""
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
        channel=ChannelColumn("channel", names=("rings", "clusters")),
    )
    channels = {
        0: GaussianSplatChannelAppearance(contrast_limits=(0.0, 0.02), color="#ff33cc"),
        1: GaussianSplatChannelAppearance(contrast_limits=(0.0, 0.02), color="#33ff66"),
    }
    controls = [
        GaussianSplatControl(
            fields=[
                "depth_projection",
                "channel_visible",
                "color",
                "contrast_limits",
                "fit_to_view",
            ]
        ),
        LoadingIndicator(),
    ]

    viewer = OrthoViewer(spatial_axes("z", "y", "x"))
    viewer.add_gaussian_splat_multiscale(
        store,
        channels,
        MultiscaleGaussianSplatAppearance(depth_projection="slab"),
        controls=controls,
    )
    for scene in viewer.scenes.values():
        viewer.controller.update_thickness(scene.id, {0: 250.0, 1: 250.0, 2: 250.0})
    viewer.center_slices()

    sliders = axis_values_from_ortho(
        viewer, step_size={"z": 50.0, "y": 50.0, "x": 50.0}
    )
    layout = Layout(
        center=build_ortho_grid_widget(viewer, sliders),
        right_dock=AppearanceControls(),
    )
    run_qt(viewer, layout, fit="ready")


if __name__ == "__main__":
    main()
