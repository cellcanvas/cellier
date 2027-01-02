# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "cellier[anywidget]",
#     "marimo",
# ]
# ///

"""Localizations in a marimo notebook."""

import marimo

__generated_with = "0.23.10"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(r"""
    # Localizations (anywidget)

    A cloud of rings, in two channels.  In 2D the view draws the slab at the z
    slider, 100 nm to each side.  "Fit to current view" sets the contrast of both
    from what is drawn.
    """)
    return


@app.cell
def _():
    import numpy as np

    from cellier.convenience import (
        AppearanceControls,
        GaussianSplatControl,
        Layout,
        LoadingIndicator,
        Viewer,
        axis_values_from_viewer,
        show_notebook,
    )
    from cellier.convenience.gui import build_canvas_widget
    from cellier.data import ChannelColumn, DownsampledAxis, build_levels
    from cellier.scene.dims import spatial_axes
    from cellier.transform import Axis
    from cellier.visuals import (
        GaussianSplatChannelAppearance,
        MultiscaleGaussianSplatAppearance,
    )

    return (
        AppearanceControls,
        Axis,
        ChannelColumn,
        DownsampledAxis,
        Layout,
        LoadingIndicator,
        MultiscaleGaussianSplatAppearance,
        GaussianSplatChannelAppearance,
        GaussianSplatControl,
        Viewer,
        axis_values_from_viewer,
        build_canvas_widget,
        build_levels,
        show_notebook,
        np,
        spatial_axes,
    )


@app.cell
def _(np):
    # Rings of 200 nm, 80 localizations each, in nanometres.
    rng = np.random.default_rng(0)
    n_rings, per_ring = 1_500, 80
    centers = rng.uniform((-400, -5_000, -5_000), (400, 5_000, 5_000), (n_rings, 3))
    angles = rng.uniform(0, 2 * np.pi, (n_rings, per_ring))
    ring = np.stack(
        [np.zeros_like(angles), 100 * np.sin(angles), 100 * np.cos(angles)], axis=-1
    )
    truth = (centers[:, None] + ring).reshape(-1, 3)
    sigma = rng.gamma(9.0, 1.0, (len(truth), 1)) * [3.0, 1.0, 1.0] + 2.0
    found = truth + rng.normal(size=truth.shape) * sigma
    table = {name: found[:, i] for i, name in enumerate("zyx")}
    table |= {f"sigma_{name}": sigma[:, i] for i, name in enumerate("zyx")}
    table["channel"] = np.repeat(rng.integers(0, 2, n_rings), per_ring)
    return (table,)


@app.cell
def _(Axis, ChannelColumn, DownsampledAxis, build_levels, table):
    store = build_levels(
        table,
        None,
        axes=[
            DownsampledAxis(
                Axis(name=name, axis_type="space", unit="nanometer"),
                column=name,
                sigma=f"sigma_{name}",
                first_cell=32.0,
            )
            for name in "zyx"
        ],
        channel=ChannelColumn("channel", names=("A", "B")),
    )
    return (store,)


@app.cell
def _(
    LoadingIndicator,
    MultiscaleGaussianSplatAppearance,
    GaussianSplatChannelAppearance,
    GaussianSplatControl,
    Viewer,
    spatial_axes,
    store,
):
    viewer = Viewer(
        spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="anywidget"
    )
    _visual = viewer.add_gaussian_splat_multiscale(
        store,
        {
            0: GaussianSplatChannelAppearance(
                contrast_limits=(0.0, 0.02), color="#ff33cc"
            ),
            1: GaussianSplatChannelAppearance(
                contrast_limits=(0.0, 0.02), color="#33ff66"
            ),
        },
        MultiscaleGaussianSplatAppearance(depth_projection="slab"),
        controls=[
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
        ],
    )
    viewer.controller.update_thickness(viewer.scene.id, {0: 100.0})
    return (viewer,)


@app.cell
def _(
    AppearanceControls,
    Layout,
    axis_values_from_viewer,
    build_canvas_widget,
    show_notebook,
    viewer,
):
    sliders = axis_values_from_viewer(viewer, step_size={"z": 20.0})
    canvas = build_canvas_widget(viewer, sliders, canvas_size=(640, 560))
    show_notebook(
        viewer, Layout(center=canvas, right_dock=AppearanceControls()), fit="ready"
    )
    return


if __name__ == "__main__":
    app.run()
