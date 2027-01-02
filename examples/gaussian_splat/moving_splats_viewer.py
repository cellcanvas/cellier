# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "cellier[pyside]",
# ]
# ///

"""Splats with a colour each, computed anew for every frame.

A made-up disc of 20,000 particles turns about its middle, the inner ones
faster.  Each has the colour of its speed, and fades out towards the rim by its
alpha.  Each step writes all positions and colours to one store, which draws
them in the next frame.

Run::

    uv run examples/gaussian_splat/moving_splats_viewer.py
"""

from __future__ import annotations

import numpy as np
from qtpy.QtCore import QTimer

from cellier.convenience import Layout, Viewer, axis_values_from_viewer, run_qt
from cellier.convenience.gui import build_canvas_widget
from cellier.data import GaussianSplatMemoryStore
from cellier.scene.dims import spatial_axes
from cellier.visuals import (
    GaussianSplatChannelAppearance,
    InMemoryGaussianSplatAppearance,
)

SLOW, FAST = np.array([60.0, 90.0, 255.0]), np.array([255.0, 170.0, 60.0])


class Disc:
    """Particles that turn about the z axis."""

    def __init__(self, n: int = 20_000) -> None:
        rng = np.random.default_rng(0)
        self.radius = 100 * np.sqrt(rng.uniform(0.01, 1.0, n))
        # Two arms, blurred.
        self.angle = np.pi * rng.integers(0, 2, n) + rng.normal(0, 0.5, n)
        self.angle += self.radius / 30
        self.z = rng.normal(0, 4, n)
        self.speed = 1.0 / np.sqrt(self.radius / 10)  # radians per second

        t = (self.speed - self.speed.min()) / np.ptp(self.speed)
        rgb = SLOW + np.sqrt(t)[:, None] * (FAST - SLOW)
        alpha = 255 * (1 - (self.radius / 100) ** 4)
        # uint8 is written as it is, with no conversion.
        self.colors = np.column_stack([rgb, alpha]).astype(np.uint8)

    def positions(self, seconds: float) -> np.ndarray:
        """Where the particles are: z, y, x."""
        angle = self.angle + self.speed * seconds
        return np.column_stack(
            [self.z, self.radius * np.sin(angle), self.radius * np.cos(angle)]
        )


def build() -> Viewer:
    """The viewer, with the disc at its first step."""
    disc = Disc()
    store = GaussianSplatMemoryStore(
        bounds=((-20.0, 20.0), (-100.0, 100.0), (-100.0, 100.0))
    )
    store.write(disc.positions(0.0), sigma=1.0, colors=disc.colors)
    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("z", "y", "x"))
    viewer.add_gaussian_splat(
        store,
        # The channel's colour is not used here; its limits and opacity are.
        {0: GaussianSplatChannelAppearance(contrast_limits=(0.0, 3.0), color="white")},
        InMemoryGaussianSplatAppearance(color_mode="vertex"),
    )
    viewer.disc, viewer.store = disc, store
    return viewer


def main() -> None:
    """Build the viewer, start the disc and run."""
    viewer = build()
    timer = QTimer()
    seconds = 0.0

    def step() -> None:
        nonlocal seconds
        seconds += 0.033
        viewer.store.write(
            viewer.disc.positions(seconds), sigma=1.0, colors=viewer.disc.colors
        )

    timer.timeout.connect(step)
    sliders = axis_values_from_viewer(viewer)
    layout = Layout(center=build_canvas_widget(viewer, sliders))
    run_qt(viewer, layout, fit="ready", on_ready=lambda: timer.start(33))


if __name__ == "__main__":
    main()
