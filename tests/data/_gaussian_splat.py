"""Small localization tables for the store and builder tests."""

from __future__ import annotations

import numpy as np

from cellier.data import ChannelColumn, ColorColumns, DownsampledAxis, SlicedAxis
from cellier.transform import Axis


def space(name: str, **kwargs) -> DownsampledAxis:
    """A spatial axis read from columns of its own name."""
    kwargs = {"column": name, "first_cell": 32.0, "sigma": f"sigma_{name}"} | kwargs
    return DownsampledAxis(
        Axis(name=name, axis_type="space", unit="nanometer"), **kwargs
    )


def steps(name: str = "round", **kwargs) -> SlicedAxis:
    """A sliced axis."""
    kwargs = {"column": name, "values": (0.0, 1.0, 2.0)} | kwargs
    return SlicedAxis(Axis(name=name, axis_type="time", sampling="discrete"), **kwargs)


def table(n: int = 5_000, seed: int = 0, dtype="f8") -> dict[str, np.ndarray]:
    """Rows over a few bricks, off the origin, with a negative axis."""
    rng = np.random.default_rng(seed)
    return {
        "x": (rng.normal(0, 1500, n) - 123_456.7).astype(dtype),
        "y": (rng.normal(0, 1500, n) + 5_000.3).astype(dtype),
        "z": rng.uniform(-300, 300, n).astype(dtype),
        "sigma_x": rng.uniform(5, 20, n).astype("f4"),
        "sigma_y": rng.uniform(5, 20, n).astype("f4"),
        "sigma_z": rng.uniform(10, 50, n).astype("f4"),
        "channel": rng.integers(0, 2, n),
        "round": rng.integers(0, 3, n),
        "photons": rng.uniform(100, 1000, n).astype("f4"),
    }


COLOR = ColorColumns(red="r", green="g", blue="b", alpha="a")


def colored(n: int = 5_000, **kwargs) -> dict[str, np.ndarray]:
    """`table` with a colour per row, of `COLOR`; a tenth are transparent."""
    rng = np.random.default_rng(1)
    colors = rng.integers(0, 256, (n, 4), np.uint8)
    colors[rng.random(n) < 0.1, 3] = 0
    return table(n, **kwargs) | dict(zip("rgba", colors.T, strict=True))


def declaration(**kwargs) -> dict:
    """The arguments of ``build_levels`` for `table`."""
    return {
        "axes": (steps(), space("z"), space("y"), space("x")),
        "channel": ChannelColumn("channel", names=("a", "b")),
        "attributes": ("photons",),
    } | kwargs
