"""Contrast limits to start from, measured on a level small enough to read."""

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from cellier.data.gaussian_splat._grid import PAGE_ROWS
from cellier.data.gaussian_splat._requests import GaussianSplatPageRequest
from cellier.data.gaussian_splat._scale import linear_part, world_per_data

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cellier.data.gaussian_splat._base_store import BaseMultiscaleGaussianSplatStore
    from cellier.transform import BaseTransform

#: Footprints are cut at this many standard deviations, as they are drawn.
_CUTOFF = 3.0

#: The least standard deviation of a footprint, in pixels, as it is drawn.
_FLOOR_PX = 0.6

_MAX_PIXELS = 64_000_000
_MAX_ROWS = 20_000_000


def estimate_contrast_limits(
    store: BaseMultiscaleGaussianSplatStore,
    *,
    level: int,
    axis: str | None,
    pixel_size: float | Sequence[float],
    percentile: float,
    transform: BaseTransform | None,
    color_mode: Literal["uniform", "vertex"] = "uniform",
) -> dict[int, tuple[float, float]]:
    """Contrast limits for each channel of a store, to pass on or to change.

    Nothing calls this: a visual's ``contrast_limits`` are always given by its
    caller.  It reads one level whole, adds up its Gaussians on a grid seen
    along one data axis, and returns ``(0, limit)`` per channel, with *limit*
    the density that *percentile* of the lit pixels stay below.

    Density depends on the view: seen along an axis with more material along
    the line of sight it is higher.

    Parameters
    ----------
    store : MultiscaleGaussianSplatMemoryStore or GaussianSplatParquetStore
        Whose channels.
    level : int
        The level to read.  Its means are exact at every level; a coarse one
        is blurred by its cells, so its peaks are lower.
    axis : str or None
        The name of the downsampled axis to look along.  ``None`` for a store
        of two downsampled axes.
    pixel_size : float or sequence of float
        The pixels to add up in, in data units: one number, or one per
        remaining downsampled axis, in declared order.  Smaller pixels have
        higher peaks.
    percentile : float
        0 to 100, over the lit pixels of all steps.
    transform : BaseTransform or None
        The visual's data-to-world.  It matters when the downsampled axes have
        different scales.  ``None`` states that they all have one.
    color_mode : {"uniform", "vertex"}
        The visual's.  With ``"vertex"`` each row counts by its weight times
        its alpha, as it is drawn.

    Returns
    -------
    dict[int, tuple[float, float]]
        Limits per channel number, in localizations per square data unit.  A
        channel without localizations is left out.

    Raises
    ------
    ValueError
        If the axis is not one to look along, or the level or the grid is too
        large to add up here, or ``color_mode="vertex"`` is asked of a store
        without colours.
    """
    if color_mode not in ("uniform", "vertex"):
        raise ValueError(
            f"color_mode must be 'uniform' or 'vertex'; got {color_mode!r}."
        )
    if color_mode == "vertex" and not store.has_colors:
        raise ValueError(f"color_mode='vertex': {store.name!r} has no colours.")
    names = [store.axes[i].axis.name for i in store.downsampled_axes]
    if axis is None:
        if len(names) != 2:
            raise ValueError(f"axis is required: one of {names}.")
        plane = [0, 1]
    else:
        if axis not in names:
            raise ValueError(f"axis {axis!r} is not a downsampled axis: {names}.")
        plane = [i for i, name in enumerate(names) if name != axis]
        if len(plane) != 2:
            raise ValueError(
                "a store of two downsampled axes is seen whole: pass axis=None."
            )
    pixel = np.broadcast_to(np.asarray(pixel_size, np.float64), (2,)).copy()
    if (pixel <= 0).any():
        raise ValueError(f"pixel_size must be positive; got {pixel_size}.")
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be over 0, at most 100; got {percentile}.")
    table = store.bricks(level)
    n_rows = int(table.counts.sum())
    if n_rows > _MAX_ROWS:
        raise ValueError(
            f"level {level} has {n_rows:,} rows; at most {_MAX_ROWS:,} are added "
            f"up here.  Use a coarser level."
        )
    factor = 1.0 if transform is None else _view_factor(store, transform, plane)
    extents = np.array([store.axis_extents[store.downsampled_axes[i]] for i in plane])
    low = extents[:, 0] - store.grid.centre[plane]
    shape = np.ceil((extents[:, 1] - extents[:, 0]) / pixel).astype(np.int64) + 1
    if int(np.prod(shape)) > _MAX_PIXELS:
        raise ValueError(
            f"a grid of {shape[0]:,} x {shape[1]:,} pixels is too large; at most "
            f"{_MAX_PIXELS:,}.  Use larger pixels."
        )

    pages = _run(_read_level(store, level, table))
    n_sliced = len(store.sliced_axes)
    series: dict[tuple, list] = {}
    for brick, page in pages:
        key = tuple(int(v) for v in table.keys[brick, : 1 + n_sliced])
        series.setdefault(key, []).append(page)
    lit: dict[int, list[np.ndarray]] = {}
    d = len(names)
    upper = {}
    for i in range(d):
        for j in range(i, d):
            upper[i, j] = len(upper)
    block = [upper[plane[0], plane[0]], upper[tuple(plane)], upper[plane[1], plane[1]]]
    for key, found in series.items():
        position = np.concatenate([p.positions[:, plane] for p in found])
        weight = np.concatenate([p.weight for p in found])
        if color_mode == "vertex":
            alpha = np.concatenate([p.color[:, 3] for p in found])
            weight = weight * (alpha / 255.0)
        covariance = np.concatenate([p.covariance[:, block] for p in found])
        image = _add_up(
            (position - low) / pixel,
            weight,
            covariance / [pixel[0] ** 2, pixel[0] * pixel[1], pixel[1] ** 2],
            tuple(shape),
        )
        if image.any():  # not when every row is transparent
            lit.setdefault(key[0], []).append(image[image > 0])
    area = float(pixel[0] * pixel[1])
    return {
        channel: (
            0.0,
            float(np.percentile(np.concatenate(values), percentile)) / area * factor,
        )
        for channel, values in sorted(lit.items())
    }


def _view_factor(store, transform: BaseTransform, plane: list[int]) -> float:
    """From a density on a data plane to one per square of the visual's unit.

    The visual's limits are per ``s**2``, with ``s`` the edge of a cube of the
    volume a data unit cube takes up in the world; a plane's data unit square
    takes up another area.
    """
    linear = linear_part(transform, store.downsampled_axes, store.sliced_axes)
    u, v = linear[:, plane[0]], linear[:, plane[1]]
    if linear.shape[1] == 3:
        sight = next(linear[:, i] for i in range(3) if i not in plane)
        sight = sight / np.linalg.norm(sight)
        # Seen along it, only what is across it counts.
        u, v = u - sight * (sight @ u), v - sight * (sight @ v)
    area = np.sqrt(max((u @ u) * (v @ v) - (u @ v) ** 2, 0.0))
    return float(world_per_data(linear) ** 2 / area)


async def _read_level(store, level: int, table) -> list[tuple[int, Any]]:
    requests = [
        GaussianSplatPageRequest(None, None, level, brick, page)
        for brick, count in enumerate(table.counts.tolist())
        for page in range(-(-count // PAGE_ROWS))
    ]
    out = []
    for first in range(0, len(requests), 64):
        batch = requests[first : first + 64]
        pages = await asyncio.gather(*(store.get_data(r) for r in batch))
        out += [(r.brick, page) for r, page in zip(batch, pages, strict=True)]
    return out


def _run(coroutine: Any) -> Any:
    """Run *coroutine* here, whether or not a loop is running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    result: dict[str, Any] = {}

    def work() -> None:
        try:
            result["value"] = asyncio.run(coroutine)
        except BaseException as error:
            result["error"] = error

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result["value"]


def _add_up(
    position: np.ndarray,
    weight: np.ndarray,
    covariance: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """Gaussians on a grid, in pixels; pixel ``i`` covers ``[i, i + 1)``.

    Parameters
    ----------
    position : np.ndarray
        ``(n, 2)``.
    weight : np.ndarray
        ``(n,)``, the mass of each.
    covariance : np.ndarray
        ``(n, 3)``: 00, 01, 11.
    shape : tuple[int, int]
        The grid.
    """
    c00, c01, c11 = np.asarray(covariance, np.float64).T
    # Floored along its own axes, as a footprint is drawn.
    mean, delta = (c00 + c11) / 2, np.hypot((c00 - c11) / 2, c01)
    floor = _FLOOR_PX**2
    large, small = mean + delta, mean - delta
    angle = 0.5 * np.arctan2(2 * c01, c00 - c11)
    cos, sin = np.cos(angle), np.sin(angle)
    large, small = np.maximum(large, floor), np.maximum(small, floor)
    c00 = large * cos**2 + small * sin**2
    c11 = large * sin**2 + small * cos**2
    c01 = (large - small) * cos * sin
    determinant = large * small
    peak = np.asarray(weight, np.float64) / (2 * np.pi * np.sqrt(determinant))
    # Grouped by how far they reach, in sizes a quarter apart.
    reach = _CUTOFF * np.sqrt(np.maximum(c00, c11)) + 1.0
    size = np.ceil(2.0 ** (np.ceil(np.log2(reach) * 3) / 3)).astype(np.int64)
    out = np.zeros(shape[0] * shape[1], np.float64)
    corner = np.floor(position).astype(np.int64)
    for radius in np.unique(size).tolist():
        rows = np.flatnonzero(size == radius)
        steps = np.arange(-radius, radius + 1)
        di, dj = (a.ravel() for a in np.meshgrid(steps, steps, indexing="ij"))
        block = max(1, 4_000_000 // len(di))
        for first in range(0, len(rows), block):
            r = rows[first : first + block, None]
            i, j = corner[r, 0] + di, corner[r, 1] + dj
            x = i + 0.5 - position[r, 0]
            y = j + 0.5 - position[r, 1]
            q = (c11[r] * x * x - 2 * c01[r] * x * y + c00[r] * y * y) / determinant[r]
            keep = (
                (q <= _CUTOFF**2)
                & (i >= 0)
                & (i < shape[0])
                & (j >= 0)
                & (j < shape[1])
            )
            value = np.broadcast_to(peak[r], q.shape)[keep] * np.exp(-0.5 * q[keep])
            out += np.bincount(
                (i * shape[1] + j)[keep], weights=value, minlength=len(out)
            )
    return out.reshape(shape)
