"""The voxels one brush step covers."""

from __future__ import annotations

import math

import numpy as np

#: Shortest piece a line is cut into, in voxels.  A box round a whole diagonal
#: line would hold mostly voxels far from it.
_MIN_PIECE: int = 8


def brush_voxels(
    start: np.ndarray, end: np.ndarray, radius: float, shape: tuple[int, ...]
) -> np.ndarray:
    """Return the voxels a ball covers on its way from *start* to *end*.

    These are the voxels within *radius* of the line, and the voxels on the
    line itself, so that a brush thinner than a voxel leaves no gaps either.

    Parameters
    ----------
    start, end : np.ndarray
        ``(ndim,)`` integer voxel indices.  May lie outside the array.  The
        same voxel twice gives the ball round it.
    radius : float
        The ball's radius, in voxels.
    shape : tuple of int
        The array's shape; only voxels inside it are returned.

    Returns
    -------
    np.ndarray
        ``(n, ndim)`` int64 voxel indices, each once, in array order.
    """
    start = np.asarray(start, dtype=np.int64)
    end = np.asarray(end, dtype=np.int64)
    if np.array_equal(start, end):
        return _near_segment(start.astype(float), end.astype(float), radius, shape)
    length = int(np.abs(end - start).max())
    n_pieces = math.ceil(length / max(_MIN_PIECE, 2 * radius))
    corners = np.linspace(start, end, n_pieces + 1)
    line = np.floor(np.linspace(start, end, length + 1) + 0.5).astype(np.int64)
    line = line[((line >= 0) & (line < np.asarray(shape))).all(axis=1)]
    parts = [line] + [
        _near_segment(a, b, radius, shape)
        for a, b in zip(corners[:-1], corners[1:], strict=True)
    ]
    flat = np.ravel_multi_index(np.concatenate(parts).T, shape)
    return np.stack(np.unravel_index(np.unique(flat), shape), axis=1).astype(np.int64)


def _near_segment(
    start: np.ndarray, end: np.ndarray, radius: float, shape: tuple[int, ...]
) -> np.ndarray:
    """The voxels of the array within *radius* of the segment."""
    low = np.maximum(np.floor(np.minimum(start, end) - radius), 0).astype(np.int64)
    high = np.minimum(
        np.ceil(np.maximum(start, end) + radius) + 1, np.asarray(shape)
    ).astype(np.int64)
    if (high <= low).any():
        return np.zeros((0, len(shape)), dtype=np.int64)
    offsets = np.ix_(
        *(np.arange(lo, hi) - at for lo, hi, at in zip(low, high, start, strict=True))
    )
    along = end - start
    squared = float(along @ along)
    nearest = 0.0
    if squared:
        nearest = sum(o * a for o, a in zip(offsets, along, strict=True)) / squared
        nearest = np.clip(nearest, 0.0, 1.0)
    distance = np.sqrt(
        sum((o - nearest * a) ** 2 for o, a in zip(offsets, along, strict=True))
    )
    return np.argwhere(distance <= radius) + low
