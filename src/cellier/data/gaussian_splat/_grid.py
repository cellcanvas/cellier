"""The grid localizations are merged and bricked on.

Level 0 has the *nominal cell*, half of ``first_cell``; level ``k`` has cells
of ``nominal * 2**k``.  A *base cell* is a level 0 brick's extent,
``nominal * block_size``: the unit that decides which level draws a region.
Base cells are counted from the origin of the data coordinates, so a row's
base cell needs no other number, and a brick's key follows from the smallest
position in it.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

#: Bricks allowed along an axis at level 0 (the bits of a brick's key).
MAX_BRICKS_PER_AXIS: int = 4096

#: Rows allowed in a brick (128 pages).
MAX_BRICK_ROWS: int = 524_288

#: Rows of a page: what is read, stored on the GPU and evicted as one.
PAGE_ROWS: int = 4096


def morton(cells: np.ndarray) -> np.ndarray:
    """Interleave two or three columns of at most 20 bits; the last is lowest.

    Parameters
    ----------
    cells : np.ndarray
        ``(n, 2)`` or ``(n, 3)`` integers, not negative.

    Returns
    -------
    np.ndarray
        ``(n,)`` int64.
    """
    n_axes = cells.shape[1]
    key = np.zeros(len(cells), np.int64)
    for a in range(n_axes):
        v = cells[:, n_axes - 1 - a].astype(np.int64)
        if n_axes == 3:
            v = (v | v << 32) & 0x1F00000000FFFF
            v = (v | v << 16) & 0x1F0000FF0000FF
            v = (v | v << 8) & 0x100F00F00F00F00F
            v = (v | v << 4) & 0x10C30C30C30C30C3
            v = (v | v << 2) & 0x1249249249249249
        else:
            v = (v | v << 16) & 0x0000FFFF0000FFFF
            v = (v | v << 8) & 0x00FF00FF00FF00FF
            v = (v | v << 4) & 0x0F0F0F0F0F0F0F0F
            v = (v | v << 2) & 0x3333333333333333
            v = (v | v << 1) & 0x5555555555555555
        key |= v << a
    return key


def run_starts(*keys: np.ndarray) -> np.ndarray:
    """Where a run of equal rows of *keys* begins (empty for no rows)."""
    n = len(keys[0])
    if n == 0:
        return np.zeros(0, np.int64)
    change = np.zeros(n, bool)
    change[0] = True
    for key in keys:
        change[1:] |= key[1:] != key[:-1]
    return np.flatnonzero(change)


class GaussianSplatGrid(NamedTuple):
    """The grid of one store.

    Attributes
    ----------
    nominal : tuple of float
        The nominal cell per downsampled axis, data units.
    block_size : int
        Cells along a side of a brick.
    low : tuple of int
        The first base cell of the data, per axis, counted from 0 in data
        coordinates.
    shape : tuple of int
        Base cells per axis.
    """

    nominal: tuple[float, ...]
    block_size: int
    low: tuple[int, ...]
    shape: tuple[int, ...]

    @property
    def base(self) -> np.ndarray:
        """Edge of a base cell, per axis."""
        return np.asarray(self.nominal, np.float64) * self.block_size

    @property
    def origin(self) -> np.ndarray:
        """The grid's lower corner in data coordinates."""
        return np.asarray(self.low, np.float64) * self.base

    @property
    def centre(self) -> np.ndarray:
        """The grid's centre in data coordinates: where GPU positions start."""
        return self.origin + np.asarray(self.shape, np.float64) * self.base / 2

    def cell(self, level: int) -> tuple[float, ...]:
        """The cell of *level*, per axis, data units."""
        return tuple(float(c) * 2**level for c in self.nominal)

    def brick_shape(self, level: int) -> tuple[int, ...]:
        """Bricks of *level* along each axis."""
        return tuple(-(-n >> level) for n in self.shape)

    def base_cells(self, positions: np.ndarray) -> np.ndarray:
        """The base cell of each position, counted from the grid's corner.

        Parameters
        ----------
        positions : np.ndarray
            ``(n, d)`` data coordinates, as they are stored.

        Returns
        -------
        np.ndarray
            ``(n, d)`` int64.
        """
        return absolute_base_cells(positions, self.base) - np.asarray(self.low)


def absolute_base_cells(positions: np.ndarray, base: np.ndarray) -> np.ndarray:
    """The base cell of each position, counted from 0 in data coordinates.

    The one place a position is put into a base cell: the builder, the
    footers' minima and the pages all use it, so they cannot disagree by a
    rounding.
    """
    return np.floor(np.asarray(positions, np.float64) / base).astype(np.int64)


def cells_in_base(
    positions: np.ndarray, absolute: np.ndarray, nominal: np.ndarray, block_size: int
) -> np.ndarray:
    """The nominal cell of each position inside its base cell.

    Parameters
    ----------
    positions : np.ndarray
        ``(n, d)`` data coordinates.
    absolute : np.ndarray
        Their base cells, from `absolute_base_cells`.
    nominal : np.ndarray
        The nominal cell per axis.
    block_size : int
        Cells along a base cell.
    """
    corner = absolute * (nominal * block_size)
    inside = np.floor((np.asarray(positions, np.float64) - corner) / nominal)
    return np.clip(inside, 0, block_size - 1).astype(np.int64)
