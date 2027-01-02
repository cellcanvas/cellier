"""The painted voxels that are not in the store yet."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping


class UnsavedPaint:
    """A sparse array of painted voxels.

    Voxels are kept in small tiles over two axes, one tile per position along
    the others: a brush touches few of them, and the paint of one slice is
    found without looking at the rest.

    Parameters
    ----------
    shape : tuple of int
        Shape of the painted array.
    tile_axes : tuple of int
        The two axes a tile extends along; the displayed ones, for speed.
    tile_size : int
        Side of a tile, in voxels.
    dtype : np.dtype
        The store's dtype.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        tile_axes: tuple[int, int],
        tile_size: int,
        dtype: np.dtype,
    ) -> None:
        self._tile_size = int(tile_size)
        self._dtype = np.dtype(dtype)
        # Voxel -> tile: divide by the tile's extent along each axis.
        self._extent = np.ones(len(shape), dtype=np.int64)
        self._extent[list(tile_axes)] = self._tile_size
        self._rows, self._cols = tile_axes
        self._grid = tuple(-(-np.asarray(shape) // self._extent))
        # flat tile index -> (values, painted), both (tile_size, tile_size)
        self._tiles: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __bool__(self) -> bool:
        """Whether any voxel is painted."""
        return bool(self._tiles)

    def empty_copy(self) -> UnsavedPaint:
        """A new one of the same layout, with nothing in it."""
        new = object.__new__(UnsavedPaint)
        new.__dict__.update(self.__dict__)
        new._tiles = {}
        return new

    def write(self, voxel_indices: np.ndarray, values: np.ndarray) -> None:
        """Paint voxels: ``(n, ndim)`` indices and ``(n,)`` values."""
        for tile, rows, at in self._by_tile(voxel_indices):
            if tile not in self._tiles:
                shape = (self._tile_size, self._tile_size)
                self._tiles[tile] = np.zeros(shape, self._dtype), np.zeros(shape, bool)
            tile_values, painted = self._tiles[tile]
            tile_values[at] = values[rows]
            painted[at] = True

    def read(self, voxel_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(values, painted)`` of voxels; a value counts only where painted."""
        values = np.zeros(len(voxel_indices), self._dtype)
        painted = np.zeros(len(voxel_indices), bool)
        for tile, rows, at in self._by_tile(voxel_indices):
            if tile in self._tiles:
                tile_values, tile_painted = self._tiles[tile]
                values[rows] = tile_values[at]
                painted[rows] = tile_painted[at]
        return values, painted

    def voxels(
        self, where: Mapping[int, int] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Every painted voxel, as ``(indices, values)``.

        Parameters
        ----------
        where : Mapping[int, int] or None
            Axis to voxel index: only the voxels at these positions.
        """
        where = dict(where or {})
        indices = [np.zeros((0, len(self._grid)), np.int64)]
        values = [np.zeros(0, self._dtype)]
        for tile, (tile_values, painted) in self._tiles.items():
            first = np.stack(np.unravel_index(tile, self._grid)) * self._extent
            if any(
                not first[axis] <= at < first[axis] + self._extent[axis]
                for axis, at in where.items()
            ):
                continue
            rows, cols = np.nonzero(painted)
            voxels = np.tile(first, (len(rows), 1))
            voxels[:, self._rows] += rows
            voxels[:, self._cols] += cols
            keep = np.ones(len(rows), bool)
            for axis, at in where.items():
                keep &= voxels[:, axis] == at
            indices.append(voxels[keep])
            values.append(tile_values[rows, cols][keep])
        return np.concatenate(indices), np.concatenate(values)

    def boxes(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        """The box around the paint in each cube of *tile_size*.

        Returns
        -------
        tuple
            One box per cube with paint in it: ``(start, stop)`` per axis.
        """
        found: dict[tuple[int, ...], np.ndarray] = {}
        for tile, (_, painted) in self._tiles.items():
            start = np.stack(np.unravel_index(tile, self._grid)) * self._extent
            cube = tuple((start // self._tile_size).tolist())
            stop = start + 1
            for axis, other in ((self._rows, 1), (self._cols, 0)):
                at = np.flatnonzero(painted.any(axis=other))
                start[axis], stop[axis] = start[axis] + at[0], start[axis] + at[-1] + 1
            if cube in found:
                start = np.minimum(start, found[cube][0])
                stop = np.maximum(stop, found[cube][1])
            found[cube] = np.stack((start, stop))
        return tuple(
            tuple(zip(*box.tolist(), strict=True)) for _, box in sorted(found.items())
        )

    def add_below(self, older: UnsavedPaint) -> None:
        """Take over *older*'s voxels, except where there is newer paint here."""
        for tile, (old_values, old_painted) in older._tiles.items():
            if tile not in self._tiles:
                self._tiles[tile] = old_values.copy(), old_painted.copy()
                continue
            values, painted = self._tiles[tile]
            take = old_painted & ~painted
            values[take] = old_values[take]
            painted |= old_painted

    def _by_tile(
        self, voxel_indices: np.ndarray
    ) -> Iterator[tuple[int, np.ndarray, tuple[np.ndarray, np.ndarray]]]:
        """``(tile, rows of voxel_indices in it, their place in it)``."""
        if len(voxel_indices) == 0:
            return
        tiles, within = np.divmod(voxel_indices, self._extent)
        flat = np.ravel_multi_index(tiles.T, self._grid)
        order = np.argsort(flat, kind="stable")
        starts = np.flatnonzero(np.diff(flat[order], prepend=-1))
        for rows in np.split(order, starts[1:]):
            at = (within[rows, self._rows], within[rows, self._cols])
            yield int(flat[rows[0]]), rows, at
