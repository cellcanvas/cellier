"""What the renderer knows of a Gaussian splat store without reading rows.

Everything follows from the store's brick tables.  A *cell* here is a base
cell of one channel and step that holds localizations: exactly the bricks of
level 0.  Levels nest, so each brick of a coarser level is a set of cells, and
one index per level and cell says which.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from cellier.data.gaussian_splat._grid import PAGE_ROWS
from cellier.render.block_cache._image_residency import pack_keys

if TYPE_CHECKING:
    from cellier.data.gaussian_splat._base_store import BaseMultiscaleGaussianSplatStore

#: Bits a page number is shifted by, above what a brick's key takes.
PAGE_SHIFT = 56
_BRICK_MASK = (1 << PAGE_SHIFT) - 1


class GaussianSplatIndex:
    """The bricks, pages and base cells of a store, as arrays.

    Parameters
    ----------
    store : BaseMultiscaleGaussianSplatStore
        Read once, when made: a store does not change.

    Attributes
    ----------
    n_levels : int
        Levels; 0 is the localizations.
    n_axes : int
        Downsampled axes, 2 or 3.
    n_steps : int
        Steps, over all sliced axes.
    series : list[np.ndarray]
        Per level, ``(n_bricks,)``: ``channel * n_steps + step``.
    grid : list[np.ndarray]
        Per level, ``(n_bricks, n_axes)``: the brick's place.
    counts, pages, starts : list[np.ndarray]
        Per level, ``(n_bricks,)``: rows, pages, first row in the level.
    reach_variance : list[np.ndarray]
        Per level, ``(n_bricks, n_axes)``: the largest variance.
    cell_series, cell_grid : np.ndarray
        ``(n_cells,)`` and ``(n_cells, n_axes)``.
    owner : list[np.ndarray]
        Per level, ``(n_cells,)``: the brick that holds the cell.
    estimate : list[np.ndarray]
        Per level, ``(n_cells,)``: the rows expected in the cell, a brick's
        rows spread evenly over its cells.
    """

    def __init__(self, store: BaseMultiscaleGaussianSplatStore) -> None:
        self.n_levels = store.level_count
        self.n_axes = len(store.downsampled_axes)
        self.step_shape = tuple(store.step_shape)
        self.n_steps = int(np.prod(self.step_shape, dtype=int))
        self.n_channels = len(store.channel_names)
        self.grid_shape = tuple(int(n) for n in store.grid.shape)

        self.series: list[np.ndarray] = []
        self.grid: list[np.ndarray] = []
        self.counts: list[np.ndarray] = []
        self.pages: list[np.ndarray] = []
        self.starts: list[np.ndarray] = []
        self.reach_variance: list[np.ndarray] = []
        self._sorted_keys: list[np.ndarray] = []
        self._key_order: list[np.ndarray] = []
        self.brick_keys: list[np.ndarray] = []
        n_sliced = len(self.step_shape)
        for level in range(self.n_levels):
            table = store.bricks(level)
            steps = np.zeros(len(table.keys), np.int64)
            for axis, n in enumerate(self.step_shape):
                steps = steps * n + table.keys[:, 1 + axis]
            series = table.keys[:, 0] * self.n_steps + steps
            grid = table.keys[:, 1 + n_sliced :]
            keys = pack_keys(
                np.full(len(series), level + 1), series, self._padded(grid)
            )
            order = np.argsort(keys)
            self.series.append(series)
            self.grid.append(grid)
            self.counts.append(np.asarray(table.counts, np.int64))
            self.pages.append(-(-np.asarray(table.counts, np.int64) // PAGE_ROWS))
            self.starts.append(np.asarray(table.starts, np.int64))
            self.reach_variance.append(np.asarray(table.max_var, np.float64))
            self.brick_keys.append(keys)
            self._key_order.append(order)
            self._sorted_keys.append(keys[order])

        self.cell_series = self.series[0]
        self.cell_grid = self.grid[0]
        self.n_cells = len(self.cell_series)
        self.owner: list[np.ndarray] = []
        self.estimate: list[np.ndarray] = []
        for level in range(self.n_levels):
            owner = self.find_bricks(level, self.cell_series, self.cell_grid >> level)
            n_cells = np.bincount(owner, minlength=len(self.counts[level]))
            self.owner.append(owner)
            self.estimate.append((self.counts[level] / np.maximum(n_cells, 1))[owner])

    @property
    def total_pages(self) -> int:
        """Pages of the whole store."""
        return int(sum(pages.sum() for pages in self.pages))

    def _padded(self, grid: np.ndarray) -> np.ndarray:
        """Grid places with three columns."""
        missing = 3 - grid.shape[1]
        return np.column_stack([np.zeros((len(grid), missing), np.int64), grid])

    def _find(self, level: int, keys: np.ndarray) -> np.ndarray:
        at = np.searchsorted(self._sorted_keys[level], keys)
        at = np.minimum(at, len(self._sorted_keys[level]) - 1)
        if not np.array_equal(self._sorted_keys[level][at], keys):
            raise KeyError(f"not bricks of level {level}")
        return self._key_order[level][at]

    def find_bricks(
        self, level: int, series: np.ndarray, grid: np.ndarray
    ) -> np.ndarray:
        """Indices of the bricks of *level* at these places, all occupied."""
        n = len(series)
        return self._find(
            level, pack_keys(np.full(n, level + 1), series, self._padded(grid))
        )

    def find_cells(self, series: int, grid: np.ndarray) -> np.ndarray:
        """Indices of the cells of one series at these places, all occupied."""
        return self.find_bricks(0, np.full(len(grid), series), grid)

    def page_keys(self, level: int, bricks: np.ndarray) -> np.ndarray:
        """The page keys of *bricks*, in order, every page of each."""
        pages = self.pages[level][bricks]
        total = int(pages.sum())
        first = np.repeat(np.cumsum(pages) - pages, pages)
        page = np.arange(total) - first
        return np.repeat(self.brick_keys[level][bricks], pages) | (page << PAGE_SHIFT)

    def unpack(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(level, brick, page)`` of page keys."""
        keys = np.asarray(keys, np.int64)
        page = keys >> PAGE_SHIFT
        brick_key = keys & _BRICK_MASK
        level = (brick_key >> 52) - 1
        brick = np.zeros(len(keys), np.int64)
        for k in np.unique(level).tolist():
            mine = level == k
            brick[mine] = self._find(k, brick_key[mine])
        return level, brick, page

    # ------------------------------------------------------------------
    # Who draws a cell
    # ------------------------------------------------------------------

    def paint(
        self, coarse: list[np.ndarray], target: list[np.ndarray] | None = None
    ) -> np.ndarray:
        """The level that draws each cell, -1 for none.

        *coarse* paint coarsest first, then *target* over them, again coarsest
        first.  The cells of a brick are whole, since levels nest, so nothing
        is drawn twice or left out.

        Parameters
        ----------
        coarse, target : list[np.ndarray]
            Per level, a bool per brick: whether it may draw.
        """
        out = np.full(self.n_cells, -1, np.int64)
        for group in (coarse, target):
            if group is None:
                continue
            for level in range(self.n_levels - 1, -1, -1):
                if group[level].any():
                    out[group[level][self.owner[level]]] = level
        return out

    def empty_masks(self) -> list[np.ndarray]:
        """Per level, no brick."""
        return [np.zeros(len(counts), bool) for counts in self.counts]

    def rows(self, painted: np.ndarray, where: np.ndarray | None = None) -> float:
        """The rows expected of a painting, over the cells *where*."""
        total = 0.0
        for level in range(self.n_levels):
            mine = painted == level
            if where is not None:
                mine = mine & where
            total += float(self.estimate[level][mine].sum())
        return total


def boxes_meet_planes(
    middle: np.ndarray, half: np.ndarray, planes: np.ndarray
) -> np.ndarray:
    """Which boxes are not wholly outside any of *planes*.

    Parameters
    ----------
    middle : np.ndarray
        ``(n, d)``.
    half : np.ndarray
        Half sizes, ``(n, d)`` or ``(d,)``.
    planes : np.ndarray
        ``(m, d + 1)`` rows ``(normal, offset)``, inside where
        ``normal . p + offset >= 0``.

    Returns
    -------
    np.ndarray
        ``(n,)`` bool.
    """
    out = np.ones(len(middle), bool)
    for plane in np.asarray(planes, np.float64):
        normal = plane[:-1]
        out &= middle @ normal + plane[-1] + half @ np.abs(normal) >= 0
    return out
