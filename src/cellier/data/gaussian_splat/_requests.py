"""What a Gaussian splat store hands out, and how it is asked."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from uuid import UUID

    import numpy as np


class LevelInfo(NamedTuple):
    """One level of a store.

    Attributes
    ----------
    level : int
        0 is the localizations themselves.
    cell : tuple of float
        The edge of a cell, per downsampled axis, data units.  At level 0 the
        nominal cell, half of ``first_cell``.
    rows : int
        Rows.
    bricks : int
        Occupied bricks.
    """

    level: int
    cell: tuple[float, ...]
    rows: int
    bricks: int


class GaussianSplatBrickTable(NamedTuple):
    """The occupied bricks of one level, in stored order.

    Attributes
    ----------
    keys : np.ndarray
        ``(n, 1 + n_sliced + n_downsampled)`` int64: the channel, the step on
        each sliced axis and the brick's place in the grid.
    starts : np.ndarray
        ``(n,)`` int64, the first row of each brick in the level.
    counts : np.ndarray
        ``(n,)`` int64, its rows.
    max_var : np.ndarray
        ``(n, n_downsampled)`` float64, the largest variance in the brick per
        axis, data units squared.  It bounds how far a splat reaches outside
        its brick.
    """

    keys: np.ndarray
    starts: np.ndarray
    counts: np.ndarray
    max_var: np.ndarray


class GaussianSplatPageRequest(NamedTuple):
    """A request for one page of a brick.

    Parameters
    ----------
    slice_request_id, chunk_request_id : UUID
        Ids of the plan and of the read; not looked at.
    scale_index : int
        The level.
    brick : int
        Index of the brick in the level's `GaussianSplatBrickTable`.
    page : int
        Which run of 4,096 rows of it.
    """

    slice_request_id: UUID
    chunk_request_id: UUID
    scale_index: int
    brick: int
    page: int


@dataclass(frozen=True, eq=False)
class GaussianSplatPage:
    """Up to 4,096 rows of one brick.

    Attributes
    ----------
    level, brick, page : int
        What was asked for.
    positions : np.ndarray
        ``(n, d)`` float32, relative to the grid's centre, one column per
        downsampled axis in data-axis order.
    weight : np.ndarray
        ``(n,)`` float32, the localizations a row stands for.
    covariance : np.ndarray
        ``(n, 6)`` float32 (``(n, 3)`` for two axes): the upper triangle, row
        by row, data units squared.
    base_cells : np.ndarray
        ``(m, d)`` int64, the base cells of the page's runs, counted from the
        grid's corner.
    base_starts : np.ndarray
        ``(m,)`` int64, the first row of each run.
    color : np.ndarray or None
        ``(n, 4)`` uint8, the rows' own sRGB colours and alpha; ``None`` for
        a store that declares no colour.
    """

    level: int
    brick: int
    page: int
    positions: np.ndarray
    weight: np.ndarray
    covariance: np.ndarray
    base_cells: np.ndarray
    base_starts: np.ndarray
    color: np.ndarray | None = None

    @property
    def n_rows(self) -> int:
        """Rows in the page."""
        return len(self.positions)

    @property
    def shape(self) -> str:
        """A one-line summary of the result, for logging."""
        return f"positions={self.positions.shape}"
