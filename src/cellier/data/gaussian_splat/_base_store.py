"""What the two Gaussian splat stores share."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
from pydantic import PrivateAttr

from cellier.data._base_data_store import BaseDataStore
from cellier.data._dataset_info import DatasetInfo, RowSection
from cellier.data.gaussian_splat._grid import (
    MAX_BRICK_ROWS,
    MAX_BRICKS_PER_AXIS,
    PAGE_ROWS,
    GaussianSplatGrid,
    run_starts,
)
from cellier.data.gaussian_splat._requests import (
    GaussianSplatBrickTable,
    GaussianSplatPage,
    GaussianSplatPageRequest,
    LevelInfo,
)
from cellier.transform import DataCoordinateSystem

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from cellier.data.gaussian_splat._declaration import GaussianSplatDeclaration

#: Bytes of decoded bricks a store keeps when told nothing else.
DEFAULT_CACHE_BYTES: int = 64 * 1024**2


class BrickReads:
    """One read per brick at a time, and a small LRU of decoded bricks.

    Not part of a store's state: a copy of the store starts with none.
    """

    def __init__(self) -> None:
        self._flying: dict[tuple[int, int], asyncio.Future] = {}
        self._kept: OrderedDict = OrderedDict()
        self._kept_bytes = 0
        #: Bricks read so far.
        self.n_reads = 0

    def __deepcopy__(self, memo: dict) -> BrickReads:
        return BrickReads()

    async def get(
        self, key: tuple[int, int], read: Callable[[], Awaitable], limit: int
    ) -> dict[str, np.ndarray]:
        """A brick's draw columns, read once however many pages ask.

        The read is shielded: a page that is cancelled leaves the others of
        its brick alone.
        """
        if key in self._kept:
            self._kept.move_to_end(key)
            return self._kept[key][0]
        future = self._flying.get(key)
        if future is None or future.get_loop() is not asyncio.get_running_loop():
            future = asyncio.ensure_future(self._read(key, read, limit))
            self._flying[key] = future
        return await asyncio.shield(future)

    async def _read(self, key, read, limit) -> dict[str, np.ndarray]:
        self.n_reads += 1
        try:
            columns = await read()
        finally:
            self._flying.pop(key, None)
        size = sum(c.nbytes for c in columns.values())
        if size <= limit and key not in self._kept:
            self._kept[key] = columns, size
            self._kept_bytes += size
            while self._kept_bytes > limit:
                _, (_, gone) = self._kept.popitem(last=False)
                self._kept_bytes -= gone
        return columns


class BaseMultiscaleGaussianSplatStore(BaseDataStore):
    """Localizations in nested levels, read a page of a brick at a time.

    A store does not change after it is built: new data is a new store.
    Subclasses say where the levels are, through `declaration`,
    ``_tables``, ``_grid`` and ``_read_brick``.
    """

    _tables: list[GaussianSplatBrickTable] = PrivateAttr(default_factory=list)
    _grid: GaussianSplatGrid | None = PrivateAttr(default=None)
    _extents: np.ndarray | None = PrivateAttr(default=None)

    _reads: BrickReads = PrivateAttr(default_factory=lambda: BrickReads())

    # -- what the store holds ----------------------------------------------

    @property
    def _declared(self) -> GaussianSplatDeclaration:
        raise NotImplementedError

    @property
    def axes(self) -> tuple:
        """The declared axes, in data-axis order."""
        return self._declared.axes

    @property
    def channel_names(self) -> tuple[str, ...]:
        """The channel names; one empty name when no channel is declared."""
        channel = self._declared.channel
        return ("",) if channel is None else channel.names

    @property
    def has_colors(self) -> bool:
        """Whether every row has a colour of its own."""
        return self._declared.color is not None

    @property
    def block_size(self) -> int:
        """Cells along a side of a brick."""
        return self._declared.block_size

    @property
    def level_count(self) -> int:
        """Number of levels."""
        return len(self._tables)

    @property
    def ndim(self) -> int:
        """Data axes: the sliced and the downsampled ones."""
        return len(self._declared.axes)

    @property
    def downsampled_axes(self) -> tuple[int, ...]:
        """The data axes rows merge along."""
        return self._declared.downsampled_axes

    @property
    def sliced_axes(self) -> tuple[int, ...]:
        """The data axes of steps."""
        return self._declared.sliced_axes

    @property
    def step_shape(self) -> tuple[int, ...]:
        """Steps of each sliced axis."""
        return self._declared.step_shape

    @property
    def grid(self) -> GaussianSplatGrid:
        """The grid of the bricks."""
        return self._grid

    @property
    def n_localizations(self) -> int:
        """Rows of level 0."""
        return int(self._tables[0].counts.sum())

    def level_info(self, level: int) -> LevelInfo:
        """The cell, rows and bricks of *level* (0 is the localizations)."""
        table = self.bricks(level)
        return LevelInfo(
            level, self.grid.cell(level), int(table.counts.sum()), len(table.counts)
        )

    def bricks(self, level: int) -> GaussianSplatBrickTable:
        """The occupied bricks of *level*."""
        if not 0 <= level < self.level_count:
            raise IndexError(
                f"{type(self).__name__} '{self.name}' has levels 0 to "
                f"{self.level_count - 1}, got {level}."
            )
        return self._tables[level]

    @property
    def axis_extents(self) -> tuple[tuple[float, float], ...] | None:
        """Per-axis ``(low, high)`` of the data.

        A downsampled axis spans its localizations' positions, with no
        padding; a sliced axis spans its steps on the edge convention,
        ``(-0.5, n_steps - 0.5)``.  ``None`` when the store is empty.
        """
        if self._extents is None:
            return None
        steps = iter(self.step_shape)
        spatial = iter(self._extents)
        return tuple(
            (-0.5, next(steps) - 0.5)
            if i in self.sliced_axes
            else tuple(float(v) for v in next(spatial))
            for i in range(self.ndim)
        )

    # -- setting up ----------------------------------------------------------

    def _install_coordinate_system(self) -> None:
        """Give the store its data axes, unless it was loaded with them."""
        if self.data_coordinate_systems:
            return
        # Fresh ids: two stores of the same files are two coordinate systems.
        axes = tuple(
            a.axis.model_copy(update={"id": uuid4()}) for a in self._declared.axes
        )
        self.data_coordinate_systems = [
            DataCoordinateSystem(name=self.name, datastore_id=self.id, axes=axes)
        ]

    # -- reading ---------------------------------------------------------------

    async def _read_brick(self, level: int, brick: int) -> dict[str, np.ndarray]:
        """The draw columns of a whole brick."""
        raise NotImplementedError

    @property
    def _cache_limit(self) -> int:
        return DEFAULT_CACHE_BYTES

    async def get_data(self, request: GaussianSplatPageRequest) -> GaussianSplatPage:
        """Return one page of a brick.

        Parameters
        ----------
        request : GaussianSplatPageRequest
            Planned by the render layer from the current view.
        """
        level, brick, page = request.scale_index, request.brick, request.page
        columns = await self._reads.get(
            (level, brick), lambda: self._read_brick(level, brick), self._cache_limit
        )
        a = page * PAGE_ROWS
        part = {name: c[a : a + PAGE_ROWS] for name, c in columns.items()}
        return decode_page(self._declared, self.grid, level, brick, page, part)

    async def read_rows(
        self, level: int, first_row: int, row_count: int
    ) -> dict[str, np.ndarray]:
        """Every stored column of a run of rows, attributes included.

        For picks; a draw reads pages.

        Parameters
        ----------
        level : int
            The level of the rows.
        first_row, row_count : int
            The run, counted over the whole level.
        """
        raise NotImplementedError

    def _check_rows(self, level: int, first_row: int, row_count: int) -> None:
        total = int(self.bricks(level).counts.sum())
        if first_row < 0 or row_count < 1 or first_row + row_count > total:
            raise IndexError(
                f"level {level} of '{self.name}' has {total} rows; asked for "
                f"{row_count} from {first_row}."
            )

    # -- describing it ----------------------------------------------------------

    def dataset_info(self) -> DatasetInfo:
        """Describe the store: localizations, channels, steps and levels."""
        declared = self._declared
        rows = [
            *self._identity_rows(),
            ("Localizations", f"{self.n_localizations:,}"),
            ("Axes", ", ".join(a.axis.name for a in declared.axes)),
        ]
        if declared.channel is not None:
            rows.append(("Channels", ", ".join(self.channel_names)))
        rows += [(f"Steps of {a.axis.name}", str(a.n_steps)) for a in declared.sliced]
        extents = self.axis_extents
        if extents is not None:
            for i in self.downsampled_axes:
                low, high = extents[i]
                axis = declared.axes[i].axis
                unit = f" {axis.unit}" if axis.unit else ""
                rows.append((f"Extent {axis.name}", f"{low:g} to {high:g}{unit}"))
        rows.append(("Brick", f"{self.block_size} cells"))
        levels = []
        for level in range(self.level_count):
            info = self.level_info(level)
            cell = " x ".join(f"{c:g}" for c in info.cell)
            text = f"{info.rows:,} rows, {info.bricks:,} bricks"
            levels.append(
                (f"Level {level}", text if level == 0 else f"{text}, cell {cell}")
            )
        return DatasetInfo(
            sections=[RowSection(None, rows), RowSection("Levels", levels, True)]
        )


def decode_page(
    declared: GaussianSplatDeclaration,
    grid: GaussianSplatGrid,
    level: int,
    brick: int,
    page: int,
    columns: dict[str, np.ndarray],
) -> GaussianSplatPage:
    """Make a page from its rows of a brick's draw columns.

    Both stores use it, so they cannot give different pages for the same rows.
    """
    positions = np.column_stack(
        [np.asarray(columns[c], np.float64) for c in declared.position_columns]
    )
    n, d = positions.shape
    covariance = np.zeros((n, len(declared.pairs)), np.float32)
    if level == 0:
        weight = np.ones(n, np.float32)
        for k, (i, j) in enumerate(declared.pairs):
            if i == j:
                sigma = np.asarray(columns[declared.sigma_columns[i]], np.float32)
                covariance[:, k] = sigma * sigma
    else:
        weight = np.asarray(columns["weight"], np.float32)
        for k, name in enumerate(declared.covariance_columns):
            covariance[:, k] = columns[name]
    color = None
    if declared.color_columns:
        color = np.column_stack([columns[c] for c in declared.color_columns])
    cells = grid.base_cells(positions)
    starts = run_starts(*(cells[:, a] for a in range(d)))
    return GaussianSplatPage(
        level=level,
        brick=brick,
        page=page,
        positions=(positions - grid.centre).astype(np.float32),
        weight=weight,
        covariance=covariance,
        base_cells=cells[starts],
        base_starts=starts,
        color=color,
    )


def check_brick_table(
    table: GaussianSplatBrickTable, level: int, grid_shape: Any, where: str
) -> None:
    """Refuse a level whose bricks break the limits.

    Parameters
    ----------
    table : GaussianSplatBrickTable
        The level's bricks.
    level : int
        The level, for the message.
    grid_shape : tuple of int
        Base cells per axis.
    where : str
        What is checked, for the message.
    """
    if max(grid_shape, default=0) > MAX_BRICKS_PER_AXIS:
        raise ValueError(
            f"{where}: the data span {tuple(grid_shape)} bricks; at most "
            f"{MAX_BRICKS_PER_AXIS} along an axis.  Use a larger first_cell or "
            f"block_size."
        )
    if len(table.counts) and table.counts.max() > MAX_BRICK_ROWS:
        raise ValueError(
            f"{where}: level {level} has a brick of {int(table.counts.max()):,} rows; "
            f"at most {MAX_BRICK_ROWS:,}.  Use a smaller first_cell or block_size."
        )
    unique = np.unique(table.keys, axis=0)
    if len(unique) != len(table.keys):
        raise ValueError(
            f"{where}: level {level} has {len(table.keys) - len(unique)} brick(s) "
            f"more than once.  The rows of a brick must be one row group."
        )
