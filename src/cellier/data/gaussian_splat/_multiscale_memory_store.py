"""Localizations held in RAM."""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import ConfigDict, field_serializer, field_validator

from cellier._model import CellierModel
from cellier.data.gaussian_splat._base_store import (
    BaseMultiscaleGaussianSplatStore,
    check_brick_table,
)
from cellier.data.gaussian_splat._declaration import (
    GaussianSplatDeclaration,  # noqa: TC001
)
from cellier.data.gaussian_splat._grid import GaussianSplatGrid, run_starts
from cellier.data.gaussian_splat._requests import GaussianSplatBrickTable


class GaussianSplatLevel(CellierModel):
    """The rows of one level, in stored order.

    Parameters
    ----------
    columns : dict of str to np.ndarray
        The columns of a level, under the names a Parquet file would give
        them, sorted as `build_levels` sorts them.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    columns: dict[str, np.ndarray]

    @field_validator("columns", mode="before")
    @classmethod
    def _coerce(cls, v: Any) -> dict[str, np.ndarray]:
        columns = {}
        for name, column in dict(v).items():
            if isinstance(column, dict):
                column = np.asarray(column["values"], column["dtype"])
            columns[name] = np.ascontiguousarray(column)
        return columns

    @field_serializer("columns")
    def _serialize(self, columns: dict[str, np.ndarray], _info: Any) -> dict:
        return {
            name: {"dtype": c.dtype.str, "values": c.tolist()}
            for name, c in columns.items()
        }


class MultiscaleGaussianSplatMemoryStore(BaseMultiscaleGaussianSplatStore):
    """Localizations and their coarser levels, held in RAM.

    Made by `build_levels` with ``out=None``.

    Parameters
    ----------
    declaration : GaussianSplatDeclaration
        What the axes are, and the grid.
    levels : list of GaussianSplatLevel
        The rows of each level, finest first.
    name : str
        Human-readable label.
    id : UUID4
        Unique identifier.
    data_coordinate_systems : list[DataCoordinateSystem]
        Made from the declared axes; not normally passed.
    level_scales, level_translations : list[tuple[float, ...]]
        Unused; the levels are described by ``level_info``.
    level_transforms : list[AffineTransform]
        The level 0 identity.  Not normally passed.
    """

    store_type: Literal["multiscale_gaussian_splat_memory"] = (
        "multiscale_gaussian_splat_memory"
    )
    DATASET_INFO_LABEL: ClassVar[str] = "in-memory localizations"
    name: str = "multiscale_gaussian_splat_memory_store"
    declaration: GaussianSplatDeclaration
    levels: list[GaussianSplatLevel]

    def model_post_init(self, __context: Any) -> None:
        """Find the bricks of each level, and check them."""
        self._open()
        self._install_coordinate_system()
        super().model_post_init(__context)

    def _open(self) -> None:
        declared = self.declaration
        if not 1 <= len(self.levels) <= declared.max_levels:
            raise ValueError(
                f"a block_size of {declared.block_size} allows 1 to "
                f"{declared.max_levels} levels, got {len(self.levels)}."
            )
        nominal = np.array([a.first_cell / 2 for a in declared.downsampled])
        base = nominal * declared.block_size
        first = self._positions(0)
        if not len(first):
            raise ValueError("a Gaussian splat store needs at least one localization.")
        low = np.floor(first.min(0) / base).astype(np.int64)
        high = np.floor(first.max(0) / base).astype(np.int64)
        self._grid = GaussianSplatGrid(
            tuple(nominal.tolist()),
            declared.block_size,
            tuple(low.tolist()),
            tuple((high - low + 1).tolist()),
        )
        self._extents = np.column_stack([first.min(0), first.max(0)])
        self._tables = [self._table(k) for k in range(len(self.levels))]
        for level, table in enumerate(self._tables):
            check_brick_table(table, level, self._grid.shape, f"store '{self.name}'")

    @property
    def _declared(self) -> GaussianSplatDeclaration:
        return self.declaration

    def _positions(self, level: int) -> np.ndarray:
        columns = self.levels[level].columns
        return np.column_stack(
            [
                np.asarray(columns[c], np.float64)
                for c in self.declaration.position_columns
            ]
        )

    def _table(self, level: int) -> GaussianSplatBrickTable:
        declared = self.declaration
        columns = self.levels[level].columns
        positions = self._positions(level)
        n = len(positions)
        channel = (
            np.zeros(n, np.int64)
            if declared.channel is None
            else columns["channel"].astype(np.int64)
        )
        keys = np.column_stack(
            [
                channel,
                *(columns[a.axis.name].astype(np.int64) for a in declared.sliced),
                self._grid.base_cells(positions) >> level,
            ]
        )
        starts = run_starts(*keys.T)
        if level == 0:
            var = np.column_stack(
                [columns[c].astype(np.float64) ** 2 for c in declared.sigma_columns]
            )
        else:
            var = np.column_stack(
                [columns[c].astype(np.float64) for c in declared.variance_columns]
            )
        return GaussianSplatBrickTable(
            keys=keys[starts],
            starts=starts,
            counts=np.diff(np.append(starts, n)),
            max_var=np.maximum.reduceat(var, starts, axis=0),
        )

    async def _read_brick(self, level: int, brick: int) -> dict[str, np.ndarray]:
        table = self._tables[level]
        a = int(table.starts[brick])
        b = a + int(table.counts[brick])
        columns = self.levels[level].columns
        return {c: columns[c][a:b] for c in self.declaration.draw_columns(level)}

    @property
    def _cache_limit(self) -> int:
        # The columns are views of what is in RAM already.
        return 0

    async def read_rows(
        self, level: int, first_row: int, row_count: int
    ) -> dict[str, np.ndarray]:
        """Every stored column of a run of rows, attributes included."""
        self._check_rows(level, first_row, row_count)
        part = slice(first_row, first_row + row_count)
        return {name: c[part] for name, c in self.levels[level].columns.items()}
