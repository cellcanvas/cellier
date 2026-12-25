"""Localizations in one Parquet file per level, local or remote."""

from __future__ import annotations

import asyncio
import io
import json
import threading
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field, PrivateAttr

from cellier.data._dataset_info import DatasetInfo, RowSection
from cellier.data.gaussian_splat._base_store import (
    DEFAULT_CACHE_BYTES,
    BaseMultiscaleGaussianSplatStore,
    check_brick_table,
)
from cellier.data.gaussian_splat._declaration import GaussianSplatDeclaration
from cellier.data.gaussian_splat._grid import GaussianSplatGrid
from cellier.data.gaussian_splat._requests import GaussianSplatBrickTable

#: The footer entry holding the declaration, as JSON.
METADATA_KEY: bytes = b"cellier"

#: The version of that entry which this release writes, and reads.
FOOTER_VERSION: int = 1


def is_remote(path: str) -> bool:
    """Whether *path* is a URL that ``fsspec`` opens, not a local file."""
    return "://" in path and not path.startswith("file://")


class _Window(io.RawIOBase):
    """A byte range of a file, read as if it were the file."""

    def __init__(self, start: int, data: bytes, size: int) -> None:
        self._start, self._data, self._size, self._at = start, data, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        self._at = {0: 0, 1: self._at, 2: self._size}[whence] + offset
        return self._at

    def tell(self) -> int:
        return self._at

    def read(self, n: int = -1) -> bytes:
        a = self._at - self._start
        n = len(self._data) - a if n < 0 else n
        if a < 0 or a + n > len(self._data):
            raise OSError(
                f"bytes {self._at} to {self._at + n} are outside the brick's range "
                f"{self._start} to {self._start + len(self._data)}"
            )
        self._at += n
        return self._data[a : a + n]


class _LevelFile:
    """One level's file: its footer, and reads of its row groups."""

    def __init__(self, path: str, fs: Any) -> None:
        self.path, self.fs = path, fs
        if fs is None:
            self.meta = pq.read_metadata(path)
            self.size = Path(path).stat().st_size
        else:
            self.size = int(fs.info(path)["size"])
            with fs.open(path, "rb", cache_type="none") as f:
                self.meta = pq.read_metadata(f)
        schema = self.meta.schema
        self.names = [schema.column(i).name for i in range(self.meta.num_columns)]
        #: The type of each column.
        self.types = {f.name: f.type for f in schema.to_arrow_schema()}
        self._local = threading.local()

    def __deepcopy__(self, memo: dict) -> _LevelFile:
        # Files do not change once they are built, so a copy of the store
        # reads through the same footers.
        return self

    def entry(self) -> dict | None:
        """The cellier footer entry, or ``None``."""
        raw = (self.meta.metadata or {}).get(METADATA_KEY)
        return None if raw is None else json.loads(raw)

    def _file(self) -> pq.ParquetFile:
        # One handle a thread: a ParquetFile is not safe to share.
        f = getattr(self._local, "file", None)
        if f is None:
            f = self._local.file = pq.ParquetFile(self.path, metadata=self.meta)
        return f

    def _span(self, group: int, columns: list[str]) -> tuple[int, int]:
        g = self.meta.row_group(group)
        at = [g.column(self.names.index(c)) for c in columns]
        first = [
            c.data_page_offset
            if c.dictionary_page_offset is None
            else c.dictionary_page_offset
            for c in at
        ]
        return min(first), max(
            a + c.total_compressed_size for a, c in zip(first, at, strict=True)
        )

    def read(self, group: int, columns: list[str]) -> pa.Table:
        """Read a row group's columns (local)."""
        return self._file().read_row_group(group, columns=columns, use_threads=False)

    def decode(self, group: int, columns: list[str], start: int, data: bytes):
        """Decode a row group's columns from the byte range that holds them."""
        window = pa.PythonFile(_Window(start, data, self.size), mode="r")
        f = pq.ParquetFile(window, metadata=self.meta)
        return f.read_row_group(group, columns=columns, use_threads=False)

    async def fetch(self, group: int, columns: list[str]) -> pa.Table:
        """Read a row group's columns off the event loop's thread."""
        loop = asyncio.get_running_loop()
        if self.fs is None:
            return await loop.run_in_executor(None, self.read, group, columns)
        start, stop = self._span(group, columns)
        if getattr(self.fs, "async_impl", False):
            # An asynchronous file system runs on a loop of its own.
            future = asyncio.run_coroutine_threadsafe(
                self.fs._cat_file(self.path, start=start, end=stop), self.fs.loop
            )
            data = await asyncio.wrap_future(future)
        else:
            data = await loop.run_in_executor(
                None, lambda: self.fs.cat_file(self.path, start=start, end=stop)
            )
        return await loop.run_in_executor(
            None, self.decode, group, columns, start, data
        )


class GaussianSplatParquetStore(BaseMultiscaleGaussianSplatStore):
    """Localizations and their coarser levels, one Parquet file per level.

    Made by `build_levels`, and opened again by its path alone::

        store = GaussianSplatParquetStore(path="tomm20_levels/")

    Only the footers are read when it opens, and one brick at a time after
    that, so the files may be larger than RAM.  A remote store needs the
    ``remote`` extra, and reads fastest with
    ``SchedulerConfig(max_in_flight=128)``: that setting counts pages.

    Parameters
    ----------
    path : str
        The folder of ``level_<k>.parquet`` files, or the path of one such
        file for a store of one level.  A local path or an ``fsspec`` URL.
        A folder without all the levels it was built with is refused.
    declaration : GaussianSplatDeclaration, optional
        Read from the footers.  Needed only for files written without the
        ``cellier`` entry.
    origin : tuple of float, optional
        The grid's lower corner per downsampled axis, data units.  Read from
        the footers, as *declaration*.
    cache_bytes : int
        Bytes of decoded bricks kept.  Default 64 MiB.
    storage_options : dict
        Passed to ``fsspec`` for a remote path.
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

    store_type: Literal["gaussian_splat_parquet"] = "gaussian_splat_parquet"
    DATASET_INFO_LABEL: ClassVar[str] = "Parquet localizations"
    name: str = "gaussian_splat_parquet_store"
    path: str
    declaration: GaussianSplatDeclaration | None = None
    origin: tuple[float, ...] | None = None
    cache_bytes: int = Field(default=DEFAULT_CACHE_BYTES, ge=0)
    storage_options: dict[str, Any] = Field(default_factory=dict)

    _files: list[_LevelFile] = PrivateAttr(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        """Read the footers, and check them."""
        self._open()
        self._install_coordinate_system()
        super().model_post_init(__context)

    @property
    def _declared(self) -> GaussianSplatDeclaration:
        return self.declaration

    @property
    def _cache_limit(self) -> int:
        return self.cache_bytes

    # -- opening -------------------------------------------------------------

    def _level_paths(self) -> tuple[Any, list[str]]:
        fs, root = None, str(self.path)
        if is_remote(root):
            try:
                import fsspec
            except ImportError as error:
                raise ImportError(
                    f"opening {root!r} needs fsspec: install cellier[remote]."
                ) from error
            fs, root = fsspec.url_to_fs(root, **self.storage_options)
        if root.endswith(".parquet"):
            return fs, [root]
        root = root.rstrip("/")
        paths = []
        while True:
            path = f"{root}/level_{len(paths)}.parquet"
            exists = Path(path).exists() if fs is None else fs.exists(path)
            if not exists:
                break
            paths.append(path)
        if not paths:
            raise FileNotFoundError(
                f"no level_0.parquet in {self.path!r}.  build_levels writes the files."
            )
        return fs, paths

    def _open(self) -> None:
        fs, paths = self._level_paths()
        self._files = [_LevelFile(p, fs) for p in paths]
        entries = [f.entry() for f in self._files]
        self._check_entries(paths, entries)
        if self.declaration is None or self.origin is None:
            if entries[0] is None:
                raise ValueError(
                    f"{paths[0]} has no 'cellier' footer entry, so declaration= and "
                    f"origin= must be given.  build_levels writes the entry."
                )
            if self.declaration is None:
                self.declaration = GaussianSplatDeclaration.model_validate(
                    entries[0]["declaration"]
                )
            if self.origin is None:
                self.origin = tuple(entries[0]["origin"])
        declared = self.declaration
        if len(self._files) > declared.max_levels:
            raise ValueError(
                f"{self.path}: a block_size of {declared.block_size} allows "
                f"{declared.max_levels} levels, found {len(self._files)}."
            )
        nominal = np.array([a.first_cell / 2 for a in declared.downsampled])
        base = nominal * declared.block_size
        low = np.round(np.asarray(self.origin, np.float64) / base).astype(np.int64)
        raw = [self._footer_table(k, low, base) for k in range(len(self._files))]
        first = raw[0][0].keys[:, -len(base) :]
        if len(first) == 0:
            raise ValueError(f"{paths[0]} has no rows.")
        if first.min() < 0:
            raise ValueError(
                f"{paths[0]}: a brick lies below the origin {self.origin}."
            )
        self._grid = GaussianSplatGrid(
            tuple(nominal.tolist()),
            declared.block_size,
            tuple(low.tolist()),
            tuple((first.max(0) + 1).tolist()),
        )
        self._extents = raw[0][1]
        self._tables = [table for table, _ in raw]
        for level, table in enumerate(self._tables):
            check_brick_table(table, level, self._grid.shape, paths[level])

    def _check_entries(self, paths: list[str], entries: list[dict | None]) -> None:
        """Refuse files of another version, and a set that is not whole.

        A file without the entry says neither, and is not checked.
        """
        for level, (path, entry) in enumerate(zip(paths, entries, strict=True)):
            if entry is None:
                continue
            version = entry.get("version")
            if version != FOOTER_VERSION:
                raise ValueError(
                    f"{path} was written as version {version}; this release of "
                    f"cellier reads version {FOOTER_VERSION}."
                )
            if entry["level"] != level:
                raise ValueError(
                    f"{path} says it is level {entry['level']}; expected {level}."
                )
        for path, entry in zip(paths, entries, strict=True):
            built = len(paths) if entry is None else entry["n_levels"]
            if built == len(paths):
                continue
            if str(self.path).endswith(".parquet"):
                raise ValueError(
                    f"{path} is one of {built} levels.  Open the folder it is in."
                )
            if built < len(paths):
                raise ValueError(
                    f"{self.path}: {path} was built with {built} levels, and there "
                    f"are {len(paths)} files."
                )
            raise ValueError(
                f"{self.path}: level_{len(paths)}.parquet is missing; the files were "
                f"built with {built} levels."
            )

    def _footer_table(
        self, level: int, low: np.ndarray, base: np.ndarray
    ) -> tuple[GaussianSplatBrickTable, np.ndarray]:
        """The bricks of *level* and the positions' bounds, from its footer."""
        declared = self.declaration
        file = self._files[level]
        variances = declared.sigma_columns if level == 0 else declared.variance_columns
        wanted = [*declared.position_columns, *declared.key_columns, *variances]
        wanted += declared.draw_columns(level)
        if level > 0:
            wanted += ["first_row", "row_count"]
        missing = [c for c in dict.fromkeys(wanted) if c not in file.names]
        if missing:
            raise ValueError(f"{file.path} has no column {missing}.")
        at = {c: file.names.index(c) for c in wanted}
        for c in declared.color_columns:
            if file.types[c] != pa.uint8():
                raise ValueError(
                    f"{file.path}: column '{c}' is {file.types[c]}; a stored colour "
                    f"is uint8."
                )
        d, n = len(base), file.meta.num_row_groups
        n_key = 1 + len(declared.sliced)
        keys = np.zeros((n, n_key + d), np.int64)
        counts = np.empty(n, np.int64)
        max_var = np.empty((n, d))
        lows, highs = np.empty((n, d)), np.empty((n, d))
        # A level without a channel column is all channel 0.
        offset = 0 if declared.channel is not None else 1
        for g in range(n):
            group = file.meta.row_group(g)
            counts[g] = group.num_rows

            def bounds(column, group=group, g=g):
                statistics = group.column(at[column]).statistics
                if statistics is None or not statistics.has_min_max:
                    raise ValueError(
                        f"{file.path}: row group {g} has no minimum and maximum of "
                        f"'{column}'.  They are the brick table; build_levels writes "
                        f"them."
                    )
                return statistics.min, statistics.max

            for k, column in enumerate(declared.key_columns):
                a, b = bounds(column)
                if a != b:
                    raise ValueError(
                        f"{file.path}: row group {g} holds '{column}' {a} to {b}; a "
                        f"row group must be one brick."
                    )
                keys[g, offset + k] = a
            for k, column in enumerate(declared.position_columns):
                lows[g, k], highs[g, k] = bounds(column)
            for k, column in enumerate(variances):
                max_var[g, k] = bounds(column)[1]
        cells = (np.floor(lows / base).astype(np.int64) - low) >> level
        ends = (np.floor(highs / base).astype(np.int64) - low) >> level
        torn = np.flatnonzero((cells != ends).any(1))
        if len(torn):
            raise ValueError(
                f"{file.path}: {len(torn)} row group(s) span more than one brick, the "
                f"first is {torn[0]}.  build_levels writes a sorted copy."
            )
        keys[:, n_key:] = cells
        if level == 0:
            max_var **= 2
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]]) if n else counts
        table = GaussianSplatBrickTable(keys, starts, counts, max_var)
        extents = np.column_stack(
            [lows.min(0), highs.max(0)] if n else [np.zeros(d), np.zeros(d)]
        )
        return table, extents

    # -- reading ---------------------------------------------------------------

    async def _read_brick(self, level: int, brick: int) -> dict[str, np.ndarray]:
        names = list(self.declaration.draw_columns(level))
        table = await self._files[level].fetch(brick, names)
        return {c: table.column(c).to_numpy() for c in names}

    async def read_rows(
        self, level: int, first_row: int, row_count: int
    ) -> dict[str, np.ndarray]:
        """Every stored column of a run of rows, attributes included."""
        self._check_rows(level, first_row, row_count)
        table = self.bricks(level)
        ends = table.starts + table.counts
        a = int(np.searchsorted(ends, first_row, side="right"))
        b = int(np.searchsorted(ends, first_row + row_count - 1, side="right"))
        file = self._files[level]
        parts = [await file.fetch(g, file.names) for g in range(a, b + 1)]
        rows = pa.concat_tables(parts).slice(
            first_row - int(table.starts[a]), row_count
        )
        return {
            name: rows.column(name).to_numpy(zero_copy_only=False)
            for name in rows.column_names
        }

    def dataset_info(self) -> DatasetInfo:
        """Describe the store: where it is, localizations, channels and levels."""
        info = super().dataset_info()
        rows = [*info.sections[0].rows, ("Path", self.path)]
        return DatasetInfo(sections=[RowSection(None, rows), *info.sections[1:]])
