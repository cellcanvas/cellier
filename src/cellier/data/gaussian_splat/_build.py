"""Build nested levels from a localization table.

Three passes over a source that may be larger than RAM:

1. check every row and count the rows of each occupied base cell;
2. append each row to the bucket of its base cell.  A bucket is a run of
   whole base cells, of at most ``bucket_rows`` rows;
3. per bucket, in order: sort, write level 0, merge level by level.

Every level is written front to back.  A brick that may go on in the next
bucket is held back; a cell never does, since no cell is larger than a base
cell.  With ``out=None`` there is one bucket, held in RAM, and the same code.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cellier.data.gaussian_splat._color import (
    LINEAR_OF_BYTE,
    bytes_of_floats,
    bytes_of_linear,
)
from cellier.data.gaussian_splat._declaration import (
    RESERVED_COLUMNS,
    ChannelColumn,
    ColorColumns,
    DownsampledAxis,
    GaussianSplatDeclaration,
    SlicedAxis,
)
from cellier.data.gaussian_splat._grid import (
    MAX_BRICK_ROWS,
    MAX_BRICKS_PER_AXIS,
    absolute_base_cells,
    cells_in_base,
    morton,
    run_starts,
)
from cellier.data.gaussian_splat._multiscale_memory_store import (
    GaussianSplatLevel,
    MultiscaleGaussianSplatMemoryStore,
)
from cellier.data.gaussian_splat._parquet_store import (
    FOOTER_VERSION,
    METADATA_KEY,
    GaussianSplatParquetStore,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Rows handled at a time while reading the source.
_BATCH_ROWS: int = 2**20

#: Bits of a base cell's Morton number inside a row's key.
_BASE_BITS: int = 36

#: Base cells from 0 a position may be, so that its cell is an exact integer.
_FARTHEST_CELL: float = 2.0**40

#: Names of the files a build writes, in its folder and in its buckets'.
_LEVEL_FILE = re.compile(r"level_\d+\.parquet")
_BUCKET_FILE = re.compile(r"\d+\.arrow")

#: Open files kept free for everything that is not a bucket.
_SPARE_FILES: int = 64


def build_levels(
    source: Any,
    out: str | Path | None,
    *,
    axes: Sequence[SlicedAxis | DownsampledAxis],
    channel: ChannelColumn | None,
    color: ColorColumns | None = None,
    attributes: Sequence[str] = (),
    drop: Sequence[str] = (),
    block_size: int = 128,
    n_levels: int | None = None,
    bucket_rows: int = 4_000_000,
    overwrite: bool = False,
    name: str | None = None,
) -> MultiscaleGaussianSplatMemoryStore | GaussianSplatParquetStore:
    """Build the levels of a localization table.

    Every source column must have exactly one role; see
    `GaussianSplatDeclaration`.  Level 0 is a sorted copy of the source.  Level
    ``k`` has one row per channel, step and occupied cell of
    ``first_cell * 2**(k - 1)``, with the cell's number of localizations, mean
    position and covariance.

    Parameters
    ----------
    source : str, Path, pyarrow.Table, mapping or iterable
        A Parquet file in any order; a table or a mapping of columns; or row
        batches that can be iterated more than once.
    out : str, Path or None
        The folder to write, one Parquet file per level.  ``None`` builds in
        RAM.  It is written as ``<out>.partial`` and renamed when it is
        complete; what an interrupted build left there is replaced.  Neither
        folder is touched when it holds anything a build does not write.
    axes : sequence of SlicedAxis or DownsampledAxis
        The data axes, in data-axis order.
    channel : ChannelColumn or None
        The channel column; ``None`` for one channel.
    color : ColorColumns or None
        The columns of a colour per localization, kept in every level.
        ``None`` (default) for no colours.
    attributes : sequence of str
        Columns kept in level 0, read by picks only.
    drop : sequence of str
        Columns that are not copied.
    block_size : int
        Cells along a side of a brick, a power of two.  Default 128.
    n_levels : int or None
        Levels to build, level 0 included.  ``None`` builds all that the block
        size allows, ``log2(block_size) + 1``.
    bucket_rows : int
        Rows sorted at a time, with about 500 bytes of RAM each.  Default
        4,000,000.  Not used in RAM.
    overwrite : bool
        Replace *out* when it exists.  Default False: refuse.  Only an empty
        folder, or one of level files alone, is replaced.
    name : str, optional
        The store's name.

    Returns
    -------
    MultiscaleGaussianSplatMemoryStore or GaussianSplatParquetStore

    Raises
    ------
    ValueError
        When a column has no role, when rows cannot be placed (with their
        counts; nothing is dropped silently), or when a limit is passed.
    """
    declared = GaussianSplatDeclaration(
        axes=tuple(axes),
        channel=channel,
        color=color,
        attributes=tuple(attributes),
        drop=tuple(drop),
        block_size=block_size,
    )
    n_levels = declared.max_levels if n_levels is None else n_levels
    if not 1 <= n_levels <= declared.max_levels:
        raise ValueError(
            f"a block_size of {block_size} allows 1 to {declared.max_levels} levels, "
            f"got n_levels={n_levels}."
        )
    if bucket_rows < 1:
        raise ValueError(f"bucket_rows must be at least 1, got {bucket_rows}.")
    rows = Source(source, declared)
    build = _Build(rows, declared, n_levels)
    extra = {} if name is None else {"name": name}
    if out is None:
        sinks = [_MemorySink() for _ in range(n_levels)]
        build.count()
        build.partition(2**62, None)
        build.merge(sinks)
        return MultiscaleGaussianSplatMemoryStore(
            declaration=declared,
            levels=[GaussianSplatLevel(columns=s.columns()) for s in sinks],
            **extra,
        )
    out = Path(out)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists.  Pass overwrite=True to replace it.")
    work = out.with_name(out.name + ".partial")
    # Before the work, so that a refusal comes at once.
    _check_replaceable(out)
    _check_replaceable(work, partial=True)
    build.count()
    build.check_buckets(bucket_rows)
    if work.exists():
        _check_replaceable(work, partial=True)
        shutil.rmtree(work)
    work.mkdir(parents=True)
    build.partition(bucket_rows, work / "buckets")
    sinks = [
        _ParquetSink(work / f"level_{k}.parquet", k, declared) for k in range(n_levels)
    ]
    try:
        build.merge(sinks)
        for k, sink in enumerate(sinks):
            sink.close(build.entry(k))
    except BaseException:
        for sink in sinks:
            sink.abort()
        raise
    shutil.rmtree(work / "buckets", ignore_errors=True)
    if out.exists():
        # Again: a build takes long enough for a file to be put there.
        _check_replaceable(out)
        shutil.rmtree(out)
    os.replace(work, out)
    return GaussianSplatParquetStore(path=str(out), **extra)


def _check_replaceable(folder: Path, *, partial: bool = False) -> None:
    """Refuse to replace what a build did not write.

    Parameters
    ----------
    folder : Path
        What is about to be removed; it need not exist.
    partial : bool
        Whether it is a build's working folder, which has buckets too.
    """
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise FileExistsError(f"{folder} is not a folder; it is not replaced.")
    if not folder.exists():
        return
    others = []
    for path in folder.iterdir():
        plain = path.is_file() and not path.is_symlink()
        if plain and (_LEVEL_FILE.fullmatch(path.name) or path.name == ".DS_Store"):
            continue
        if partial and path.name == "buckets" and path.is_dir():
            others += [
                f"buckets/{p.name}"
                for p in path.iterdir()
                if not (p.is_file() and _BUCKET_FILE.fullmatch(p.name))
            ]
            continue
        others.append(path.name)
    if others:
        others.sort()
        more = f" and {len(others) - 3} more" if len(others) > 3 else ""
        raise FileExistsError(
            f"{folder} holds files that build_levels does not write "
            f"({', '.join(others[:3])}{more}), so it is not replaced.  Move them, or "
            "write to another folder."
        )


# ---------------------------------------------------------------------------
# The source
# ---------------------------------------------------------------------------


class Source:
    """A localization table, read in batches as often as needed."""

    def __init__(self, source: Any, declared: GaussianSplatDeclaration) -> None:
        self._declared = declared
        self._source = source
        if isinstance(source, (str, Path)):
            schema = pq.read_schema(source)
        elif isinstance(source, pa.Table):
            schema = source.schema
        elif isinstance(source, Mapping):
            self._source = pa.table({k: np.asarray(v) for k, v in source.items()})
            schema = self._source.schema
        elif isinstance(source, Iterable):
            if isinstance(source, Iterator):
                raise TypeError(
                    "source is an iterator, which can be read once; the builder reads "
                    "it twice.  Pass a list of batches, or an object whose __iter__ "
                    "starts again."
                )
            first = next(iter(source), None)
            if first is None:
                raise ValueError("source has no batches.")
            schema = first.schema
        else:
            raise TypeError(
                f"source must be a Parquet path, a pyarrow Table, a mapping of columns "
                f"or an iterable of batches, got {type(source).__name__}."
            )
        declared.check_columns(list(schema.names))
        self._check_types(schema)
        self.columns = list(declared.source_columns)
        #: The stored type of each position column.
        self.position_types = [
            np.dtype(np.float64)
            if schema.field(a.column).type not in (pa.float32(), pa.float16())
            else np.dtype(np.float32)
            for a in declared.downsampled
        ]

    def _check_types(self, schema: pa.Schema) -> None:
        declared = self._declared

        def check(column: str, role: str, test, what: str) -> None:
            kind = schema.field(column).type
            if not any(t(kind) for t in test):
                raise ValueError(f"column '{column}' is {kind}; {role} must be {what}.")

        number = (pa.types.is_floating, pa.types.is_integer)
        for a in declared.axes:
            check(a.column, f"the position on '{a.axis.name}'", number, "a number")
        for a in declared.downsampled:
            if isinstance(a.sigma, str):
                check(a.sigma, f"the sigma of '{a.axis.name}'", number, "a number")
        if declared.channel is not None:
            check(
                declared.channel.column,
                "the channel",
                (pa.types.is_integer,),
                "an integer",
            )
        if declared.color is not None:
            for name, column in declared.color.columns.items():
                check(
                    column,
                    f"the {name} of the colour",
                    (pa.types.is_uint8, pa.types.is_floating),
                    "uint8, or floating point from 0 to 1",
                )

    def batches(self) -> Iterator[pa.Table]:
        """The rows, as tables of at most about a million."""
        if isinstance(self._source, (str, Path)):
            with pq.ParquetFile(self._source) as f:
                for batch in f.iter_batches(
                    batch_size=_BATCH_ROWS, columns=self.columns
                ):
                    yield pa.Table.from_batches([batch])
            return
        tables = [self._source] if isinstance(self._source, pa.Table) else self._source
        for table in tables:
            if isinstance(table, pa.RecordBatch):
                table = pa.Table.from_batches([table])
            missing = [c for c in self.columns if c not in table.column_names]
            if missing:
                raise ValueError(f"a batch of the source has no column {missing}.")
            table = table.select(self.columns)
            for a in range(0, table.num_rows, _BATCH_ROWS):
                yield table.slice(a, _BATCH_ROWS)

    def positions(self, table: pa.Table) -> list[np.ndarray]:
        """The position columns in their stored types."""
        return [
            _numbers(table.column(a.column)).astype(dtype)
            for a, dtype in zip(
                self._declared.downsampled, self.position_types, strict=True
            )
        ]

    def sigmas(self, table: pa.Table) -> list[np.ndarray]:
        """The sigma columns as they are stored, float32."""
        return [
            _numbers(table.column(a.sigma)).astype(np.float32)
            if isinstance(a.sigma, str)
            else np.full(table.num_rows, a.sigma, np.float32)
            for a in self._declared.downsampled
        ]

    def colors(self, table: pa.Table) -> tuple[np.ndarray, np.ndarray] | None:
        """The colours as they are stored, and which rows have a proper one.

        ``(n, 4)`` ``uint8`` sRGB and ``(n,)`` bool, or ``None`` when no
        colour is declared.
        """
        declared = self._declared.color
        if declared is None:
            return None
        out = np.full((table.num_rows, 4), 255, np.uint8)
        proper = np.ones(table.num_rows, bool)
        for name, source in declared.columns.items():
            column = table.column(source)
            k = RESERVED_COLUMNS.index(name)
            whole = pa.types.is_uint8(column.type)
            if not whole and not pa.types.is_floating(column.type):
                raise ValueError(
                    f"column '{source}' is {column.type} in one batch of the source."
                )
            if whole and column.null_count == 0:
                out[:, k] = _numbers(column)
                continue
            # A null is NaN here, which is in no range.
            value = _numbers(column).astype(np.float64) / (255.0 if whole else 1.0)
            ok = (value >= 0) & (value <= 1)
            proper &= ok
            out[:, k] = bytes_of_floats(np.where(ok, value, 0))
        return out, proper

    def channel(self, table: pa.Table) -> np.ndarray:
        """The channel of each row; -1 where there is none."""
        declared = self._declared.channel
        if declared is None:
            return np.zeros(table.num_rows, np.int64)
        column = table.column(declared.column)
        value = column.cast(pa.int64()).fill_null(-1).to_numpy()
        return np.where((value >= 0) & (value < len(declared.names)), value, -1)

    def steps(self, table: pa.Table) -> list[np.ndarray]:
        """The step index of each row on each sliced axis; -1 where it fits none."""
        steps = []
        for a in self._declared.sliced:
            value = _numbers(table.column(a.column)).astype(np.float64)
            if a.values is not None:
                known = np.asarray(a.values, np.float64)
                at = np.clip(np.searchsorted(known, value), 0, len(known) - 1)
                step = np.where(known[at] == value, at, -1)
            else:
                edges = np.asarray(a.edges, np.float64)
                at = np.searchsorted(edges, value, side="right") - 1
                step = np.where((value >= edges[0]) & (value < edges[-1]), at, -1)
            steps.append(step.astype(np.int64))
        return steps


def _numbers(column: pa.ChunkedArray) -> np.ndarray:
    """A numeric column; a null is not a number."""
    return column.to_numpy(zero_copy_only=False)


# ---------------------------------------------------------------------------
# Where the levels go
# ---------------------------------------------------------------------------


class _MemorySink:
    """Keeps a level's rows in RAM."""

    def __init__(self) -> None:
        self._parts: list[pa.Table] = []

    def append(self, table: pa.Table, bricks: list[np.ndarray]) -> None:
        self._parts.append(table)

    def columns(self) -> dict[str, np.ndarray]:
        table = pa.concat_tables(self._parts)
        return {
            c: table.column(c).to_numpy(zero_copy_only=False)
            for c in table.column_names
        }


class _ParquetSink:
    """Writes a level's file, a row group per brick, as bricks complete."""

    def __init__(
        self, path: Path, level: int, declared: GaussianSplatDeclaration
    ) -> None:
        self._path, self._level, self._declared = path, level, declared
        self._writer: pq.ParquetWriter | None = None
        self._tail: list[pa.Table] = []
        self._tail_key: tuple | None = None

    def append(self, table: pa.Table, bricks: list[np.ndarray]) -> None:
        starts = run_starts(*bricks)
        ends = np.append(starts[1:], table.num_rows)
        for a, b in zip(starts.tolist(), ends.tolist(), strict=True):
            key = tuple(int(k[a]) for k in bricks)
            if key != self._tail_key:
                self._flush()
                self._tail_key = key
            self._tail.append(table.slice(a, b - a))

    def _flush(self) -> None:
        if not self._tail:
            return
        table = pa.concat_tables(self._tail).combine_chunks()
        self._tail = []
        if table.num_rows > MAX_BRICK_ROWS:
            raise ValueError(
                f"level {self._level} has a brick of {table.num_rows:,} rows; at most "
                f"{MAX_BRICK_ROWS:,}.  Use a smaller first_cell or block_size."
            )
        if self._writer is None:
            self._writer = self._open(table.schema)
        self._writer.write_table(table, row_group_size=2**30)

    def _open(self, schema: pa.Schema) -> pq.ParquetWriter:
        declared = self._declared
        variances = (
            declared.sigma_columns if self._level == 0 else declared.variance_columns
        )
        split = [f.name for f in schema if f.type in (pa.float32(), pa.float64())]
        return pq.ParquetWriter(
            self._path,
            schema,
            compression="zstd",
            use_dictionary=[*declared.key_columns, *declared.color_columns],
            use_byte_stream_split=split,
            write_statistics=[
                *declared.position_columns,
                *declared.key_columns,
                *variances,
            ],
        )

    def close(self, entry: dict) -> None:
        self._flush()
        self._writer.add_key_value_metadata({METADATA_KEY.decode(): json.dumps(entry)})
        self._writer.close()

    def abort(self) -> None:
        if self._writer is not None and self._writer.is_open:
            self._writer.close()


# ---------------------------------------------------------------------------
# The passes
# ---------------------------------------------------------------------------


class _Build:
    def __init__(
        self, source: Source, declared: GaussianSplatDeclaration, n_levels: int
    ) -> None:
        self.source, self.declared, self.n_levels = source, declared, n_levels
        self.nominal = np.array([a.first_cell / 2 for a in declared.downsampled])
        self.base = self.nominal * declared.block_size
        self.n_axes = len(self.nominal)

    def _group(self, channel: np.ndarray, steps: list[np.ndarray]) -> np.ndarray:
        """One number for the channel and the steps, in sorted order."""
        group = channel
        for step, n in zip(steps, self.declared.step_shape, strict=True):
            group = group * n + step
        return group

    # -- pass 1 ----------------------------------------------------------

    def count(self) -> None:
        """Check every row and count the rows of each (group, base cell)."""
        declared = self.declared
        bad = dict.fromkeys(("position", "sigma", "channel", "step", "color"), 0)
        boxes: dict[tuple, int] = {}
        self.n = 0
        for table in self.source.batches():
            if table.num_rows == 0:
                continue
            self.n += table.num_rows
            pos = np.column_stack(
                [p.astype(np.float64) for p in self.source.positions(table)]
            )
            channel, steps = self.source.channel(table), self.source.steps(table)
            ok_pos = np.isfinite(pos).all(1)
            ok_sigma = np.ones(len(pos), bool)
            for sigma in self.source.sigmas(table):
                ok_sigma &= np.isfinite(sigma) & (sigma > 0)
            ok_step = np.ones(len(pos), bool)
            for step in steps:
                ok_step &= step >= 0
            colors = self.source.colors(table)
            ok_color = np.ones(len(pos), bool) if colors is None else colors[1]
            ok = ok_pos & ok_sigma & ok_step & ok_color & (channel >= 0)
            if not ok.all():
                bad["position"] += int((~ok_pos).sum())
                bad["sigma"] += int((~ok_sigma).sum())
                bad["channel"] += int((channel < 0).sum())
                bad["step"] += int((~ok_step).sum())
                bad["color"] += int((~ok_color).sum())
                continue
            if any(bad.values()):
                continue
            far = float((np.abs(pos) / self.base).max())
            if far > _FARTHEST_CELL:
                raise ValueError(
                    f"a position is {far:.3g} bricks from 0.  A placeholder for a "
                    f"missing value, perhaps; remove such rows first."
                )
            cells = absolute_base_cells(pos, self.base)
            self._add_counts(boxes, self._group(channel, steps), cells)
        if any(bad.values()):
            what = {
                "position": "a position that is not finite",
                "sigma": "a sigma that is not finite or not above 0",
                "channel": f"a channel outside 0 to {declared.n_channels - 1}",
                "step": "a value on a sliced axis that fits no step",
                "color": "a colour that is missing or outside 0 to 1",
            }
            raise ValueError(
                "; ".join(f"{n:,} row(s) with {what[k]}" for k, n in bad.items() if n)
                + f", of {self.n:,}.  Nothing is dropped silently: remove or correct "
                "them first."
            )
        if not self.n:
            raise ValueError("the source has no rows.")
        keys = np.array(list(boxes), np.int64)
        counts = np.fromiter(boxes.values(), np.int64, len(boxes))
        self.low = keys[:, 1:].min(0)
        keys[:, 1:] -= self.low
        self.shape = keys[:, 1:].max(0) + 1
        self._check_limits(counts)
        packed = self._pack(keys)
        order = np.argsort(packed)
        #: The occupied (group, base cell)s in stored order, and their rows.
        self.boxes, self.counts = packed[order], counts[order]
        self.raw_keys = keys[order]

    def _check_limits(self, counts: np.ndarray) -> None:
        if self.shape.max() > MAX_BRICKS_PER_AXIS:
            raise ValueError(
                f"the data span {tuple(self.shape.tolist())} bricks; at most "
                f"{MAX_BRICKS_PER_AXIS} along an axis.  Use a larger first_cell or "
                f"block_size."
            )
        if counts.max() > MAX_BRICK_ROWS:
            raise ValueError(
                f"a brick of level 0 has {int(counts.max()):,} rows; at most "
                f"{MAX_BRICK_ROWS:,}.  Use a smaller first_cell or block_size."
            )

    @staticmethod
    def _pack(keys: np.ndarray) -> np.ndarray:
        """One sortable number for each (group, base cell)."""
        return (keys[:, 0] << _BASE_BITS) | morton(keys[:, 1:])

    @staticmethod
    def _add_counts(boxes: dict, group: np.ndarray, cells: np.ndarray) -> None:
        columns = np.column_stack([group, cells])
        low = columns.min(0)
        dims = columns.max(0) - low + 1
        if float(np.prod(dims.astype(float))) < 2**62:
            flat = np.ravel_multi_index((columns - low).T, dims)
            found, count = np.unique(flat, return_counts=True)
            unique = np.stack(np.unravel_index(found, dims), 1) + low
        else:
            unique, count = np.unique(columns, axis=0, return_counts=True)
        for key, c in zip(map(tuple, unique.tolist()), count.tolist(), strict=True):
            boxes[key] = boxes.get(key, 0) + c

    def _buckets(self, bucket_rows: int) -> tuple[np.ndarray, list[int]]:
        """The bucket of each box, and the buckets' rows."""
        bucket = np.zeros(len(self.counts), np.int64)
        sizes: list[int] = []
        size = 0
        for k, c in enumerate(self.counts.tolist()):
            if size and size + c > bucket_rows:
                sizes.append(size)
                size = 0
            bucket[k] = len(sizes)
            size += c
        sizes.append(size)
        return bucket, sizes

    def check_buckets(self, bucket_rows: int) -> None:
        """Refuse more buckets than files may be open."""
        n = len(self._buckets(bucket_rows)[1])
        limit = _open_file_limit() - _SPARE_FILES
        if n > limit:
            need = bucket_rows * 2
            while len(self._buckets(need)[1]) > limit:
                need *= 2
            raise ValueError(
                f"bucket_rows={bucket_rows:,} makes {n} temporary files; at most "
                f"{limit} may be open at once.  Use bucket_rows={need:,}."
            )

    # -- pass 2 ----------------------------------------------------------

    def _box_keys(self, table: pa.Table) -> np.ndarray:
        pos = np.column_stack(
            [p.astype(np.float64) for p in self.source.positions(table)]
        )
        cells = absolute_base_cells(pos, self.base) - self.low
        group = self._group(self.source.channel(table), self.source.steps(table))
        outside = ((cells < 0) | (cells >= self.shape)).any(1) | (group < 0)
        if outside.any():
            raise ValueError("the source changed between two reads of it.")
        return (group << _BASE_BITS) | morton(cells)

    def _box_index(self, keys: np.ndarray) -> np.ndarray:
        at = np.searchsorted(self.boxes, keys)
        at = np.minimum(at, len(self.boxes) - 1)
        if not np.array_equal(self.boxes[at], keys):
            raise ValueError("the source changed between two reads of it.")
        return at

    def partition(self, bucket_rows: int, folder: Path | None) -> None:
        """Put each row into its bucket: files, or RAM when there is one."""
        bucket, self.sizes = self._buckets(bucket_rows)
        n = len(self.sizes)
        self._held: list[pa.Table] = []
        self._paths: list[Path] = []
        if n == 1:
            self._held = [t for t in self.source.batches() if t.num_rows]
            return
        folder.mkdir()
        self._paths = [folder / f"{k}.arrow" for k in range(n)]
        files: list[Any] = [None] * n
        try:
            for table in self.source.batches():
                if table.num_rows == 0:
                    continue
                which = bucket[self._box_index(self._box_keys(table))]
                order = np.argsort(which, kind="stable")
                which = which[order]
                table = table.take(pa.array(order)).combine_chunks()
                starts = run_starts(which)
                ends = np.append(starts[1:], len(which))
                for a, b in zip(starts.tolist(), ends.tolist(), strict=True):
                    k = int(which[a])
                    if files[k] is None:
                        files[k] = pa.ipc.new_file(str(self._paths[k]), table.schema)
                    files[k].write_table(table.slice(a, b - a))
        finally:
            for f in files:
                if f is not None:
                    f.close()

    def _read_bucket(self, k: int) -> pa.Table:
        if not self._paths:
            held, self._held = self._held, []
            return pa.concat_tables(held).combine_chunks()
        path = self._paths[k]
        if not path.exists():
            raise ValueError("the source changed between two reads of it.")
        # Read, not mapped: a mapped file cannot be removed on Windows.
        with pa.OSFile(str(path), "rb") as source:
            table = pa.ipc.open_file(source).read_all().combine_chunks()
        path.unlink()
        return table

    # -- pass 3 ----------------------------------------------------------

    def merge(self, sinks: list) -> None:
        """Sort each bucket, write level 0 and merge the levels above."""
        done = 0
        for k, size in enumerate(self.sizes):
            table = self._read_bucket(k)
            if table.num_rows != size:
                raise ValueError("the source changed between two reads of it.")
            table, rows = self._sorted(table, done)
            done += size
            sinks[0].append(self._level_0(table, rows), self._bricks(rows, 0))
            del table
            for level in range(1, self.n_levels):
                rows = self._merged(rows, level)
                sinks[level].append(self._level_k(rows), self._bricks(rows, level))

    def _sorted(self, table: pa.Table, done: int) -> tuple[pa.Table, dict]:
        pos = np.column_stack(
            [p.astype(np.float64) for p in self.source.positions(table)]
        )
        absolute = absolute_base_cells(pos, self.base)
        inside = cells_in_base(pos, absolute, self.nominal, self.declared.block_size)
        box = self._box_index(self._box_keys(table))
        # A base cell holds at most 256 cells an axis: 24 bits of Morton.
        order = np.argsort((box << 24) | morton(inside), kind="stable")
        table = table.take(pa.array(order)).combine_chunks()
        base = (absolute - self.low)[order]
        corner = absolute[order] * self.base
        n = len(order)
        cov = np.zeros((n, len(self.declared.pairs)))
        sigmas = self.source.sigmas(table)
        for k, (i, j) in enumerate(self.declared.pairs):
            if i == j:
                cov[:, k] = sigmas[i].astype(np.float64) ** 2
        rows = {
            "rel": pos[order] - corner,
            "base": base,
            "box": box[order],
            "cell": morton(inside[order]),
            "inside": inside[order],
            "weight": np.ones(n),
            "cov": cov,
            "first_row": np.arange(done, done + n),
            "row_count": np.ones(n, np.int64),
        }
        if (colors := self.source.colors(table)) is not None:
            alpha = colors[0][:, 3:] / 255.0
            rows["light"] = np.hstack([LINEAR_OF_BYTE[colors[0][:, :3]] * alpha, alpha])
        return table, rows

    def _merged(self, rows: dict, level: int) -> dict:
        """Level ``level`` from the level below it, with float64 moments."""
        cell = rows["cell"] >> self.n_axes
        starts = run_starts(rows["box"], cell)
        inside = rows["inside"][starts] >> 1
        w = rows["weight"]
        total = np.add.reduceat(w, starts)
        counts = np.diff(np.append(starts, len(w)))
        # Moments about the cell's corner, which is near every row of it.
        size = self.nominal * 2.0**level
        corner = np.repeat(inside * size, counts, axis=0)
        rel = rows["rel"] - corner
        mean = np.add.reduceat(rel * w[:, None], starts) / total[:, None]
        cov = np.empty((len(starts), len(self.declared.pairs)))
        for k, (i, j) in enumerate(self.declared.pairs):
            moment = w * (rel[:, i] * rel[:, j] + rows["cov"][:, k])
            cov[:, k] = np.add.reduceat(moment, starts) / total
            cov[:, k] -= mean[:, i] * mean[:, j]
        merged = {
            "rel": inside * size + np.clip(mean, 0, size),
            "base": rows["base"][starts],
            "box": rows["box"][starts],
            "cell": cell[starts],
            "inside": inside,
            "weight": total,
            "cov": cov,
            "first_row": rows["first_row"][starts],
            "row_count": np.add.reduceat(rows["row_count"], starts),
            "level": level,
        }
        if "light" in rows:
            # Linear colour times alpha, and alpha: means of these are the
            # mean colour weighted by alpha, and the mean alpha.
            light = np.add.reduceat(rows["light"] * w[:, None], starts)
            merged["light"] = light / total[:, None]
        return merged

    def _bricks(self, rows: dict, level: int) -> list[np.ndarray]:
        group = self.boxes[rows["box"]] >> _BASE_BITS
        return [group, *(rows["base"] >> level).T]

    # -- the stored columns ------------------------------------------------

    def _key_columns(self, rows: dict) -> dict[str, np.ndarray]:
        group = self.boxes[rows["box"]] >> _BASE_BITS
        columns: dict[str, np.ndarray] = {}
        for a, n in reversed(
            list(zip(self.declared.sliced, self.declared.step_shape, strict=True))
        ):
            columns[a.axis.name] = (group % n).astype(np.int32)
            group = group // n
        if self.declared.channel is not None:
            columns["channel"] = group.astype(np.int32)
        return {c: columns[c] for c in self.declared.key_columns}

    def _level_0(self, table: pa.Table, rows: dict) -> pa.Table:
        declared = self.declared
        columns: dict[str, Any] = dict(
            zip(declared.position_columns, self.source.positions(table), strict=True)
        )
        columns |= zip(declared.sigma_columns, self.source.sigmas(table), strict=True)
        if (colors := self.source.colors(table)) is not None:
            columns |= zip(declared.color_columns, colors[0].T, strict=True)
        columns |= self._key_columns(rows)
        for name in declared.attributes:
            columns[name] = table.column(name)
        return pa.table(columns)

    def _level_k(self, rows: dict) -> pa.Table:
        declared = self.declared
        positions = self._stored_means(rows)
        columns: dict[str, Any] = dict(
            zip(declared.position_columns, positions, strict=True)
        )
        columns["weight"] = rows["weight"].astype(np.float32)
        for k, name in enumerate(declared.covariance_columns):
            columns[name] = rows["cov"][:, k].astype(np.float32)
        if "light" in rows:
            alpha = rows["light"][:, 3:]
            # All of it transparent: black.
            color = bytes_of_linear(rows["light"][:, :3] / np.where(alpha, alpha, 1))
            color = np.hstack([color, bytes_of_floats(alpha)])
            columns |= zip(declared.color_columns, color.T, strict=True)
        columns |= self._key_columns(rows)
        columns["first_row"] = rows["first_row"]
        columns["row_count"] = rows["row_count"].astype(np.int32)
        return pa.table(columns)

    def _stored_means(self, rows: dict) -> list[np.ndarray]:
        """The means in the stored types, still inside their cells.

        Adding the corner and rounding can carry a mean over the edge of its
        cell, and then its row group would span two bricks.
        """
        corner = (rows["base"] + self.low) * self.base
        size = self.nominal * 2.0 ** rows["level"]
        centre = corner + (rows["inside"] + 0.5) * size
        out = []
        for a, dtype in enumerate(self.source.position_types):
            value = (corner[:, a] + rows["rel"][:, a]).astype(dtype)
            middle = centre[:, a].astype(dtype)
            own = self._cell_of(centre[:, a], a) >> rows["level"]
            for _ in range(8):
                wrong = (self._cell_of(value, a) >> rows["level"]) != own
                if not wrong.any():
                    break
                value[wrong] = np.nextafter(value[wrong], middle[wrong])
            else:
                value[wrong] = middle[wrong]
            out.append(value)
        return out

    def _cell_of(self, value: np.ndarray, a: int) -> np.ndarray:
        """Nominal cells from 0 along axis *a*, as the pages and footers see them."""
        base = self.base[a : a + 1]
        column = np.asarray(value, np.float64)[:, None]
        absolute = absolute_base_cells(column, base)
        inside = cells_in_base(
            column, absolute, self.nominal[a : a + 1], self.declared.block_size
        )
        return (absolute * self.declared.block_size + inside)[:, 0]

    def entry(self, level: int) -> dict:
        """The footer entry of *level*."""
        return {
            "version": FOOTER_VERSION,
            "level": level,
            "n_levels": self.n_levels,
            "origin": (self.low * self.base).tolist(),
            "declaration": self.declared.model_dump(mode="json", by_alias=True),
        }


def _open_file_limit() -> int:
    """How many files this process may have open."""
    try:
        import resource
    except ImportError:  # Windows
        return 2048
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    return 2**20 if soft == resource.RLIM_INFINITY else int(soft)
