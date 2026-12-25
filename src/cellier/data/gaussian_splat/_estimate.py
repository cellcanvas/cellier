"""What different cells and bricks would cost, before building."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from cellier.data.gaussian_splat._build import Source, _Build
from cellier.data.gaussian_splat._declaration import (
    ChannelColumn,
    ColorColumns,
    DownsampledAxis,
    GaussianSplatDeclaration,
    SlicedAxis,
)
from cellier.data.gaussian_splat._grid import (
    MAX_BRICK_ROWS,
    MAX_BRICKS_PER_AXIS,
    PAGE_ROWS,
    absolute_base_cells,
    cells_in_base,
    morton,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Bytes of a footer per row group, measured with three axes and statistics.
FOOTER_BYTES: int = 750


class LevelsEstimate(NamedTuple):
    """One candidate of `estimate_levels`.

    Attributes
    ----------
    first_cell : tuple of float
        The candidate's cell per downsampled axis.
    block_size : int
        The candidate's block size.
    refused : str
        Why `build_levels` would refuse it; empty when it would not.
    n_levels : int
        Levels.
    bricks : int
        Row groups of level 0.
    largest_brick : int
        Rows of its largest brick.
    memory_factor : float
        GPU memory of level 0's whole pages over what its rows need.
    extra_rows : float
        Rows of the levels above 0, as a fraction of level 0's.
    footer_bytes : int
        Size of every footer together, about.
    unit_per_px : float
        The zoom at which the densest window of level 0 passes ``max_rows``,
        in data units per pixel; ``inf`` when all of it fits.
    cell_px : float
        The first cell in pixels at that zoom; at most 4 px looks the same as
        the localizations.  0 when all of level 0 fits.
    """

    first_cell: tuple[float, ...]
    block_size: int
    refused: str
    n_levels: int
    bricks: int
    largest_brick: int
    memory_factor: float
    extra_rows: float
    footer_bytes: int
    unit_per_px: float
    cell_px: float


def estimate_levels(
    source: Any,
    *,
    axes: Sequence[SlicedAxis | DownsampledAxis],
    channel: ChannelColumn | None,
    color: ColorColumns | None = None,
    attributes: Sequence[str] = (),
    drop: Sequence[str] = (),
    first_cell_factors: Sequence[float] = (0.5, 1.0, 2.0),
    block_sizes: Sequence[int] = (64, 128, 256),
    max_rows: int = 3_000_000,
    window_px: tuple[int, int] = (2560, 1600),
    sample_rows: int = 20_000_000,
    show: bool = True,
) -> list[LevelsEstimate]:
    """Print what different cells and bricks would cost.  It chooses nothing.

    Reads the source once or twice per candidate and writes nothing.

    Parameters
    ----------
    source, axes, channel, color, attributes, drop
        As `build_levels`.
    first_cell_factors : sequence of float
        Multiples of the axes' ``first_cell`` to try.
    block_sizes : sequence of int
        Block sizes to try.
    max_rows : int
        The row budget of the visual that will draw the levels.
    window_px : tuple of int
        Width and height of the view for ``unit_per_px``, looking along the
        first of three downsampled axes.
    sample_rows : int
        Rows ``extra_rows`` is counted on: whole base cells, spread over the
        data.  A smaller source is counted whole.
    show : bool
        Print the table.  Default True.

    Returns
    -------
    list of LevelsEstimate
        One per candidate.
    """
    results = []
    zoom: float | None = None
    for factor in first_cell_factors:
        scaled = tuple(
            a.model_copy(update={"first_cell": a.first_cell * factor})
            if isinstance(a, DownsampledAxis)
            else a
            for a in axes
        )
        for size in block_sizes:
            declared = GaussianSplatDeclaration(
                axes=scaled,
                channel=channel,
                color=color,
                attributes=tuple(attributes),
                drop=tuple(drop),
                block_size=size,
            )
            rows = Source(source, declared)
            if zoom is None:
                zoom = _zoom_at_budget(rows, declared, max_rows, window_px)
            results.append(_estimate(rows, declared, zoom, sample_rows))
    if show:
        print(_table(results))
    return results


def _estimate(
    source: Source,
    declared: GaussianSplatDeclaration,
    zoom: float,
    sample_rows: int,
) -> LevelsEstimate:
    build = _CountOnly(source, declared, declared.max_levels)
    build.count()
    counts = build.counts
    refused = ""
    if build.shape.max() > MAX_BRICKS_PER_AXIS:
        refused = f"{int(build.shape.max())} bricks along an axis"
    elif counts.max() > MAX_BRICK_ROWS:
        refused = f"a brick of {int(counts.max()):,} rows"
    extra, groups = (
        (float("nan"), len(counts)) if refused else build.levels(sample_rows)
    )
    first = tuple(a.first_cell for a in declared.downsampled)
    pages = np.ceil(counts / PAGE_ROWS).sum() * PAGE_ROWS
    fits = not np.isfinite(zoom)
    return LevelsEstimate(
        first_cell=first,
        block_size=declared.block_size,
        refused=refused,
        n_levels=declared.max_levels,
        bricks=len(counts),
        largest_brick=int(counts.max()),
        memory_factor=float(pages / counts.sum()),
        extra_rows=extra,
        footer_bytes=int(groups * FOOTER_BYTES),
        unit_per_px=zoom,
        cell_px=0.0 if fits else max(first[-2:]) / zoom,
    )


class _CountOnly(_Build):
    """The count pass, without its refusals."""

    def _check_limits(self, counts: np.ndarray) -> None:
        pass

    def _pack(self, keys: np.ndarray) -> np.ndarray:
        # Only an order; a grid past the limits has no packed key.
        return np.arange(len(keys))

    def levels(self, sample_rows: int) -> tuple[float, int]:
        """Extra rows and row groups of all levels, from a sample of base cells."""
        n_axes = self.n_axes
        rng = np.random.default_rng(0)
        order = rng.permutation(len(self.counts))
        n = int(np.searchsorted(np.cumsum(self.counts[order]), sample_rows)) + 1
        chosen = np.sort(order[:n])
        known = {k: i for i, k in enumerate(self.keys_of(chosen))}
        boxes, cells = [], []
        for table in self.source.batches():
            if not table.num_rows:
                continue
            pos = np.column_stack(
                [p.astype(np.float64) for p in self.source.positions(table)]
            )
            absolute = absolute_base_cells(pos, self.base)
            group = self._group(self.source.channel(table), self.source.steps(table))
            columns = np.column_stack([group, absolute - self.low])
            unique, inverse = np.unique(columns, axis=0, return_inverse=True)
            at = np.array([known.get(tuple(u), -1) for u in unique.tolist()])
            box = at[inverse.ravel()]
            keep = box >= 0
            boxes.append(box[keep])
            cells.append(
                morton(
                    cells_in_base(
                        pos[keep],
                        absolute[keep],
                        self.nominal,
                        self.declared.block_size,
                    )
                )
            )
        key = (np.concatenate(boxes) << 24) | np.concatenate(cells)
        total = len(key)
        rows = 0
        for _ in range(1, self.n_levels):
            key = np.unique(key >> n_axes)
            rows += len(key)
        groups = len(self.counts)
        keys = self.raw_keys
        for level in range(1, self.n_levels):
            coarse = np.column_stack([keys[:, 0], keys[:, 1:] >> level])
            groups += len(np.unique(coarse, axis=0))
        return rows / total, groups

    def keys_of(self, at: np.ndarray) -> list[tuple]:
        return [tuple(k) for k in self.raw_keys[at].tolist()]


def _zoom_at_budget(
    source: Source,
    declared: GaussianSplatDeclaration,
    max_rows: int,
    window_px: tuple[int, int],
) -> float:
    """Data units per pixel where the densest window holds *max_rows* rows."""
    low, high, n = None, None, 0
    for table in source.batches():
        if not table.num_rows:
            continue
        p = np.column_stack(
            [c.astype(np.float64) for c in source.positions(table)[-2:]]
        )
        a, b = p.min(0), p.max(0)
        low = a if low is None else np.minimum(low, a)
        high = b if high is None else np.maximum(high, b)
        n += len(p)
    if n <= max_rows:
        return float("inf")
    # A histogram fine enough that a window's edge is a small part of it.
    span = np.maximum(high - low, 1e-12)
    bins = 2048
    hist = np.zeros((bins, bins))
    for table in source.batches():
        if not table.num_rows:
            continue
        p = np.column_stack(
            [c.astype(np.float64) for c in source.positions(table)[-2:]]
        )
        at = np.minimum((p - low) / span * bins, bins - 1).astype(np.int64)
        flat = at[:, 0] * bins + at[:, 1]
        hist += np.bincount(flat, minlength=bins * bins).reshape(bins, bins)
    total = np.zeros((bins + 1, bins + 1))
    total[1:, 1:] = hist.cumsum(0).cumsum(1)

    def densest(zoom: float) -> float:
        size = np.array([window_px[1], window_px[0]]) * zoom / span * bins
        h, w = np.clip(np.round(size), 1, bins).astype(int)
        box = total[h:, w:] - total[:-h, w:] - total[h:, :-w] + total[:-h, :-w]
        return float(box.max())

    a, b = 0.0, float((span / np.array([window_px[1], window_px[0]])).max()) * 2
    for _ in range(40):
        middle = (a + b) / 2
        a, b = (a, middle) if densest(middle) > max_rows else (middle, b)
    return b


def _table(results: list[LevelsEstimate]) -> str:
    head = (
        f"{'first_cell':>18} {'block':>5} {'levels':>6} {'bricks':>9} "
        f"{'largest':>8} {'memory':>6} {'extra rows':>10} {'footer':>8} "
        f"{'units/px':>9} {'cell px':>7}"
    )
    lines = [head]
    for r in results:
        cell = " ".join(f"{c:g}" for c in r.first_cell)
        line = (
            f"{cell:>18} {r.block_size:>5} {r.n_levels:>6} {r.bricks:>9,} "
            f"{r.largest_brick:>8,} {r.memory_factor:>6.2f} {r.extra_rows:>10.1%} "
            f"{r.footer_bytes / 1e6:>6.1f}MB {r.unit_per_px:>9.3g} {r.cell_px:>7.2f}"
        )
        lines.append(line + (f"  refused: {r.refused}" if r.refused else ""))
    return "\n".join(lines)
