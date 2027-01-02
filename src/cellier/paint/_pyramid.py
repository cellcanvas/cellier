"""Bringing the coarser levels of a painted store up to date."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import tensorstore as ts

#: Bricks read at once.  Enough to hide a store's response time; few enough to
#: keep their data small.
_BATCH: int = 64


def rebuild_pyramid(
    transaction: ts.Transaction,
    stores: Sequence[ts.TensorStore],
    level_scales: Sequence[Sequence[float]],
    bricks: Iterable[tuple[int, ...]],
    block_size: int,
) -> dict[int, int]:
    """Recompute the coarser bricks over changed level-0 bricks.

    Each level takes every n-th voxel of the finer one along each axis, where
    n is the ratio of their scales; nothing is averaged, so labels stay
    labels.

    Parameters
    ----------
    transaction : ts.Transaction
        The open transaction with the level-0 changes.  Everything is read
        and written through it, so all levels are saved together.
    stores : Sequence[ts.TensorStore]
        One handle per level, finest first.
    level_scales : Sequence[Sequence[float]]
        Per level, the size of a voxel in level-0 voxels along each axis.
    bricks : Iterable[tuple[int, ...]]
        Grid positions of the changed level-0 bricks.
    block_size : int
        Side of a brick in voxels, the same at every level.

    Returns
    -------
    dict[int, int]
        Level to the number of bricks written, for each coarser level.
    """
    stats: dict[int, int] = {}
    changed = set(bricks)
    for level in range(1, len(stores)):
        ratio = np.divide(level_scales[level], level_scales[level - 1])
        stride = np.maximum(1, np.round(ratio)).astype(np.int64)
        changed = {tuple((np.asarray(b) // stride).tolist()) for b in changed}
        fine = stores[level - 1].with_transaction(transaction)
        coarse = stores[level].with_transaction(transaction)
        # What the brick covers in this level, where the finer level has data.
        end = np.minimum(coarse.shape, -(-np.asarray(fine.shape) // stride))
        regions = [
            (start, stop)
            for start in (np.asarray(b) * block_size for b in sorted(changed))
            if (start < (stop := np.minimum(start + block_size, end))).all()
        ]
        for first in range(0, len(regions), _BATCH):
            batch = regions[first : first + _BATCH]
            reads = [
                fine[_slices(start * stride, (stop - 1) * stride + 1)].read()
                for start, stop in batch
            ]
            every = _slices(None, None, stride)
            writes = [
                coarse[_slices(start, stop)].write(np.asarray(read.result())[every])
                for (start, stop), read in zip(batch, reads, strict=True)
            ]
            for write in writes:
                write.result()
        stats[level] = len(regions)
    return stats


def _slices(start, stop, step=None) -> tuple[slice, ...]:
    """One slice per axis, from arrays of bounds."""
    ndim = len(start if start is not None else step)
    bounds = [
        [None] * ndim if bound is None else np.asarray(bound).tolist()
        for bound in (start, stop, step)
    ]
    return tuple(slice(*axis) for axis in zip(*bounds, strict=True))
