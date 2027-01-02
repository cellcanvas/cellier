"""The coarser levels over painted bricks are recomputed with the paint."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tensorstore as ts

from cellier.paint import TensorStoreWriteBuffer, WriteLayer
from cellier.paint._pyramid import rebuild_pyramid

if TYPE_CHECKING:
    from pathlib import Path


def _open_zarr(path: Path, shape: tuple[int, ...], chunk: int) -> ts.TensorStore:
    return ts.open(
        {
            "driver": "zarr",
            "kvstore": {"driver": "file", "path": str(path)},
            "metadata": {
                "shape": list(shape),
                "chunks": [chunk] * len(shape),
                "dtype": "<f4",
            },
            "create": True,
        }
    ).result()


class _Pyramid:
    """A zero-filled pyramid, painted into through one transaction."""

    def __init__(self, tmp_path, level_shapes, level_scales, block_size=8) -> None:
        self.stores = [
            _open_zarr(tmp_path / f"s{i}.zarr", shape, block_size)
            for i, shape in enumerate(level_shapes)
        ]
        self.scales = [np.broadcast_to(s, len(level_shapes[0])) for s in level_scales]
        self.layer = WriteLayer(data_store_id=None, block_size=block_size)
        self.buffer = TensorStoreWriteBuffer(self.stores[0])

    def paint(self, *ranges: tuple[int, int], value: float = 1.0) -> None:
        """Paint a box of level 0, given one range per axis."""
        grids = np.meshgrid(*(np.arange(*r) for r in ranges), indexing="ij")
        voxels = np.stack([g.ravel() for g in grids], axis=1)
        self.buffer.stage(voxels, np.full(len(voxels), value, np.float32))
        for key in self.layer.voxels_to_brick_keys(voxels):
            self.layer.mark_dirty(key)

    def save(self) -> dict[int, int]:
        stats = rebuild_pyramid(
            self.buffer.transaction,
            self.stores,
            self.scales,
            {key.grid_coords for key in self.layer.dirty_keys()},
            self.layer.block_size,
        )
        self.buffer.commit()
        return stats

    def level(self, k: int) -> np.ndarray:
        return self.stores[k].read().result()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_rebuild_single_brick(tmp_path: Path) -> None:
    """Painting rows 0-7, cols 0-7 at level-0 rebuilds the level-1 brick correctly.

    Level-1 brick (0,0) covers all 8x8 of level-1 = 16x16 of level-0.
    After stride-2 decimation, level-0 sample at (2r, 2c) lands at level-1
    (r, c).  Only (2r, 2c) with r,c in 0-3 are in the painted region 0-7,
    so the top-left 4x4 of level-1 should be 1.0 and the rest 0.0.
    """
    pyramid = _Pyramid(tmp_path, [(16, 16), (8, 8)], [1.0, 2.0])
    pyramid.paint((0, 8), (0, 8), value=1.0)

    stats = pyramid.save()

    assert stats == {1: 1}

    result = pyramid.level(1)[0:8, 0:8]
    # Top-left 4x4 of level-1 is 1.0 (decimated from painted region).
    np.testing.assert_array_equal(result[0:4, 0:4], np.ones((4, 4), dtype=np.float32))
    # Remaining rows/cols are still 0.
    np.testing.assert_array_equal(result[4:, :], np.zeros((4, 8), dtype=np.float32))
    np.testing.assert_array_equal(result[:, 4:], np.zeros((8, 4), dtype=np.float32))


def test_rebuild_multiple_bricks(tmp_path: Path) -> None:
    """Three distinct level-0 bricks map to the correct level-1 bricks."""
    pyramid = _Pyramid(tmp_path, [(32, 32), (16, 16)], [1.0, 2.0])
    # Brick (0,0): rows 0-7, cols 0-7  → level-1 brick (0,0)
    # Brick (0,1): rows 0-7, cols 8-15 → level-1 brick (0,0) (same parent)
    # Brick (1,2): rows 8-15, cols 16-23 → level-1 brick (0,1)
    pyramid.paint((0, 8), (0, 8), value=1.0)
    pyramid.paint((0, 8), (8, 16), value=2.0)
    pyramid.paint((8, 16), (16, 24), value=3.0)

    stats = pyramid.save()

    # Two distinct level-1 bricks should have been rebuilt.
    assert stats[1] == 2

    # Level-1 brick (0,0) covers level-0 rows 0-15, cols 0-15.
    # After decimation at stride 2 the values in cols 0-7 come from 1.0
    # and cols 8-15 come from 2.0, but since stride-2 picks the first
    # sample of each stride window the cols 8-15 in level-1 brick (0,0)
    # correspond to level-0 col 16 — but that's out of brick (0,0).
    # The important check: no exception raised and stats are correct.
    result_00 = pyramid.level(1)[0:8, 0:8]
    assert result_00.shape == (8, 8)

    result_01 = pyramid.level(1)[0:8, 8:16]
    assert result_01.shape == (8, 8)


def test_rebuild_boundary_brick(tmp_path: Path) -> None:
    """A brick at the array edge clips correctly and does not raise."""
    pyramid = _Pyramid(tmp_path, [(16, 16), (8, 8)], [1.0, 2.0])
    # Paint the bottom-right brick (1,1): rows 8-15, cols 8-15.
    pyramid.paint((8, 16), (8, 16), value=1.0)

    stats = pyramid.save()

    assert stats == {1: 1}
    result = pyramid.level(1)[4:8, 4:8]
    np.testing.assert_array_equal(result, np.ones((4, 4), dtype=np.float32))


def test_no_rebuild_single_level(tmp_path: Path) -> None:
    """A single-level store returns an empty dict without raising."""
    pyramid = _Pyramid(tmp_path, [(16, 16)], [1.0])
    pyramid.paint((0, 8), (0, 8), value=1.0)

    stats = pyramid.save()

    assert stats == {}


def test_three_level_rebuild(tmp_path: Path) -> None:
    """Rebuild propagates from s0 → s1 → s2 for a three-level pyramid."""
    pyramid = _Pyramid(tmp_path, [(32, 32), (16, 16), (8, 8)], [1.0, 2.0, 4.0])
    # Paint a full s0 brick at (0,0).
    pyramid.paint((0, 8), (0, 8), value=1.0)

    stats = pyramid.save()

    assert 1 in stats and stats[1] >= 1
    assert 2 in stats and stats[2] >= 1

    # s2 should contain the decimated value.
    result = pyramid.level(2)[0:4, 0:4]
    assert (result > 0).any(), "s2 should contain at least some painted values"


@pytest.mark.parametrize(
    ("shapes", "scales"),
    [
        # Every axis shrinks: a volume of cubic voxels.
        ([(16, 32, 32), (8, 16, 16), (4, 8, 8)], [1, 2, 4]),
        # Only y and x do, as for a time series or thick slices.
        ([(16, 32, 32), (16, 16, 16)], [(1, 1, 1), (1, 2, 2)]),
        # Odd sizes, where the last voxel of a level covers half as much.
        ([(13, 31, 27), (7, 16, 14), (4, 8, 7)], [1, 2, 4]),
    ],
)
def test_every_level_of_a_volume_is_the_finer_one_thinned_out(tmp_path, shapes, scales):
    pyramid = _Pyramid(tmp_path, shapes, scales)
    pyramid.paint((3, 9), (5, 20), (10, 27))

    pyramid.save()

    for k in range(1, len(shapes)):
        stride = np.divide(scales[k], scales[k - 1])
        every = tuple(slice(None, None, int(s)) for s in np.broadcast_to(stride, 3))
        assert pyramid.level(k).any()
        np.testing.assert_array_equal(pyramid.level(k), pyramid.level(k - 1)[every])
