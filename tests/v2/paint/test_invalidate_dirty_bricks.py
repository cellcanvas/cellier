"""A save loads again what was painted, and no more."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from cellier.paint._multiscale import MultiscalePaintController
from cellier.paint._unsaved import UnsavedPaint


def _paint(*voxels, shape=(48, 64, 64), tile_axes=(1, 2)) -> UnsavedPaint:
    paint = UnsavedPaint(shape, tile_axes, 16, np.int32)
    paint.write(np.array(voxels), np.ones(len(voxels), np.int32))
    return paint


def test_one_box_around_the_paint_in_each_brick() -> None:
    paint = _paint((33, 3, 5), (35, 9, 2), (35, 9, 40))
    # Every data axis, in data-axis order; the slices of a brick are one box.
    assert paint.boxes() == (
        ((33, 36), (3, 10), (2, 6)),
        ((35, 36), (9, 10), (40, 41)),
    )


def test_boxes_whichever_axes_are_displayed() -> None:
    paint = _paint((33, 3, 5), (35, 9, 2), tile_axes=(0, 2))
    assert paint.boxes() == (((33, 36), (3, 10), (2, 6)),)


def test_boxes_hold_every_painted_voxel_and_touch_them_on_each_side() -> None:
    rng = np.random.default_rng(0)
    voxels = np.unique(rng.integers(0, (48, 64, 64), (200, 3)), axis=0)
    boxes = _paint(*voxels).boxes()
    seen = np.zeros(len(voxels), int)
    for box in boxes:
        low, high = np.array(box).T
        inside = ((voxels >= low) & (voxels < high)).all(axis=1)
        seen += inside
        np.testing.assert_array_equal(voxels[inside].min(axis=0), low)
        np.testing.assert_array_equal(voxels[inside].max(axis=0) + 1, high)
        assert (low // 16 == (high - 1) // 16).all()
    assert (seen == 1).all()


def test_nothing_saved_touches_nothing() -> None:
    assert UnsavedPaint((8, 64, 64), (1, 2), 16, np.int32).boxes() == ()
    calls = []
    paint = object.__new__(MultiscalePaintController)
    paint._data_store = SimpleNamespace(id=uuid4())
    paint._controller = SimpleNamespace(_invalidate_painted_regions=calls.append)
    assert paint._invalidate(()) == []
    assert calls == []
