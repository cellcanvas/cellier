"""The voxels a brush step covers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cellier.paint._brush import brush_voxels


@pytest.mark.parametrize("radius", [0.0, 1.0, math.sqrt(3), 2.5])
def test_a_brush_that_stays_covers_a_ball(radius):
    at = np.array([5, 6, 7])
    voxels = brush_voxels(at, at, radius, (12, 12, 12))
    every = np.argwhere(np.ones((12, 12, 12)))
    inside = every[np.linalg.norm(every - at, axis=1) <= radius]
    np.testing.assert_array_equal(voxels, inside)


def test_a_line_covers_the_voxels_near_it_once_each():
    """Long enough to be worked out in several pieces."""
    start, end = np.array([10, 5]), np.array([60, 115])
    voxels = brush_voxels(start, end, 3.0, (70, 120))

    every = np.argwhere(np.ones((70, 120)))
    along = (end - start) / np.linalg.norm(end - start)
    reach = np.clip((every - start) @ along, 0, np.linalg.norm(end - start))
    distance = np.linalg.norm(every - start - reach[:, None] * along, axis=1)
    np.testing.assert_array_equal(voxels, every[distance <= 3.0])


def test_only_voxels_of_the_array_are_covered():
    shape = (10, 10)
    voxels = brush_voxels(np.array([-5, 5]), np.array([15, 5]), 1.0, shape)
    assert sorted(set(voxels[:, 0])) == list(range(10))
    outside = np.array([-5, -5])
    assert brush_voxels(outside, outside, 1.0, shape).shape == (0, 2)
    assert brush_voxels(outside, np.array([-5, 20]), 1.0, shape).shape == (0, 2)
