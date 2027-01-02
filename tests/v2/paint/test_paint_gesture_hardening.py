"""Defensive gesture-hardening tests for the paint controller.

These cover the capture-broken edge cases: a stroke whose release never
arrives, and stray moves belonging to a different gesture.  They also cover
pointer positions far apart, and a change of slice during a stroke.  The code under
test lives in ``cellier.paint._abstract`` and ``_history``.
"""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest
from scipy.ndimage import label

from cellier.controller import CellierController
from cellier.data.label._label_memory_store import LabelMemoryStore
from cellier.events._events import (
    CanvasMouseMove2DEvent,
    CanvasMousePress2DEvent,
    CanvasMouseRelease2DEvent,
    CanvasPickInfo,
)
from cellier.scene.dims import spatial_axes, world_coordinate_system
from cellier.visuals._label_memory import InMemoryLabelsAppearance


@pytest.fixture
def paint_setup(qtbot):
    """Build a 2D scene/canvas/labels visual and a SyncPaintController."""
    controller = CellierController()
    cs = world_coordinate_system(spatial_axes("z", "y", "x"), name="world")
    scene = controller.add_scene(
        displayed_axes=("y", "x"),
        coordinate_system=cs,
        name="paint_scene",
        render_modes={"2d"},
    )

    data = np.zeros((8, 32, 32), dtype=np.int32)
    store = LabelMemoryStore(data=data, name="paint_store")
    visual = controller.add_labels(
        data=store,
        scene_id=scene.id,
        appearance=InMemoryLabelsAppearance(),
        name="paint_labels",
    )

    controller.add_canvas(scene_id=scene.id)
    canvas_id = controller.get_canvas_ids(scene.id)[0]

    paint_ctrl = controller.add_paint_controller(
        visual_id=visual.id,
        canvas_id=canvas_id,
        brush_value=1,
        brush_radius_voxels=2.0,
    )
    return controller, paint_ctrl, store, scene.id, canvas_id


def _press(canvas_id, scene_id, coord, gesture_id):
    return CanvasMousePress2DEvent(
        source_id=canvas_id,
        scene_id=scene_id,
        world_coordinate=np.asarray(coord, dtype=np.float64),
        pick_info=CanvasPickInfo(hit_visual_id=None),
        gesture_id=gesture_id,
    )


def _move(canvas_id, scene_id, coord, gesture_id, buttons=(1,)):
    return CanvasMouseMove2DEvent(
        source_id=canvas_id,
        scene_id=scene_id,
        world_coordinate=np.asarray(coord, dtype=np.float64),
        pick_info=CanvasPickInfo(hit_visual_id=None),
        buttons=buttons,
        gesture_id=gesture_id,
    )


def _release(canvas_id, scene_id, coord, gesture_id):
    return CanvasMouseRelease2DEvent(
        source_id=canvas_id,
        scene_id=scene_id,
        world_coordinate=np.asarray(coord, dtype=np.float64),
        pick_info=CanvasPickInfo(hit_visual_id=None),
        gesture_id=gesture_id,
    )


async def test_dangling_stroke_finalised_on_next_press(paint_setup):
    _controller, paint_ctrl, _store, scene_id, canvas_id = paint_setup
    gesture_a = uuid4()
    gesture_b = uuid4()

    # press -> moves, but NO release (capture broken).
    paint_ctrl._on_mouse_press(_press(canvas_id, scene_id, [0, 10, 10], gesture_a))
    paint_ctrl._on_mouse_move(_move(canvas_id, scene_id, [0, 11, 11], gesture_a))

    # A fresh press should finalise the dangling stroke into history and
    # start a new active stroke.
    paint_ctrl._on_mouse_press(_press(canvas_id, scene_id, [0, 20, 20], gesture_b))

    assert paint_ctrl._history.can_undo
    assert len(paint_ctrl._history._undo_stack) == 1
    assert paint_ctrl._active_stroke is not None
    assert paint_ctrl._active_stroke.gesture_id == gesture_b


async def test_move_from_other_gesture_ignored(paint_setup):
    _controller, paint_ctrl, _store, scene_id, canvas_id = paint_setup
    gesture_a = uuid4()
    gesture_b = uuid4()

    paint_ctrl._on_mouse_press(_press(canvas_id, scene_id, [0, 10, 10], gesture_a))
    chunks_after_press = len(paint_ctrl._active_stroke._voxel_chunks)

    # A move tagged with a different gesture must be ignored.
    paint_ctrl._on_mouse_move(_move(canvas_id, scene_id, [0, 12, 12], gesture_b))

    assert len(paint_ctrl._active_stroke._voxel_chunks) == chunks_after_press


async def test_normal_stroke_produces_one_command(paint_setup):
    _controller, paint_ctrl, _store, scene_id, canvas_id = paint_setup
    gesture = uuid4()

    paint_ctrl._on_mouse_press(_press(canvas_id, scene_id, [0, 10, 10], gesture))
    paint_ctrl._on_mouse_move(_move(canvas_id, scene_id, [0, 11, 11], gesture))
    paint_ctrl._on_mouse_move(_move(canvas_id, scene_id, [0, 12, 12], gesture))
    paint_ctrl._on_mouse_release(_release(canvas_id, scene_id, [0, 12, 12], gesture))

    assert len(paint_ctrl._history._undo_stack) == 1
    assert paint_ctrl._active_stroke is None


async def test_a_hover_after_a_lost_release_ends_the_stroke(paint_setup):
    _controller, paint_ctrl, store, scene_id, canvas_id = paint_setup
    gesture = uuid4()
    paint_ctrl._on_mouse_press(_press(canvas_id, scene_id, [0, 10, 10], gesture))
    paint_ctrl._on_mouse_move(_move(canvas_id, scene_id, [0, 11, 11], gesture))
    painted = store.data.copy()

    for at in (14, 20, 26):
        hover = _move(canvas_id, scene_id, [0, at, at], gesture, buttons=())
        paint_ctrl._on_mouse_move(hover)

    np.testing.assert_array_equal(store.data, painted)
    assert paint_ctrl._active_stroke is None
    paint_ctrl.undo()
    assert not store.data.any()


@pytest.mark.parametrize("radius", [0.0, 0.5, 2.0])
async def test_positions_far_apart_make_one_connected_stroke(paint_setup, radius):
    """The pointer's moves are merged between frames; the paint has no gaps."""
    _controller, paint_ctrl, store, scene_id, canvas_id = paint_setup
    paint_ctrl.brush_radius_voxels = radius
    gesture = uuid4()
    at = [[4, 3, 4], [4, 7, 27], [4, 20, 14], [4, 28, 29]]
    paint_ctrl._on_mouse_press(_press(canvas_id, scene_id, at[0], gesture))
    paint_ctrl._on_mouse_move(_move(canvas_id, scene_id, at[1], gesture))
    paint_ctrl._on_mouse_move(_move(canvas_id, scene_id, at[2], gesture))
    paint_ctrl._on_mouse_release(_release(canvas_id, scene_id, at[3], gesture))

    _, n_pieces = label(store.data, np.ones((3, 3, 3)))
    assert n_pieces == 1
    assert all(store.data[tuple(voxel)] for voxel in at)
    paint_ctrl.undo()
    assert not store.data.any()


async def test_two_strokes_are_not_joined(paint_setup):
    _controller, paint_ctrl, store, scene_id, canvas_id = paint_setup
    for at in ([0, 5, 5], [0, 25, 25]):
        gesture = uuid4()
        paint_ctrl._on_mouse_press(_press(canvas_id, scene_id, at, gesture))
        paint_ctrl._on_mouse_release(_release(canvas_id, scene_id, at, gesture))
    assert not store.data[0, 15, 15]


async def test_a_change_of_slice_does_not_paint_the_slices_between(paint_setup):
    _controller, paint_ctrl, store, scene_id, canvas_id = paint_setup
    paint_ctrl.brush_radius_voxels = 1.0
    gesture = uuid4()
    paint_ctrl._on_mouse_press(_press(canvas_id, scene_id, [0, 10, 10], gesture))
    paint_ctrl._on_mouse_move(_move(canvas_id, scene_id, [7, 10, 10], gesture))
    assert store.data[0, 10, 10] and store.data[7, 10, 10]
    assert not store.data[3:5].any()


async def test_the_brush_paints_the_slice_that_is_shown(paint_setup):
    """Halfway between two slices the upper one is drawn, so it is painted."""
    _controller, paint_ctrl, store, scene_id, canvas_id = paint_setup
    paint_ctrl.brush_radius_voxels = 0.0
    paint_ctrl._on_mouse_press(_press(canvas_id, scene_id, [2.5, 10, 10], uuid4()))
    assert np.argwhere(store.data).tolist() == [[3, 10, 10]]
