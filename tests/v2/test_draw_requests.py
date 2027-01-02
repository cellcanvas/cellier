"""A change that changes the picture must ask the canvas for a frame.

A canvas that draws continuously hides a change that asks for nothing: the next
frame comes anyway.  One that draws on demand keeps its old picture.  These are
the changes that used to ask for nothing; the ones an appearance write makes are
in ``test_appearance_redraw.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from cellier.controller import _RENDER_CONFIG_ROUTES, CellierController
from cellier.data.image._image_memory_store import ImageMemoryStore
from cellier.scene.dims import spatial_axes, world_coordinate_system
from cellier.visuals import InMemoryImageSingleAppearance

#: One new value for every render setting.
RENDER_SETTINGS = [
    ("outline", "enabled", True),
    ("outline", "boundaries.enabled", False),
    ("outline", "selection.enabled", False),
    ("outline", "boundaries.inward_thickness", 3),
    ("outline", "boundaries.outward_thickness", 3),
    ("outline", "selection.inward_thickness", 3),
    ("outline", "selection.outward_thickness", 3),
    ("outline", "inner_thickness", 3),
    ("outline", "boundaries.color", (1.0, 0.0, 0.0, 1.0)),
    ("outline", "inner_color", (1.0, 0.0, 0.0, 1.0)),
    ("outline", "palette", [(1.0, 0.0, 0.0, 1.0)]),
    ("ambient_occlusion", "enabled", True),
    ("ambient_occlusion", "n_samples", 4),
    ("ambient_occlusion", "blur_radius", 1),
    ("ambient_occlusion", "radius", 2.0),
    ("ambient_occlusion", "auto_radius_fraction", 0.1),
    ("ambient_occlusion", "bias", 0.1),
    ("ambient_occlusion", "strength", 0.5),
    ("ambient_occlusion", "power", 3.0),
    ("temporal", "enabled", False),
    ("temporal", "blend_weight", 0.5),
    ("reduce_canvas_resolution_while_moving", "pixel_ratio", 0.5),
    ("reduce_canvas_resolution_while_moving", "camera_3d", True),
    ("reduce_canvas_resolution_while_moving", "camera_2d", True),
    ("reduce_canvas_resolution_while_moving", "dims", True),
]


def _viewer(with_image: bool) -> SimpleNamespace:
    """Two 3D canvases on one scene, and the draws each has asked for."""
    controller = CellierController(gui="offscreen")
    scene = controller.add_scene(
        displayed_axes=("z", "y", "x"),
        coordinate_system=world_coordinate_system(spatial_axes("z", "y", "x")),
        name="scene",
        render_modes={"2d", "3d"},
    )
    if with_image:
        data = np.zeros((8, 16, 16), dtype=np.float32)
        controller.add_image(
            ImageMemoryStore(data=data),
            scene.id,
            single=InMemoryImageSingleAppearance(color_map="viridis", clim=(0, 1)),
        )
    for _ in range(2):
        controller.add_canvas(scene.id)
    draws: list = []
    canvases = controller.render_manager._canvases
    for canvas_id, view in canvases.items():

        def counted(_ask=view.request_draw, _id=canvas_id) -> None:
            draws.append(_id)
            _ask()

        view.request_draw = counted
    return SimpleNamespace(
        controller=controller, scene=scene, canvas_ids=list(canvases), draws=draws
    )


@pytest.fixture
def empty(qtbot):
    viewer = _viewer(with_image=False)
    yield viewer
    viewer.controller.close()


@pytest.fixture
def in_memory(qtbot):
    viewer = _viewer(with_image=True)
    viewer.controller.fit_camera(viewer.scene.id)
    viewer.draws.clear()
    yield viewer
    viewer.controller.close()


def test_every_render_setting_is_listed():
    assert {(s, f) for s, f, _ in RENDER_SETTINGS} == set(_RENDER_CONFIG_ROUTES)


@pytest.mark.parametrize(("section", "field", "value"), RENDER_SETTINGS)
def test_a_render_setting_draws_every_canvas(empty, section, field, value):
    empty.controller.update_render_config_field(section, field, value)

    assert set(empty.draws) == set(empty.canvas_ids)


def test_a_render_setting_asks_once(empty):
    empty.controller.ambient_occlusion_strength = 0.5

    assert sorted(empty.draws) == sorted(empty.canvas_ids)


@pytest.mark.parametrize(
    "method",
    [
        "reset_temporal_accumulation",
        "apply_ambient_occlusion_config",
        "apply_outline_config",
    ],
)
def test_reapplying_render_settings_draws_every_canvas(empty, method):
    getattr(empty.controller, method)()

    assert sorted(empty.draws) == sorted(empty.canvas_ids)


@pytest.mark.parametrize("interactive", [False, True])
def test_a_camera_moved_from_code_draws_its_canvas(in_memory, interactive):
    """An in-memory scene reslices nothing for a camera, so nothing else asks."""
    controller, canvas_id = in_memory.controller, in_memory.canvas_ids[0]
    state = controller.get_camera_state(canvas_id)
    moved = state._replace(position=(1.0, 2.0, 50.0))

    controller.set_camera_state(canvas_id, moved, interactive=interactive)

    assert set(in_memory.draws) == {canvas_id}


def test_a_camera_that_did_not_move_asks_for_nothing(in_memory):
    controller, canvas_id = in_memory.controller, in_memory.canvas_ids[0]

    controller.set_camera_state(canvas_id, controller.get_camera_state(canvas_id))

    assert not in_memory.draws


def test_a_fit_draws_the_canvas_it_moved(in_memory):
    controller, canvas_id = in_memory.controller, in_memory.canvas_ids[0]
    state = controller.get_camera_state(canvas_id)
    controller.set_camera_state(canvas_id, state._replace(position=(1.0, 2.0, 50.0)))
    in_memory.draws.clear()

    controller.fit_camera(in_memory.scene.id)

    assert set(in_memory.draws) == {canvas_id}


def test_switching_an_empty_scene_to_2d_and_back_draws(empty):
    """With no visual to reslice, only the switch itself can ask."""
    for axes in ((1, 2), (0, 1, 2)):
        empty.draws.clear()
        empty.controller.set_displayed_axes(empty.scene.id, axes)
        assert set(empty.draws) == set(empty.canvas_ids)


# -- asking by hand ----------------------------------------------------------------


def test_request_draw_asks_every_canvas(empty):
    empty.controller.request_draw()

    assert sorted(empty.draws) == sorted(empty.canvas_ids)


def test_request_draw_asks_the_canvases_of_one_scene(empty):
    controller = empty.controller
    other = controller.add_scene(displayed_axes=("z", "y", "x"), name="other")
    controller.add_canvas(other.id)
    empty.draws.clear()

    controller.request_draw(other.id)
    assert not empty.draws

    controller.request_draw(empty.scene.id)
    assert sorted(empty.draws) == sorted(empty.canvas_ids)


def test_request_draw_refuses_an_unknown_scene(empty):
    with pytest.raises(KeyError):
        empty.controller.request_draw(uuid4())


def test_loading_that_belongs_to_no_scene_draws_nothing(empty):
    empty.controller.render_manager._request_draw_scene(None)

    assert not empty.draws
