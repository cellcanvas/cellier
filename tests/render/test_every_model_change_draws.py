"""Every field of every model asks for a frame when written, or draws nothing new.

An on-demand canvas keeps its picture until it is asked for another one, so a
write that forgets to ask leaves an old picture on the screen.  The tables below
name every field that can be written:

* ``DRAWN``: a new value.  Writing it must ask for a frame.
* ``NOT_DRAWN``: a new value, and why nothing changes.
* ``NOT_WRITTEN``: why the test leaves it alone.

After every write a forced frame must show the picture that is there already, so
a field put in the wrong table is found out.  A field added to a model fails
`test_every_field_is_listed` until it is in one of them.  The controller's methods
are in ``test_every_controller_change_draws.py``.
"""

from __future__ import annotations

import operator
from typing import Any, Literal, get_args, get_origin

import numpy as np
import pytest
from cmap import Colormap
from psygnal import EventedModel
from transformnd.transforms.affine import Affine

from cellier.data import (
    GaussianSplatMemoryStore,
    GraphMemoryStore,
    ImageMemoryStore,
    LabelMemoryStore,
    LinesMemoryStore,
    MeshMemoryStore,
    PointsMemoryStore,
)
from cellier.data._base_data_store import BaseDataStore
from cellier.data.mesh import MultiscaleMeshStore
from cellier.scene import (
    BackgroundAppearance,
    DimsManager,
    OrbitCameraController,
    OrthographicCamera,
    PanZoomCameraController,
    PerspectiveCamera,
    Scene,
)
from cellier.visuals import (
    AABBParams,
    BaseImageAppearance,
    BaseImageSingleAppearance,
    BaseImageVisual,
    BaseLabelsAppearance,
    CanvasOverlay,
    CenteredAxes2D,
    CenteredAxes2DAppearance,
    ClippingPlane,
    DrawStatusOverlay,
    GaussianSplatChannelAppearance,
    GaussianSplatHighlight,
    GaussianSplatSphere,
    GaussianSplatVisual,
    GeometryLodConfig,
    GraphAppearance,
    GraphVisual,
    ImageVisual,
    InMemoryGaussianSplatAppearance,
    InMemoryImageAppearance,
    InMemoryImageChannelAppearance,
    InMemoryImageSingleAppearance,
    InMemoryLabelsAppearance,
    LabelMemoryVisual,
    LinesMemoryAppearance,
    LinesVisual,
    MaskedImageAppearance,
    MaskedImageSingleAppearance,
    MaskedImageVisual,
    MeshFlatAppearance,
    MeshPhongAppearance,
    MeshSectionConfig,
    MultiscaleGaussianSplatAppearance,
    MultiscaleGaussianSplatVisual,
    MultiscaleImageAppearance,
    MultiscaleImageChannelAppearance,
    MultiscaleImageSingleAppearance,
    MultiscaleImageVisual,
    MultiscaleLabelsAppearance,
    MultiscaleLabelVisual,
    MultiscaleMeshVisual,
    PointsMarkerAppearance,
    PointsVisual,
    SceneBoundingBox,
    SceneBoundingBoxAppearance,
    SceneOverlay,
    TrailConfig,
    VisualOutline,
    VisualType,
)
from cellier.visuals._base_visual import (
    BaseAppearance,
    BaseDrawAppearance,
    BaseVisual,
)
from cellier.visuals._label_memory import BaseLabelsVisual
from cellier.visuals._mesh_memory import BaseMeshVisual
from tests.render._shown import ALL_2D, ALL_3D, KINDS, Shown, splat_rows

pytestmark = [
    pytest.mark.usefixtures("offscreen_renderer"),
    # ``pick_write`` is switched off while an outline is on.
    pytest.mark.filterwarnings("ignore:.*pick_write=True:RuntimeWarning"),
    # A 2D view of no thickness shows an empty slab.
    pytest.mark.filterwarnings("ignore:.*draws a slab:RuntimeWarning"),
]

GREEN = (0.0, 1.0, 0.0, 1.0)


# A callable value is given the `Shown` it is for.


def _clip(shown: Shown) -> tuple[ClippingPlane, ...]:
    system = shown.store.data_coordinate_systems[0]
    names = [axis.name for axis in system.axes][-3:]
    lows, highs = zip(*shown.store.axis_extents[-3:], strict=True)
    middle = [(low + high) / 2 for low, high in zip(lows, highs, strict=True)]
    return (
        ClippingPlane.from_point_normal(system, middle, (0, 0, 1), axes=tuple(names)),
    )


def _moved(shown: Shown):
    """The visual's transform, shifted along every spatial axis."""
    matrix = np.array(shown.visual.transform.matrix)
    matrix[-4:-1, -1] += 3.0
    return shown.visual.transform.model_copy(update={"transform": Affine(matrix)})


def _reversed(field: str):
    return lambda shown: getattr(shown.store, field)[::-1].copy()


def _render_plane(shown: Shown):
    return (shown.controller.default_render_plane(shown.visual.id),)


def _looser_backstop(shown: Shown):
    config = shown.visual.render_config
    loading = config.loading.model_copy(update={"backstop_extent": "full"})
    if loading == config.loading:
        loading = config.loading.model_copy(update={"backstop_extent": "view"})
    return config.model_copy(update={"loading": loading})


#: A new value for each field that draws, by the class that declares it.
DRAWN: dict[type, dict[str, Any]] = {
    BaseDrawAppearance: {
        "visible": False,
        "render_order": 5,
        "depth_test": False,
        "depth_write": False,
        "depth_compare": "<=",
        "transparency_mode": "weighted_blend",
    },
    BaseAppearance: {"opacity": 0.5},
    BaseVisual: {
        "pick_write": False,
        "transform": _moved,
        "ambient_occlusion": False,
        "clipping_planes": _clip,
    },
    AABBParams: {"enabled": True, "color": "#00ff00", "line_width": 5.0},
    VisualOutline: {"slot": 2, "placement": "outward"},
    BaseImageAppearance: {
        "interpolation": "linear",
        "slab_projection": "mip",
        "projection_axes": ("z",),
        "projection_steps_per_voxel": 2.0,
    },
    InMemoryImageAppearance: {"settled_lod_bias": 4.0, "force_level": 1},
    MultiscaleImageAppearance: {
        "attenuation": 2.5,
        "settled_lod_bias": 4.0,
        "force_level": 1,
        "frustum_cull": False,
        "ray_steps_per_voxel": 2.0,
    },
    MaskedImageAppearance: {
        "interpolation": "nearest",
        "target_bricks": "surface",
        "value_force_level": 1,
    },
    BaseImageSingleAppearance: {
        "color_map": "viridis",
        "clim": (0.1, 0.6),
        "opacity": 0.5,
        "iso_threshold": 0.4,
    },
    InMemoryImageSingleAppearance: {"render_mode": "iso"},
    InMemoryImageChannelAppearance: {"visible": False},
    MultiscaleImageSingleAppearance: {"render_mode": "mip"},
    MultiscaleImageChannelAppearance: {"visible": False},
    MaskedImageSingleAppearance: {
        "surface_thickness": 3.0,
        "surface_projection": "mean",
        "surface_placement": "outward",
        "surface_min_width_px": 4.0,
        "band_rays": 2,
        "band_cap": 3,
    },
    BaseImageVisual: {"composite": True, "render_planes": _render_plane},
    ImageVisual: {
        "single": InMemoryImageSingleAppearance(color_map="viridis"),
        "channels": {1: InMemoryImageChannelAppearance(color_map="green")},
        "render_config": _looser_backstop,
    },
    MultiscaleImageVisual: {
        "single": MultiscaleImageSingleAppearance(color_map="viridis"),
        "channels": {1: MultiscaleImageChannelAppearance(color_map="green")},
        "render_config": _looser_backstop,
    },
    MaskedImageVisual: {"single": MaskedImageSingleAppearance(color_map="viridis")},
    BaseLabelsAppearance: {
        "background_label": 3,
        "salt": 5,
        "color_dict": {3: GREEN},
        "render_mode": "flat_categorical",
        "smooth_geometry_level": 0.3,
    },
    InMemoryLabelsAppearance: {"settled_lod_bias": 4.0, "force_level": 1},
    MultiscaleLabelsAppearance: {
        "settled_lod_bias": 4.0,
        "force_level": 1,
        "frustum_cull": False,
        "ray_steps_per_voxel": 2.0,
    },
    BaseLabelsVisual: {
        "outline_mode": "whole_object",
        "outline_selected_labels": {3: 2},
        "outline_depth_range": (0.02, 0.1),
        "render_planes": _render_plane,
    },
    LabelMemoryVisual: {"render_config": _looser_backstop},
    MultiscaleLabelVisual: {"render_config": _looser_backstop},
    MeshFlatAppearance: {
        "color": GREEN,
        "color_mode": "vertex",
        "wireframe": True,
        "wireframe_thickness": 3.0,
        "side": "front",
    },
    MeshPhongAppearance: {
        "color": GREEN,
        "color_mode": "vertex",
        "shininess": 5.0,
        "side": "both",
        "flat_shading": True,
    },
    MeshSectionConfig: {
        "mode": "slab",
        "outline": False,
        "fill": False,
        "outline_width": 5.0,
    },
    MultiscaleMeshVisual: {
        "lod": GeometryLodConfig(dims_drag="full", camera_motion="full")
    },
    PointsMarkerAppearance: {
        "color": GREEN,
        "size": 20.0,
        "size_space": "world",
        "color_mode": "vertex",
        "size_mode": "vertex",
    },
    LinesMemoryAppearance: {
        "color": GREEN,
        "thickness": 8.0,
        "thickness_space": "world",
        "color_mode": "vertex",
    },
    GraphAppearance: {
        "node_color": GREEN,
        "node_size": 20.0,
        "node_size_space": "world",
        "node_color_mode": "vertex",
        "node_size_mode": "vertex",
        "node_visible": False,
        "node_pick_write": False,
        "node_depth_compare": "<",
        "edge_color": GREEN,
        "edge_thickness": 8.0,
        "edge_thickness_space": "world",
        "edge_color_mode": "vertex",
        "edge_visible": False,
        "edge_pick_write": False,
        "edge_depth_compare": "<=",
    },
    GraphVisual: {"trail": {}},
    TrailConfig: {
        "before": 2.0,
        "after": 2.0,
        "fade": False,
        "fade_before": 0.5,
        "fade_after": 0.5,
        "min_alpha": 0.5,
    },
    InMemoryGaussianSplatAppearance: {
        "visible": False,
        "render_order": 5,
        "depth_test": False,
        "color_mode": "vertex",
        "transparency_mode": "weighted_blend",
        "depth_weight": 2.0,
        "extra_sigma": (2.0, 2.0, 2.0),
        "floor_px": 3.0,
        "cutoff": 1.0,
        "depth_falloff": 1.0,
    },
    GaussianSplatVisual: {
        "channels": {
            0: GaussianSplatChannelAppearance(
                contrast_limits=(0.0, 0.01), color="#0000ff"
            )
        }
    },
    MultiscaleGaussianSplatAppearance: {
        "visible": False,
        "render_order": 5,
        "depth_test": False,
        "color_mode": "vertex",
        "transparency_mode": "weighted_blend",
        "depth_weight": 2.0,
        "depth_projection": "slab",
        "extra_sigma": (2.0, 2.0, 2.0),
        "floor_px": 3.0,
        "cutoff": 1.0,
        "depth_falloff": 1.0,
        "settled_lod_bias": 8.0,
        "force_level": 2,
        "frustum_cull": False,
    },
    MultiscaleGaussianSplatVisual: {
        "channels": {
            1: GaussianSplatChannelAppearance(
                contrast_limits=(0.0, 0.01), color="#0000ff"
            )
        },
        "highlight": GaussianSplatHighlight(
            shape=GaussianSplatSphere(center=(15.0, 20.0, 4000.0), radius=60.0),
            mode="keep",
        ),
        "render_config": _looser_backstop,
    },
    GaussianSplatChannelAppearance: {
        "contrast_limits": (0.0, 0.1),
        "color": "#0000ff",
        "visible": False,
        "opacity": 0.3,
    },
    BackgroundAppearance: {
        "visible": False,
        "mode": "uniform",
        "color": GREEN,
        "bottom_color": GREEN,
        "top_color": GREEN,
    },
    Scene: {
        "background": BackgroundAppearance(mode="uniform", color=GREEN),
    },
    DimsManager: {
        "selection": lambda shown: shown.scene.dims.selection.model_copy(
            update={"slice_indices": {**shown.scene.dims.selection.slice_indices, 0: 1}}
        ),
    },
    PerspectiveCamera: {
        "fov": 40.0,
        "width": 40.0,
        "height": 40.0,
        "near_clipping_plane": 5.0,
        "far_clipping_plane": 30.0,
        "position": np.array([30.0, 20.0, 25.0]),
        "rotation": np.array([0.0, 0.0, 0.6, 0.8]),
        "up_direction": np.array([0.0, 1.0, 0.0]),
    },
    OrthographicCamera: {
        "width": 40.0,
        "height": 40.0,
        "near_clipping_plane": -5.0,
        "far_clipping_plane": 30.0,
        "position": np.array([3.0, 2.0, 0.0]),
        "rotation": np.array([0.0, 0.0, 0.6, 0.8]),
    },
    CanvasOverlay: {"visible": False},
    SceneOverlay: {"visible": False},
    CenteredAxes2D: {
        "appearance": CenteredAxes2DAppearance(length_px=9),
        "axis_a_direction": (0.0, -1.0, 0.0),
        "axis_a_label": "M",
        "axis_b_direction": (-1.0, 0.0, 0.0),
        "axis_b_label": "W",
    },
    CenteredAxes2DAppearance: {
        "axis_a_color": GREEN,
        "axis_b_color": GREEN,
        "line_thickness_px": 5.0,
        "length_px": 12.0,
        "corner": "top_right",
        "corner_offset_px": (4.0, 4.0),
        "show_labels": False,
        "font_size_px": 20.0,
        "label_color": GREEN,
    },
    DrawStatusOverlay: {
        "font_size_px": 20.0,
        "color": GREEN,
        "corner_offset_px": (2.0, 2.0),
    },
    SceneBoundingBox: {"appearance": SceneBoundingBoxAppearance(thickness=9)},
    SceneBoundingBoxAppearance: {
        "color": GREEN,
        "thickness": 6.0,
        "render_order": 5,
    },
    ImageMemoryStore: {"data": lambda shown: shown.store.data[..., ::-1].copy()},
    LabelMemoryStore: {"data": lambda shown: shown.store.data * 2},
    MeshMemoryStore: {
        "positions": lambda shown: shown.store.positions + 1,
        "indices": lambda shown: shown.store.indices[::2].copy(),
        "colors": _reversed("colors"),
    },
    MultiscaleMeshStore: {"levels": lambda shown: shown.store.levels[::-1]},
    PointsMemoryStore: {
        "positions": lambda shown: shown.store.positions + 1,
        "colors": _reversed("colors"),
        "sizes": _reversed("sizes"),
    },
    LinesMemoryStore: {
        "positions": lambda shown: shown.store.positions + 1,
        "colors": _reversed("colors"),
    },
    GraphMemoryStore: {
        "positions": lambda shown: shown.store.positions + 1,
        "edges": lambda shown: shown.store.edges[::2].copy(),
        "node_colors": _reversed("node_colors"),
        "node_sizes": _reversed("node_sizes"),
        "edge_colors": _reversed("edge_colors"),
    },
    GaussianSplatMemoryStore: {"bounds": ((0.0, 8.0),) * 3},
}

_REPLACED = "only its fields are followed; replacing the whole model does nothing"
_AT_ADD = "read when the visual is added"
_MOVING = "only chooses what is loaded or drawn during the next motion"
_IDENTITY = "says which store or space the visual was built for"


def _replaced(name: str, **fields: Any):
    """A copy of the visual's *name* model with other *fields*."""
    return lambda shown: getattr(shown.visual, name).model_copy(update=fields)


#: A new value and why it draws nothing new, by the class that declares the field.
NOT_DRAWN: dict[type, dict[str, tuple[Any, str]]] = {
    BaseVisual: {
        "name": ("another", "never drawn"),
        "aabb": (AABBParams(enabled=True), _REPLACED),
        "outline": (VisualOutline(placement="outward"), _REPLACED),
    },
    BaseImageVisual: {
        "max_channels": (8, _AT_ADD),
        "appearance": (_replaced("appearance", visible=False), _REPLACED),
    },
    BaseLabelsVisual: {
        "appearance": (_replaced("appearance", visible=False), _REPLACED)
    },
    BaseMeshVisual: {
        "appearance": (_replaced("appearance", visible=False), _REPLACED),
        "section": (MeshSectionConfig(mode="slab"), _REPLACED),
    },
    PointsVisual: {"appearance": (_replaced("appearance", visible=False), _REPLACED)},
    LinesVisual: {"appearance": (_replaced("appearance", visible=False), _REPLACED)},
    GraphVisual: {"appearance": (_replaced("appearance", visible=False), _REPLACED)},
    GaussianSplatVisual: {
        "appearance": (_replaced("appearance", visible=False), _REPLACED)
    },
    MultiscaleGaussianSplatVisual: {
        "appearance": (_replaced("appearance", visible=False), _REPLACED)
    },
    InMemoryImageAppearance: {"coarsest_while_moving_2d": (None, _MOVING)},
    MultiscaleImageAppearance: {
        "coarsest_while_moving_2d": (None, _MOVING),
        "coarsest_while_moving_3d": (None, _MOVING),
    },
    InMemoryLabelsAppearance: {"coarsest_while_moving_2d": (None, _MOVING)},
    MultiscaleLabelsAppearance: {
        "coarsest_while_moving_2d": (None, _MOVING),
        "coarsest_while_moving_3d": (None, _MOVING),
    },
    InMemoryGaussianSplatAppearance: {"camera_motion": ("full", _MOVING)},
    MultiscaleGaussianSplatAppearance: {
        "camera_motion": ("full", _MOVING),
        "coarsest_while_moving_2d": (None, _MOVING),
        "coarsest_while_moving_3d": (None, _MOVING),
    },
    Scene: {"name": ("another", "never drawn")},
    DimsManager: {"slider_overrides": ({0: False}, "only for the dims controls")},
    CanvasOverlay: {"name": ("another", "never drawn")},
    SceneOverlay: {"name": ("another", "never drawn")},
    PerspectiveCamera: {
        "controller": (OrbitCameraController(enabled=False), "only for input"),
    },
    OrthographicCamera: {
        "controller": (PanZoomCameraController(enabled=False), "only for input"),
    },
    BaseDataStore: {"name": ("another", "never drawn")},
}

_STRUCTURE = "changed through the controller's add and remove methods"

#: Why a field is not written here, by the class that declares it.
NOT_WRITTEN: dict[type, dict[str, str]] = {
    BaseVisual: {"data_store_id": _IDENTITY},
    MultiscaleImageVisual: {"level_transforms": _IDENTITY},
    MultiscaleLabelVisual: {"level_transforms": _IDENTITY},
    MaskedImageVisual: {
        "value_level_transforms": _IDENTITY,
        "composite": "refused: a MaskedImage has one channel",
        "channels": "refused: a MaskedImage has one channel",
    },
    MaskedImageAppearance: {
        "slab_projection": "refused: a MaskedImage projects no slab",
        "projection_axes": "refused: a MaskedImage projects no slab",
    },
    BaseLabelsVisual: {"render_planes": "see test_render_planes_draw_in_plane_mode"},
    BaseImageVisual: {"render_planes": "see test_render_planes_draw_in_plane_mode"},
    Scene: {
        "dims": "its fields are written instead",
        "visuals": _STRUCTURE,
        "canvases": _STRUCTURE,
        "overlays": _STRUCTURE,
        "render_modes": "read when the scene is added",
        "lighting": "read when the scene is added",
    },
    DimsManager: {"world_coordinate_system": _IDENTITY},
    PerspectiveCamera: {"frustum": "an output: written by the controller"},
    BaseDataStore: {
        "data_coordinate_systems": _IDENTITY,
        "level_scales": _IDENTITY,
        "level_translations": _IDENTITY,
        "level_transforms": _IDENTITY,
    },
    MeshMemoryStore: {"colors_layout": "refused unless it fits ``colors``"},
    GraphMemoryStore: {
        "node_ids": "only reported by picks",
        "axis_scales": _IDENTITY,
        "axis_offsets": _IDENTITY,
        "directed": "never drawn",
        "slice_strategy": "how a slice is found, not what is in it",
    },
}


def _merged(table: dict[type, dict], model: type) -> dict:
    """*table* for *model* and the classes it derives from."""
    merged: dict = {}
    for cls in reversed(model.__mro__):
        merged.update(table.get(cls, {}))
    return merged


def _writable(model: type) -> set[str]:
    """The fields of *model* that can be given another value."""
    return {
        name
        for name, field in model.model_fields.items()
        if not field.frozen
        # A discriminator: one value is all it can have.
        and not (
            get_origin(field.annotation) is Literal
            and len(get_args(field.annotation)) == 1
        )
    }


def _tables(model: type) -> tuple[dict, dict, dict]:
    """``(drawn, not drawn, not written)``, the last one over the others."""
    drawn, silent, skipped = (
        _merged(table, model) for table in (DRAWN, NOT_DRAWN, NOT_WRITTEN)
    )
    return (
        {name: value for name, value in drawn.items() if name not in skipped},
        {name: value for name, (value, _) in silent.items() if name not in skipped},
        skipped,
    )


def _of_a_visual(shown: Shown) -> dict[str, EventedModel]:
    """The visual and every evented model it holds, by path."""
    visual = shown.visual
    models = {"visual": visual, "aabb": visual.aabb, "outline": visual.outline}
    for name in ("appearance", "single", "section"):
        if hasattr(visual, name):
            models[name] = getattr(visual, name)
    for name in ("channels", "trail"):
        for key, model in getattr(visual, name, {}).items():
            models[f"{name}[{key}]"] = model
    return models


def _same(old: Any, new: Any) -> bool:
    if isinstance(old, np.ndarray):
        return np.array_equal(old, new)
    if isinstance(old, Colormap):
        # ``==`` refuses colormaps of different lengths.
        return old.name == Colormap(new).name
    if isinstance(old, EventedModel):
        fields = type(old).model_fields
        return all(_same(getattr(old, f), getattr(new, f)) for f in fields)
    if isinstance(old, list):
        return len(old) == len(new) and all(map(operator.is_, old, new))
    return bool(old == new)


async def _problems(shown: Shown, models: dict[str, EventedModel], skip=()) -> list:
    """Write every field of *models* and put it back; what went wrong."""
    problems = []
    for path, model in models.items():
        drawn, silent, _ = _tables(type(model))
        for field, value in {**drawn, **silent}.items():
            if (path, field) in skip:
                continue
            old = getattr(model, field)
            if callable(value):
                value = value(shown)
            elif value is None:
                value = not old  # a flag whose default differs between classes
            assert not _same(old, value), f"{path}.{field} already is {value!r}"
            for write, written in (("new", value), ("old", old)):
                outcome = await shown.change(
                    lambda model=model, field=field, value=written: setattr(
                        model, field, value
                    )
                )
                if outcome.stale or (field in drawn and not outcome.asked):
                    problems.append(f"{path}.{field} ({write} value): {outcome}")
    return problems


# -- the tests ---------------------------------------------------------------------


def _every_model() -> set[type]:
    """Every evented model a viewer holds, but for the structure around them."""
    found = {*SCENE_MODELS, *STORES}
    for visual in get_args(get_args(VisualType)[0]):
        found |= {visual, *_nested(visual)}
    return found


def _nested(model: type) -> set[type]:
    """The evented models among the types of *model*'s fields, at any depth."""
    found, pending = set(), [f.annotation for f in model.model_fields.values()]
    while pending:
        annotation = pending.pop()
        if isinstance(annotation, type) and issubclass(annotation, EventedModel):
            found |= {annotation, *_nested(annotation)}
        pending += get_args(annotation)
    return found


SCENE_MODELS = (
    Scene,
    DimsManager,
    BackgroundAppearance,
    PerspectiveCamera,
    OrthographicCamera,
    CenteredAxes2D,
    CenteredAxes2DAppearance,
    DrawStatusOverlay,
    SceneBoundingBox,
    SceneBoundingBoxAppearance,
)

#: The stores written from memory.  Those read from disk announce a change with
#: ``notify_changed``, which every store has.
STORES = (
    ImageMemoryStore,
    LabelMemoryStore,
    MeshMemoryStore,
    MultiscaleMeshStore,
    PointsMemoryStore,
    LinesMemoryStore,
    GraphMemoryStore,
    GaussianSplatMemoryStore,
)


@pytest.fixture(autouse=True)
def _keep_field_comparisons():
    """Put back how each class compares its fields.

    Comparing two colormaps of different lengths raises, and psygnal then
    compares that field by identity for the rest of the process.
    """
    kept = {model: dict(model.__eq_operators__) for model in _every_model()}
    yield
    for model, operators in kept.items():
        model.__eq_operators__.clear()
        model.__eq_operators__.update(operators)


def test_every_visual_has_a_scene(tmp_path):
    built = {type(Shown(kind, tmp_path).visual) for kind in KINDS}

    assert built == set(get_args(get_args(VisualType)[0]))


@pytest.mark.parametrize("model", sorted(_every_model(), key=lambda m: m.__name__))
def test_every_field_is_listed(model):
    drawn, silent, skipped = _tables(model)
    assert not set(drawn) & set(silent)

    assert {*drawn, *silent, *skipped} == _writable(model)


#: Splats write no pick ids, so an outline slot is refused.
REFUSED = {"splats": {("outline", "slot")}, "multiscale_splats": {("outline", "slot")}}


@pytest.mark.parametrize("displayed", [ALL_3D, ALL_2D], ids=["3d", "2d"])
@pytest.mark.parametrize("kind", KINDS)
async def test_every_field_of_a_visual(kind, displayed, tmp_path):
    shown = Shown(kind, tmp_path, displayed)
    await shown.load()

    problems = await _problems(
        shown, _of_a_visual(shown), skip=REFUSED.get(kind, set())
    )

    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("displayed", [ALL_3D, ALL_2D], ids=["3d", "2d"])
async def test_every_field_of_a_scene(displayed, tmp_path):
    shown = Shown("mesh_flat", tmp_path, displayed)
    controller, scene, canvas_id = shown.controller, shown.scene, shown.canvas_id
    axes = controller.add_canvas_overlay(canvas_id, CenteredAxes2D(name="axes"))
    box = controller.add_scene_overlay(scene.id, SceneBoundingBox(name="box"))
    status = DrawStatusOverlay()
    controller.show_draw_status(canvas_id, status)
    await shown.load()
    camera = scene.canvases[canvas_id].cameras["3d" if len(displayed) == 3 else "2d"]

    problems = await _problems(
        shown,
        {
            "scene": scene,
            "dims": scene.dims,
            "background": scene.background,
            "camera": camera,
            "axes": axes,
            "axes.appearance": axes.appearance,
            "box": box,
            "box.appearance": box.appearance,
            "status": status,
        },
    )

    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("displayed", [ALL_3D, ALL_2D], ids=["3d", "2d"])
@pytest.mark.parametrize(
    "kind",
    [
        "image",
        "labels",
        "mesh_flat",
        "multiscale_mesh",
        "points",
        "lines",
        "graph",
        "splats",
    ],
)
async def test_every_field_of_a_store(kind, displayed, tmp_path):
    shown = Shown(kind, tmp_path, displayed)
    assert type(shown.store) in STORES
    # Both boxes follow the extent of the store.
    shown.visual.aabb.enabled = True
    shown.controller.add_scene_overlay(shown.scene.id, SceneBoundingBox(name="box"))
    await shown.load()

    problems = await _problems(shown, {"store": shown.store})

    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("kind", KINDS)
async def test_an_announced_store_change(kind, tmp_path):
    """What a store read from disk does; here nothing in it is different."""
    shown = Shown(kind, tmp_path)
    await shown.load()

    for change in ("contents", "extent"):
        outcome = await shown.change(lambda c=change: shown.store.notify_changed(c))
        assert not outcome.stale


async def test_splats_written_to_a_store(tmp_path):
    shown = Shown("splats", tmp_path)
    await shown.load()

    outcome = await shown.change(
        lambda: shown.store.write_instances(splat_rows(seed=4))
    )

    assert outcome == (True, False)


@pytest.mark.parametrize(
    "kind", ["image", "multiscale_image", "labels", "multiscale_labels"]
)
async def test_render_planes_draw_in_plane_mode(kind, tmp_path):
    """Outside plane mode the planes are not drawn."""
    shown = Shown(kind, tmp_path)
    visual = shown.visual
    appearance = visual.single if "image" in kind else visual.appearance
    await shown.load()
    plane = shown.controller.default_render_plane(visual.id)
    moved = plane.model_copy(
        update={"origin": tuple(v + 2.0 for v in plane.origin)},
    )
    hidden = plane.model_copy(update={"enabled": False})

    assert not (await shown.change(lambda: setattr(visual, "render_planes", ()))).stale
    for make in (
        lambda: setattr(visual, "render_planes", (plane,)),
        lambda: setattr(appearance, "render_mode", "plane"),
        lambda: setattr(visual, "render_planes", (moved,)),
        lambda: setattr(visual, "render_planes", (hidden,)),
    ):
        outcome = await shown.change(make)
        assert not outcome.stale
    assert outcome.asked
