"""CellierController is the coordinator between the models and the rendered views."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import difflib
import functools
import logging
import warnings
import weakref
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Generator,
    Literal,
    NamedTuple,
    get_args,
)
from uuid import UUID, uuid4

import numpy as np

from cellier._interaction_driver import _InteractionDriver
from cellier._masked_image import (
    check_in_memory_fits,
    check_masked_pair,
    resolve_value_to_mask,
    value_world_transform,
    visual_store_ids,
)
from cellier.clipping import (
    ClippingPlaneGizmoController,
    PlaneGizmoController,
    RenderPlaneGizmoController,
)
from cellier.data._axes import (
    data_axes_from_world,
    default_data_to_world,
    install_level_transforms,
    level_coordinate_systems,
    scale_and_translation_transform,
    store_level_transforms,
)
from cellier.data._in_memory_bricks import InMemoryBrickSource, downsampled_axes
from cellier.data._level_contract import validate_store_levels
from cellier.data.gaussian_splat import (
    GaussianSplatMemoryStore,
    GaussianSplatParquetStore,
    MultiscaleGaussianSplatMemoryStore,
)
from cellier.data.gaussian_splat._scale import linear_part
from cellier.events import (
    AABBChangedEvent,
    AABBUpdateEvent,
    AppearanceChangedEvent,
    AppearanceUpdateEvent,
    BackgroundChangedEvent,
    BackgroundUpdateEvent,
    BackstopCompleteEvent,
    CameraChangedEvent,
    CameraInteractionEvent,
    CanvasAddedEvent,
    CanvasConnectedEvent,
    CanvasSizeChangedEvent,
    ChannelAppearanceChangedEvent,
    ChannelAppearanceUpdateEvent,
    ClippingPlanesChangedEvent,
    ClippingPlanesUpdateEvent,
    DataStoreContentsChangedEvent,
    DataStoreMetadataChangedEvent,
    DimsChangedEvent,
    DimsInteractionEvent,
    DimsInteractionUpdateEvent,
    DimsUpdateEvent,
    DrawStatus,
    DrawStatusChangedEvent,
    EventBus,
    FrameRenderedEvent,
    GaussianSplatChannelsChangedEvent,
    GaussianSplatContrastFitUpdateEvent,
    GaussianSplatHighlightChangedEvent,
    GaussianSplatHighlightUpdateEvent,
    GaussianSplatPickEvent,
    GaussianSplatPickInfo,
    ImageCompositeChangedEvent,
    ImageCompositeUpdateEvent,
    LoadingConfigChangedEvent,
    LoadingConfigUpdateEvent,
    LoadingProgress,
    LodConfigChangedEvent,
    LodConfigUpdateEvent,
    MeshSectionChangedEvent,
    MeshSectionUpdateEvent,
    OverlayChangedEvent,
    OverlayUpdateEvent,
    PickWriteChangedEvent,
    PlaneGizmoChangedEvent,
    PlaneGizmoUpdateEvent,
    PlaneInteractionEvent,
    RenderConfigChangedEvent,
    RenderConfigUpdateEvent,
    RenderPlanesChangedEvent,
    RenderPlanesUpdateEvent,
    ResliceCompletedEvent,
    ResliceProgressEvent,
    ResliceStartedEvent,
    SceneAddedEvent,
    SceneRemovedEvent,
    SingleAppearanceChangedEvent,
    SingleAppearanceUpdateEvent,
    SliderAxesChangedEvent,
    SliderOverrideUpdateEvent,
    SubscriberInfo,
    SubscriptionHandle,
    SubscriptionSpec,
    TrailChangedEvent,
    TrailUpdateEvent,
    TransformChangedEvent,
    TransformInteractionEvent,
    VisualAddedEvent,
    VisualRemovedEvent,
    VisualRenderChangedEvent,
    VisualRenderUpdateEvent,
    VisualVisibilityChangedEvent,
)
from cellier.events._events import (
    PICK_EVENT_TYPES,
    CanvasMouseMove2DEvent,
    CanvasMouseMove3DEvent,
    CanvasMousePress2DEvent,
    CanvasMousePress3DEvent,
    CanvasMouseRelease2DEvent,
    CanvasMouseRelease3DEvent,
    GraphEdgePickInfo,
    GraphNodePickInfo,
    GraphPickEvent,
    ImagePickEvent,
    ImagePickInfo,
    LabelsPickEvent,
    LabelsPickInfo,
    LinesPickEvent,
    LinesPickInfo,
    MaskedImagePickEvent,
    MeshPickEvent,
    MeshPickInfo,
    PointsPickEvent,
    PointsPickInfo,
    _CameraControllerEvent,
    _CanvasRawPointerEvent,
)
from cellier.logging import (
    _CACHE_LOGGER,
    _CAMERA_LOGGER,
    _SCHEDULER_LOGGER,
    _SOURCE_ID_LOGGER,
)
from cellier.render._capture import capture_scene
from cellier.render._config import RenderManagerConfig, UpdateMode
from cellier.render._float_blend import request_feature
from cellier.render._render_planes import SLAB_OPS, SlabSettings
from cellier.render._scene_config import VisualRenderConfig
from cellier.render._spaces import (
    RenderSpaces,
    axis_correspondence,
    build_render_spaces,
)
from cellier.render._splats import canvas_refusal
from cellier.render._visual_lut import (
    KIND_LABEL,
    KIND_LABEL_ALL,
    KIND_WHOLE_OBJECT,
)
from cellier.render.render_manager import RenderManager
from cellier.render.scheduling import PlanMode
from cellier.render.visuals._brick_route_host import BrickRouteHost
from cellier.render.visuals._canvas_overlay import (
    GFXCenteredAxes2D,
    GFXDrawStatusOverlay,
)
from cellier.render.visuals._gaussian_splat import (
    GFXMultiscaleGaussianSplatVisual,
    check_channel_numbers,
    check_clip_count,
    check_color_mode,
    check_extra_sigma,
    check_highlight,
)
from cellier.render.visuals._gaussian_splat_memory import GFXGaussianSplatMemoryVisual
from cellier.render.visuals._graph_memory import GFXGraphMemoryVisual
from cellier.render.visuals._image import GFXMultiscaleImageVisual
from cellier.render.visuals._image_memory import GFXImageMemoryVisual
from cellier.render.visuals._label_memory import GFXLabelMemoryVisual
from cellier.render.visuals._label_multiscale import GFXMultiscaleLabelVisual
from cellier.render.visuals._lines_memory import GFXLinesMemoryVisual
from cellier.render.visuals._masked_image import GFXMaskedImageVisual
from cellier.render.visuals._mesh import GFXMeshVisual
from cellier.render.visuals._points_memory import GFXPointsMemoryVisual
from cellier.render.visuals._scene_overlay import GFXSceneBoundingBox, project_bounds
from cellier.scene._background import BackgroundAppearance
from cellier.scene._bounds import scene_world_bounds
from cellier.scene._fit_orientation import (
    AxisVector,
    check_not_parallel,
    normalize_axis_vector,
    resolve_fit_orientation,
)
from cellier.scene.cameras import (
    CameraType,
    OrbitCameraController,
    OrthographicCamera,
    PanZoomCameraController,
    PerspectiveCamera,
)
from cellier.scene.canvas import Canvas
from cellier.scene.dims import (
    AxisAlignedSelection,
    DimsManager,
    WorldAxesLike,
    resolve_displayed_axes,
    spatial_axes,
    world_coordinate_system,
)
from cellier.scene.scene import Scene
from cellier.transform import (
    AffineTransform,
    CoordinateSystemType,
    NonAffineTransformError,
    NonInvertibleTransformError,
    RegionSelection,
    RenderedCoordinateSystem,
    SliceAlignment,
    ViewClassification,
    VisualCoordinateSystem,
    classify_view,
    effective_transform,
)
from cellier.transform._alignment import _rank_of_rows
from cellier.transform._slice_plane import (
    DepthAlignment,
    ProjectionRefusal,
    ProjectionRefusalReason,
    RouteDecision,
    RouteRefusalReason,
    SliceRoute,
    choose_slice_route,
    classify_projection,
    projection_axis,
    slice_footprint,
)
from cellier.viewer_model import DataManager, ViewerModel

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from cellier.gui._constants import GuiName
    from cellier.paint import AbstractPaintController
    from cellier.transform import AxisRef, BaseTransform, Plane
    from cellier.visuals._base_visual import BaseVisual, VisualOutline
    from cellier.visuals._label_memory import OutlineMode
from cellier.visuals._canvas_overlay import (
    CanvasOverlay,
    CenteredAxes2D,
    DrawStatusOverlay,
)
from cellier.visuals._clipping import ClippingPlane, validate_clipping_planes
from cellier.visuals._gaussian_splat import (
    GaussianSplatChannelAppearance,
    GaussianSplatHighlight,
    MultiscaleGaussianSplatAppearance,
    MultiscaleGaussianSplatRenderConfig,
    MultiscaleGaussianSplatVisual,
    check_visible_channels,
)
from cellier.visuals._gaussian_splat_memory import (
    GaussianSplatVisual,
    InMemoryGaussianSplatAppearance,
    check_gaussian_splat_memory_channels,
)
from cellier.visuals._graph_memory import (
    GraphAppearance,
    GraphVisual,
    TrailConfig,
)
from cellier.visuals._image import (
    MultiscaleImageAppearance,
    MultiscaleImageChannelAppearance,
    MultiscaleImageRenderConfig,
    MultiscaleImageSingleAppearance,
    MultiscaleImageVisual,
)
from cellier.visuals._image_memory import (
    BaseImageVisual,
    ImageVisual,
    InMemoryImageAppearance,
    InMemoryImageChannelAppearance,
    InMemoryImageRenderConfig,
    InMemoryImageSingleAppearance,
    check_channels_share_render_mode,
)
from cellier.visuals._label_memory import (
    BaseLabelsAppearance,
    BaseLabelsVisual,
    InMemoryLabelRenderConfig,
    LabelMemoryVisual,
)
from cellier.visuals._labels import (
    MultiscaleLabelRenderConfig,
    MultiscaleLabelsAppearance,
    MultiscaleLabelVisual,
)
from cellier.visuals._lines_memory import LinesMemoryAppearance, LinesVisual
from cellier.visuals._loading import GeometryLodConfig, ProgressiveLoadingConfig
from cellier.visuals._masked_image import (
    MaskedImageAppearance,
    MaskedImageRenderConfig,
    MaskedImageSingleAppearance,
    MaskedImageVisual,
)
from cellier.visuals._mesh_memory import (
    SECTION_RESLICE_FIELDS,
    BaseMeshVisual,
    MeshAppearance,
    MeshPhongAppearance,
    MeshSectionConfig,
    MeshVisual,
    MultiscaleMeshVisual,
)
from cellier.visuals._plane_outline import without_outlines
from cellier.visuals._points_memory import PointsMarkerAppearance, PointsVisual
from cellier.visuals._render_plane import (
    MAX_RENDER_PLANES,
    PLANE_RENDER_MODE,
    RenderPlane,
    validate_render_planes,
)
from cellier.visuals._scene_overlay import SceneBoundingBox, SceneOverlay

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Sequence

    from psygnal import EmissionInfo
    from PySide6.QtWidgets import QWidget

    from cellier._interaction import Transition
    from cellier._state import CameraState, DimsState
    from cellier.data._base_data_store import BaseDataStore
    from cellier.data._changes import StoreChange
    from cellier.data.graph._graph_memory_store import GraphMemoryStore
    from cellier.data.image._image_memory_store import ImageMemoryStore
    from cellier.data.label._label_memory_store import LabelMemoryStore
    from cellier.data.lines._lines_memory_store import LinesMemoryStore
    from cellier.data.mesh._mesh_memory_store import MeshMemoryStore
    from cellier.data.mesh._mesh_multiscale_store import MultiscaleMeshStore
    from cellier.data.points._points_memory_store import PointsMemoryStore
    from cellier.gui._protocol import WidgetView
    from cellier.render._config import RenderManagerConfig
    from cellier.render.canvas_view import CanvasView
    from cellier.render.visuals._canvas_overlay import GFXCanvasOverlay
    from cellier.render.visuals._scene_overlay import GFXSceneOverlay
    from cellier.visuals._types import VisualType


# Appearance fields that require a reslice (not just a GPU material update).
_RESLICE_FIELDS: frozenset[str] = frozenset(
    {
        "settled_lod_bias",
        "force_level",
        "frustum_cull",
        # A MaskedImage's.
        "value_force_level",
        "target_bricks",
        # Multiscale Gaussian splats'.
        "depth_projection",
    }
)

#: A MaskedImage's single fields its ``target_bricks="surface"`` plan
#: reads: a change re-plans which bricks are near the surface.
_SURFACE_PLAN_FIELDS: frozenset[str] = frozenset({"iso_threshold", "surface_thickness"})

#: Re-plans a second a ``target_bricks="surface"`` MaskedImage takes while its
#: threshold or thickness is dragged.  The first change re-plans at once;
#: changes inside the interval fold into one trailing re-plan at its end.  A
#: plan reads nothing (the coarse mask is kept), so this caps only the
#: planning and the reads the new plan starts.
SURFACE_REPLAN_MAX_HZ = 10.0

#: An image appearance's projection fields: a change can move the image
#: onto the brick route or off it.
_PROJECTION_FIELDS: frozenset[str] = frozenset(
    {"slab_projection", "projection_axes", "projection_steps_per_voxel"}
)


def _projection_key(visual: Any, scene: Any) -> Any:
    """What a cached route depends on beyond the transform and the axes.

    An image's projection fields, and which world axes have a thickness
    (a thickness crossing zero changes the route); ``None`` for labels.
    """
    appearance = getattr(visual, "appearance", None)
    if appearance is None or not hasattr(appearance, "slab_projection"):
        return None
    if appearance.slab_projection == "none" or not appearance.projection_axes:
        return (appearance.slab_projection, tuple(appearance.projection_axes))
    thick = frozenset(
        axis
        for axis, value in scene.dims.selection.thickness.items()
        if float(value) != 0.0
    )
    return (appearance.slab_projection, tuple(appearance.projection_axes), thick)


#: Default of `_refresh_scene_overlays`'s *bounds*: measure them there.
_MEASURE = object()

#: Visuals that load nothing while they draw nothing; showing one reslices it.
#: They are retired while hidden: their reads stop, and shown again at an
#: unchanged position they read nothing.
_SKIP_WHEN_HIDDEN = (
    BaseImageVisual,
    LabelMemoryVisual,
    BaseMeshVisual,
    PointsVisual,
    LinesVisual,
    GraphVisual,
    MultiscaleGaussianSplatVisual,
)


def _draws_nothing(visual: BaseVisual) -> bool:
    """Whether *visual* draws nothing now (hidden, or no drawn channel)."""
    own = getattr(visual, "draws_nothing", None)
    if own is not None:
        return bool(own())
    return not visual.appearance.visible


#: Visuals with a ``"plane"`` render mode and ``render_planes``.
_PLANE_VISUALS = (BaseImageVisual, BaseLabelsVisual)

_DRAW_STATUS_LOGGER = logging.getLogger("cellier.draw_status")

_NOT_OBLIQUE = frozenset(
    {SliceAlignment.AXIS_ALIGNED, SliceAlignment.IN_PLANE, SliceAlignment.SLICE_SHIFT}
)

#: Which view alignments each visual family draws.  A view whose cell is
#: not enabled draws nothing of the visual and says why, never something
#: wrong.
_EVERY_ALIGNMENT = frozenset(SliceAlignment)

#: Raster OBLIQUE (a 2D image or labels view on a tilted slice) is out of
#: scope for the planar path: those views draw nothing and say why --
#: except a 2D view the brick route draws (``_BRICK_ROUTE_FAMILIES``).
_DRAWABLE: dict[str, frozenset[SliceAlignment]] = {
    "image": _NOT_OBLIQUE,
    "image_multiscale": _NOT_OBLIQUE,
    "labels": _NOT_OBLIQUE,
    "labels_multiscale": _NOT_OBLIQUE,
    "mesh": _EVERY_ALIGNMENT,
    "mesh_multiscale": _EVERY_ALIGNMENT,
    "points": _EVERY_ALIGNMENT,
    "lines": _EVERY_ALIGNMENT,
    "graph": _EVERY_ALIGNMENT,
    "multiscale_gaussian_splat": _EVERY_ALIGNMENT,
    "gaussian_splat_memory": _EVERY_ALIGNMENT,
}

#: The families whose tilted 2D views the brick route draws: images and
#: labels, in memory and multiscale.  A raster view the route table refuses
#: (a slice along a line, or through too many data axes) draws nothing
#: whatever its family and alignment.
_BRICK_ROUTE_FAMILIES = frozenset(
    {"image_multiscale", "labels_multiscale", "image", "labels"}
)

#: The noun each family's draw-status reason uses.
_FAMILY_NOUN = {
    "image": "image",
    "image_multiscale": "image",
    "labels": "labels volume",
    "labels_multiscale": "labels volume",
    "mesh": "mesh",
    "mesh_multiscale": "mesh",
    "points": "point set",
    "lines": "line set",
    "graph": "graph",
    "multiscale_gaussian_splat": "multiscale Gaussian splats",
    "gaussian_splat_memory": "in-memory Gaussian splats",
}

_RASTER_FAMILIES = frozenset(
    {"image", "image_multiscale", "labels", "labels_multiscale"}
)
_RASTER_VISUALS = (BaseImageVisual, BaseLabelsVisual)


def _has_bijection(transform: Any) -> bool:
    """Whether *transform* has the axis correspondence the planar path reads."""
    try:
        transform.axis_correspondence()
    except ValueError:
        return False
    return True


def _visual_family(visual: BaseVisual) -> str:
    """The `_DRAWABLE` key of a visual model."""
    if isinstance(visual, MultiscaleImageVisual):
        return "image_multiscale"
    if isinstance(visual, BaseImageVisual):
        return "image"
    if isinstance(visual, MultiscaleLabelVisual):
        return "labels_multiscale"
    if isinstance(visual, BaseLabelsVisual):
        return "labels"
    if isinstance(visual, MultiscaleMeshVisual):
        return "mesh_multiscale"
    if isinstance(visual, BaseMeshVisual):
        return "mesh"
    if isinstance(visual, PointsVisual):
        return "points"
    if isinstance(visual, LinesVisual):
        return "lines"
    if isinstance(visual, GraphVisual):
        return "graph"
    if isinstance(visual, MultiscaleGaussianSplatVisual):
        return "multiscale_gaussian_splat"
    if isinstance(visual, GaussianSplatVisual):
        return "gaussian_splat_memory"
    raise TypeError(f"No draw-status family for {type(visual).__name__}.")


class _RouteEntry(NamedTuple):
    """One raster visual's route in its 2D view.

    Cached on the transform object, the displayed axes and the projection
    key (the appearance's projection fields and which axes have a
    thickness).
    """

    transform: Any
    displayed: tuple[int, ...]
    projection_key: Any
    decision: RouteDecision
    axes: tuple[int, int, int] | None
    retained: tuple[int, ...]
    projection: Any = None
    refusal: Any = None


def _slice_layout(effective: Any, axes: tuple[int, int, int]) -> tuple[int, ...]:
    """The data axes a slice node over world *axes* lays out, ascending.

    Those the three world axes retain and some world axis reads.
    """
    coupling = effective.axis_coupling()
    return tuple(
        axis
        for axis in classify_view(effective, axes).retained_data_axes
        if coupling[:, axis].any()
    )


def retained_raster_axes(
    transform: Any, classification: Any, displayed: Sequence[int]
) -> tuple[int, ...]:
    """The data axes a placement keeps off the brick route, ascending.

    The pure core of `CellierController._retained_data_axes`, with the
    transform and its classification passed in, so the value side of a
    MaskedImage is placed by the same rule as the visual.

    Parameters
    ----------
    transform : Any
        The placement's ``data -> world`` transform.
    classification : ViewClassification
        ``classify_view(transform, displayed)``.
    displayed : Sequence[int]
        The displayed world axes.
    """
    if classification.alignment is not SliceAlignment.AXIS_ALIGNED or not (
        _has_bijection(classification.effective_transform)
    ):
        # Rotated, sheared or drifted, or two sliced axes coupled to each
        # other in an otherwise aligned view: the data axes no sliced
        # world axis reads.  A data axis that reaches no world axis at
        # all has no extent to keep, as before.
        coupling = transform.axis_coupling()
        return tuple(
            axis
            for axis in classification.retained_data_axes
            if coupling[:, axis].any()
        )
    # The snapped matrix, which the classifier called aligned.
    data_axis_of_world = {
        world_axis: data_axis
        for data_axis, world_axis in axis_correspondence(
            classification.effective_transform
        ).items()
    }
    return tuple(
        sorted(
            data_axis_of_world[axis] for axis in displayed if axis in data_axis_of_world
        )
    )


def _coupled_to_others(coupling: np.ndarray, data_axis: int) -> bool:
    """Whether *data_axis* shares a world row with another data axis.

    Its own world row is not coupling: a channel axis under a transform that
    rotates the spatial axes still maps to one world axis alone.
    """
    rows = np.flatnonzero(coupling[:, data_axis])
    return len(rows) > 1 or any(coupling[row].sum() > 1 for row in rows)


def _route_refusal_reason(
    family: str, decision: RouteDecision, projecting: bool = False
) -> str:
    """Why the route table refuses a raster view."""
    noun = _FAMILY_NOUN[family]
    if decision.reason is RouteRefusalReason.PULLBACK_WRONG_DIMENSION:
        # A slab over a 2D store meets it along a line too.
        if (decision.dimension or 0) < (3 if projecting else 2):
            return f"this view cuts the {noun} along a line; nothing to draw"
        return (
            f"this view's slice runs through {decision.dimension} data "
            f"dimensions of the {noun}; {noun}s can draw slices through a plane"
        )
    if decision.reason is RouteRefusalReason.VARYING_AXES_NOT_THREE:
        return (
            f"this view's slice runs through {decision.dimension} data axes of "
            f"the {noun}; {noun}s can draw slices through at most 3"
        )
    return (
        f"this view's slice through the {noun} is tilted along "
        f"{decision.dimension} sliced axes at once, which is not drawn"
    )


def _projection_refusal_reason(refusal: ProjectionRefusal) -> str:
    """Why a projecting image draws its plane instead."""
    if refusal.reason is ProjectionRefusalReason.MULTIPLE_AXES:
        return "projects over one axis only; drawing the slice"
    if refusal.reason is ProjectionRefusalReason.DISPLAYED_AXIS:
        return "cannot project along a displayed axis"
    return f"no world axis named {', '.join(refusal.axes)}"


def _undrawable_reason(family: str, alignment: SliceAlignment) -> str:
    """Why a view of *alignment* does not draw a visual of *family*."""
    noun = _FAMILY_NOUN[family]
    if alignment is SliceAlignment.OBLIQUE and family in _RASTER_FAMILIES:
        return (
            f"this view's slice cuts the {noun} at an angle (its transform is "
            f"OBLIQUE here); {noun}s can be shown in 3D, or in a 2D view whose "
            f"slice is not tilted by the transform"
        )
    if alignment is SliceAlignment.OBLIQUE:
        return (
            f"this view's slice cuts the {noun} at an angle (its transform is "
            f"OBLIQUE here), which is not drawn for a {noun} yet"
        )
    return (
        f"moving this view's slice shifts the {noun} across the view (its "
        f"transform is {alignment.name} here), which is not drawn for a "
        f"{noun} yet"
    )


#: The pick event for each render-layer pick detail that is complete as
#: decoded.  Image and labels details are promoted first; see
#: ``CellierController._emit_pick_event``.
_PICK_EVENT_FOR_INFO: dict[type, type] = {
    PointsPickInfo: PointsPickEvent,
    LinesPickInfo: LinesPickEvent,
    MeshPickInfo: MeshPickEvent,
    GraphNodePickInfo: GraphPickEvent,
    GraphEdgePickInfo: GraphPickEvent,
    GaussianSplatPickInfo: GaussianSplatPickEvent,
}


_GAUSSIAN_SPLAT_OUTLINE = (
    "a Gaussian splat visual cannot be outlined: splats write no pick ids for the "
    "outline pass to read."
)

#: Rows of a localization hit that its pick event carries.
_PICK_ROWS = 1_000


class _RowsRequest(NamedTuple):
    """A read of the level 0 rows of a localization hit."""

    slice_request_id: UUID
    first_row: int
    row_count: int


def _pick_event_type(raw_pick: Any) -> type | None:
    """The public pick event type for a render-layer pick detail, if any."""
    from cellier.render.render_manager import (
        _ImageDisplayedDataCoord,
        _LabelsDisplayedDataCoord,
    )

    if isinstance(raw_pick, _ImageDisplayedDataCoord):
        return ImagePickEvent
    if isinstance(raw_pick, _LabelsDisplayedDataCoord):
        return LabelsPickEvent
    return _PICK_EVENT_FOR_INFO.get(type(raw_pick))


def _voxel_index(
    coordinate: tuple[float, ...], shape: tuple[int, ...]
) -> tuple[int, ...] | None:
    """``floor`` of every component, or ``None`` outside an array of *shape*."""
    if len(coordinate) != len(shape):
        return None
    index = tuple(int(np.floor(value)) for value in coordinate)
    if any(not 0 <= i < size for i, size in zip(index, shape, strict=True)):
        return None
    return index


def _level_voxel_index(
    coordinate: tuple[float, ...], store: Any, level: int
) -> tuple[int, ...] | None:
    """The voxel of pyramid *level* that holds a level-0 data point.

    *level* is 1-based (1 is the finest).  The rule is the one the shaders
    sample with (``level_mapping.wgsl``): with ``p = v - 0.5`` the point in
    centred level-0 coordinates, level voxel ``i`` is centred on
    ``p = s * i + t``, and the nearest voxel is ``floor((p - t) / s + 0.5)``.
    The index is clamped into the level, so a hit on the far face of a
    dilated coarse voxel still reads that voxel.

    Returns ``None`` when the store does not describe *level*.
    """
    k = level - 1
    scales, translations = store.level_scales, store.level_translations
    if not 0 <= k < min(len(scales), len(translations), len(store.level_shapes)):
        return None
    shape = store.level_shapes[k]
    if not len(coordinate) == len(shape) == len(scales[k]) == len(translations[k]):
        return None
    return tuple(
        min(max(int(np.floor((v - 0.5 - t) / s + 0.5)), 0), int(size) - 1)
        for v, s, t, size in zip(
            coordinate, scales[k], translations[k], shape, strict=True
        )
    )


def _image_pick_positions(
    visual: Any,
    coordinate: tuple[float, ...],
    raw_pick: Any,
    camera_type: str,
) -> tuple[tuple[float, ...], dict[int, tuple[float, ...]]]:
    """The reported coordinate and where to read each channel's value.

    By channel mode: no channel axis reads ``{0}``; single mode reads the
    drawn plane the coordinate already names; composite mode moves the
    channel component to the pick-buffer winner and reads every drawn channel
    on a 2D canvas, or only the winner on a 3D one.

    Returns
    -------
    coordinate : tuple[float, ...]
        The data coordinate to report.
    positions : dict[int, tuple[float, ...]]
        Channel index -> the data coordinate to read.
    """
    axis = getattr(visual, "channel_axis", None)
    if axis is None:
        return coordinate, {0: coordinate}
    if not visual.composite:
        return coordinate, {int(np.floor(coordinate[axis])): coordinate}
    drawn = tuple(raw_pick.drawn_channels)
    winner = raw_pick.channel_index
    if winner is None:
        if not drawn:
            return coordinate, {}
        winner = drawn[0]

    def at(channel: int) -> tuple[float, ...]:
        return tuple(
            channel + 0.5 if data_axis == axis else value
            for data_axis, value in enumerate(coordinate)
        )

    channels = (winner,) if camera_type == "3d" else drawn
    return at(winner), {channel: at(channel) for channel in channels}


def _visual_render_config(visual: BaseVisual) -> VisualRenderConfig:
    """Build the render settings one reslice passes for *visual*.

    Parameters
    ----------
    visual : BaseVisual
        The visual model.

    Returns
    -------
    VisualRenderConfig
        LOD settings from a multiscale visual's appearance, its backstop
        settings (``render_config.loading``), and ``slicing_enabled=False``
        for an image or mesh visual that draws nothing: hidden, or a
        composite image with no drawn channel.
    """
    slicing_enabled = not (
        isinstance(visual, _SKIP_WHEN_HIDDEN) and _draws_nothing(visual)
    )
    if isinstance(
        visual,
        (MultiscaleImageVisual, MultiscaleLabelVisual, MultiscaleGaussianSplatVisual),
    ):
        return VisualRenderConfig(
            settled_lod_bias=visual.appearance.settled_lod_bias,
            force_level=visual.appearance.force_level,
            frustum_cull=visual.appearance.frustum_cull,
            slicing_enabled=slicing_enabled,
            loading=visual.render_config.loading,
        )
    if isinstance(visual, (ImageVisual, LabelMemoryVisual)):
        # Read by the brick route only; the planar path ignores them.
        return VisualRenderConfig(
            settled_lod_bias=visual.appearance.settled_lod_bias,
            force_level=visual.appearance.force_level,
            slicing_enabled=slicing_enabled,
            loading=visual.render_config.loading,
        )
    return VisualRenderConfig(slicing_enabled=slicing_enabled)


# Context variable used by update_slice_indices / update_appearance_field to
# thread a caller-supplied source_id through the synchronous psygnal bridge.
# Default None means the bridge falls back to the controller's own ID.
_source_id_override: contextvars.ContextVar[UUID | None] = contextvars.ContextVar(
    "_source_id_override", default=None
)

# Parallel context variable for update_section_field / _make_section_handler.
_section_source_id_override: contextvars.ContextVar[UUID | None] = (
    contextvars.ContextVar("_section_source_id_override", default=None)
)

# Parallel context variable for update_aabb_field / _make_aabb_handler.
_aabb_source_id_override: contextvars.ContextVar[UUID | None] = contextvars.ContextVar(
    "_aabb_source_id_override", default=None
)

# Parallel context variable for update_background_field /
# _make_background_handler.  Background writes are unrelated to appearance
# writes, so they get their own variable rather than sharing one that an
# in-flight appearance write may already have set.
_background_source_id_override: contextvars.ContextVar[UUID | None] = (
    contextvars.ContextVar("_background_source_id_override", default=None)
)

# Parallel context variable for update_overlay_field / the overlay bridges.
# Overlays are neither visuals nor scenes, so they get their own variable.
_overlay_source_id_override: contextvars.ContextVar[UUID | None] = (
    contextvars.ContextVar("_overlay_source_id_override", default=None)
)


@dataclass
class _OverlayEntry:
    """The controller's record of one registered overlay.

    Attributes
    ----------
    model : CanvasOverlay or SceneOverlay
        The model-layer overlay, held in ``Canvas.overlays`` or
        ``Scene.overlays``.
    gfx : GFXCanvasOverlay or GFXSceneOverlay
        Its render-layer counterpart.
    kind : "canvas" or "scene"
        Which category it belongs to.
    owner_id : UUID
        The canvas (``kind="canvas"``) or scene (``kind="scene"``) holding it.
    scene_id : UUID
        The scene it is drawn in -- the owner itself for a scene overlay,
        the canvas's scene for a canvas overlay.  What a redraw is asked of.
    handlers : list[tuple]
        ``(signal, handler)`` psygnal connections, for teardown.
    appearance : object or None
        The appearance model the appearance bridge is attached to, so a
        wholesale replacement can move it.
    appearance_handler : Callable or None
        That bridge's handler.
    extent_key : tuple or None
        Scene overlays only: the ``(displayed_axes, bounds)`` last pushed to
        the render layer, so an unchanged scene rebuilds nothing.
    """

    model: Any
    gfx: Any
    kind: Literal["canvas", "scene"]
    owner_id: UUID
    scene_id: UUID
    handlers: list[tuple] = field(default_factory=list)
    appearance: Any = None
    appearance_handler: Callable | None = None
    extent_key: tuple | None = None


# Parallel context variable for ``render_config.loading`` changes, stamped on
# ``LoadingConfigChangedEvent`` (``set_loading_config``).
_loading_source_id_override: contextvars.ContextVar[UUID | None] = (
    contextvars.ContextVar("_loading_source_id_override", default=None)
)

# Parallel context variable for ``visual.clipping_planes`` changes, stamped
# on ``ClippingPlanesChangedEvent`` (``set_clipping_planes``).
_clipping_source_id_override: contextvars.ContextVar[UUID | None] = (
    contextvars.ContextVar("_clipping_source_id_override", default=None)
)

# The same for ``visual.render_planes`` changes, stamped on
# ``RenderPlanesChangedEvent`` (``set_render_planes``).
_render_planes_source_id_override: contextvars.ContextVar[UUID | None] = (
    contextvars.ContextVar("_render_planes_source_id_override", default=None)
)

# Parallel context variable for ``visual.lod`` changes, stamped on
# ``LodConfigChangedEvent`` (``set_lod_config``).
_lod_source_id_override: contextvars.ContextVar[UUID | None] = contextvars.ContextVar(
    "_lod_source_id_override", default=None
)

# Parallel context variable for the per-visual render settings (outline slot
# and placement, the occlusion tri-state, the labels selection).
_visual_render_source_id_override: contextvars.ContextVar[UUID | None] = (
    contextvars.ContextVar("_visual_render_source_id_override", default=None)
)

#: The message both halves of the pick_write conflict carry.  Outlines are a
#: screen-space post-process and the pick buffer is the only per-pixel
#: identity channel they have, so a visual that does not write pick resolves
#: to LUT entry 0 -- permanently inert -- and is silently not outlined.
_PICK_WRITE_REQUIRED = "outlines require pick_write=True."

#: Same mechanism for an ambient occlusion *exclusion*, which also has to
#: identify the visual per pixel.  An occlusion *inclusion* does not, which is
#: why the normal target is deliberately not gated on pick.
_AO_PICK_WRITE_REQUIRED = "ambient occlusion exclusions require pick_write=True."


class _RenderConfigRoute(NamedTuple):
    """How one render-config field reaches the GPU.

    Attributes
    ----------
    apply : Callable
        Called with ``(controller, new_value)`` after the model has been
        written.  Either forwards to a live setter on ``RenderManager`` or
        re-applies the whole section.
    recompiles : bool
        Whether changing this field recompiles a shader.  Not used to decide
        anything -- the apply route already handles it -- but it is the fact
        a GUI wants in a tooltip, and recording it beside the route is what
        keeps the two from drifting.
    """

    apply: Callable[[Any, Any], None]
    recompiles: bool = False


def _manager_setter(name: str) -> Callable[[Any, Any], None]:
    """Route a field to a live ``RenderManager`` property of *name*."""

    def _apply(controller, value) -> None:
        setattr(controller._render_manager, name, value)

    return _apply


def _nothing_to_push(_controller, _value) -> None:
    """Route a field whose config object the canvases read themselves."""


def _reapply_outline(controller, _value) -> None:
    """Route a field to a whole-section re-apply of the outline config."""
    controller._render_manager.apply_outline_config()


def _apply_palette(controller, value) -> None:
    """Re-apply the outline config, warning about slots the palette lost.

    A visual outlined in a slot the palette no longer reaches draws a
    transparent band -- the same failure as asking for a slot past the end,
    reached from the other direction.  Checked here rather than in a widget
    so it fires for ``render_config.outline.palette = [...]`` in a notebook
    just as it does for a button.
    """
    orphaned = controller.visuals_outlined_beyond(len(value))
    if orphaned:
        named = ", ".join(sorted(f"{name!r} (slot {slot})" for name, slot in orphaned))
        warnings.warn(
            f"the palette now holds {len(value)} entries, so these visuals "
            f"draw a transparent outline: {named}",
            RuntimeWarning,
            stacklevel=2,
        )
    controller._render_manager.apply_outline_config()


#: Every settable render-config field, and how it reaches the GPU.
#:
#: Keys are ``(section, dotted field)``.  A field absent from this table is
#: not settable through `CellierController.update_render_config_field`,
#: which is deliberate for two of them: ``OutlineLayerConfig.color`` exists on
#: the shared layer model but does nothing on the *selection* layer, whose
#: colour comes from the palette slot carried in the LUT.  Recording that here
#: once is what lets every GUI simply not draw a control for it.
_RENDER_CONFIG_ROUTES: dict[tuple[str, str], _RenderConfigRoute] = {
    # -- Outlines.  Thicknesses are shader template vars; the rest are
    # uniforms.  Both go through apply_outline_config, which knows which.
    ("outline", "enabled"): _RenderConfigRoute(_manager_setter("outline_enabled")),
    ("outline", "boundaries.enabled"): _RenderConfigRoute(
        _manager_setter("outline_boundaries_enabled")
    ),
    ("outline", "selection.enabled"): _RenderConfigRoute(
        _manager_setter("outline_selection_enabled")
    ),
    ("outline", "boundaries.inward_thickness"): _RenderConfigRoute(
        _reapply_outline, recompiles=True
    ),
    ("outline", "boundaries.outward_thickness"): _RenderConfigRoute(
        _reapply_outline, recompiles=True
    ),
    ("outline", "selection.inward_thickness"): _RenderConfigRoute(
        _reapply_outline, recompiles=True
    ),
    ("outline", "selection.outward_thickness"): _RenderConfigRoute(
        _reapply_outline, recompiles=True
    ),
    ("outline", "inner_thickness"): _RenderConfigRoute(
        _reapply_outline, recompiles=True
    ),
    ("outline", "boundaries.color"): _RenderConfigRoute(_reapply_outline),
    ("outline", "inner_color"): _RenderConfigRoute(_reapply_outline),
    ("outline", "palette"): _RenderConfigRoute(_apply_palette),
    # -- Ambient occlusion.
    ("ambient_occlusion", "enabled"): _RenderConfigRoute(
        _manager_setter("ambient_occlusion_enabled")
    ),
    ("ambient_occlusion", "n_samples"): _RenderConfigRoute(
        _manager_setter("ambient_occlusion_n_samples"), recompiles=True
    ),
    ("ambient_occlusion", "blur_radius"): _RenderConfigRoute(
        _manager_setter("ambient_occlusion_blur_radius"), recompiles=True
    ),
    ("ambient_occlusion", "radius"): _RenderConfigRoute(
        _manager_setter("ambient_occlusion_radius")
    ),
    ("ambient_occlusion", "auto_radius_fraction"): _RenderConfigRoute(
        _manager_setter("ambient_occlusion_auto_radius_fraction")
    ),
    ("ambient_occlusion", "bias"): _RenderConfigRoute(
        _manager_setter("ambient_occlusion_bias")
    ),
    ("ambient_occlusion", "strength"): _RenderConfigRoute(
        _manager_setter("ambient_occlusion_strength")
    ),
    ("ambient_occlusion", "power"): _RenderConfigRoute(
        _manager_setter("ambient_occlusion_power")
    ),
    # -- Temporal accumulation.
    ("temporal", "enabled"): _RenderConfigRoute(_manager_setter("temporal_enabled")),
    ("temporal", "blend_weight"): _RenderConfigRoute(
        _manager_setter("temporal_blend_weight")
    ),
    # -- Fewer canvas pixels while moving.  Each canvas reads the config before
    # every frame, so there is nothing to push.
    **{
        ("reduce_canvas_resolution_while_moving", field): _RenderConfigRoute(
            _nothing_to_push
        )
        for field in ("pixel_ratio", "camera_3d", "camera_2d", "dims")
    },
}

#: The sections ``update_render_config_field`` accepts.
RENDER_CONFIG_SECTIONS: tuple[str, ...] = (
    "outline",
    "ambient_occlusion",
    "temporal",
    "reduce_canvas_resolution_while_moving",
)

#: Every field ``update_render_config_field``'s per-visual twin accepts.
#:
#: ``outline_selected_labels`` is only meaningful on a labels visual -- every
#: other visual type is outlined as one silhouette -- so it is listed here but
#: rejected per visual at the call.
VISUAL_RENDER_FIELDS: tuple[str, ...] = (
    "outline.slot",
    "outline.placement",
    "ambient_occlusion",
    "outline_selected_labels",
    "outline_mode",
    "outline_depth_range",
    "pick_write",
)
"""``pick_write`` is here because both features depend on it.

It already has an outgoing event of its own (``PickWriteChangedEvent``), so a
widget driving it subscribes to that and writes through here -- which is why
setting it does *not* also emit ``VisualRenderChangedEvent``: one field, one
outgoing event.
"""


def _resolve_render_config_route(section: str, field: str) -> _RenderConfigRoute:
    """Return the route for one field, or raise with a suggestion.

    The annotation cannot enforce a closed vocabulary here, so the lookup
    does -- at the call, rather than as render-time silence.
    """
    route = _RENDER_CONFIG_ROUTES.get((section, field))
    if route is not None:
        return route
    if section not in RENDER_CONFIG_SECTIONS:
        close = difflib.get_close_matches(section, RENDER_CONFIG_SECTIONS, n=1)
        suggestion = f" Did you mean {close[0]!r}?" if close else ""
        raise ValueError(
            f"{section!r} is not a render config section.{suggestion} "
            f"Valid sections: {list(RENDER_CONFIG_SECTIONS)}."
        )
    valid = sorted(f for s, f in _RENDER_CONFIG_ROUTES if s == section)
    close = difflib.get_close_matches(field, valid, n=1)
    suggestion = f" Did you mean {close[0]!r}?" if close else ""
    raise ValueError(
        f"{field!r} is not a settable field of the {section!r} render config."
        f"{suggestion} Valid fields: {valid}."
    )


#: ``outline_mode`` -> the LUT ``kind`` that implements it, and whether the
#: visual's ``outline_depth_range`` is sent with it.  Spelled out rather than
#: tested against one mode, so a mode added to the model without an entry
#: here fails loudly instead of silently outlining as a silhouette.
_LABELS_OUTLINE_KINDS: dict[str, tuple[int, bool]] = {
    "per_label": (KIND_LABEL, False),
    "whole_object": (KIND_WHOLE_OBJECT, False),
    "all_boundaries": (KIND_LABEL_ALL, False),
    "depth_threshold": (KIND_LABEL_ALL, True),
}

#: The modes in which every band takes the colour of the visual's own slot,
#: so that the per-label selection is suppressed on the GPU.
_LABELS_SLOT_COLOUR_MODES: frozenset[str] = frozenset(
    {"all_boundaries", "depth_threshold"}
)

#: The render fields only a labels visual has.
_LABELS_ONLY_RENDER_FIELDS: frozenset[str] = frozenset(
    {"outline_selected_labels", "outline_mode", "outline_depth_range"}
)


def _atomic_add(method: Callable[..., Any]) -> Callable[..., Any]:
    """Make an ``add_*`` method leave no registration behind when it raises.

    See `CellierController._undo_registrations_on_failure`.
    """

    @functools.wraps(method)
    def add(self: CellierController, *args: Any, **kwargs: Any) -> Any:
        with self._undo_registrations_on_failure():
            return method(self, *args, **kwargs)

    return add


def _render_mode_for(displayed_axes: Sequence[int]) -> str:
    """The render mode a displayed-axes tuple selects: 3 axes is 3D, 2 is 2D."""
    return "3d" if len(displayed_axes) == 3 else "2d"


def _outline_kind(visual) -> int:
    """Return the LUT ``kind`` the outline pass should use for *visual*.

    ``kind`` is the shader's mode selector, and it decides two things at
    once: what the outline key is, and where the colour comes from.
    ``KIND_WHOLE_OBJECT`` keys on the pick id, so a region is one object.
    ``KIND_LABEL`` keys on the per-pixel label, so a region is one label and
    touching labels keep a band between them, coloured per label.
    ``KIND_LABEL_ALL`` keys on the label too but colours every one of them
    from the visual's own slot.

    Only a labels visual has a choice, and it makes it through
    ``outline_mode``.  Everything else is one object by construction.
    """
    from cellier.visuals._label_memory import BaseLabelsVisual

    if isinstance(visual, BaseLabelsVisual):
        return _LABELS_OUTLINE_KINDS[visual.outline_mode][0]
    return KIND_WHOLE_OBJECT


def _outline_depth_range(visual) -> tuple[float, float] | None:
    """Return the depth range the outline pass should use for *visual*.

    ``None`` unless the visual is a labels visual in a mode that draws depth
    bands: the range is a field of every labels visual and is sent only then.
    """
    from cellier.visuals._label_memory import BaseLabelsVisual

    if (
        isinstance(visual, BaseLabelsVisual)
        and _LABELS_OUTLINE_KINDS[visual.outline_mode][1]
    ):
        return tuple(visual.outline_depth_range)
    return None


def _check_outline_mode(outline_mode) -> None:
    """Raise unless *outline_mode* is a mode of the labels model.

    The labels model does not validate on assignment, so an unknown mode
    would otherwise be stored silently.
    """
    from typing import get_args

    from cellier.visuals._label_memory import OutlineMode

    valid = get_args(OutlineMode)
    if outline_mode not in valid:
        raise ValueError(
            f"outline_mode must be one of {list(valid)}; got {outline_mode!r}."
        )


def _default_placement(visual) -> str:
    """Return the default outline placement for one visual.

    ``"outward"`` for anything whose on-screen footprint is a few pixels
    wide by default -- lines, points, and graphs, whose nodes and edges are
    both ``"screen"``-spaced -- because an inward band twice the thickness
    of the thing it outlines consumes it entirely.  ``"inward"`` for
    everything else, so the region never appears to grow.
    """
    from cellier.visuals._graph_memory import GraphVisual
    from cellier.visuals._lines_memory import LinesVisual
    from cellier.visuals._points_memory import PointsVisual

    thin = (LinesVisual, PointsVisual, GraphVisual)
    return "outward" if isinstance(visual, thin) else "inward"


def _apply_render_settings(
    visual_model,
    *,
    outline=None,
    ambient_occlusion: bool | None = None,
    outline_selected_labels: dict[int, int] | None = None,
    pick_write: bool | None = None,
    outline_mode: str | None = None,
    outline_depth_range: tuple[float, float] | None = None,
):
    """Apply the screen-space render settings an ``add_*`` call carried.

    Written onto the model *before* ``add_visual`` registers it, so the
    values are already in place when ``_seed_visual_render`` pushes them to
    the render layer.  That ordering is what makes a visual added with an
    outline outlined on its first frame, and it is also what makes the
    warnings fire once, from the seed, rather than twice.
    """
    if outline is not None:
        visual_model.outline = outline
    if ambient_occlusion is not None:
        visual_model.ambient_occlusion = ambient_occlusion
    if outline_selected_labels is not None:
        visual_model.outline_selected_labels = dict(outline_selected_labels)
    if pick_write is not None:
        visual_model.pick_write = pick_write
    if outline_mode is not None:
        _check_outline_mode(outline_mode)
        visual_model.outline_mode = outline_mode
    if outline_depth_range is not None:
        from cellier.visuals._label_memory import validate_outline_depth_range

        # Checked here for the same reason as the mode.
        visual_model.outline_depth_range = validate_outline_depth_range(
            outline_depth_range
        )
    return visual_model


class CellierController:
    """The main class for constructing and controlling a cellier visualization.

    Wraps a ViewerModel (model layer) and a RenderManager (render layer) and
    performs the synchronization between both: scenes, visuals, canvases
    and data stores are added here, and changes to their models are
    forwarded to the renderer.  The convenience viewers (``Viewer``,
    ``OrthoViewer``) build one of these and expose it as ``controller``.

    Parameters
    ----------
    widget_parent : object or None
        Qt parent for the canvas widgets.  Only used by the ``"qt"`` gui;
        ignored otherwise.  Default None.
    render_config : RenderManagerConfig or None
        Render manager settings.  None uses the defaults.  The object is
        shared with ``model.render_config``, so later changes to it are
        saved with the model.
    gui : {"qt", "anywidget", "offscreen"}
        Toolkit for the render canvases: ``"qt"`` widgets (needs a
        ``QApplication``), ``"anywidget"`` for notebooks, or
        ``"offscreen"`` for headless rendering.  Default ``"qt"``.
    """

    def __init__(
        self,
        widget_parent: object | None = None,
        render_config: RenderManagerConfig | None = None,
        gui: GuiName = "qt",
    ) -> None:
        # gui selects the render canvas toolkit ("qt", "anywidget" or
        # "offscreen"); threaded
        # to CanvasView via add_canvas.  widget_parent is Qt-only and ignored
        # for the anywidget gui (notebook canvases have no Qt parent).
        self._gui = gui
        self._widget_parent = widget_parent
        # Before the first visual or canvas makes the GPU device.
        request_feature()
        self._model = ViewerModel(data=DataManager())
        self._render_manager = RenderManager(config=render_config)
        # Keep model.render_config pointing at the same object so runtime
        # mutations (e.g. camera_settle_threshold_s) are captured on serialize.
        self._model.render_config = self._render_manager._config
        # Reverse map: visual_model_id → scene_id (model layer mirror of render layer)
        self._visual_to_scene: dict[UUID, UUID] = {}
        # Reverse map: canvas_id → scene_id
        self._canvas_to_scene: dict[UUID, UUID] = {}
        # Forward map: scene_id → list[canvas_id]
        self._scene_to_canvases: dict[UUID, list[UUID]] = {}
        # Event buses
        self._id: UUID = uuid4()
        self._outgoing_events: EventBus = EventBus()
        self._incoming_events: EventBus = EventBus()
        # Cache of last-known displayed_axes per scene for change detection
        self._dims_cache: dict[UUID, tuple[int, ...]] = {}
        # Cache of last-known slice positions and thicknesses per scene.  A
        # move here rebuilds only the rendered -> world embedding, whose
        # constant column carries the slice position; the rendered system
        # itself is unchanged, which is what keeps axis ids stable across a
        # slider drag.
        self._slice_cache: dict[UUID, tuple] = {}
        # The last ``Scene.slider_axes`` emitted per scene.  Used only to
        # decide whether a model change moved the derived set and so needs a
        # ``SliderAxesChangedEvent``; nothing reads it as state.
        self._slider_axes_cache: dict[UUID, tuple[int, ...]] = {}
        # id -> coordinate system, for every system this session knows about:
        # the stored ones (world, per-level data) and the runtime ones
        # (rendered, visual).  Three transform methods -- map_bounding_box, then and
        # validate_against -- take system *objects* while a transform stores
        # only ids, so a lookup is required.  Deliberately a plain dict: no
        # edges, no path finding, no automatic composition.
        self._coordinate_systems: dict[UUID, CoordinateSystemType] = {}
        # canvas_id -> (rendered system, rendered -> world embedding).
        # Rebuilt when displayed_axes changes, including a pure reorder; only
        # the embedding is rebuilt when slice_indices or thickness moves.
        self._rendered: dict[
            UUID, tuple[RenderedCoordinateSystem, AffineTransform]
        ] = {}
        # (visual_id, render_mode) -> the space that visual's GPU geometry is
        # indexed in.  One per mode: a multiscale visual's 3D node is in
        # normalized proxy-box space and its 2D node in level-0 pixels.
        self._visual_spaces: dict[tuple[UUID, str], VisualCoordinateSystem] = {}
        # MaskedImage id -> (mode, retained axes, the value side's visual
        # system): the value store's placement, keyed by the MaskedImage's
        # own id since the value side has none.
        self._value_spaces: dict[
            UUID, tuple[str, tuple[int, ...], VisualCoordinateSystem]
        ] = {}
        # Canvases whose camera could not be fitted when their displayed
        # axes changed, because the scene was momentarily empty.  Drained
        # by ``_request_draw_for_scene`` once a reslice commits.
        self._canvases_awaiting_fit: set[UUID] = set()
        # render_modes registered per scene (determines which nodes visuals build)
        self._scene_render_modes: dict[UUID, set[Literal["2d", "3d"]]] = {}
        # Camera motion, one tracker per canvas.
        self._camera_driver = _InteractionDriver(
            lambda: self._render_manager.config.camera.settle_threshold_s,
            self._on_camera_transition,
        )
        # Canvas resizes, one tracker per canvas.  Not the camera's: nothing
        # the user would call a camera motion happened.
        self._resize_driver = _InteractionDriver(
            lambda: self._render_manager.config.camera.settle_threshold_s,
            self._on_resize_transition,
        )
        # Camera reslices detected inside a draw or a commit round, where
        # planning must not run: one task per scene on the loop, or, with no
        # loop, scenes resliced when the frame being drawn has rendered.
        self._camera_reslice_tasks: dict[UUID, asyncio.Task] = {}
        self._camera_reslices_after_draw: list[UUID] = []
        # Per scene: camera-sensitive visuals a scrub left planned coarse
        # because a camera of the scene was moving when it ended.  That
        # camera's end plans them in full.
        self._replan_on_camera_end: dict[UUID, set[UUID]] = {}
        # True while this controller emits the ``CameraChangedEvent`` of a
        # programmatic move, which it has already acted on.
        self._announcing_camera_move: bool = False
        # Dims scrubs, one tracker per scene.  Per scene: the visuals that
        # planned coarse during the current scrub, the sliced axes it has
        # moved, and, while ``update_slice_indices`` applies a tick,
        # whether that tick is interactive.
        self._dims_driver = _InteractionDriver(
            lambda: self._render_manager.config.scheduler.dims_settle_s,
            self._on_dims_transition,
        )
        self._replan_on_dims_end: dict[UUID, set[UUID]] = {}
        self._dims_scrub_axes: dict[UUID, set[int]] = {}
        self._dims_ticks: dict[UUID, bool] = {}
        # Plane drags, one tracker per visual.  ``_replan_on_plane_end`` holds
        # the visuals a drag left without a plan: the drag's end plans
        # them.
        self._plane_interaction_driver = _InteractionDriver(
            lambda: self._render_manager.config.scheduler.dims_settle_s,
            self._on_plane_transition,
        )
        self._replan_on_plane_end: set[UUID] = set()
        # Transform drags, one tracker per visual. ``_replan_on_transform_end``
        # holds the visuals a drag planned coarse or held: the drag's end
        # plans them.
        self._transform_interaction_driver = _InteractionDriver(
            lambda: self._render_manager.config.scheduler.dims_settle_s,
            self._on_transform_transition,
        )
        self._replan_on_transform_end: set[UUID] = set()
        # Render planes.  Per visual: whether a 3D view shows it in plane
        # mode, the render mode its channels share (to put a refused one
        # back), and whether it has been warned that a plane's axes are not
        # the displayed ones.
        self._plane_mode_shown: dict[UUID, bool] = {}
        self._channel_render_modes: dict[UUID, dict[int, str]] = {}
        # Image visuals whose channels' render modes are being set together
        # (``set_image_render_mode``): the one-mode rule is not checked
        # between the channels of the batch.
        self._render_mode_sync: set[UUID] = set()
        self._render_plane_axes_warned: set[UUID] = set()
        # Each visual's draw status in its scene's current view, and the
        # classification it came from, cached on (transform object,
        # displayed axes).
        self._draw_status: dict[UUID, DrawStatus] = {}
        self._classifications: dict[
            UUID, tuple[Any, tuple[int, ...], ViewClassification]
        ] = {}
        # Each raster visual's route in its 2D view, cached like the
        # classification, with the slice node's world axes (normal first),
        # the data axes they keep and the projection.
        self._slice_routes: dict[UUID, _RouteEntry] = {}
        # Visual id -> (axes, canvas id, rendered system) of a slice node's
        # own rendered system, kept while its axes and canvas are, so its
        # ids are stable across a scrub.
        self._slice_rendered: dict[
            UUID, tuple[tuple[int, int, int], UUID, RenderedCoordinateSystem]
        ] = {}
        # The transform each visual had before its latest assignment, to put
        # back when an assignment is refused.
        self._accepted_transforms: dict[UUID, Any] = {}
        # Canvas id -> (model, render overlay, handler) of show_draw_status.
        self._draw_status_overlays: dict[UUID, tuple[Any, Any, Any]] = {}
        # The plane gizmo of each canvas that has one: at most one per
        # canvas, on a clipping plane or a render plane.
        self._plane_gizmos: dict[UUID, PlaneGizmoController] = {}
        # Paint sessions that have not ended, or are still saving.
        self._paint_sessions: dict[UUID, AbstractPaintController] = {}
        # Called at the start of ``close``: what has the viewer on the screen
        # takes it off.
        self._close_callbacks: list[Callable[[], None]] = []
        # The source to stamp on the state event of a gizmo closed on
        # request, and whether one is being replaced (no event for the old).
        self._plane_gizmo_source: UUID | None = None
        self._plane_gizmo_replacing: bool = False
        # Reslices after store changes, capped per store at
        # ``SchedulerConfig.store_change_max_hz``: the loop time of the last
        # one, the trailing one waiting to run, and whether an extent change
        # is folded into it.
        self._store_reslice_at: dict[UUID, float] = {}
        self._store_reslice_tasks: dict[UUID, asyncio.Task] = {}
        self._store_reslice_extent: dict[UUID, bool] = {}
        # A target_bricks="surface" MaskedImage's re-plans: the loop time
        # of the last one and the one waiting.
        self._surface_replan_at: dict[UUID, float] = {}
        self._surface_replan_tasks: dict[UUID, asyncio.Task] = {}
        # The live ``on_pick`` subscriptions per canvas.  The render layer
        # extracts pick details for a canvas only while it has one.  Each
        # subscription leaves this set through its bus ``on_remove`` cleanup,
        # whichever route removes it.
        self._pick_subscriptions: dict[UUID, set[SubscriptionHandle]] = {}
        # Per scene, the handle of each pending readiness tracker
        # (`_notify_when_resliced`), so `remove_scene` can cancel them.
        self._readiness_trackers: dict[UUID, set[SubscriptionHandle]] = {}
        # The count per (canvas, pick event type): a pick event is built,
        # and image and labels values are read, only while its type has one.
        self._pick_event_counts: dict[tuple[UUID, type], int] = {}
        # In-flight asynchronous pick value reads: the ``move`` read per
        # canvas, which a newer pointer event cancels, and every read per
        # visual, which ``remove_visual`` cancels.
        self._move_pick_reads: dict[UUID, UUID] = {}
        self._pick_reads_by_visual: dict[UUID, set[UUID]] = {}
        # Stored psygnal bridge handlers keyed by visual_id.
        # Each entry is a list of (signal, handler) pairs.  psygnal
        # disconnect() requires the exact handler object; closures are not
        # equality-comparable by value, so references must be retained.
        # Storing the signal alongside the handler avoids branching on visual
        # type during teardown.
        self._visual_psygnal_handlers: dict[UUID, list[tuple]] = {}
        # Per image visual: the channel appearance handlers, rewired whenever
        # ``channels`` is replaced, and the model + handler of the ``single``
        # bridge, moved whenever ``single`` is replaced.
        self._channel_psygnal_handlers: dict[UUID, list[tuple]] = {}
        self._single_bridges: dict[UUID, tuple] = {}
        # Same bookkeeping for the scene-level dims bridge, so it can be
        # disconnected on teardown.  Without a record the handler -- which
        # closes over ``self`` -- keeps the whole controller reachable from
        # the scene's psygnal signal for the lifetime of the process.
        self._scene_psygnal_handlers: dict[UUID, list[tuple]] = {}
        # Per canvas: the handlers that apply camera-model assignments to the
        # live cameras, with the signal each is connected to.
        self._canvas_psygnal_handlers: dict[UUID, list[tuple]] = {}
        # The BackgroundAppearance object each scene's background bridge is
        # currently attached to, with its handler.  Needed to move the bridge
        # when the whole model is replaced (scene.background = ...), which
        # would otherwise leave the bridge listening to an orphaned object.
        self._scene_background_bridges: dict[UUID, tuple] = {}
        # Every registered overlay, canvas and scene alike, keyed by the
        # overlay model's id.
        self._overlays: dict[UUID, _OverlayEntry] = {}
        # Each registered store's ``data_changed`` connection, as
        # ``(signal, handler)``, keyed by store id -- for teardown.
        self._store_psygnal_handlers: dict[UUID, tuple] = {}
        # When True, transform-change handlers skip reslice_scene.  Managed
        # by the suppress_reslice context manager.  This is a flat boolean, so
        # nested suppress_reslice calls or concurrent async transform mutations
        # will interfere — use a depth counter if that ever becomes necessary.
        self._suppress_reslice: bool = False
        self._outgoing_events.subscribe(
            CameraChangedEvent,
            self._on_camera_changed,
            owner_id=self._id,
        )
        self._outgoing_events.subscribe(
            _CameraControllerEvent,
            self._on_camera_controller_event,
            owner_id=self._id,
        )
        self._outgoing_events.subscribe(
            FrameRenderedEvent,
            self._on_frame_rendered_run_reslices,
            owner_id=self._id,
        )
        self._outgoing_events.subscribe(
            CanvasSizeChangedEvent,
            self._on_canvas_size_changed,
            owner_id=self._id,
        )
        # A MaskedImage's surface target waits for its coarse mask.
        self._outgoing_events.subscribe(
            BackstopCompleteEvent,
            self._on_backstop_complete_surface,
            owner_id=self._id,
        )
        self._render_manager.connect_event_bus(self._outgoing_events)
        # Controller's own dims handler: reslice the affected scene.
        self._outgoing_events.subscribe(
            DimsChangedEvent,
            self._on_dims_changed_bus,
            owner_id=self._id,
        )
        # New data on the GPU is a content change like any other, and unlike
        # an appearance write nothing on this path asks for a frame.
        self._outgoing_events.subscribe(
            ResliceCompletedEvent,
            self._on_reslice_completed_redraw,
            owner_id=self._id,
        )
        # Subscribe to internal raw pointer events emitted by RenderManager.
        self._outgoing_events.subscribe(
            _CanvasRawPointerEvent,
            self._on_raw_pointer_event,
            owner_id=self._id,
        )
        # Incoming bus: GUI update events dispatched to update_* methods.
        self._incoming_events.subscribe(
            AppearanceUpdateEvent,
            self._on_appearance_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            DimsUpdateEvent,
            self._on_dims_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            DimsInteractionUpdateEvent,
            self._on_dims_interaction_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            SliderOverrideUpdateEvent,
            self._on_slider_override_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            AABBUpdateEvent,
            self._on_aabb_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            MeshSectionUpdateEvent,
            self._on_section_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            ChannelAppearanceUpdateEvent,
            self._on_channel_appearance_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            SingleAppearanceUpdateEvent,
            self._on_single_appearance_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            ImageCompositeUpdateEvent,
            self._on_image_composite_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            BackgroundUpdateEvent,
            self._on_background_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            OverlayUpdateEvent,
            self._on_overlay_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            RenderConfigUpdateEvent,
            self._on_render_config_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            VisualRenderUpdateEvent,
            self._on_visual_render_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            TrailUpdateEvent,
            self._on_trail_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            LoadingConfigUpdateEvent,
            self._on_loading_config_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            LodConfigUpdateEvent,
            self._on_lod_config_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            ClippingPlanesUpdateEvent,
            self._on_clipping_planes_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            RenderPlanesUpdateEvent,
            self._on_render_planes_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            PlaneGizmoUpdateEvent,
            self._on_plane_gizmo_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            GaussianSplatHighlightUpdateEvent,
            self._on_gaussian_splat_highlight_update,
            owner_id=self._id,
        )
        self._incoming_events.subscribe(
            GaussianSplatContrastFitUpdateEvent,
            self._on_gaussian_splat_contrast_fit,
            owner_id=self._id,
        )

    @property
    def incoming_events(self) -> EventBus:
        """Incoming event bus for GUI-driven model mutations.

        Emit any of the 21 request types in `cellier.events`
        (``AppearanceUpdateEvent``, ``DimsUpdateEvent``,
        ``ClippingPlanesUpdateEvent``, ...) onto this bus to request a model
        change.  The controller dispatches each event to the corresponding
        ``update_*`` method, preserving ``source_id`` end-to-end.
        """
        return self._incoming_events

    def set_widget_parent(self, parent: object) -> None:
        """Set the Qt parent for subsequently created canvas widgets.

        Only meaningful for a controller built with ``gui="qt"``; the
        anywidget and offscreen guis ignore the parent (their canvases are
        not laid out by a Qt parent).

        Parameters
        ----------
        parent : QWidget or None
            The parent of every canvas widget created after this call.
            ``None`` creates parentless widgets.
        """
        self._widget_parent = parent

    # ------------------------------------------------------------------
    # Construction class methods
    # ------------------------------------------------------------------

    @classmethod
    def from_model(
        cls,
        model: ViewerModel,
        widget_parent: QWidget | None = None,
        render_config: RenderManagerConfig | None = None,
        *,
        gui: GuiName = "qt",
    ) -> CellierController:
        """Construct a controller from a serialized ViewerModel.

        Iteratively adds all data stores, scenes, visuals, and canvases
        through the public API. The order is:

        1. Data stores  — registered before visuals reference them.
        2. Scenes       — registered with render_modes and lighting from model.
        3. Visuals      — added per scene; data stores must already be present.
        4. Canvases     — restored with their cameras: field of view,
                          clipping planes, controller ``enabled`` and, where
                          the model has one, the pose; see
                          `add_canvas_model`.

        The model does not record a GUI toolkit; pass the one to build the
        canvases with as *gui*.

        Parameters
        ----------
        model : ViewerModel
            A ViewerModel loaded from disk or constructed programmatically.
        widget_parent : QWidget or None
            Qt parent for canvas widgets. Defaults to None.
        render_config : RenderManagerConfig or None
            Render pipeline configuration. Defaults to None (uses defaults).
        gui : {"qt", "anywidget", "offscreen"}
            Toolkit for the restored canvases.  ``"qt"`` (the default) needs
            a ``QApplication``.

        Returns
        -------
        CellierController
        """
        controller = cls(
            widget_parent=widget_parent,
            render_config=render_config
            if render_config is not None
            else model.render_config,
            gui=gui,
        )

        # 1. Register all data stores.
        for store in model.data.stores.values():
            controller.add_data_store(store)

        # 2. Register all scenes (render_modes and lighting come from the model).
        for scene in model.scenes.values():
            controller.add_scene_model(scene)

        # 3. Add visuals per scene. Data stores are already registered in step 1.
        # The deserialized model's scene.visuals already contains the models.
        # Clear them first so _add_* helpers can re-append with proper wiring.
        for scene in model.scenes.values():
            visual_models = list(scene.visuals)
            scene.visuals.clear()
            for visual_model in visual_models:
                controller.add_visual(scene.id, visual_model)

        # 4. Restore canvases with camera state from the model.
        for scene in model.scenes.values():
            for canvas_model in scene.canvases.values():
                controller.add_canvas_model(scene.id, canvas_model)

        return controller

    @classmethod
    def from_file(
        cls,
        path: str | pathlib.Path,
        widget_parent: QWidget | None = None,
        render_config: RenderManagerConfig | None = None,
        *,
        gui: GuiName = "qt",
    ) -> CellierController:
        """Deserialize a ViewerModel from disk and construct a controller.

        See `from_model` for what is restored.

        Parameters
        ----------
        path : str or Path
            Path to a JSON file previously written by ``to_file``.
        widget_parent : QWidget or None
            Qt parent for canvas widgets.
        render_config : RenderManagerConfig or None
            Render pipeline configuration.
        gui : {"qt", "anywidget", "offscreen"}
            Toolkit for the restored canvases.  Default ``"qt"``.

        Returns
        -------
        CellierController
        """
        model = ViewerModel.from_file(path)
        return cls.from_model(
            model,
            widget_parent=widget_parent,
            render_config=render_config,
            gui=gui,
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_file(self, path: str | pathlib.Path) -> None:
        """Serialize the current model state to a JSON file.

        Parameters
        ----------
        path : str or pathlib.Path
            The file to write; overwritten if it exists.  Read it back with
            `from_file`.
        """
        self._model.to_file(path)

    def to_model(self) -> ViewerModel:
        """Return a copy of the current model state."""
        return self._model.model_copy(deep=True)

    # ------------------------------------------------------------------
    # Scene management
    # ------------------------------------------------------------------

    def add_scene_model(self, scene: Scene) -> Scene:
        """Register a pre-built Scene model with the controller.

        Used by ``from_model`` to restore scenes from a serialized
        ViewerModel, and called internally by ``add_scene``.

        Parameters
        ----------
        scene : Scene
            Pre-built scene model.

        Returns
        -------
        Scene
            The same object passed in.
        """
        self._model.scenes[scene.id] = scene
        self._scene_render_modes[scene.id] = scene.render_modes
        self._render_manager.add_scene(
            scene.id, lighting=scene.lighting, background=scene.background
        )
        self._scene_to_canvases[scene.id] = []
        self._wire_dims_model(scene)
        self._wire_scene_background(scene)
        # A scene restored from a serialized model arrives with its overlays
        # already in ``scene.overlays``; wire them without re-appending.
        for overlay in scene.overlays:
            self._check_new_overlay(overlay)
            self._register_scene_overlay(scene.id, overlay)
        self._outgoing_events.emit(
            SceneAddedEvent(source_id=self._id, scene_id=scene.id)
        )
        return scene

    def add_scene(
        self,
        *,
        name: str = "scene",
        displayed_axes: Sequence[AxisRef],
        coordinate_system: WorldAxesLike | None = None,
        render_modes: set[Literal["2d", "3d"]] | None = None,
        lighting: Literal["none", "default"] = "none",
        background: BackgroundAppearance | None = None,
    ) -> Scene:
        """Create a Scene from keyword arguments and register it.

        Parameters
        ----------
        name : str
            Human-readable scene name.
        displayed_axes : sequence of str or UUID
            The axes the scene displays first, in display order.  Two
            entries start the scene in 2D, three in 3D.  Each entry is an
            axis name or an axis id; an axis whose name another axis shares
            is given by id.  Any axis can be displayed, whatever its type.
        coordinate_system : WorldAxesLike or None
            The scene's world axes: a ``WorldCoordinateSystem``, or a sequence
            of ``Axis`` objects and/or ``(name, axis_type)`` pairs.  Axis
            types are stated, never inferred -- ``spatial_axes("z", "y", "x")``
            is the shorthand for an all-spatial world.  Defaults to a 3-axis
            spatial ``("z", "y", "x")`` world when ``None``.
        render_modes : set or None
            Which rendering modes visuals should support.  Defaults to
            ``{"2d", "3d"}``.
        lighting : "none" or "default"
            Pass ``"default"`` to add ambient/directional lights (required for
            ``MeshPhongAppearance``).
        background : BackgroundAppearance or None
            Background appearance for the scene.  ``None`` uses the model
            defaults (the cellier vertical gray gradient).

        Returns
        -------
        Scene
            The newly created and registered Scene.

        Raises
        ------
        TypeError
            If an entry of ``displayed_axes`` is neither a name nor an id.
        ValueError
            If ``displayed_axes`` does not have 2 or 3 entries, an entry
            names no axis or an ambiguous one, an axis is given twice, or
            ``render_modes`` does not include the mode the number of
            entries selects.
        """
        world = (
            world_coordinate_system(spatial_axes("z", "y", "x"))
            if coordinate_system is None
            else world_coordinate_system(coordinate_system)
        )
        ndim = world.ndim
        modes = render_modes if render_modes is not None else {"2d", "3d"}
        displayed = resolve_displayed_axes(world, displayed_axes, modes)
        # Every axis gets a position, displayed ones included.
        slice_indices = dict.fromkeys(range(ndim), 0.0)
        dims = DimsManager(
            world_coordinate_system=world,
            selection=AxisAlignedSelection(
                displayed_axes=displayed,
                slice_indices=slice_indices,
            ),
        )
        scene = Scene(
            name=name,
            dims=dims,
            render_modes=modes,
            lighting=lighting,
            background=background if background is not None else BackgroundAppearance(),
        )
        return self.add_scene_model(scene)

    # ------------------------------------------------------------------
    # Data store management
    # ------------------------------------------------------------------

    def add_data_store(self, data_store: BaseDataStore) -> BaseDataStore:
        """Register a data store and return it.

        Parameters
        ----------
        data_store : BaseDataStore
            The store to register.

        Returns
        -------
        BaseDataStore
            The same object passed in.
        """
        self._model.data.stores[data_store.id] = data_store
        self._register_coordinate_systems(*data_store.data_coordinate_systems)
        self._wire_data_store(data_store)
        return data_store

    def _wire_data_store(self, data_store: BaseDataStore) -> None:
        """Relay *data_store*'s change announcements (``_on_store_changed``).

        Idempotent for the same store object; a different object registered
        under the same id replaces the old connection.
        """
        existing = self._store_psygnal_handlers.get(data_store.id)
        if existing is not None:
            signal, handler = existing
            if signal is data_store.data_changed:
                return
            signal.disconnect(handler)
        store_id = data_store.id

        def _on_data_changed(change: StoreChange) -> None:
            self._on_store_changed(store_id, change)

        data_store.data_changed.connect(_on_data_changed)
        self._store_psygnal_handlers[store_id] = (
            data_store.data_changed,
            _on_data_changed,
        )

    @contextmanager
    def _undo_registrations_on_failure(self) -> Generator[None, None, None]:
        """Unregister the stores and coordinate systems a failed add registered.

        An add registers its store and the store's coordinate systems before
        it checks the visual and builds its render objects, so any of those
        can refuse the visual after the store is in.  If the body raises,
        every store it registered is removed again (as `remove_data_store`
        would), unless a visual already reads it, and every coordinate system
        it registered is forgotten, unless it belongs to a store that stays
        registered.  Stores and systems registered before the body ran stay.
        The store object keeps the coordinate systems it was given, so a
        transform built against them still works when the add is retried.
        """
        stores_before = set(self._model.data.stores)
        systems_before = set(self._coordinate_systems)
        try:
            yield
        except BaseException:
            read = {
                store_id
                for scene in self._model.scenes.values()
                for visual in scene.visuals
                for store_id in visual_store_ids(visual)
            }
            added = [
                store_id
                for store_id in self._model.data.stores
                if store_id not in stores_before and store_id not in read
            ]
            for store_id in added:
                self._model.data.stores.pop(store_id)
                connection = self._store_psygnal_handlers.pop(store_id, None)
                if connection is not None:
                    connection[0].disconnect(connection[1])
            # A registered store keeps its systems registered, including
            # ones the body gave it (a bare store has none until added).
            kept = systems_before | {
                system.id
                for store in self._model.data.stores.values()
                for system in store.data_coordinate_systems
            }
            self._forget_coordinate_systems(
                *(
                    system
                    for system_id, system in list(self._coordinate_systems.items())
                    if system_id not in kept
                )
            )
            raise

    def _store_readers(self, store_id: UUID) -> list[tuple[UUID, Any]]:
        """``(scene_id, visual)`` for every placed visual reading *store_id*."""
        return [
            (scene_id, visual)
            for scene_id, scene in self._model.scenes.items()
            for visual in scene.visuals
            if store_id in visual_store_ids(visual)
            and visual.id in self._visual_to_scene
        ]

    def _on_store_changed(self, store_id: UUID, change: StoreChange) -> None:
        """React to a store announcing that its data changed.

        For an ``"extent"`` change, first refresh what is derived from the
        store's extent: the render layer's per-visual extents (the
        out-of-domain slice check) and the scene overlays of every scene
        showing the store.  Then announce the change on the bus and
        invalidate the GPU bricks the chunk scheduler read from the store,
        both at once: the scheduler reads what is still wanted again.
        Finally, for an ``"extent"`` change, reslice the visuals reading the
        store, so a caller that changes a store need not reslice by hand,
        at most ``SchedulerConfig.store_change_max_hz`` times a second
        per store (`_request_store_reslice`).
        """
        readers = [
            (scene_id, visual.id) for scene_id, visual in self._store_readers(store_id)
        ]
        if change.kind == "extent":
            for scene_id, visual_id in readers:
                self._render_manager.refresh_visual_axis_extents(visual_id)
                self._refresh_brick_source(scene_id, visual_id)
            for scene_id in dict.fromkeys(scene_id for scene_id, _ in readers):
                self._on_scene_box_changed(scene_id)
            event: Any = DataStoreMetadataChangedEvent(
                source_id=self._id, data_store_id=store_id
            )
        else:
            event = DataStoreContentsChangedEvent(
                source_id=self._id, data_store_id=store_id, regions=change.regions
            )
        self._outgoing_events.emit(event)
        if change.kind == "contents":
            # An in-memory Gaussian splat visual uploaded the frame as the event
            # went by; nothing replans, so ask for the frame to be drawn here.
            for scene_id in dict.fromkeys(
                scene_id
                for scene_id, visual in self._store_readers(store_id)
                if isinstance(visual, GaussianSplatVisual)
            ):
                self._request_draw_for_scene(scene_id)
        # Bricks already on the GPU were read before the change: drop the
        # ones it touches (all of them without regions) so the reslice below
        # fetches them again rather than finding them resident.
        self._render_manager.invalidate_store(store_id, change.regions)
        extent = change.kind == "extent"
        if extent or any(
            self._surface_reads_mask(visual, store_id)
            for _, visual in self._store_readers(store_id)
        ):
            # A contents change replans nothing else, so it schedules no
            # reslice at all.
            self._request_store_reslice(store_id, extent=extent)

    def _request_store_reslice(self, store_id: UUID, *, extent: bool) -> None:
        """Reslice *store_id*'s readers, rate-capped.

        The first change after a quiet interval reslices at once.  Changes
        inside the interval fold into one trailing reslice at its end, so a
        store streaming frames at any rate costs at most
        ``store_change_max_hz`` plans a second.  Invalidation is not
        deferred: it already ran, so nothing stale is drawn meanwhile.
        """
        self._store_reslice_extent[store_id] = (
            self._store_reslice_extent.get(store_id, False) or extent
        )
        if store_id in self._store_reslice_tasks:
            return  # the trailing reslice picks this change up
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No event loop: nothing to coalesce with.
            self._reslice_store_readers(store_id)
            return
        interval = 1.0 / self._render_manager.config.scheduler.store_change_max_hz
        last = self._store_reslice_at.get(store_id)
        wait = 0.0 if last is None else last + interval - loop.time()
        if wait <= 0.0:
            self._reslice_store_readers(store_id)
            return
        _SCHEDULER_LOGGER.info(
            "store_change  store=%s: reslice deferred %.0f ms (rate cap)",
            store_id,
            wait * 1000,
        )
        self._store_reslice_tasks[store_id] = loop.create_task(
            self._store_reslice_after(store_id, wait)
        )

    async def _store_reslice_after(self, store_id: UUID, wait: float) -> None:
        await asyncio.sleep(wait)
        self._store_reslice_tasks.pop(store_id, None)
        self._reslice_store_readers(store_id)

    def _reslice_store_readers(self, store_id: UUID) -> None:
        """Reslice the visuals reading *store_id* after a change.

        Every visual loads through the chunk scheduler, so a ``"contents"``
        change needs no new plan: invalidation already requeued what each
        visual wants, and the scheduler reads it again.  Only an
        ``"extent"`` change, which can change what should be planned,
        replans the readers -- and a ``MaskedImage`` whose surface target is
        planned from the changed mask store, for either kind.
        """
        extent = self._store_reslice_extent.pop(store_id, False)
        try:
            self._store_reslice_at[store_id] = asyncio.get_running_loop().time()
        except RuntimeError:
            pass
        _SCHEDULER_LOGGER.info(
            "store_change  store=%s kind=%s: reslicing readers",
            store_id,
            "extent" if extent else "contents",
        )
        for _scene_id, visual in self._store_readers(store_id):
            if not extent and not self._surface_reads_mask(visual, store_id):
                continue
            self.reslice_visual(visual.id)

    # -- target_bricks="surface" -----------------------------------------------

    def _on_backstop_complete_surface(self, event: BackstopCompleteEvent) -> None:
        """Re-plan a MaskedImage whose surface target waited for this backstop.

        The scheduler can report a backstop from inside a plan (one already
        resident), so the re-plan runs as a task, never in this callback.
        """
        scene_manager = self._render_manager._scenes.get(event.scene_id)
        if scene_manager is None:
            return
        try:
            gfx_visual = scene_manager.get_visual(event.visual_id)
        except KeyError:
            return
        if isinstance(gfx_visual, GFXMaskedImageVisual) and (
            gfx_visual.settle_surface()
        ):
            self._queue_surface_replan(event.visual_id, capped=False)

    def _on_surface_field(self, visual_id: UUID, field_name: str) -> None:
        """Re-plan a 3D surface target after a threshold or thickness change."""
        if field_name not in _SURFACE_PLAN_FIELDS:
            return
        scene_id = self._visual_to_scene.get(visual_id)
        visual = None if scene_id is None else self._get_visual_model(visual_id)
        if (
            not isinstance(visual, MaskedImageVisual)
            or visual.appearance.target_bricks != "surface"
            or scene_id is None
        ):
            return
        displayed = self._dims_state_for_scene(scene_id).selection.displayed_axes
        if len(displayed) != 3:
            return  # 2D plans no surface filter
        self._queue_surface_replan(visual_id, capped=True)

    def _queue_surface_replan(self, visual_id: UUID, *, capped: bool) -> None:
        """Re-plan *visual_id*, at most ``SURFACE_REPLAN_MAX_HZ`` when *capped*.

        Uncapped, the re-plan still runs as a task (it is asked for from a
        scheduler callback); with no running loop it runs at once.
        """
        if visual_id in self._surface_replan_tasks:
            return  # the waiting re-plan picks this change up
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._surface_replan(visual_id)
            return
        wait = 0.0
        if capped:
            last = self._surface_replan_at.get(visual_id)
            interval = 1.0 / SURFACE_REPLAN_MAX_HZ
            wait = 0.0 if last is None else last + interval - loop.time()
            if wait <= 0.0:
                self._surface_replan(visual_id)
                return
        self._surface_replan_tasks[visual_id] = loop.create_task(
            self._surface_replan_after(visual_id, max(wait, 0.0))
        )

    async def _surface_replan_after(self, visual_id: UUID, wait: float) -> None:
        await asyncio.sleep(wait)
        self._surface_replan_tasks.pop(visual_id, None)
        self._surface_replan(visual_id)

    def _surface_replan(self, visual_id: UUID) -> None:
        if visual_id not in self._visual_to_scene:
            return
        try:
            self._surface_replan_at[visual_id] = asyncio.get_running_loop().time()
        except RuntimeError:
            pass
        self.reslice_visual(visual_id)

    @staticmethod
    def _surface_reads_mask(visual: Any, store_id: UUID) -> bool:
        """Whether *visual* plans a surface target from *store_id*.

        Its coarse mask is forgotten when the mask store changes, so even a
        contents change re-plans it: the target waits for the new backstop.
        """
        return (
            isinstance(visual, MaskedImageVisual)
            and visual.appearance.target_bricks == "surface"
            and UUID(str(visual.data_store_id)) == UUID(str(store_id))
        )

    def _deferred_reslice_tasks(self) -> list[asyncio.Task]:
        """Reslices still to come: interaction ends, queued and store-change ones.

        The stillness timers of dims scrubs, transform drags and camera
        motions, canvas resizes, camera reslices queued from a draw, and
        rate-capped store-change reslices.
        Quiescence helpers (``convenience.capture``, the test drains) await
        these before waiting on the loaders, or they would see an idle
        scheduler while a reslice is still to come.
        """
        return [
            *self._dims_driver.tasks(),
            *self._transform_interaction_driver.tasks(),
            *self._camera_driver.tasks(),
            *self._resize_driver.tasks(),
            *(
                task
                for tasks in (
                    self._camera_reslice_tasks,
                    self._store_reslice_tasks,
                    self._surface_replan_tasks,
                )
                for task in tasks.values()
                if not task.done()
            ),
        ]

    # ------------------------------------------------------------------
    # Visual management — public API
    # ------------------------------------------------------------------

    @_atomic_add
    def add_visual(
        self,
        scene_id: UUID,
        visual_model: VisualType,
        data_store: BaseDataStore | None = None,
    ) -> VisualType:
        """Register a pre-built visual model with a scene.

        This is the canonical construction path used by ``from_model``.
        All typed convenience methods (``add_image``, ``add_mesh``, etc.)
        delegate to this method internally.

        Parameters
        ----------
        scene_id : UUID
            ID of an existing scene.
        visual_model : VisualType
            Pre-built visual model. Its ``data_store_id`` must already be
            registered via ``add_data_store``, or ``data_store`` must be
            passed explicitly.
        data_store : BaseDataStore or None
            If provided, register the store first (no-op if already present),
            then use it. If ``None``, the store is looked up by
            ``visual_model.data_store_id``; a ``KeyError`` is raised if not
            found.  If the add raises, a store it registered is unregistered
            again: a refused visual leaves nothing behind.

        Returns
        -------
        VisualType
            The same visual_model passed in.

        Raises
        ------
        KeyError
            If ``data_store`` is None and ``visual_model.data_store_id`` is not
            registered.
        TypeError
            If the visual type is not recognized.
        """
        if data_store is not None:
            if data_store.id not in self._model.data.stores:
                self._model.data.stores[data_store.id] = data_store
                self._wire_data_store(data_store)
        else:
            data_store = self._model.data.stores[UUID(visual_model.data_store_id)]

        # Before any GFX object is built: the store must be able to say what
        # its axes are, because everything downstream -- the data -> world
        # transform, the visual space, the region pull-back -- is addressed
        # by axis id.
        self._ensure_data_coordinate_systems(scene_id, data_store, visual_model)
        self._check_clipping_planes(visual_model, visual_model.clipping_planes)
        world = self._model.scenes[scene_id].dims.world_coordinate_system
        supplied = getattr(visual_model, "transform", None)
        if supplied is None:
            visual_model.transform = default_data_to_world(
                data_store.data_coordinate_system, world
            )
        self._check_transform_assignable(
            scene_id, visual_model, visual_model.transform, data_store
        )
        if isinstance(visual_model, _PLANE_VISUALS):
            self._check_render_planes(
                visual_model, visual_model.render_planes, scene_id=scene_id
            )
        if isinstance(visual_model, BaseImageVisual):
            self._check_image_axes(scene_id, visual_model)

        # Before the multiscale branch: a MaskedImage is a multiscale image.
        if isinstance(visual_model, MaskedImageVisual):
            return self._add_masked_image_visual(scene_id, visual_model)
        if isinstance(visual_model, MultiscaleImageVisual):
            return self._add_multiscale_image_visual(scene_id, visual_model)
        elif isinstance(visual_model, ImageVisual):
            return self._add_image_visual(scene_id, visual_model)
        elif isinstance(visual_model, MultiscaleLabelVisual):
            return self._add_multiscale_label_visual(scene_id, visual_model)
        elif isinstance(visual_model, LabelMemoryVisual):
            return self._add_label_memory_visual(scene_id, visual_model)
        elif isinstance(visual_model, PointsVisual):
            return self._add_points_visual(scene_id, visual_model)
        elif isinstance(visual_model, LinesVisual):
            return self._add_lines_visual(scene_id, visual_model)
        elif isinstance(visual_model, BaseMeshVisual):
            return self._add_mesh_visual(scene_id, visual_model)
        elif isinstance(visual_model, GraphVisual):
            return self._add_graph_visual(scene_id, visual_model)
        elif isinstance(visual_model, MultiscaleGaussianSplatVisual):
            return self._add_gaussian_splat_visual(scene_id, visual_model)
        elif isinstance(visual_model, GaussianSplatVisual):
            return self._add_gaussian_splat_memory_visual(scene_id, visual_model)
        else:
            raise TypeError(
                f"Unrecognized visual type {type(visual_model)!r}. "
                "Register a handler in add_visual."
            )

    @_atomic_add
    def add_image(
        self,
        data: ImageMemoryStore,
        scene_id: UUID,
        appearance: InMemoryImageAppearance | None = None,
        name: str = "image",
        *,
        single: InMemoryImageSingleAppearance | None = None,
        channel_axis: int | None = None,
        composite: bool = False,
        channels: dict[int, InMemoryImageChannelAppearance] | None = None,
        max_channels: int = 4,
        transform: AffineTransform | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_planes: Sequence[RenderPlane] = (),
        render_config: InMemoryImageRenderConfig | None = None,
    ) -> ImageVisual:
        """Add an in-memory image visual to a scene.

        One visual draws the image single-channel or composited:
        ``composite`` picks the mode, ``single`` is the appearance single
        mode draws with, and ``channels`` the per-channel appearances
        composite mode draws with.

        Parameters
        ----------
        data : ImageMemoryStore
            The backing data store.
        scene_id : UUID
            ID of an existing scene.
        appearance : InMemoryImageAppearance or None
            Shared by both modes.  ``None`` uses the defaults.
        name : str
            Human-readable label. Default ``"image"``.
        single : InMemoryImageSingleAppearance or None
            Single mode's appearance.  ``None`` uses the defaults.
        channel_axis : int or None
            The data axis a composite draws channels along.  It must map to a
            world axis.  ``None`` (default) gives an image with no channels.
        composite : bool
            Start in composite mode.  Requires *channel_axis*.
        channels : dict[int, InMemoryImageChannelAppearance] or None
            Composite mode's per-channel appearances.  ``None`` is none.
        max_channels : int
            The most channels the visual may hold.  Default 4.
        transform : AffineTransform or None
            The ``data -> world`` transform.  ``None`` (default) is the
            identity between the store's level-0 system and the world.
        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic.
        pick_write : bool
            Whether the visual writes to the pick buffer.  Default ``True``.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.
        render_planes : Sequence[RenderPlane]
            The planes the visual draws its data on in a 3D view while its
            render mode is ``"plane"``, in the scene's world space; at most
            four.  Build them from the scene's world coordinate system
            (``RenderPlane.from_point_normal``).  They can be changed later
            with `set_render_planes`.  Default none.
        render_config : InMemoryImageRenderConfig or None
            The GPU configuration of the brick route, which draws a tilted
            2D view of the image.  ``None`` uses the defaults.

        Returns
        -------
        ImageVisual

        Raises
        ------
        ValueError
            If *composite* is set without *channel_axis*, if *channel_axis*
            maps to no world axis, if the composited axis is displayed, or if
            *channels* has more than *max_channels* entries.
        """
        visual_model = ImageVisual(
            clipping_planes=clipping_planes,
            render_planes=render_planes,
            name=name,
            data_store_id=str(data.id),
            appearance=appearance
            if appearance is not None
            else InMemoryImageAppearance(),
            single=single if single is not None else InMemoryImageSingleAppearance(),
            channel_axis=channel_axis,
            composite=composite,
            channels=dict(channels or {}),
            max_channels=max_channels,
            transform=self._prepare_transform(scene_id, data, transform),
            render_config=render_config
            if render_config is not None
            else InMemoryImageRenderConfig(),
        )
        self._check_image_axes(scene_id, visual_model)
        _apply_render_settings(
            visual_model,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
        )
        return self.add_visual(scene_id, visual_model, data_store=data)

    @_atomic_add
    def add_labels(
        self,
        data: LabelMemoryStore,
        scene_id: UUID,
        appearance: BaseLabelsAppearance | None = None,
        name: str = "labels",
        transform: AffineTransform | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        outline_selected_labels: dict[int, int] | None = None,
        outline_mode: OutlineMode = "per_label",
        outline_depth_range: tuple[float, float] | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_planes: Sequence[RenderPlane] = (),
        render_config: InMemoryLabelRenderConfig | None = None,
    ) -> LabelMemoryVisual:
        """Add an in-memory label visual to a scene.

        Parameters
        ----------
        data : LabelMemoryStore
            Backing label store (int8, int16 or int32).
        scene_id : UUID
            ID of an existing scene.
        appearance : BaseLabelsAppearance or None
            Appearance parameters. Defaults to InMemoryLabelsAppearance().
        name : str
            Human-readable label. Default ``"labels"``.
        transform : AffineTransform or None
            Data-to-world transform. Defaults to identity when None.

        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled;
            see `outline_enabled`.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        pick_write : bool
            Whether the visual writes to the pick buffer.  ``True`` (default)
            makes it pickable.  ``False`` keeps it out -- say, a volume drawn
            over outlined visuals, whose pick ids would otherwise erase their
            outlines.  Outlines and ambient-occlusion exclusions are both
            derived from the pick buffer, so turning it off stops them on
            this visual; asking for an outline as well turns it back on,
            with a warning.
        outline_selected_labels : dict[int, int] or None
            Maps a label value to the palette slot the selection layer
            draws it in.  ``None`` (default) selects no label, so an
            outlined labels visual shows boundaries only.
        outline_mode : str
            How the labels are outlined: ``"per_label"``, ``"whole_object"``,
            ``"all_boundaries"`` or ``"depth_threshold"``.  ``"per_label"``
            (default) outlines the label values in
            ``outline_selected_labels``, each in its own slot's colour.
            ``"whole_object"`` outlines the volume as one silhouette and
            ``"all_boundaries"`` every label's boundary, both in the colour
            of the ``outline`` slot.  ``"depth_threshold"`` is
            ``"all_boundaries"`` and also a line where one part of a label
            passes in front of another part of the same label.
        outline_depth_range : tuple[float, float] or None
            ``(start, solid)`` of the depth lines of ``"depth_threshold"``
            mode, as fractions of the distance from the camera: a jump in
            depth of ``start`` is where a line begins and from ``solid`` up
            it is drawn in full.  ``None`` (default) keeps the model's
            default, ``(0.01, 0.06)``.  No effect in the other modes.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.
        render_planes : Sequence[RenderPlane]
            The planes the visual draws its data on in a 3D view while its
            render mode is ``"plane"``, in the scene's world space; at most
            four.  Build them from the scene's world coordinate system
            (``RenderPlane.from_point_normal``).  They can be changed later
            with `set_render_planes`.  Default none.
        render_config : InMemoryLabelRenderConfig or None
            The GPU configuration of the brick route, which draws a tilted
            2D view of the labels.  ``None`` uses the defaults.

        Returns
        -------
        LabelMemoryVisual
        """
        if appearance is None:
            from cellier.visuals._label_memory import InMemoryLabelsAppearance

            appearance = InMemoryLabelsAppearance()

        resolved_transform = self._prepare_transform(scene_id, data, transform)
        visual_model = LabelMemoryVisual(
            clipping_planes=clipping_planes,
            render_planes=render_planes,
            name=name,
            data_store_id=str(data.id),
            appearance=appearance,
            transform=resolved_transform,
            render_config=render_config
            if render_config is not None
            else InMemoryLabelRenderConfig(),
        )
        _apply_render_settings(
            visual_model,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
            outline_selected_labels=outline_selected_labels,
            outline_mode=outline_mode,
            outline_depth_range=outline_depth_range,
        )
        return self.add_visual(scene_id, visual_model, data_store=data)

    @_atomic_add
    def add_mesh(
        self,
        data: MeshMemoryStore,
        scene_id: UUID,
        appearance: MeshAppearance,
        name: str = "mesh",
        transform: AffineTransform | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        section: MeshSectionConfig | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> MeshVisual:
        """Add a mesh visual to a scene.

        Parameters
        ----------
        data : MeshMemoryStore
            In-memory mesh.  Normals are always computed from the faces (the
            store has no normals field); indices are coerced to int32.
        scene_id : UUID
            ID of an existing scene.
        appearance : MeshFlatAppearance | MeshPhongAppearance
            Appearance.  Use MeshPhongAppearance with ``lighting="default"``
            on the scene for shaded rendering.
        name : str
            Human-readable label.  Default ``"mesh"``.
        transform : AffineTransform or None
            Data-to-world transform for this visual. Defaults to identity when
            ``None``.

        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled;
            see `outline_enabled`.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        pick_write : bool
            Whether the visual writes to the pick buffer.  ``True`` (default)
            makes it pickable.  ``False`` keeps it out -- say, a volume drawn
            over outlined visuals, whose pick ids would otherwise erase their
            outlines.  Outlines and ambient-occlusion exclusions are both
            derived from the pick buffer, so turning it off stops them on
            this visual; asking for an outline as well turns it back on,
            with a warning.
        section : MeshSectionConfig or None
            How the mesh is drawn in a 2D view: the outline and fill of its
            cross-section, and whether the cut is the slice plane
            (``mode="cut"``) or the scene's slab (``mode="slab"``).
            ``None`` (default) is an outline and a fill of the cut.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        MeshVisual
        """
        resolved_transform = self._prepare_transform(scene_id, data, transform)
        visual_model = MeshVisual(
            clipping_planes=clipping_planes,
            name=name,
            data_store_id=str(data.id),
            appearance=appearance,
            transform=resolved_transform,
            **({} if section is None else {"section": section}),
        )
        _apply_render_settings(
            visual_model,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
        )
        return self.add_visual(scene_id, visual_model, data_store=data)

    @_atomic_add
    def add_multiscale_mesh(
        self,
        data: MultiscaleMeshStore,
        scene_id: UUID,
        appearance: MeshAppearance,
        name: str = "mesh",
        transform: AffineTransform | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        section: MeshSectionConfig | None = None,
        lod: GeometryLodConfig | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> MultiscaleMeshVisual:
        """Add a mesh with levels of detail to a scene.

        Two levels are kept loaded: the finest, and one coarse level.  When
        the position changes the coarse level is read first, so the mesh is
        back on screen sooner, and the finest replaces it when it has
        loaded.  A pick reports which level was drawn
        (``MeshPickInfo.level``, 0 the finest).  The bounding box and a
        camera fit use the finest level's extent.

        Parameters
        ----------
        data : MultiscaleMeshStore
            The mesh's levels, finest first.  A store of one level loads as
            a plain mesh.
        scene_id : UUID
            ID of an existing scene.
        appearance : MeshFlatAppearance | MeshPhongAppearance
            Appearance, shared by both levels.  Use MeshPhongAppearance with
            ``lighting="default"`` on the scene for shaded rendering.
        name : str
            Human-readable label.  Default ``"mesh"``.
        transform : AffineTransform or None
            Data-to-world transform for this visual. Defaults to identity when
            ``None``.
        outline : VisualOutline or None
            Screen-space outline assignment; see `add_mesh`.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion; see
            `add_mesh`.
        pick_write : bool
            Whether the visual writes to the pick buffer; see
            `add_mesh`.
        section : MeshSectionConfig or None
            How the mesh is drawn in a 2D view; see `add_mesh`.
        lod : GeometryLodConfig or None
            Which coarse level is kept (``coarse_level``, 1-based; the
            coarsest by default), and when it is loaded and drawn.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        MultiscaleMeshVisual

        Raises
        ------
        ValueError
            If ``lod.coarse_level`` names a level the store does not have.
        """
        resolved_lod = GeometryLodConfig() if lod is None else lod
        # Before anything is registered, so a refused level leaves no store.
        resolved_lod.coarse_scale_index(data.level_count)
        resolved_transform = self._prepare_transform(scene_id, data, transform)
        visual_model = MultiscaleMeshVisual(
            clipping_planes=clipping_planes,
            name=name,
            data_store_id=str(data.id),
            appearance=appearance,
            transform=resolved_transform,
            lod=resolved_lod,
            **({} if section is None else {"section": section}),
        )
        _apply_render_settings(
            visual_model,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
        )
        return self.add_visual(scene_id, visual_model, data_store=data)

    @_atomic_add
    def add_points(
        self,
        data: PointsMemoryStore,
        scene_id: UUID,
        appearance: PointsMarkerAppearance | None = None,
        name: str = "points",
        transform: AffineTransform | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> PointsVisual:
        """Add a points visual backed by a PointsMemoryStore.

        Parameters
        ----------
        data : PointsMemoryStore
            The backing data store.
        scene_id : UUID
            ID of the target scene.
        appearance : PointsMarkerAppearance or None
            Appearance model.  Defaults to PointsMarkerAppearance() if None.
        name : str
            Human-readable label for the visual.
        transform : AffineTransform or None
            Data-to-world transform for this visual. Defaults to identity when
            ``None``.

        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled;
            see `outline_enabled`.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        pick_write : bool
            Whether the visual writes to the pick buffer.  ``True`` (default)
            makes it pickable.  ``False`` keeps it out -- say, a volume drawn
            over outlined visuals, whose pick ids would otherwise erase their
            outlines.  Outlines and ambient-occlusion exclusions are both
            derived from the pick buffer, so turning it off stops them on
            this visual; asking for an outline as well turns it back on,
            with a warning.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        PointsVisual
        """
        if appearance is None:
            appearance = PointsMarkerAppearance()

        resolved_transform = self._prepare_transform(scene_id, data, transform)
        visual_model = PointsVisual(
            clipping_planes=clipping_planes,
            name=name,
            data_store_id=str(data.id),
            appearance=appearance,
            transform=resolved_transform,
        )
        _apply_render_settings(
            visual_model,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
        )
        return self.add_visual(scene_id, visual_model, data_store=data)

    @_atomic_add
    def add_gaussian_splat_multiscale(
        self,
        data: MultiscaleGaussianSplatMemoryStore | GaussianSplatParquetStore,
        scene_id: UUID,
        channels: dict[int, GaussianSplatChannelAppearance],
        appearance: MultiscaleGaussianSplatAppearance | None = None,
        name: str = "multiscale_gaussian_splat",
        *,
        highlight: GaussianSplatHighlight | None = None,
        transform: BaseTransform | None = None,
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_config: MultiscaleGaussianSplatRenderConfig | None = None,
    ) -> MultiscaleGaussianSplatVisual:
        """Add a visual that draws localizations as Gaussians of light.

        Parameters
        ----------
        data : MultiscaleGaussianSplatMemoryStore or GaussianSplatParquetStore
            The backing data store.
        scene_id : UUID
            ID of the target scene.
        channels : dict[int, GaussianSplatChannelAppearance]
            How each channel is drawn, by its number in the store.  A channel
            left out is not drawn or loaded.  Each needs ``contrast_limits``
            (`estimate_contrast_limits` gives a place to start) and a
            ``color``.
        appearance : MultiscaleGaussianSplatAppearance or None
            Shared by the channels.  Defaults to MultiscaleGaussianSplatAppearance().
        name : str
            Human-readable label for the visual.
        highlight : GaussianSplatHighlight or None
            Localizations set apart.  Default none.
        transform : BaseTransform or None
            Data-to-world transform.  Defaults to identity when ``None``.  It
            must be affine on the downsampled axes.
        pick_write : bool
            Whether the localizations can be picked.  Splats write no pick
            ids, so this costs nothing while drawing.
        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's data coordinates.  A row counts
            with its share on the kept side.  Default none.
        render_config : MultiscaleGaussianSplatRenderConfig or None
            GPU budget and loading.  Defaults to MultiscaleGaussianSplatRenderConfig().

        Returns
        -------
        MultiscaleGaussianSplatVisual

        Raises
        ------
        ValueError
            If the store does not have the channels, more are visible than
            ``max_channels``, or the GPU budget cannot hold the coarsest level.
        """
        resolved_transform = self._prepare_transform(scene_id, data, transform)
        visual_model = MultiscaleGaussianSplatVisual(
            clipping_planes=clipping_planes,
            name=name,
            data_store_id=str(data.id),
            appearance=appearance or MultiscaleGaussianSplatAppearance(),
            channels=channels,
            highlight=highlight,
            transform=resolved_transform,
            render_config=render_config or MultiscaleGaussianSplatRenderConfig(),
        )
        _apply_render_settings(visual_model, pick_write=pick_write)
        return self.add_visual(scene_id, visual_model, data_store=data)

    @_atomic_add
    def add_gaussian_splat(
        self,
        data: GaussianSplatMemoryStore,
        scene_id: UUID,
        channels: dict[int, GaussianSplatChannelAppearance],
        appearance: InMemoryGaussianSplatAppearance | None = None,
        name: str = "gaussian_splat_memory",
        *,
        transform: BaseTransform | None = None,
    ) -> GaussianSplatVisual:
        """Add a visual that draws splats rewritten as often as every frame.

        Each ``data.write`` or ``data.write_instances`` goes straight into
        the visual's GPU buffer and asks for a draw.  Canvases draw at most
        ``render_config.max_fps`` frames a second; raise it with
        `set_max_fps` for a source faster than 30 Hz.

        Parameters
        ----------
        data : GaussianSplatMemoryStore
            The backing data store.
        scene_id : UUID
            ID of the target scene.
        channels : dict[int, GaussianSplatChannelAppearance]
            How each channel is drawn, by the number splats carry (0 to 63).
            Splats of a channel left out are not drawn.  Contrast limits are
            in summed weight per square data unit.
        appearance : InMemoryGaussianSplatAppearance or None
            Shared by the channels.  Defaults to InMemoryGaussianSplatAppearance().
        name : str
            Human-readable label for the visual.
        transform : BaseTransform or None
            Data-to-world transform.  Defaults to identity.  It must be
            affine on the displayed axes.

        Returns
        -------
        GaussianSplatVisual
        """
        resolved_transform = self._prepare_transform(scene_id, data, transform)
        visual_model = GaussianSplatVisual(
            name=name,
            data_store_id=str(data.id),
            appearance=appearance or InMemoryGaussianSplatAppearance(),
            channels=channels,
            transform=resolved_transform,
        )
        return self.add_visual(scene_id, visual_model, data_store=data)

    @_atomic_add
    def add_lines(
        self,
        data: LinesMemoryStore,
        scene_id: UUID,
        appearance: LinesMemoryAppearance | None = None,
        name: str = "lines",
        transform: AffineTransform | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> LinesVisual:
        """Add a lines visual backed by a LinesMemoryStore.

        Parameters
        ----------
        data : LinesMemoryStore
            The backing data store.
        scene_id : UUID
            ID of the target scene.
        appearance : LinesMemoryAppearance or None
            Appearance model.  Defaults to LinesMemoryAppearance() if None.
        name : str
            Human-readable label for the visual.
        transform : AffineTransform or None
            Data-to-world transform for this visual. Defaults to identity when
            ``None``.

        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled;
            see `outline_enabled`.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        pick_write : bool
            Whether the visual writes to the pick buffer.  ``True`` (default)
            makes it pickable.  ``False`` keeps it out -- say, a volume drawn
            over outlined visuals, whose pick ids would otherwise erase their
            outlines.  Outlines and ambient-occlusion exclusions are both
            derived from the pick buffer, so turning it off stops them on
            this visual; asking for an outline as well turns it back on,
            with a warning.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        LinesVisual
        """
        if appearance is None:
            appearance = LinesMemoryAppearance()

        resolved_transform = self._prepare_transform(scene_id, data, transform)
        visual_model = LinesVisual(
            clipping_planes=clipping_planes,
            name=name,
            data_store_id=str(data.id),
            appearance=appearance,
            transform=resolved_transform,
        )
        _apply_render_settings(
            visual_model,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
        )
        return self.add_visual(scene_id, visual_model, data_store=data)

    @_atomic_add
    def add_graph(
        self,
        data: GraphMemoryStore,
        scene_id: UUID,
        appearance: GraphAppearance | None = None,
        name: str = "graph",
        transform: AffineTransform | None = None,
        trail: dict[int, TrailConfig] | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> GraphVisual:
        """Add a spatial-graph visual backed by a GraphMemoryStore.

        Parameters
        ----------
        data : GraphMemoryStore
            The backing data store.
        scene_id : UUID
            ID of the target scene.
        appearance : GraphAppearance or None
            Appearance model.  Defaults to ``GraphAppearance()`` if None.
        name : str
            Human-readable label for the visual.
        transform : AffineTransform or None
            Data-to-world transform for this visual.  When ``None``, the
            store's own transform is used if it has one -- a geff file's
            per-axis ``scale`` / ``offset`` -- and identity otherwise.  An
            explicit argument always wins, as it does for every other
            visual: the store's transform is a default, not a constraint.
        trail : dict[int, TrailConfig] or None
            Axis index -> window configuration.  Keys are validated against
            the store's ``ndim``; an out-of-range axis raises
            ``ValueError``.

        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled;
            see `outline_enabled`.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        pick_write : bool
            Whether the visual writes to the pick buffer.  ``True`` (default)
            makes it pickable.  ``False`` keeps it out -- say, a volume drawn
            over outlined visuals, whose pick ids would otherwise erase their
            outlines.  Outlines and ambient-occlusion exclusions are both
            derived from the pick buffer, so turning it off stops them on
            this visual; asking for an outline as well turns it back on,
            with a warning.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.

        Returns
        -------
        GraphVisual

        Raises
        ------
        ValueError
            If any ``trail`` key is not a valid axis index for ``data``.
        """
        if appearance is None:
            appearance = GraphAppearance()

        # A geff file states its own per-axis scale and offset, which
        # stands in for an explicit transform.  They are raw numbers -- the
        # store cannot name the scene's world -- so they become a transform
        # here, between the two systems this method knows.
        resolved_transform = transform
        if resolved_transform is None and data.axis_scales is not None:
            self._ensure_data_coordinate_systems(scene_id, data)
            resolved_transform = scale_and_translation_transform(
                data.data_coordinate_system,
                self._model.scenes[scene_id].dims.world_coordinate_system,
                data.axis_scales,
                data.axis_offsets,
            )
        resolved_transform = self._prepare_transform(scene_id, data, resolved_transform)

        visual_model = GraphVisual(
            clipping_planes=clipping_planes,
            name=name,
            data_store_id=str(data.id),
            appearance=appearance,
            transform=resolved_transform,
            trail=dict(trail or {}),
        )
        _apply_render_settings(
            visual_model,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
        )
        return self.add_visual(scene_id, visual_model, data_store=data)

    @_atomic_add
    def add_image_multiscale(
        self,
        data: BaseDataStore,
        scene_id: UUID,
        appearance: MultiscaleImageAppearance | None = None,
        name: str = "image",
        render_config: MultiscaleImageRenderConfig | None = None,
        transform: AffineTransform | None = None,
        *,
        single: MultiscaleImageSingleAppearance | None = None,
        channel_axis: int | None = None,
        composite: bool = False,
        channels: dict[int, MultiscaleImageChannelAppearance] | None = None,
        max_channels: int = 4,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_planes: Sequence[RenderPlane] = (),
    ) -> MultiscaleImageVisual:
        """Add a multiscale image visual to a scene.

        The multiscale twin of `add_image`; see it for the two modes.

        Parameters
        ----------
        data : BaseDataStore
            The backing multiscale data store.
        scene_id : UUID
            ID of an existing scene.
        appearance : MultiscaleImageAppearance or None
            Shared by both modes, including the LOD settings.  ``None`` uses
            the defaults.
        name : str
            Human-readable label. Default ``"image"``.
        render_config : MultiscaleImageRenderConfig or None
            GPU cache configuration.  The budget is split evenly between the
            channels the visual draws (its ``channels``); a visual with no
            channel axis, or with no channels, gets all of it.
        transform : AffineTransform or None
            Data-to-world transform. Defaults to identity when None.
        single : MultiscaleImageSingleAppearance or None
            Single mode's appearance.
        channel_axis : int or None
            The data axis a composite draws channels along.
        composite : bool
            Start in composite mode.  Requires *channel_axis*.
        channels : dict[int, MultiscaleImageChannelAppearance] or None
            Composite mode's per-channel appearances.
        max_channels : int
            The most channels the visual may hold.  Default 4.
        outline : VisualOutline or None
            Screen-space outline assignment.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.
        pick_write : bool
            Whether the visual writes to the pick buffer.  Default ``True``.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.
        render_planes : Sequence[RenderPlane]
            The planes the visual draws its data on in a 3D view while its
            render mode is ``"plane"``, in the scene's world space; at most
            four.  Build them from the scene's world coordinate system
            (``RenderPlane.from_point_normal``).  They can be changed later
            with `set_render_planes`.  Default none.

        Returns
        -------
        MultiscaleImageVisual

        Raises
        ------
        ValueError
            As `add_image`.
        """
        if render_config is None:
            render_config = MultiscaleImageRenderConfig()

        resolved_transform = self._prepare_transform(scene_id, data, transform)
        visual_model = MultiscaleImageVisual(
            clipping_planes=clipping_planes,
            render_planes=render_planes,
            name=name,
            data_store_id=str(data.id),
            level_transforms=data.level_transforms,
            appearance=(
                appearance if appearance is not None else MultiscaleImageAppearance()
            ),
            single=single if single is not None else MultiscaleImageSingleAppearance(),
            channel_axis=channel_axis,
            composite=composite,
            channels=dict(channels or {}),
            max_channels=max_channels,
            render_config=render_config,
            transform=resolved_transform,
        )
        self._check_image_axes(scene_id, visual_model)
        _apply_render_settings(
            visual_model,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
        )
        return self.add_visual(scene_id, visual_model, data_store=data)

    @_atomic_add
    def add_masked_image(
        self,
        mask: BaseDataStore,
        value: BaseDataStore,
        scene_id: UUID,
        value_to_mask: AffineTransform | np.ndarray | None = None,
        transform: AffineTransform | None = None,
        appearance: MaskedImageAppearance | None = None,
        single: MaskedImageSingleAppearance | None = None,
        render_config: MaskedImageRenderConfig | None = None,
        name: str = "masked image",
        *,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        clipping_planes: Sequence[ClippingPlane] = (),
    ) -> MaskedImageVisual:
        """Add a MaskedImage: a mask's isosurface coloured by a value image.

        The surface is found and lit in *mask* at ``single.iso_threshold`` and
        coloured from *value*.  In 3D the colour is the max, mean or min of the
        value along the surface normal over ``single.surface_thickness``; in 2D
        the thickness is the width of a contour band, each pixel showing its own
        value.

        Parameters
        ----------
        mask : BaseDataStore
            The image whose isosurface is drawn: an in-memory or a multiscale
            store.  It is the visual's ``data_store_id``.
        value : BaseDataStore
            The image the surface is coloured from, in memory or multiscale,
            on its own grid.  Its non-spatial axes (time, a ``c`` slider)
            must follow the same world axes as the mask's.
        scene_id : UUID
            ID of an existing scene.
        value_to_mask : AffineTransform, array-like or None
            Value level-0 data coordinates to mask level-0 data coordinates,
            as a transform between the two stores' level-0 systems or an
            augmented matrix in data axis order.  ``None`` (default): the two
            share a grid.  The value's world transform is ``transform`` after
            this, so moving the visual moves both images.
        transform : AffineTransform or None
            The mask's data-to-world transform.  Defaults to the identity.
        appearance : MaskedImageAppearance or None
            Shared appearance, including each image's level of detail.
        single : MaskedImageSingleAppearance or None
            The surface's appearance: the value's colour map, ``clim`` and
            opacity, the mask's ``iso_threshold``, and the thickness fields.
        render_config : MaskedImageRenderConfig or None
            Block size and each image's GPU budget.  Each side allocates its
            whole budget, 1,100 MiB by default; lower the two fields to
            reserve less.
        name : str
            Human-readable name.  Default ``"masked image"``.
        outline, ambient_occlusion, pick_write, clipping_planes
            As `add_image_multiscale`.

        Returns
        -------
        MaskedImageVisual

        Raises
        ------
        ValueError
            If a store has fewer than three spatial axes; the two stores'
            non-spatial axes do not follow the same world axes; ``value_to_mask``
            couples a slider axis to a spatial one or names other systems; or
            an in-memory side does not fit its GPU budget.  Each message says
            which.
        """
        for store in (mask, value):
            if store.id not in self._model.data.stores:
                self.add_data_store(store)
        resolved_transform = self._prepare_transform(scene_id, mask, transform)
        self._ensure_data_coordinate_systems(scene_id, value)
        resolved_value_to_mask = resolve_value_to_mask(
            value_to_mask,
            value.data_coordinate_systems[0],
            mask.data_coordinate_systems[0],
        )
        visual_model = MaskedImageVisual(
            clipping_planes=clipping_planes,
            name=name,
            data_store_id=str(mask.id),
            level_transforms=mask.level_transforms,
            value_store_id=str(value.id),
            value_to_mask=resolved_value_to_mask,
            value_level_transforms=value.level_transforms,
            appearance=(
                appearance if appearance is not None else MaskedImageAppearance()
            ),
            single=single if single is not None else MaskedImageSingleAppearance(),
            render_config=(
                render_config
                if render_config is not None
                else MaskedImageRenderConfig()
            ),
            transform=resolved_transform,
        )
        _apply_render_settings(
            visual_model,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
        )
        return self.add_visual(scene_id, visual_model, data_store=mask)

    @_atomic_add
    def add_labels_multiscale(
        self,
        data: BaseDataStore,
        scene_id: UUID,
        appearance: MultiscaleLabelsAppearance | None = None,
        name: str = "labels",
        render_config: MultiscaleLabelRenderConfig | None = None,
        transform: AffineTransform | None = None,
        outline: VisualOutline | None = None,
        ambient_occlusion: bool | None = None,
        pick_write: bool = True,
        outline_selected_labels: dict[int, int] | None = None,
        outline_mode: OutlineMode = "per_label",
        outline_depth_range: tuple[float, float] | None = None,
        clipping_planes: Sequence[ClippingPlane] = (),
        render_planes: Sequence[RenderPlane] = (),
    ) -> MultiscaleLabelVisual:
        """Add a multiscale label visual to a scene.

        Parameters
        ----------
        data : BaseDataStore
            The backing label data store (e.g. ``OMEZarrLabelDataStore``).
        scene_id : UUID
            ID of an existing scene.
        appearance : MultiscaleLabelsAppearance or None
            Visual appearance parameters.  Defaults to
            ``MultiscaleLabelsAppearance()`` when ``None``.
        name : str
            Human-readable label. Default ``"labels"``.
        render_config : MultiscaleLabelRenderConfig or None
            Render-layer configuration. Defaults to
            ``MultiscaleLabelRenderConfig()`` with all default values if None.
        transform : AffineTransform or None
            Data-to-world transform. Defaults to identity when None.

        outline : VisualOutline or None
            Screen-space outline assignment.  ``None`` (default) leaves the
            visual unoutlined.  Requires the outline pass to be enabled;
            see `outline_enabled`.
        ambient_occlusion : bool or None
            Whether this visual receives ambient occlusion.  ``None``
            (default) is automatic: excluded while it renders in a
            MIP-family mode, included otherwise.
        pick_write : bool
            Whether the visual writes to the pick buffer.  ``True`` (default)
            makes it pickable.  ``False`` keeps it out -- say, a volume drawn
            over outlined visuals, whose pick ids would otherwise erase their
            outlines.  Outlines and ambient-occlusion exclusions are both
            derived from the pick buffer, so turning it off stops them on
            this visual; asking for an outline as well turns it back on,
            with a warning.
        outline_selected_labels : dict[int, int] or None
            Maps a label value to the palette slot the selection layer
            draws it in.  ``None`` (default) selects no label, so an
            outlined labels visual shows boundaries only.
        outline_mode : str
            How the labels are outlined: ``"per_label"``, ``"whole_object"``,
            ``"all_boundaries"`` or ``"depth_threshold"``.  ``"per_label"``
            (default) outlines the label values in
            ``outline_selected_labels``, each in its own slot's colour.
            ``"whole_object"`` outlines the volume as one silhouette and
            ``"all_boundaries"`` every label's boundary, both in the colour
            of the ``outline`` slot.  ``"depth_threshold"`` is
            ``"all_boundaries"`` and also a line where one part of a label
            passes in front of another part of the same label.
        outline_depth_range : tuple[float, float] or None
            ``(start, solid)`` of the depth lines of ``"depth_threshold"``
            mode, as fractions of the distance from the camera: a jump in
            depth of ``start`` is where a line begins and from ``solid`` up
            it is drawn in full.  ``None`` (default) keeps the model's
            default, ``(0.01, 0.06)``.  No effect in the other modes.

        clipping_planes : Sequence[ClippingPlane]
            Clipping planes, in the store's level-0 data coordinates: the
            visual is drawn only on the kept side of every enabled plane.
            Build them from ``data.data_coordinate_systems[0]``.  They can
            be changed later by assigning ``visual.clipping_planes``.
            Default none.
        render_planes : Sequence[RenderPlane]
            The planes the visual draws its data on in a 3D view while its
            render mode is ``"plane"``, in the scene's world space; at most
            four.  Build them from the scene's world coordinate system
            (``RenderPlane.from_point_normal``).  They can be changed later
            with `set_render_planes`.  Default none.

        Returns
        -------
        MultiscaleLabelVisual
        """
        if appearance is None:
            appearance = MultiscaleLabelsAppearance()
        if render_config is None:
            render_config = MultiscaleLabelRenderConfig()

        resolved_transform = self._prepare_transform(scene_id, data, transform)
        visual_model = MultiscaleLabelVisual(
            clipping_planes=clipping_planes,
            render_planes=render_planes,
            name=name,
            data_store_id=str(data.id),
            level_transforms=data.level_transforms,
            appearance=appearance,
            render_config=render_config,
            transform=resolved_transform,
        )
        _apply_render_settings(
            visual_model,
            outline=outline,
            ambient_occlusion=ambient_occlusion,
            pick_write=pick_write,
            outline_selected_labels=outline_selected_labels,
            outline_mode=outline_mode,
            outline_depth_range=outline_depth_range,
        )
        return self.add_visual(scene_id, visual_model, data_store=data)

    def _get_visual_model(self, visual_id: UUID) -> VisualType:
        """Return the visual model for *visual_id*.

        Raises
        ------
        KeyError
            If *visual_id* is not registered.
        """
        scene_id = self._visual_to_scene[visual_id]
        scene = self._model.scenes[scene_id]
        for visual in scene.visuals:
            if visual.id == visual_id:
                return visual
        raise KeyError(f"Visual {visual_id} not found.")

    def add_channel(
        self,
        visual_id: UUID,
        channel_index: int,
        appearance: InMemoryImageChannelAppearance | MultiscaleImageChannelAppearance,
    ) -> None:
        """Add a channel to an image visual's composite channels.

        The ``channels`` bridge reslices the visual, so a composite draws the
        new channel straight away.

        Parameters
        ----------
        visual_id : UUID
            ID of an ``ImageVisual`` or ``MultiscaleImageVisual``.
        channel_index : int
            Index along the visual's ``channel_axis``.  Must not already be
            present.
        appearance : channel appearance
            The channel's appearance, of the visual's own family.

        Raises
        ------
        ValueError
            If the visual has no ``channel_axis``, *channel_index* is already
            present, or the visual already holds ``max_channels`` channels.
        """
        visual = self._get_visual_model(visual_id)
        if not isinstance(visual, BaseImageVisual) or visual.channel_axis is None:
            raise ValueError(
                f"Visual {visual_id} has no channel_axis, so it has no channels."
            )
        if channel_index in visual.channels:
            raise ValueError(
                f"channel_index={channel_index} already in visual.channels."
            )
        if len(visual.channels) >= visual.max_channels:
            raise ValueError(
                f"The visual already holds max_channels={visual.max_channels} "
                "channels.  Remove one first, or build it with a larger "
                "max_channels."
            )
        new_channels = dict(visual.channels)
        new_channels[channel_index] = appearance
        visual.channels = new_channels

    def remove_channel(self, visual_id: UUID, channel_index: int) -> None:
        """Remove a channel from an image visual's composite channels.

        Any channel may be removed, including the last; an empty
        composite draws nothing.  The ``channels`` bridge reslices.

        Parameters
        ----------
        visual_id : UUID
            ID of an ``ImageVisual`` or ``MultiscaleImageVisual``.
        channel_index : int
            Index of the channel to remove.

        Raises
        ------
        KeyError
            If channel_index is not in visual.channels.
        """
        visual = self._get_visual_model(visual_id)
        if channel_index not in visual.channels:
            raise KeyError(f"channel_index={channel_index} not in visual.channels.")
        visual.channels = {
            k: v for k, v in visual.channels.items() if k != channel_index
        }

    def _composited_world_axis(self, visual: Any) -> int | None:
        """The world axis an image in composite mode composites, else ``None``."""
        if (
            not isinstance(visual, BaseImageVisual)
            or not visual.composite
            or visual.channel_axis is None
            or visual.transform is None
        ):
            return None
        # A channel axis is uncoupled (refused at assignment otherwise).
        return visual.transform.exclusive_axis_correspondence().get(visual.channel_axis)

    def _check_image_axes(self, scene_id: UUID, visual: BaseImageVisual) -> None:
        """Refuse an image whose channel axis is unusable where it is going.

        The channel axis must map to a world axis, and a composited axis
        cannot be displayed.

        Raises
        ------
        ValueError
            On either.
        """
        if visual.channel_axis is None or visual.transform is None:
            return
        coupling = None
        try:
            correspondence = visual.transform.axis_correspondence()
        except ValueError:
            # Rotated, sheared or drifted somewhere: only the uncoupled pairs
            # have a correspondence, and the channel axis must be one.
            correspondence = visual.transform.exclusive_axis_correspondence()
            coupling = visual.transform.axis_coupling()
        if (
            coupling is not None
            and 0 <= visual.channel_axis < coupling.shape[1]
            and _coupled_to_others(coupling, visual.channel_axis)
        ):
            raise ValueError(
                f"channel_axis={visual.channel_axis} is rotated, sheared or "
                f"drifted into other axes by this visual's transform.  Space "
                f"and time may be coupled, but a channel axis must map to one "
                f"world axis alone."
            )
        if visual.channel_axis not in correspondence:
            raise ValueError(
                f"channel_axis={visual.channel_axis} maps to no world axis "
                f"through this visual's transform.  A channel axis with no "
                f"world counterpart is not supported."
            )
        world_axis = correspondence[visual.channel_axis]
        displayed = self._model.scenes[scene_id].dims.selection.displayed_axes
        if visual.composite and world_axis in displayed:
            raise ValueError(
                f"Cannot composite channel_axis={visual.channel_axis}: it maps "
                f"to world axis {world_axis}, which the scene displays "
                f"{tuple(displayed)}."
            )

    # ------------------------------------------------------------------
    # Visual management — private dispatch methods
    # ------------------------------------------------------------------

    def _register_visual(
        self,
        scene_id: UUID,
        visual_model: BaseVisual,
        gfx_visual: Any,
        data_store: Any,
        displayed_axes: tuple[int, ...],
    ) -> None:
        """Register a pre-built (visual_model, gfx_visual) pair in one scene.

        Single point of truth for all post-construction wiring:
        - Appends the visual to the scene's visual list.
        - Registers the GFX visual with the RenderManager.
        - Records the visual→scene mapping.
        - Wires psygnal bridges (appearance, channels, aabb, transform,
          pick_write).
        - Subscribes the GFX visual to all EventBus events it handles.
        - Emits VisualAddedEvent.
        """
        scene = self._model.scenes[scene_id]
        scene.visuals.append(visual_model)
        self._render_manager.add_visual(
            scene_id, gfx_visual, data_store, displayed_axes
        )
        self._visual_to_scene[visual_model.id] = scene_id
        if isinstance(gfx_visual, BrickRouteHost):
            self._give_brick_source(scene_id, visual_model, gfx_visual, data_store)
        self._rebuild_visual_space(
            visual_model.id,
            self._space_mode(visual_model.id, displayed_axes),
            data_store,
        )
        scene_manager = self._render_manager._scenes.get(scene_id)
        if scene_manager is not None:
            self._apply_slice_route(scene_manager, visual_model.id)
        self._set_render_spaces(gfx_visual, visual_model.id)
        if scene_manager is not None:
            self._push_slice_footprint(scene_manager, visual_model.id)
        if visual_model.clipping_planes:
            # A visual constructed with planes is clipped on its first frame.
            self._render_manager.set_visual_clipping_planes(
                visual_model.id, visual_model.clipping_planes
            )
        if getattr(visual_model, "render_planes", ()):
            # The bus carries later changes; a visual constructed with
            # planes draws them on its first frame.
            self._render_manager.set_visual_render_planes(
                visual_model.id, visual_model.render_planes
            )

        # psygnal bridges
        if hasattr(visual_model, "appearance"):
            self._wire_appearance(visual_model)
        if isinstance(visual_model, BaseImageVisual):
            self._wire_image(visual_model)
        if isinstance(visual_model, GraphVisual):
            self._wire_trail(visual_model)
        if isinstance(visual_model, MultiscaleGaussianSplatVisual):
            self._wire_gaussian_splat(visual_model)
        if isinstance(visual_model, GaussianSplatVisual):
            self._wire_gaussian_splat_memory(visual_model)
        self._wire_aabb(visual_model)
        if isinstance(visual_model, BaseMeshVisual):
            self._wire_section(visual_model)
        if isinstance(visual_model, MultiscaleMeshVisual):
            self._wire_lod(visual_model)
        self._wire_transform(visual_model, scene_id)
        self._wire_clipping_planes(visual_model)
        if isinstance(visual_model, _PLANE_VISUALS):
            self._wire_render_planes(visual_model)
            self._warn_render_planes_not_displayed(visual_model)
        self._wire_render_config(visual_model)
        self._wire_pick_write(visual_model)
        self._wire_visual_render(visual_model)
        # Seed the render layer from the model, so a visual constructed with
        # an outline already set is outlined on its first frame rather than
        # needing a post-hoc call.
        self._seed_visual_render(visual_model)
        self._check_slider_axes(scene_id)
        self._on_scene_box_changed(scene_id)
        self._refresh_plane_outlines(scene_id)
        self._accepted_transforms[visual_model.id] = visual_model.transform
        self._refresh_draw_status(scene_id)

        # EventBus subscriptions — only subscribe when the GFX visual implements
        # the handler so new visual types get wired automatically.
        for event_type, handler_name in (
            (AppearanceChangedEvent, "on_appearance_changed"),
            (ChannelAppearanceChangedEvent, "on_channel_appearance_changed"),
            (SingleAppearanceChangedEvent, "on_single_appearance_changed"),
            (ImageCompositeChangedEvent, "on_image_composite_changed"),
            (AABBChangedEvent, "on_aabb_changed"),
            (MeshSectionChangedEvent, "on_section_changed"),
            (ClippingPlanesChangedEvent, "on_clipping_planes_changed"),
            (RenderPlanesChangedEvent, "on_render_planes_changed"),
            (VisualVisibilityChangedEvent, "on_visibility_changed"),
            (TrailChangedEvent, "on_trail_changed"),
            (TransformChangedEvent, "on_transform_changed"),
            (PickWriteChangedEvent, "on_pick_write_changed"),
            (GaussianSplatChannelsChangedEvent, "on_gaussian_splat_channels_changed"),
            (GaussianSplatHighlightChangedEvent, "on_gaussian_splat_highlight_changed"),
        ):
            handler = getattr(gfx_visual, handler_name, None)
            if handler is not None:
                self._outgoing_events.subscribe(
                    event_type,
                    handler,
                    entity_id=visual_model.id,
                    owner_id=visual_model.id,
                )

        # Store changes are keyed by the store, not the visual.  The
        # controller emits them before it reslices the store's readers, so a
        # visual that remembers what it loaded forgets it in time.
        for event_type, handler_name in (
            (DataStoreContentsChangedEvent, "on_data_store_contents_changed"),
            (DataStoreMetadataChangedEvent, "on_data_store_metadata_changed"),
        ):
            handler = getattr(gfx_visual, handler_name, None)
            if handler is None:
                continue
            # A MaskedImage reads two stores; it hands each event to the
            # side that reads the store.
            for store_id in visual_store_ids(visual_model):
                self._outgoing_events.subscribe(
                    event_type,
                    handler,
                    entity_id=store_id,
                    owner_id=visual_model.id,
                )

        self._outgoing_events.emit(
            VisualAddedEvent(
                source_id=self._id,
                scene_id=scene_id,
                visual_id=visual_model.id,
            )
        )
        self._request_draw_for_scene(scene_id)

    def _add_multiscale_image_visual(
        self,
        scene_id: UUID,
        visual_model: MultiscaleImageVisual,
    ) -> MultiscaleImageVisual:
        """Wire and register a pre-built MultiscaleImageVisual."""
        data_store = self._model.data.stores[UUID(visual_model.data_store_id)]
        scene = self._model.scenes[scene_id]
        displayed_axes = scene.dims.selection.displayed_axes
        render_modes = self._scene_render_modes.get(
            scene_id, {"3d"} if len(displayed_axes) == 3 else {"2d"}
        )
        gfx_visual = GFXMultiscaleImageVisual.from_cellier_model(
            model=visual_model,
            level_shapes=list(data_store.level_shapes),
            render_modes=render_modes,
            displayed_axes=displayed_axes,
        )
        self._register_visual(
            scene_id, visual_model, gfx_visual, data_store, displayed_axes
        )
        return visual_model

    def _check_masked_image(self, scene_id: UUID, visual_model: MaskedImageVisual):
        """Refuse a MaskedImage whose stores cannot be drawn together.

        Runs before any render object is built, on every path in
        (`add_masked_image` and `add_visual` from a model).

        Returns
        -------
        tuple
            ``(mask store, value store)``.
        """
        mask_store = self._model.data.stores[UUID(visual_model.data_store_id)]
        value_id = UUID(visual_model.value_store_id)
        if value_id not in self._model.data.stores:
            raise KeyError(
                f"MaskedImage {visual_model.name!r} reads value store "
                f"{value_id}, which is not registered; add it with "
                "add_data_store first."
            )
        value_store = self._model.data.stores[value_id]
        self._ensure_data_coordinate_systems(scene_id, value_store)
        mask_system = mask_store.data_coordinate_systems[0]
        value_system = value_store.data_coordinate_systems[0]
        world = self._model.scenes[scene_id].dims.world_coordinate_system
        check_masked_pair(
            mask_system,
            value_system,
            visual_model.transform,
            visual_model.value_to_mask,
            world,
        )
        config = visual_model.render_config
        check_in_memory_fits(
            mask_store, mask_system, "mask", "gpu_budget_bytes", config
        )
        check_in_memory_fits(
            value_store, value_system, "value", "value_gpu_budget_bytes", config
        )
        return mask_store, value_store

    def _masked_image_fit_refusal(self, visual: MaskedImageVisual) -> str | None:
        """Why an in-memory side of *visual* no longer fits, or ``None``.

        Refused when added (`_check_masked_image`); a live store that
        grows later cannot be, so the view draws nothing of the visual
        while it does not fit.
        """
        for store_id, side, field_name in (
            (visual.data_store_id, "mask", "gpu_budget_bytes"),
            (visual.value_store_id, "value", "value_gpu_budget_bytes"),
        ):
            store = self._model.data.stores.get(UUID(str(store_id)))
            if store is None or not store.data_coordinate_systems:
                continue
            try:
                check_in_memory_fits(
                    store,
                    store.data_coordinate_systems[0],
                    side,
                    field_name,
                    visual.render_config,
                )
            except ValueError as error:
                return str(error)
        return None

    def _add_masked_image_visual(
        self,
        scene_id: UUID,
        visual_model: MaskedImageVisual,
    ) -> MaskedImageVisual:
        """Check, wire and register a pre-built MaskedImageVisual."""
        mask_store, value_store = self._check_masked_image(scene_id, visual_model)
        scene = self._model.scenes[scene_id]
        displayed_axes = scene.dims.selection.displayed_axes
        world = scene.dims.world_coordinate_system
        gfx_visual = GFXMaskedImageVisual(
            visual_model,
            level_shapes=list(mask_store.level_shapes),
            value_level_shapes=list(value_store.level_shapes),
            value_store=value_store,
            value_transform=value_world_transform(
                visual_model.transform,
                visual_model.value_to_mask,
                value_store.data_coordinate_systems[0],
                world,
            ),
            world=world,
            displayed_axes=displayed_axes,
        )
        self._register_visual(
            scene_id, visual_model, gfx_visual, mask_store, displayed_axes
        )
        return visual_model

    def _add_multiscale_label_visual(
        self,
        scene_id: UUID,
        visual_model: MultiscaleLabelVisual,
    ) -> MultiscaleLabelVisual:
        """Wire and register a pre-built MultiscaleLabelVisual."""
        data_store = self._model.data.stores[UUID(visual_model.data_store_id)]
        scene = self._model.scenes[scene_id]
        displayed_axes = scene.dims.selection.displayed_axes
        render_modes = self._scene_render_modes.get(
            scene_id, {"3d"} if len(displayed_axes) == 3 else {"2d"}
        )
        gfx_visual = GFXMultiscaleLabelVisual.from_cellier_model(
            model=visual_model,
            level_shapes=list(data_store.level_shapes),
            render_modes=render_modes,
            displayed_axes=displayed_axes,
        )
        self._register_visual(
            scene_id, visual_model, gfx_visual, data_store, displayed_axes
        )
        return visual_model

    def _add_image_visual(
        self,
        scene_id: UUID,
        visual_model: ImageVisual,
    ) -> ImageVisual:
        """Wire and register a pre-built ImageVisual."""
        data_store = self._model.data.stores[UUID(visual_model.data_store_id)]
        scene = self._model.scenes[scene_id]
        displayed_axes = scene.dims.selection.displayed_axes
        render_modes = self._scene_render_modes.get(
            scene_id, {"3d"} if len(displayed_axes) == 3 else {"2d"}
        )
        gfx_visual = GFXImageMemoryVisual(
            visual_model=visual_model,
            data_store=data_store,
            render_modes=render_modes,
            transform=visual_model.transform,
        )
        self._register_visual(
            scene_id, visual_model, gfx_visual, data_store, displayed_axes
        )
        return visual_model

    def _add_points_visual(
        self,
        scene_id: UUID,
        visual_model: PointsVisual,
    ) -> PointsVisual:
        """Wire and register a pre-built PointsVisual."""
        data_store = self._model.data.stores[UUID(visual_model.data_store_id)]
        scene = self._model.scenes[scene_id]
        displayed_axes = scene.dims.selection.displayed_axes
        render_modes = self._scene_render_modes.get(
            scene_id, {"3d"} if len(displayed_axes) == 3 else {"2d"}
        )
        gfx_visual = GFXPointsMemoryVisual(
            visual_model=visual_model,
            render_modes=render_modes,
            transform=visual_model.transform,
        )
        self._register_visual(
            scene_id, visual_model, gfx_visual, data_store, displayed_axes
        )
        return visual_model

    def _add_lines_visual(
        self,
        scene_id: UUID,
        visual_model: LinesVisual,
    ) -> LinesVisual:
        """Wire and register a pre-built LinesVisual."""
        data_store = self._model.data.stores[UUID(visual_model.data_store_id)]
        scene = self._model.scenes[scene_id]
        displayed_axes = scene.dims.selection.displayed_axes
        render_modes = self._scene_render_modes.get(
            scene_id, {"3d"} if len(displayed_axes) == 3 else {"2d"}
        )
        gfx_visual = GFXLinesMemoryVisual(
            visual_model=visual_model,
            render_modes=render_modes,
            transform=visual_model.transform,
        )
        self._register_visual(
            scene_id, visual_model, gfx_visual, data_store, displayed_axes
        )
        return visual_model

    def _add_graph_visual(
        self,
        scene_id: UUID,
        visual_model: GraphVisual,
    ) -> GraphVisual:
        """Wire and register a pre-built GraphVisual."""
        data_store = self._model.data.stores[UUID(visual_model.data_store_id)]
        self._validate_trail_axes(visual_model.trail, data_store)

        scene = self._model.scenes[scene_id]
        displayed_axes = scene.dims.selection.displayed_axes
        render_modes = self._scene_render_modes.get(
            scene_id, {"3d"} if len(displayed_axes) == 3 else {"2d"}
        )
        gfx_visual = GFXGraphMemoryVisual(
            visual_model=visual_model,
            render_modes=render_modes,
            transform=visual_model.transform,
        )
        self._register_visual(
            scene_id, visual_model, gfx_visual, data_store, displayed_axes
        )
        return visual_model

    def _add_gaussian_splat_visual(
        self,
        scene_id: UUID,
        visual_model: MultiscaleGaussianSplatVisual,
    ) -> MultiscaleGaussianSplatVisual:
        """Wire and register a pre-built MultiscaleGaussianSplatVisual."""
        data_store = self._model.data.stores[UUID(visual_model.data_store_id)]
        if not isinstance(
            data_store, (MultiscaleGaussianSplatMemoryStore, GaussianSplatParquetStore)
        ):
            raise TypeError(
                "A MultiscaleGaussianSplatVisual needs a "
                "MultiscaleGaussianSplatMemoryStore or a "
                f"GaussianSplatParquetStore, got {type(data_store).__name__}."
            )
        scene = self._model.scenes[scene_id]
        displayed_axes = scene.dims.selection.displayed_axes
        render_modes = self._scene_render_modes.get(
            scene_id, {"3d"} if len(displayed_axes) == 3 else {"2d"}
        )
        n_slots = sum(c.visible for c in visual_model.channels.values())
        n_slots += visual_model.highlight is not None
        appearance = visual_model.appearance
        # A 2D view has no depth, so nothing covers anything there.
        in_3d = len(displayed_axes) == 3
        modes = appearance.color_mode, appearance.transparency_mode if in_3d else "add"
        for canvas_id in self.get_canvas_ids(scene_id):
            blender = self.get_canvas_view(canvas_id)._renderer._blender
            if not blender.size:
                continue
            if refusal := canvas_refusal(blender.size, n_slots, *modes):
                raise ValueError(refusal)
        gfx_visual = GFXMultiscaleGaussianSplatVisual(
            visual_model=visual_model,
            store=data_store,
            render_modes=render_modes,
            transform=visual_model.transform,
        )
        self._register_visual(
            scene_id, visual_model, gfx_visual, data_store, displayed_axes
        )
        return visual_model

    def _add_gaussian_splat_memory_visual(
        self,
        scene_id: UUID,
        visual_model: GaussianSplatVisual,
    ) -> GaussianSplatVisual:
        """Wire and register a pre-built GaussianSplatVisual."""
        data_store = self._model.data.stores[UUID(visual_model.data_store_id)]
        if not isinstance(data_store, GaussianSplatMemoryStore):
            raise TypeError(
                "A GaussianSplatVisual needs a GaussianSplatMemoryStore, got "
                f"{type(data_store).__name__}."
            )
        scene = self._model.scenes[scene_id]
        displayed_axes = scene.dims.selection.displayed_axes
        render_modes = self._scene_render_modes.get(
            scene_id, {"3d"} if len(displayed_axes) == 3 else {"2d"}
        )
        n_slots = sum(c.visible for c in visual_model.channels.values())
        appearance = visual_model.appearance
        # A 2D view has no depth, so nothing covers anything there.
        in_3d = len(displayed_axes) == 3
        modes = appearance.color_mode, appearance.transparency_mode if in_3d else "add"
        for canvas_id in self.get_canvas_ids(scene_id):
            blender = self.get_canvas_view(canvas_id)._renderer._blender
            if not blender.size:
                continue
            if refusal := canvas_refusal(blender.size, n_slots, *modes):
                raise ValueError(refusal)
        gfx_visual = GFXGaussianSplatMemoryVisual(
            visual_model=visual_model,
            store=data_store,
            render_modes=render_modes,
            transform=visual_model.transform,
        )
        self._register_visual(
            scene_id, visual_model, gfx_visual, data_store, displayed_axes
        )
        return visual_model

    def _wire_gaussian_splat_memory(self, visual: GaussianSplatVisual) -> None:
        """Bridge an in-memory Gaussian splat visual's channels.

        Each channel's fields become ``ChannelAppearanceChangedEvent``; a
        replaced ``channels`` dict is checked, rewired and announced as
        ``GaussianSplatChannelsChangedEvent``.  A dict the check refuses is
        put back, and the error raised.
        """
        visual_id = visual.id
        handlers = self._visual_psygnal_handlers.setdefault(visual_id, [])
        good = {"channels": visual.channels}

        def _wire_channels(channels: dict) -> None:
            for signal, handler in self._channel_psygnal_handlers.pop(visual_id, []):
                signal.disconnect(handler)
            wired = []
            for number, channel in channels.items():
                handler = _channel_handler(number)
                channel.events.connect(handler)
                wired.append((channel.events, handler))
            self._channel_psygnal_handlers[visual_id] = wired

        def _channel_handler(number: int) -> Callable:
            def _on_field(info: EmissionInfo) -> None:
                self._outgoing_events.emit(
                    ChannelAppearanceChangedEvent(
                        source_id=_source_id_override.get() or self._id,
                        visual_id=visual_id,
                        channel_index=number,
                        field_name=info.signal.name,
                        new_value=info.args[0],
                    )
                )
                self._request_draw_for_visual(visual_id)

            return _on_field

        def _on_channels(channels: dict) -> None:
            try:
                if not channels:
                    raise ValueError(
                        "an in-memory Gaussian splat visual needs a channel."
                    )
                check_gaussian_splat_memory_channels(channels)
            except ValueError:
                with visual.events.channels.blocked():
                    visual.channels = good["channels"]
                raise
            good["channels"] = channels
            _wire_channels(channels)
            self._outgoing_events.emit(
                GaussianSplatChannelsChangedEvent(
                    source_id=_source_id_override.get() or self._id,
                    visual_id=visual_id,
                    channels=channels,
                )
            )
            self._request_draw_for_visual(visual_id)

        _wire_channels(visual.channels)
        visual.events.channels.connect(_on_channels)
        handlers.append((visual.events.channels, _on_channels))

    def _wire_gaussian_splat(self, visual: MultiscaleGaussianSplatVisual) -> None:
        """Bridge a Gaussian splat visual's channels and highlight.

        Three connections: each channel's fields, a replaced ``channels``
        dict and a replaced ``highlight``.  A value the store or
        ``max_channels`` refuses is put back, and the error raised.
        """
        visual_id = visual.id
        store = self._model.data.stores[UUID(visual.data_store_id)]
        handlers = self._visual_psygnal_handlers.setdefault(visual_id, [])
        good = {"channels": visual.channels, "highlight": visual.highlight}

        def _reslice() -> None:
            if visual_id in self._visual_to_scene and not self._suppress_reslice:
                self.reslice_visual(visual_id)
            self._request_draw_for_visual(visual_id)

        def _wire_channels(channels: dict) -> None:
            for signal, handler in self._channel_psygnal_handlers.pop(visual_id, []):
                signal.disconnect(handler)
            wired = []
            for number, channel in channels.items():
                handler = _channel_handler(number, channel)
                channel.events.connect(handler)
                wired.append((channel.events, handler))
            self._channel_psygnal_handlers[visual_id] = wired

        def _channel_handler(number: int, channel: Any) -> Callable:
            def _on_field(info: EmissionInfo) -> None:
                field_name = info.signal.name
                if field_name == "visible" and info.args[0]:
                    try:
                        check_visible_channels(
                            visual.channels, visual.render_config.max_channels
                        )
                    except ValueError:
                        with channel.events.visible.blocked():
                            channel.visible = False
                        raise
                self._outgoing_events.emit(
                    ChannelAppearanceChangedEvent(
                        source_id=_source_id_override.get() or self._id,
                        visual_id=visual_id,
                        channel_index=number,
                        field_name=field_name,
                        new_value=info.args[0],
                    )
                )
                if field_name == "visible":
                    _reslice()
                else:
                    self._request_draw_for_visual(visual_id)

            return _on_field

        def _on_channels(channels: dict) -> None:
            try:
                check_channel_numbers(channels, store.channel_names)
            except ValueError:
                with visual.events.channels.blocked():
                    visual.channels = good["channels"]
                raise
            good["channels"] = channels
            _wire_channels(channels)
            self._outgoing_events.emit(
                GaussianSplatChannelsChangedEvent(
                    source_id=_source_id_override.get() or self._id,
                    visual_id=visual_id,
                    channels=channels,
                )
            )
            _reslice()

        def _on_highlight(highlight: Any) -> None:
            try:
                check_highlight(highlight, len(store.downsampled_axes))
            except ValueError:
                with visual.events.highlight.blocked():
                    visual.highlight = good["highlight"]
                raise
            good["highlight"] = highlight
            self._outgoing_events.emit(
                GaussianSplatHighlightChangedEvent(
                    source_id=_source_id_override.get() or self._id,
                    visual_id=visual_id,
                    highlight=highlight,
                )
            )
            self._request_draw_for_visual(visual_id)

        _wire_channels(visual.channels)
        visual.events.channels.connect(_on_channels)
        handlers.append((visual.events.channels, _on_channels))
        visual.events.highlight.connect(_on_highlight)
        handlers.append((visual.events.highlight, _on_highlight))

    @staticmethod
    def _validate_trail_axes(trail: dict, data_store: Any) -> None:
        """Raise if any trail key is out of range for the store.

        This lives in the controller rather than on the visual because the
        visual holds only ``data_store_id`` while ``ndim`` is on the store.
        An out-of-range axis is always a bug -- there is no view in which it
        becomes meaningful -- so it raises rather than warning.  A *valid*
        axis that merely happens to be displayed is a different situation
        and warns once per (visual, axis); see
        ``GFXGraphMemoryVisual._build_request``.
        """
        ndim = data_store.ndim
        for axis in trail:
            if not isinstance(axis, (int, np.integer)) or not (0 <= axis < ndim):
                raise ValueError(
                    f"Trail axis {axis!r} is out of range for a {ndim}-axis "
                    f"graph; valid axes are 0 to {ndim - 1}."
                )

    def _wire_trail(self, visual: GraphVisual) -> None:
        """Subscribe to trail changes on a graph visual.

        Two subscriptions, and both are needed for the same reason
        ``GraphAppearance`` is flat: psygnal does not propagate nested
        ``EventedModel`` field changes to the parent's event group.

        1. One handler per ``TrailConfig``, so editing ``before`` on an
           existing config reaches the render layer.  Modelled on
           ``_wire_channels``.
        2. A direct connect on ``visual.events.trail``, so whole-dict
           replacement (``visual.trail = {...}``) rewires the per-config
           handlers and reslices.

        Note that an out-of-range axis assigned through route 2 surfaces as
        psygnal's ``EmitLoopError`` wrapping the ``ValueError``, not as a
        bare ``ValueError``: the check needs the store's ``ndim``, so it can
        only run inside the callback, and psygnal wraps whatever a callback
        raises.  The message and ``__cause__`` are preserved.  The
        ``add_graph`` path raises the ``ValueError`` directly.
        """
        for axis, config in visual.trail.items():
            self._connect_trail_config(visual, axis, config)

        handler = self._make_trail_dict_handler(visual)
        visual.events.trail.connect(handler)
        self._visual_psygnal_handlers.setdefault(visual.id, []).append(
            (visual.events.trail, handler)
        )

    def _connect_trail_config(
        self, visual: GraphVisual, axis: int, config: TrailConfig
    ) -> None:
        """Connect one ``TrailConfig``'s field events."""
        handler = self._make_trail_config_handler(visual, axis)
        config.events.connect(handler)
        self._visual_psygnal_handlers.setdefault(visual.id, []).append(
            (config.events, handler)
        )

    def _make_trail_config_handler(self, visual: GraphVisual, axis: int) -> Callable:
        """Return a psygnal catch-all handler for one ``TrailConfig``."""

        def _on_trail_config_psygnal(info: EmissionInfo) -> None:
            self._emit_trail_changed(visual, field_name=info.signal.name, axis=axis)

        return _on_trail_config_psygnal

    def _make_trail_dict_handler(self, visual: GraphVisual) -> Callable:
        """Return a handler for whole-dict replacement of ``visual.trail``.

        Revalidates the new keys, rewires the per-config handlers onto the
        new ``TrailConfig`` objects, and reslices.
        """

        def _on_trail_replaced(new_trail: dict) -> None:
            data_store = self._model.data.stores[UUID(visual.data_store_id)]
            self._validate_trail_axes(new_trail, data_store)
            for axis, config in new_trail.items():
                self._connect_trail_config(visual, axis, config)
            self._emit_trail_changed(visual)

        return _on_trail_replaced

    def _emit_trail_changed(
        self,
        visual: GraphVisual,
        field_name: str | None = None,
        axis: int | None = None,
    ) -> None:
        """Emit a TrailChangedEvent and reslice.

        The trail selects *which data is fetched*, so every change to it
        must trigger a reslice -- an appearance push alone would leave the
        old geometry on screen.
        """
        self._outgoing_events.emit(
            TrailChangedEvent(
                source_id=_source_id_override.get() or self._id,
                visual_id=visual.id,
                trail=dict(visual.trail),
                field_name=field_name,
                axis=axis,
            )
        )
        if visual.id in self._visual_to_scene:
            self.reslice_visual(visual.id)

    def _add_mesh_visual(
        self,
        scene_id: UUID,
        visual_model: BaseMeshVisual,
    ) -> BaseMeshVisual:
        """Wire and register a pre-built mesh visual, of one level or two."""
        import warnings

        if isinstance(visual_model.appearance, MeshPhongAppearance):
            if not self._render_manager.scene_has_lighting(scene_id):
                warnings.warn(
                    "MeshPhongAppearance requires lights in the scene. "
                    "Pass lighting='default' to the Scene model, otherwise "
                    "the mesh will render black.",
                    stacklevel=3,
                )
        data_store = self._model.data.stores[UUID(visual_model.data_store_id)]
        scene = self._model.scenes[scene_id]
        displayed_axes = scene.dims.selection.displayed_axes
        render_modes = self._scene_render_modes.get(
            scene_id, {"3d"} if len(displayed_axes) == 3 else {"2d"}
        )
        coarse_level = None
        if isinstance(visual_model, MultiscaleMeshVisual):
            level_count = getattr(data_store, "level_count", None)
            if level_count is None:
                raise TypeError(
                    "A MultiscaleMeshVisual needs a MultiscaleMeshStore, got "
                    f"{type(data_store).__name__}."
                )
            # Refuses a coarse_level the store does not have; None for a
            # store of one level, which then loads as a plain mesh.
            coarse_level = visual_model.lod.coarse_scale_index(level_count)
        gfx_visual = GFXMeshVisual(
            visual_model=visual_model,
            render_modes=render_modes,
            transform=visual_model.transform,
            axis_extents=data_store.axis_extents,
            coarse_level=coarse_level,
        )
        self._register_visual(
            scene_id, visual_model, gfx_visual, data_store, displayed_axes
        )
        return visual_model

    def _add_label_memory_visual(
        self,
        scene_id: UUID,
        visual_model: LabelMemoryVisual,
    ) -> LabelMemoryVisual:
        """Wire and register a pre-built LabelMemoryVisual."""
        data_store = self._model.data.stores[UUID(visual_model.data_store_id)]
        scene = self._model.scenes[scene_id]
        displayed_axes = scene.dims.selection.displayed_axes
        render_modes = self._scene_render_modes.get(
            scene_id, {"3d"} if len(displayed_axes) == 3 else {"2d"}
        )
        gfx_visual = GFXLabelMemoryVisual(
            visual_model=visual_model,
            data_store=data_store,
            render_modes=render_modes,
            transform=visual_model.transform,
        )
        self._register_visual(
            scene_id, visual_model, gfx_visual, data_store, displayed_axes
        )
        return visual_model

    # ------------------------------------------------------------------
    # Overlays
    # ------------------------------------------------------------------

    # Two categories share one registry, one bridge and one event pair:

    # * canvas overlays (``Canvas.overlays``) draw in screen space as a
    #   post-pass on one canvas, with their own camera;
    # * scene overlays (``Scene.overlays``) draw in the scene's world, in the
    #   main pass, by the scene camera.  Their geometry depends on the scene's
    # contents, so ``_refresh_scene_overlays`` rebuilds it whenever those
    # change.

    # The controller constructs the GFX objects; the render manager is a
    # passive registrar, as for visuals.

    def _build_gfx_canvas_overlay(
        self,
        canvas_id: UUID,
        overlay_model: CanvasOverlay,
    ) -> GFXCanvasOverlay:
        """Construct the render-layer overlay for a canvas overlay model.

        Raises
        ------
        TypeError
            If *overlay_model* has an unrecognised type.
        """
        canvas_view = self._render_manager._canvases[canvas_id]
        if isinstance(overlay_model, CenteredAxes2D):
            return GFXCenteredAxes2D(
                model=overlay_model,
                camera=canvas_view.camera,
            )
        if isinstance(overlay_model, DrawStatusOverlay):
            scene_id = self._canvas_to_scene[canvas_id]
            return GFXDrawStatusOverlay(
                overlay_model, lines=lambda: self._draw_status_lines(scene_id)
            )
        raise TypeError(
            f"Unrecognised canvas overlay type {type(overlay_model)!r}. "
            "Register a handler in _build_gfx_canvas_overlay."
        )

    def _build_gfx_scene_overlay(self, overlay_model: SceneOverlay) -> GFXSceneOverlay:
        """Construct the render-layer overlay for a scene overlay model.

        Raises
        ------
        TypeError
            If *overlay_model* has an unrecognised type.
        """
        if isinstance(overlay_model, SceneBoundingBox):
            return GFXSceneBoundingBox(overlay_model)
        raise TypeError(
            f"Unrecognised scene overlay type {type(overlay_model)!r}. "
            "Register a handler in _build_gfx_scene_overlay."
        )

    def add_canvas_overlay(
        self,
        canvas_id: UUID,
        overlay: CanvasOverlay,
    ) -> CanvasOverlay:
        """Attach a screen-space overlay to a specific canvas.

        The overlay is rendered as a post-pass on top of the main scene each
        frame.  It does not participate in reslicing, has no world-space
        transform, and is not added to ``scene.visuals``.  It is stored in the
        ``Canvas.overlays`` list of *canvas_id*, making it part of the
        serializable model, and its fields are live: assign to them directly
        or through `update_overlay_field`.

        Parameters
        ----------
        canvas_id : UUID
            ID of the canvas that should display the overlay.  Use
            `get_canvas_ids` to look up canvas IDs for a scene.
        overlay : CanvasOverlay
            Model-layer overlay description, e.g. a
            `CenteredAxes2D`.

        Returns
        -------
        CanvasOverlay
            The same overlay object passed in (for ID access or chaining).

        Raises
        ------
        KeyError
            If *canvas_id* is not registered.
        ValueError
            If an overlay with the same id is already registered.
        """
        scene_id = self._canvas_to_scene[canvas_id]
        self._check_new_overlay(overlay)
        canvas_model = self._model.scenes[scene_id].canvases[canvas_id]
        canvas_model.overlays.append(overlay)
        self._register_canvas_overlay(canvas_id, overlay)
        self._request_draw_for_scene(scene_id)
        return overlay

    def show_draw_status(self, canvas_id: UUID, overlay: DrawStatusOverlay) -> None:
        """Draw the visuals a canvas's view does not draw, as text on it.

        Unlike `add_canvas_overlay` the overlay is not put in
        ``Canvas.overlays``: it is a viewer setting (the convenience viewers
        attach one to every canvas they make), not part of the scene, so
        overlay listings and docks are unchanged.  Its fields stay live.
        Calling it again for the same canvas replaces the previous one.

        Parameters
        ----------
        canvas_id : UUID
            The canvas.
        overlay : DrawStatusOverlay
            Its appearance model.

        Raises
        ------
        KeyError
            If *canvas_id* is not registered.
        """
        scene_id = self._canvas_to_scene[canvas_id]
        previous = self._draw_status_overlays.pop(canvas_id, None)
        if previous is not None:
            old_model, old_gfx, old_handler = previous
            old_model.events.disconnect(old_handler)
            self._render_manager.remove_canvas_overlay(canvas_id, old_gfx)
        gfx_overlay = self._build_gfx_canvas_overlay(canvas_id, overlay)
        self._render_manager.add_canvas_overlay(canvas_id, gfx_overlay)

        def _on_field(info: EmissionInfo) -> None:
            gfx_overlay.apply(info.signal.name, info.args[0])
            self._request_draw_for_scene(scene_id)

        overlay.events.connect(_on_field)
        self._draw_status_overlays[canvas_id] = (overlay, gfx_overlay, _on_field)
        self._request_draw_for_scene(scene_id)

    def add_scene_overlay(
        self,
        scene_id: UUID,
        overlay: SceneOverlay,
    ) -> SceneOverlay:
        """Attach a world-space overlay to a scene.

        The overlay is drawn in the scene's world by the scene camera, in the
        main pass, on every canvas showing the scene.  Its geometry follows
        the scene: it is rebuilt when visuals are added or removed, a
        transform is replaced, the displayed axes change, or a store changes
        (signalled by `reslice_visual`).  It is stored in
        ``Scene.overlays``, and its fields are live.

        Parameters
        ----------
        scene_id : UUID
            ID of the scene that should hold the overlay.
        overlay : SceneOverlay
            Model-layer overlay description, e.g. a
            `SceneBoundingBox`.

        Returns
        -------
        SceneOverlay
            The same overlay object passed in.

        Raises
        ------
        KeyError
            If *scene_id* is not registered.
        ValueError
            If an overlay with the same id is already registered.
        NotImplementedError
            If the scene's selection is not axis aligned.
        """
        scene = self._model.scenes[scene_id]
        self._check_new_overlay(overlay)
        scene.overlays.append(overlay)
        self._register_scene_overlay(scene_id, overlay)
        return overlay

    def _check_new_overlay(self, overlay: CanvasOverlay | SceneOverlay) -> None:
        """Reject an overlay that is already registered.

        One model drives one render-layer object; registering it twice would
        leave two bridges writing to two nodes and ``remove_overlay`` able to
        find only one of them.
        """
        if overlay.id in self._overlays:
            raise ValueError(
                f"Overlay {overlay.name!r} (id={overlay.id}) is already "
                "registered.  Create a new overlay model instead."
            )

    def _register_canvas_overlay(self, canvas_id: UUID, overlay: CanvasOverlay) -> None:
        """Build, attach and bridge a canvas overlay already in its canvas model."""
        gfx_overlay = self._build_gfx_canvas_overlay(canvas_id, overlay)
        self._render_manager.add_canvas_overlay(canvas_id, gfx_overlay)
        entry = _OverlayEntry(
            model=overlay,
            gfx=gfx_overlay,
            kind="canvas",
            owner_id=canvas_id,
            scene_id=self._canvas_to_scene[canvas_id],
        )
        self._overlays[overlay.id] = entry
        self._wire_overlay(entry)

    def _register_scene_overlay(self, scene_id: UUID, overlay: SceneOverlay) -> None:
        """Build, attach, bridge and size a scene overlay already in its scene."""
        gfx_overlay = self._build_gfx_scene_overlay(overlay)
        self._render_manager.add_scene_overlay(scene_id, overlay.id, gfx_overlay)
        entry = _OverlayEntry(
            model=overlay,
            gfx=gfx_overlay,
            kind="scene",
            owner_id=scene_id,
            scene_id=scene_id,
        )
        self._overlays[overlay.id] = entry
        self._wire_overlay(entry)
        self._refresh_scene_overlays(scene_id, overlay_ids={overlay.id})
        self._request_draw_for_scene(scene_id)

    def _wire_overlay(self, entry: _OverlayEntry) -> None:
        """Bridge an overlay model's field changes to the render layer and bus.

        Two connections, as for the scene background: ``overlay.events`` for
        top-level fields (``visible``, an axis label, a wholesale
        ``appearance`` replacement), and ``overlay.appearance.events`` for
        appearance fields, since psygnal does not propagate a nested model's
        changes to its parent.  The second is moved when the appearance model
        is replaced.
        """
        handler = self._make_overlay_handler(entry.model.id)
        entry.model.events.connect(handler)
        entry.handlers.append((entry.model.events, handler))
        appearance = getattr(entry.model, "appearance", None)
        if appearance is not None:
            self._connect_overlay_appearance(entry, appearance)

    def _connect_overlay_appearance(
        self, entry: _OverlayEntry, appearance: Any
    ) -> None:
        """Attach the appearance bridge to *appearance*, detaching the old one."""
        if entry.appearance is not None and entry.appearance_handler is not None:
            entry.appearance.events.disconnect(entry.appearance_handler)
        handler = self._make_overlay_appearance_handler(entry.model.id)
        appearance.events.connect(handler)
        entry.appearance = appearance
        entry.appearance_handler = handler

    def _make_overlay_handler(self, overlay_id: UUID) -> Callable:
        """Return a psygnal catch-all handler for an overlay's own fields."""

        def _on_overlay_psygnal(info: EmissionInfo) -> None:
            entry = self._overlays.get(overlay_id)
            if entry is None:
                return
            name = info.signal.name
            value = info.args[0]
            if name == "appearance":
                if value is entry.appearance:
                    return
                self._connect_overlay_appearance(entry, value)
            self._push_overlay_change(entry, name, value)

        return _on_overlay_psygnal

    def _make_overlay_appearance_handler(self, overlay_id: UUID) -> Callable:
        """Return a psygnal catch-all handler for an overlay's appearance."""

        def _on_overlay_appearance_psygnal(info: EmissionInfo) -> None:
            entry = self._overlays.get(overlay_id)
            if entry is None:
                return
            self._push_overlay_change(
                entry, f"appearance.{info.signal.name}", info.args[0]
            )

        return _on_overlay_appearance_psygnal

    def _push_overlay_change(
        self, entry: _OverlayEntry, field_name: str, value: Any
    ) -> None:
        """Apply one overlay field change to the render layer and announce it."""
        entry.gfx.apply(field_name, value)
        if entry.kind == "scene" and field_name == "visible" and value:
            # A hidden scene overlay skips rebuilds; catch it up now.
            self._refresh_scene_overlays(entry.owner_id, overlay_ids={entry.model.id})
        resolved_source_id = _overlay_source_id_override.get() or self._id
        _SOURCE_ID_LOGGER.debug(
            "bridge  handler=_on_overlay_psygnal  overlay=%s  field=%s"
            "  resolved_source=%s  override_active=%s",
            entry.model.id,
            field_name,
            resolved_source_id,
            _overlay_source_id_override.get() is not None,
        )
        self._outgoing_events.emit(
            OverlayChangedEvent(
                source_id=resolved_source_id,
                overlay_id=entry.model.id,
                field_name=field_name,
                new_value=value,
            )
        )
        # Overlays are not visuals and never reslice, so nothing else on this
        # path asks for a frame.
        self._request_draw_for_scene(entry.scene_id)

    def _on_scene_box_changed(self, scene_id: UUID, *, replan: bool = True) -> None:
        """React to a change that can move the scene's data box.

        Called wherever the box can change: a visual added or removed,
        ``scene.visuals`` replaced, a store's extent, a transform, the
        displayed axes.  Measures the box once (every visual, hidden ones
        included), then, on each canvas of the scene:

        * a canvas waiting for a fit (`fit_camera` or a first visit found no
          box) is fitted now;
        * any other canvas keeps its camera, and its 3D camera's far plane
          grows if the box no longer fits in it (`CanvasView.grow_far_3d`).

        A canvas whose camera changed reports it: a jump whose camera reslice
        is queued, or, with *replan* ``False`` (the displayed-axes change,
        which plans the scene itself afterwards), an announcement only.  Then
        the occlusion radius follows the box, and the scene overlays are
        rebuilt from the same bounds.

        Parameters
        ----------
        scene_id : UUID
            The scene whose box may have changed.  An unregistered scene is
            ignored.
        replan : bool
            Whether a camera change reslices.
        """
        scene = self._model.scenes.get(scene_id)
        if scene is None:
            return
        bounds = scene_world_bounds(scene, self.get_data_store)
        box = project_bounds(bounds, scene.dims.selection.displayed_axes)
        if box is not None:
            for canvas_id in list(self._scene_to_canvases.get(scene_id, [])):
                self._follow_scene_box(canvas_id, box, replan=replan)
            self._push_scene_extent(scene_id, box)
        self._refresh_scene_overlays(scene_id, bounds=bounds)

    def _follow_scene_box(
        self,
        canvas_id: UUID,
        box: tuple[np.ndarray, np.ndarray],
        *,
        replan: bool,
    ) -> None:
        """Fit a waiting canvas to *box*, or grow its 3D far plane for it."""
        canvas_view = self._render_manager._canvases.get(canvas_id)
        if canvas_view is None:
            return
        if canvas_id in self._canvases_awaiting_fit:
            self._fit_canvas(canvas_id, box)
        elif not canvas_view.grow_far_3d(box):
            # Also the case in 2D: the box has two axes then, so a 3D camera
            # is caught up when the displayed axes go back to 3D, which comes
            # through here too.
            return
        if replan and canvas_view.is_fitted(canvas_view.dim):
            self._after_programmatic_camera_move(canvas_id, queue=True)
        else:
            # A camera not fitted yet is planned by the fit to come; with
            # *replan* off the caller plans.
            self._announce_camera_move(canvas_id, interactive=False)

    def _refresh_scene_overlays(
        self,
        scene_id: UUID,
        *,
        overlay_ids: set[UUID] | None = None,
        bounds: tuple[np.ndarray, np.ndarray] | None | object = _MEASURE,
    ) -> None:
        """Rebuild the scene overlays of *scene_id* for its current contents.

        Uses the scene's world bounds -- every visual, hidden ones included --
        and hands them with the displayed axes to each visible scene overlay
        whose last input differs.  A hidden overlay is skipped and caught up
        when it is shown.

        Parameters
        ----------
        scene_id : UUID
            The scene whose overlays to rebuild.  An unregistered scene is
            ignored.
        overlay_ids : set[UUID] or None
            Restrict the rebuild to these overlays.  ``None`` means all.
        bounds : tuple[np.ndarray, np.ndarray] or None
            The scene's world bounds when the caller already measured them
            (`_on_scene_box_changed`).  Measured here when not given.

        Raises
        ------
        NotImplementedError
            If the scene's selection is not axis aligned: the world ->
            rendered projection is then not a selection of axes.
        """
        scene = self._model.scenes.get(scene_id)
        if scene is None:
            return
        entries = [
            entry
            for entry in self._overlays.values()
            if entry.kind == "scene"
            and entry.owner_id == scene_id
            and entry.model.visible
            and (overlay_ids is None or entry.model.id in overlay_ids)
        ]
        if not entries:
            return
        displayed_axes = tuple(scene.dims.selection.displayed_axes)
        if bounds is _MEASURE:
            bounds = scene_world_bounds(scene, self.get_data_store)
        key = (
            displayed_axes,
            None if bounds is None else (bounds[0].tobytes(), bounds[1].tobytes()),
        )
        changed = False
        for entry in entries:
            if entry.extent_key == key:
                continue
            entry.gfx.update_scene_extent(bounds, displayed_axes)
            entry.extent_key = key
            changed = True
        if changed:
            self._request_draw_for_scene(scene_id)

    def get_overlay(self, overlay_id: UUID) -> CanvasOverlay | SceneOverlay:
        """Return the overlay model registered under *overlay_id*.

        Parameters
        ----------
        overlay_id : UUID
            The id of a canvas or scene overlay.

        Returns
        -------
        CanvasOverlay or SceneOverlay
            The live overlay model.

        Raises
        ------
        KeyError
            If no overlay with that id is registered.
        """
        return self._overlay_entry(overlay_id).model

    def _overlay_entry(self, overlay_id: UUID) -> _OverlayEntry:
        entry = self._overlays.get(overlay_id)
        if entry is None:
            raise KeyError(
                f"No overlay with id={overlay_id!r} found.  Add it with "
                "add_canvas_overlay or add_scene_overlay first."
            )
        return entry

    def remove_overlay(self, overlay_id: UUID) -> None:
        """Remove an overlay of either category.

        Disconnects its bridge, detaches it from the render layer, and removes
        it from ``Canvas.overlays`` / ``Scene.overlays``.

        Parameters
        ----------
        overlay_id : UUID
            ID of the overlay to remove.

        Raises
        ------
        KeyError
            If no overlay with that id is registered.
        """
        entry = self._overlay_entry(overlay_id)
        self._forget_overlay(overlay_id)
        if entry.kind == "scene":
            overlays = self._model.scenes[entry.owner_id].overlays
        else:
            overlays = (
                self._model.scenes[entry.scene_id].canvases[entry.owner_id].overlays
            )
        # By identity: model equality is not safe to rely on (a field
        # ``__eq__`` that raises degrades a model class to identity).
        overlays[:] = [overlay for overlay in overlays if overlay is not entry.model]
        self._request_draw_for_scene(entry.scene_id)

    def _forget_overlay(self, overlay_id: UUID) -> None:
        """Disconnect and detach one overlay, leaving its model list alone.

        Used by `remove_overlay` and by scene and canvas teardown, where
        the model list goes away with its owner.
        """
        entry = self._overlays.pop(overlay_id, None)
        if entry is None:
            return
        for signal, handler in entry.handlers:
            signal.disconnect(handler)
        if entry.appearance is not None and entry.appearance_handler is not None:
            entry.appearance.events.disconnect(entry.appearance_handler)
        if entry.kind == "scene":
            self._render_manager.remove_scene_overlay(entry.owner_id, overlay_id)
        else:
            self._render_manager.remove_canvas_overlay(entry.owner_id, entry.gfx)

    def update_overlay_field(
        self,
        overlay_id: UUID,
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one field on an overlay model.

        Tags the emitted ``OverlayChangedEvent`` with *source_id*.  GUI
        widgets should pass their ``widget_id`` so their own subscription
        can ignore the echo.

        Parameters
        ----------
        overlay_id : UUID
            Target overlay, of either category.
        field : str
            Dotted path on the overlay model: ``"visible"``, or
            ``"appearance.color"`` for an appearance field.
        value : Any
            New value for the field.
        source_id : UUID or None
            UUID to stamp on the emitted event.  Defaults to the controller's
            own ID.

        Raises
        ------
        KeyError
            If no overlay with that id is registered.
        """
        target = self._overlay_entry(overlay_id).model
        *parents, name = field.split(".")
        for parent in parents:
            target = getattr(target, parent)
        token = _overlay_source_id_override.set(source_id)
        try:
            setattr(target, name, value)
        finally:
            _overlay_source_id_override.reset(token)

    def set_overlay_visible(
        self,
        overlay_id: UUID,
        visible: bool,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Show or hide an overlay of either category.

        Equivalent to ``update_overlay_field(overlay_id, "visible", visible)``.

        Parameters
        ----------
        overlay_id : UUID
            ID of the overlay.
        visible : bool
            ``True`` to show the overlay, ``False`` to hide it.
        source_id : UUID or None
            UUID to stamp on the emitted ``OverlayChangedEvent``.

        Raises
        ------
        KeyError
            If no overlay with ``overlay_id`` is registered.
        """
        self.update_overlay_field(
            overlay_id, "visible", bool(visible), source_id=source_id
        )

    def _on_overlay_update(self, event: OverlayUpdateEvent) -> None:
        self.update_overlay_field(
            event.overlay_id, event.field, event.value, source_id=event.source_id
        )

    # ------------------------------------------------------------------
    # Canvas management
    # ------------------------------------------------------------------

    def add_canvas(
        self,
        scene_id: UUID,
        render_modes: set[str] | None = None,
        initial_dim: str | None = None,
        fov: float = 70.0,
        depth_range_3d: tuple[float, float] = (1.0, 8000.0),
        depth_range_2d: tuple[float, float] = (-500.0, 500.0),
        canvas_size: tuple[int, int] | None = None,
        fit_view_direction_3d: Mapping[AxisRef, float] | None = None,
        fit_up_3d: Mapping[AxisRef, float] | None = None,
    ) -> QWidget:
        """Create a canvas attached to a scene and return its embeddable widget.

        Parameters
        ----------
        scene_id : UUID
            ID of an existing scene.
        render_modes : set[str] or None
            Which camera modes to prepare on the canvas.  Each entry must be
            ``"2d"`` or ``"3d"``.  When ``None``, defaults to the scene's own
            ``render_modes``.  Pass ``{"2d", "3d"}`` for a canvas that can
            switch between views.
        initial_dim : str or None
            Which mode is active when the canvas first appears.  Must be a
            member of ``render_modes``.  When ``None``, inferred from the
            scene's current ``displayed_axes`` length (3 axes -> ``"3d"``,
            otherwise ``"2d"``).
        fov : float
            Vertical field of view in degrees for the 3D perspective camera.
            Ignored when ``"3d"`` is not in ``render_modes``.  Default ``70.0``.
        depth_range_3d : tuple[float, float]
            ``(near, far)`` clip distances for the 3D perspective camera.
            Default ``(1.0, 8000.0)``.  The range a fit starts from: a fit
            (`fit_camera`) and a change to the scene's data box raise far
            when the data needs more, so the whole box stays in view until
            the camera is zoomed out 4 times the fitted distance.  Near and
            a far that is already long enough are kept.
        depth_range_2d : tuple[float, float]
            ``(near, far)`` clip distances for the 2D orthographic camera.
            Default ``(-500.0, 500.0)``.
        canvas_size : tuple[int, int] or None
            Initial CSS pixel size for the anywidget canvas.  Ignored for the
            Qt gui (which is sized by its parent layout).  Defaults to
            ``(600, 600)`` when ``None`` for the anywidget gui.
        fit_view_direction_3d : Mapping[AxisRef, float] or None
            The direction the 3D camera looks along whenever it is fitted to
            the scene, as the component along each named world axis, e.g.
            ``{"z": 1.0, "y": -1.0, "x": -1.0}``.  An axis left out has
            component 0.  ``None`` (default) looks along minus all three
            displayed axes.

            The vector is used only while every axis it has a component on is
            displayed; otherwise the fit uses the default, without a warning.
            The same holds when it is parallel to the up vector in use.
        fit_up_3d : Mapping[AxisRef, float] or None
            The up direction of a fitted 3D camera, given like
            *fit_view_direction_3d*, e.g. ``{"z": -1.0}``.  ``None``
            (default) is the first displayed axis.

        Returns
        -------
        QWidget
            The render widget.  Embed with ``layout.addWidget(widget)``.

        Raises
        ------
        TypeError
            If a fit vector is not a mapping.
        KeyError
            If a fit vector names an axis the scene's world does not have.
        ValueError
            If ``initial_dim`` is supplied but is not a member of
            ``render_modes``, or a fit vector is zero, not finite, or the
            two are parallel.
        """
        scene = self._model.scenes[scene_id]
        world = scene.dims.world_coordinate_system
        fit_view_direction = normalize_axis_vector(
            world, fit_view_direction_3d, "fit_view_direction_3d"
        )
        fit_up = normalize_axis_vector(world, fit_up_3d, "fit_up_3d")
        check_not_parallel(fit_view_direction, fit_up)

        if render_modes is None:
            render_modes = scene.render_modes

        if initial_dim is None:
            initial_dim = (
                "3d" if len(scene.dims.selection.displayed_axes) == 3 else "2d"
            )

        if initial_dim not in render_modes:
            raise ValueError(
                f"initial_dim={initial_dim!r} is not in render_modes={render_modes!r}."
            )

        cameras: dict[str, CameraType] = {}
        if "3d" in render_modes:
            cameras["3d"] = PerspectiveCamera(
                fov=fov,
                near_clipping_plane=depth_range_3d[0],
                far_clipping_plane=depth_range_3d[1],
                controller=OrbitCameraController(enabled=True),
            )
        if "2d" in render_modes:
            cameras["2d"] = OrthographicCamera(
                near_clipping_plane=depth_range_2d[0],
                far_clipping_plane=depth_range_2d[1],
                controller=PanZoomCameraController(enabled=True),
            )

        canvas_model = Canvas(
            cameras=cameras,
            fit_view_direction_3d=fit_view_direction,
            fit_up_3d=fit_up,
        )
        return self.add_canvas_model(
            scene_id, canvas_model, initial_dim=initial_dim, canvas_size=canvas_size
        )

    def add_canvas_model(
        self,
        scene_id: UUID,
        canvas_model: Canvas,
        initial_dim: str | None = None,
        canvas_size: tuple[int, int] | None = None,
    ) -> QWidget:
        """Register a pre-built Canvas model with a scene.

        Used by ``from_model`` to restore canvases from a serialized
        ViewerModel, and called internally by ``add_canvas``.  Each camera
        in ``canvas_model.cameras`` gets its model's field of view, clipping
        planes and controller ``enabled``.  A camera whose model has a pose
        (``position``/``rotation`` other than the defaults; see
        `has_pose`) starts at it,
        with its extent and up, and is not fitted when its dim is
        first shown; any other camera is fitted as usual.  From then on,
        assigning a camera model's fields moves its camera; see
        `BaseCamera`.

        Parameters
        ----------
        scene_id : UUID
            ID of an existing scene.
        canvas_model : Canvas
            Pre-built canvas model.  Must have at least one entry in
            ``canvas_model.cameras``.
        initial_dim : str or None
            Which dim to activate first.  When ``None``, the one the scene
            shows (``"3d"`` with three displayed axes, ``"2d"`` with two) if
            ``canvas_model.cameras`` has it, otherwise its first key.
        canvas_size : tuple[int, int] or None
            Initial CSS pixel size for the anywidget canvas.  Ignored for the
            Qt gui.  Defaults to ``(600, 600)`` for the anywidget gui.

        Returns
        -------
        QWidget
            The render widget.

        Raises
        ------
        ValueError
            If ``canvas_model.cameras`` is empty, or if ``initial_dim`` is not
            a key in ``canvas_model.cameras``.
        """
        if not canvas_model.cameras:
            raise ValueError("canvas_model.cameras must not be empty.")

        if initial_dim is None:
            displayed = self._model.scenes[scene_id].dims.selection.displayed_axes
            shown = "3d" if len(displayed) == 3 else "2d"
            initial_dim = (
                shown
                if shown in canvas_model.cameras
                else next(iter(canvas_model.cameras))
            )

        if initial_dim not in canvas_model.cameras:
            raise ValueError(
                f"initial_dim={initial_dim!r} is not a key in "
                f"canvas_model.cameras ({list(canvas_model.cameras)!r})."
            )

        active_camera = canvas_model.cameras[initial_dim]
        depth_range = (
            active_camera.near_clipping_plane,
            active_camera.far_clipping_plane,
        )

        # Store the model using its existing id.
        self._model.scenes[scene_id].canvases[canvas_model.id] = canvas_model

        # Use canvas_model.id as the single canonical ID for both layers.
        if isinstance(active_camera, PerspectiveCamera):
            canvas_view = self._render_manager.add_canvas(
                canvas_model.id,
                scene_id,
                parent=self._widget_parent,
                dim=initial_dim,
                fov=active_camera.fov,
                depth_range=depth_range,
                gui=self._gui,
                size=canvas_size,
            )
        else:
            # OrthographicCamera: fov is not meaningful; omit it so CanvasView
            # uses its own internal default for the 3D camera it keeps in reserve.
            canvas_view = self._render_manager.add_canvas(
                canvas_model.id,
                scene_id,
                parent=self._widget_parent,
                dim=initial_dim,
                depth_range=depth_range,
                gui=self._gui,
                size=canvas_size,
            )

        canvas_view.set_event_bus(self._outgoing_events)

        # Fix the reserve (non-active) camera's depth range.  CanvasView builds
        # both the 2D and 3D cameras up front but applies only the active
        # camera's range to both; the reserve camera (e.g. the 3D perspective
        # camera when starting in 2D) is then left with the active camera's
        # range, which may have an invalid near plane and render nothing on the
        # first toggle.  Only the reserve camera is touched here: re-setting the
        # active camera's range would change its captured state and spuriously
        # emit a CameraChangedEvent (starting an unwanted camera motion).
        for dim_key, camera_model in canvas_model.cameras.items():
            if dim_key == initial_dim:
                continue
            reserve_range = (
                camera_model.near_clipping_plane,
                camera_model.far_clipping_plane,
            )
            # A model saved while the camera state reported an automatic
            # range as ``(0.0, 0.0)`` holds an empty one; it was automatic.
            if reserve_range[0] == reserve_range[1]:
                reserve_range = None
            canvas_view.set_depth_range_for_dim(dim_key, reserve_range)

        self._restore_camera_models(canvas_model.id, canvas_model)
        self._connect_camera_models(canvas_model.id, canvas_model)

        self._canvas_to_scene[canvas_model.id] = scene_id
        self._scene_to_canvases[scene_id].append(canvas_model.id)

        # Wire any overlays already stored on this canvas model to the render
        # layer.  For canvases created via add_canvas() this loop is a no-op
        # (overlays=[]).  For canvases restored from a serialized ViewerModel
        # the overlays list is already populated, so this call is sufficient —
        # from_model needs no additional overlay-restoration step.
        # _register_canvas_overlay is called directly rather than
        # add_canvas_overlay to avoid re-appending models that are already in
        # canvas_model.overlays.
        for overlay_model in canvas_model.overlays:
            self._register_canvas_overlay(canvas_model.id, overlay_model)
        # The rendered system is derived from (world, displayed_axes,
        # canvas_id) rather than stored on the Canvas: storing it would be a
        # second source of truth for displayed_axes.
        rendered, embedding = self._build_rendered(scene_id, canvas_model.id)
        self._rendered[canvas_model.id] = (rendered, embedding)
        self._register_coordinate_systems(rendered)
        self._push_fit_orientation(scene_id, canvas_model.id)
        # The first canvas is what makes a rendered system exist, so visuals
        # added before it could not be placed.  They can be now.
        self._push_render_spaces(scene_id)
        self._outgoing_events.emit(
            CanvasAddedEvent(
                source_id=self._id, scene_id=scene_id, canvas_id=canvas_model.id
            )
        )

        return canvas_view.widget

    # ------------------------------------------------------------------
    # Scene and visual lookup
    # ------------------------------------------------------------------

    def get_scene(self, scene_id: UUID) -> Scene:
        """Return the live Scene model for *scene_id*.

        Parameters
        ----------
        scene_id : UUID
            The id of a scene added to this controller.

        Returns
        -------
        Scene
            The live model: assigning its fields updates the view.

        Raises
        ------
        KeyError
            If no scene has that id.
        """
        return self._model.scenes[scene_id]

    def get_visual_scene_id(self, visual_id: UUID) -> UUID:
        """Return the id of the scene *visual_id* belongs to.

        Parameters
        ----------
        visual_id : UUID
            ID of a visual added to one of the controller's scenes.

        Returns
        -------
        UUID

        Raises
        ------
        KeyError
            If no visual with *visual_id* has been added.
        """
        try:
            return self._visual_to_scene[visual_id]
        except KeyError:
            raise KeyError(f"No visual with id {visual_id}") from None

    def get_data_store(self, store_id: UUID) -> BaseDataStore:
        """Return the registered data store for store_id.

        Parameters
        ----------
        store_id : UUID
            ID of a previously registered data store.

        Returns
        -------
        BaseDataStore

        Raises
        ------
        KeyError
            If no store with store_id has been registered.
        """
        return self._model.data.stores[store_id]

    def fit_camera(
        self,
        scene_id: UUID,
        canvas_id: UUID | None = None,
        *,
        interactive: bool = False,
        only_visible_visuals: bool = False,
    ) -> None:
        """Fit the camera to the box the scene's data occupies.

        The box is measured from the stores and transforms (every visual's
        store extent mapped into the world, projected onto the displayed
        axes), not from what has been drawn, so it is safe to call right
        after ``add_image`` / ``add_image_multiscale``, before any data has
        loaded.  The camera is fitted to the box's sphere; a 3D camera's far
        plane then grows, if it is short, to keep the box in view until the
        user has zoomed out 4 times the fitted distance.  Near is never
        changed.

        The move is a **jump**: camera-sensitive visuals (multiscale image
        and labels) reslice at once for the fitted view, and a camera motion
        in progress on the canvas ends.  A fit that leaves the camera where
        it is does nothing.  See `set_camera_state` for *interactive*.

        A scene with no data yet (only empty stores, or no visuals) cannot
        be fitted: its canvases are fitted when the scene first has a box,
        unless the camera is moved before that.

        Parameters
        ----------
        scene_id : UUID
            ID of the scene whose camera should be fitted.
        canvas_id : UUID or None
            If provided, fit only that canvas.  When ``None`` (default),
            all canvases attached to *scene_id* are fitted.
        interactive : bool
            Whether the move is a tick of a camera motion instead of a jump.
        only_visible_visuals : bool
            Fit to the visuals that are shown only (``appearance.visible``).
            The far plane still keeps every visual in view, so showing a
            hidden one later is not clipped.  With nothing shown, nothing
            happens.  Default ``False``: hidden visuals count.
        """
        targets = (
            [canvas_id]
            if canvas_id is not None
            else list(self._scene_to_canvases.get(scene_id, []))
        )
        far_box = self._displayed_scene_box(scene_id)
        fit_box = (
            self._displayed_scene_box(scene_id, only_visible=True)
            if only_visible_visuals
            else far_box
        )
        for cid in targets:
            canvas = self._render_manager._canvases.get(cid)
            if canvas is None:
                continue
            if fit_box is None:
                if not only_visible_visuals:
                    self._canvases_awaiting_fit.add(cid)
                continue
            self._fit_canvas(cid, fit_box, far_box)
            self._after_programmatic_camera_move(cid, interactive=interactive)
        self._push_scene_extent(scene_id, far_box)

    def _displayed_scene_box(
        self, scene_id: UUID, *, only_visible: bool = False
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """The scene's data box on its displayed axes, in displayed order.

        ``None`` when there is nothing to fit: no visual has an extent, or a
        displayed axis has no finite extent.
        """
        scene = self._model.scenes.get(scene_id)
        if scene is None:
            return None
        return project_bounds(
            scene_world_bounds(scene, self.get_data_store, only_visible=only_visible),
            scene.dims.selection.displayed_axes,
        )

    def _fit_canvas(
        self,
        canvas_id: UUID,
        box: tuple[np.ndarray, np.ndarray],
        far_box: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """Fit *canvas_id*'s active camera to *box*; in 3D grow far for *far_box*.

        Only the fit: the caller reports the move, each in its own way (a
        jump, an announcement without a reslice, or a queued reslice).
        """
        self._render_manager._canvases[canvas_id].fit_to_box(box, far_box=far_box)
        self._canvases_awaiting_fit.discard(canvas_id)

    def _push_scene_extent(
        self, scene_id: UUID, box: tuple[np.ndarray, np.ndarray] | None
    ) -> None:
        """Hand the diagonal of the scene's *box* to its canvases' occlusion pass."""
        if box is None:
            return
        diagonal = float(np.linalg.norm(np.asarray(box[1]) - np.asarray(box[0])))
        self._render_manager.set_scene_extent(scene_id, diagonal)

    def get_scene_by_name(self, name: str) -> Scene:
        """Return the live Scene model for the given name.

        Parameters
        ----------
        name : str
            The scene's ``name``.

        Returns
        -------
        Scene
            The live model.

        Raises
        ------
        KeyError
            If no scene with that name exists.
        """
        for scene in self._model.scenes.values():
            if scene.name == name:
                return scene
        raise KeyError(f"No scene named {name!r}")

    def get_canvas_ids(self, scene_id: UUID) -> list[UUID]:
        """Return the IDs of all canvases registered for *scene_id*.

        Parameters
        ----------
        scene_id : UUID
            ID of an existing scene.

        Returns
        -------
        list[UUID]
            Canvas IDs in registration order.  Empty if no canvases have
            been added yet.
        """
        return list(self._scene_to_canvases.get(scene_id, []))

    @property
    def canvas_ids(self) -> tuple[UUID, ...]:
        """IDs of every canvas registered with this controller, across scenes.

        Scene-scoped callers want `get_canvas_ids`; this is for code that
        must find canvases without knowing which scene they belong to -- the Qt
        window composite in
        `screenshot_window` walks this to discover
        which canvases live inside a given window.
        """
        return tuple(self._render_manager._canvases)

    def get_canvas_view(self, canvas_id: UUID) -> CanvasView:
        """Return the render-layer ``CanvasView`` for *canvas_id*.

        Provides access to the rendering backend (camera, widget, overlays)
        for a canvas registered via `add_canvas` or
        `add_canvas_model`.

        Parameters
        ----------
        canvas_id : UUID
            ID of a registered canvas.

        Returns
        -------
        CanvasView

        Raises
        ------
        KeyError
            If *canvas_id* is not registered.
        """
        return self._render_manager._canvases[canvas_id]

    def get_camera_state(self, canvas_id: UUID) -> CameraState:
        """Return a snapshot of the current camera state for *canvas_id*.

        Useful for seeding downstream widgets (e.g. orientation overlays)
        with the post-fit camera state without constructing a synthetic
        ``CameraChangedEvent``.

        Parameters
        ----------
        canvas_id : UUID
            ID of a registered canvas.

        Returns
        -------
        CameraState

        Raises
        ------
        KeyError
            If *canvas_id* is not registered.
        """
        return self.get_canvas_view(canvas_id).capture_camera_state()

    def screenshot(
        self,
        canvas_id: UUID,
        size: tuple[int, int] | None = None,
        scale: float = 1.0,
        *,
        frames: int | Literal["converged"] = 1,
        **capture_kwargs,
    ) -> np.ndarray:
        """Capture a reproducible screenshot as an RGBA uint8 array.

        The frame is rendered on a **dedicated offscreen canvas** built on the
        same scene, not read back from the canvas on screen.  Two captures of
        the same viewer state therefore produce byte-identical arrays (on the
        same machine and GPU driver), at exactly the size asked for, whether
        or not anything is on screen and whichever GUI toolkit is in use.

        *canvas_id* selects a **viewpoint, not a surface**: the capture copies
        that canvas's camera, dimensionality and depth range, then renders its
        own frame.  Use `screenshot_scene` to capture a scene that has
        no canvas at all.

        What the capture shows is the data **currently resident on the GPU**.
        It does not reslice, so a multiscale scene is captured at the level of
        detail already loaded; a higher *scale* enlarges that level rather
        than fetching a finer one.  Call `on_scene_ready` (or use the
        convenience launchers' ``on_ready``) before capturing if a load may
        still be in flight.

        Parameters
        ----------
        canvas_id : UUID
            ID of a registered canvas, whose viewpoint the capture copies.
        size : tuple[int, int] or None
            Target ``(width, height)`` in pixels before *scale*.  Defaults to
            the canvas's physical size, so an unqualified call reproduces the
            on-screen framing.
        scale : float
            Multiplier applied to *size*.  ``scale=2`` doubles the output
            resolution.
        frames : int or "converged"
            ``1`` (default) disables temporal accumulation and draws a single
            frame.  ``"converged"`` enables it and draws the number of frames
            the accumulator needs to settle (44 at the default blend weight)
            -- what you want whenever ambient occlusion is enabled, since a
            single-sample AO frame is visibly noisy.  ``N`` draws exactly N
            accumulated frames.
        **capture_kwargs
            Forwarded to the capture helper (``max_frames``, ``residual``).

        Returns
        -------
        np.ndarray
            RGBA uint8 array of shape ``(height, width, 4)``.

        Raises
        ------
        KeyError
            If *canvas_id* is not registered.
        RuntimeError
            If ``frames="converged"`` would need more than ``max_frames``
            frames to settle.
        """
        return capture_scene(
            self._render_manager,
            self._canvas_to_scene[canvas_id],
            seed_canvas_id=canvas_id,
            size=size,
            scale=scale,
            frames=frames,
            **capture_kwargs,
        )

    def screenshot_scene(
        self,
        scene_id: UUID,
        size: tuple[int, int] | None = None,
        scale: float = 1.0,
        *,
        frames: int | Literal["converged"] = 1,
        dim: str | None = None,
        **capture_kwargs,
    ) -> np.ndarray:
        """Capture *scene_id* without needing a canvas to exist.

        The same offscreen capture as `screenshot`, but with the camera
        fitted to the scene rather than copied from a canvas -- so a scene can
        be captured with no window, no widget and no event loop.

        **A scene with no canvas has no data.**  Slice requests are planned
        per canvas, from its camera, size and frustum, so ``reslice_all`` on a
        scene with no canvas requests nothing and this returns a correct
        picture of an empty scene.  Add a canvas (``add_canvas``) and let the
        reslice complete before capturing; ``cellier.convenience.capture`` does exactly
        that.  This method's own fit is for the case where a canvas exists but
        its viewpoint is not the one you want.

        Parameters
        ----------
        scene_id : UUID
            ID of the scene to render.
        size : tuple[int, int] or None
            Target ``(width, height)`` before *scale*.  Defaults to
            ``(600, 600)``.
        scale : float
            Multiplier applied to *size*.
        frames : int or "converged"
            See `screenshot`.
        dim : str or None
            ``"2d"`` or ``"3d"``.  Inferred from the scene's displayed axes
            when ``None``.
        **capture_kwargs
            Forwarded to the capture helper.

        Returns
        -------
        np.ndarray
            RGBA uint8 array of shape ``(height, width, 4)``.
        """
        if dim is None:
            scene = self._model.scenes[scene_id]
            dim = "3d" if len(scene.dims.selection.displayed_axes) == 3 else "2d"
        return capture_scene(
            self._render_manager,
            scene_id,
            seed_canvas_id=None,
            size=size,
            scale=scale,
            frames=frames,
            dim=dim,
            fit_box=self._displayed_scene_box(scene_id),
            **capture_kwargs,
        )

    def get_visual_model(self, visual_id: UUID) -> BaseVisual:
        """Return the live visual model for *visual_id*, from any scene.

        Parameters
        ----------
        visual_id : UUID
            The id of a visual added to one of this controller's scenes.

        Returns
        -------
        BaseVisual
            The live model, of whatever visual type was added.

        Raises
        ------
        KeyError
            If no visual has that id.
        """
        for scene in self._model.scenes.values():
            for visual in scene.visuals:
                if visual.id == visual_id:
                    return visual
        raise KeyError(f"No visual with id {visual_id}")

    # ------------------------------------------------------------------
    # Reslicing
    # ------------------------------------------------------------------

    def _build_visual_configs_for_scene(
        self, scene_id: UUID
    ) -> dict[UUID, VisualRenderConfig]:
        """Build a VisualRenderConfig dict from all visuals in a scene."""
        scene = self._model.scenes[scene_id]
        configs: dict[UUID, VisualRenderConfig] = {}
        for visual in scene.visuals:
            configs[visual.id] = self._render_config_for(scene_id, visual)
        return configs

    def _render_config_for(
        self, scene_id: UUID, visual: BaseVisual
    ) -> VisualRenderConfig:
        """Build one visual's render settings, with the plan mode of the moment.

        The one place a plan mode is decided, so every reslice path agrees:
        while the scene's dims are being scrubbed, a visual with
        ``plans_coarse_while_moving`` for the scene's view (2D or 3D) plans
        ``BACKSTOP_ONLY`` and joins the scene's ``_replan_on_dims_end`` set,
        which the scrub's end plans in full.  A visual that scrub handed to a camera
        end stays ``BACKSTOP_ONLY`` until then.

        A drag of the visual's planes has no plan mode: while it holds the
        plan nothing is planned at all (`_plane_drag_holds_plan`), and
        a reslice that does reach here during one is a jump, planned in full.
        A drag of the visual's transform plans ``BACKSTOP_ONLY`` in a 2D view
        with ``plans_coarse_while_moving``, and holds the plan in a 3D view
        as a plane drag does.

        A visual in plane mode with no plane to draw in this view draws
        nothing, so it is not sliced.
        """
        config = _visual_render_config(visual)
        if config.slicing_enabled and self._plane_mode_draws_nothing(scene_id, visual):
            config = dataclasses.replace(config, slicing_enabled=False)
        if config.slicing_enabled and not self._view_draws(visual.id):
            # A view that cannot draw the visual loads nothing for it.
            config = dataclasses.replace(config, slicing_enabled=False)
        if self._dims_driver.is_active(scene_id) and visual.plans_coarse_while_moving(
            self._n_displayed_dims(scene_id)
        ):
            self._replan_on_dims_end.setdefault(scene_id, set()).add(visual.id)
            return dataclasses.replace(config, plan_mode=PlanMode.BACKSTOP_ONLY)
        if self._transform_drag_plans_coarse(visual):
            # A tick of a transform drag in a 2D view: the drag's end
            # plans the target.
            self._replan_on_transform_end.add(visual.id)
            return dataclasses.replace(config, plan_mode=PlanMode.BACKSTOP_ONLY)
        if visual.id in self._replan_on_camera_end.get(scene_id, ()):
            # Left to a camera end by the scrub that just ended.
            return dataclasses.replace(config, plan_mode=PlanMode.BACKSTOP_ONLY)
        return config

    # ------------------------------------------------------------------
    # Coordinate systems: the registry, and the runtime systems
    # ------------------------------------------------------------------

    def coordinate_system(self, system_id: UUID) -> CoordinateSystemType:
        """Return the coordinate system with *system_id*.

        Three ``transform`` methods -- ``map_bounding_box``, ``then`` and
        ``validate_against`` -- take coordinate system **objects** while a
        transform stores only their ids, so composing anything needs this
        lookup.  It is a plain dict: no edges, no path finding and no
        automatic composition.

        Parameters
        ----------
        system_id : UUID
            The system's id.

        Returns
        -------
        CoordinateSystemType
            The registered system.

        Raises
        ------
        KeyError
            If no system with that id is registered.  A stored transform
            naming an unregistered system usually means it outlived the scene
            or store that owned its endpoint.
        """
        try:
            return self._coordinate_systems[system_id]
        except KeyError:
            raise KeyError(
                f"No coordinate system {system_id} is registered.  It belongs "
                f"to a scene, data store, canvas or visual that is not in "
                f"this viewer."
            ) from None

    def _register_coordinate_systems(self, *systems: CoordinateSystemType) -> None:
        """Add systems to the registry, keyed by id."""
        for system in systems:
            self._coordinate_systems[system.id] = system

    def _forget_coordinate_systems(self, *systems: CoordinateSystemType) -> None:
        """Drop systems from the registry."""
        for system in systems:
            self._coordinate_systems.pop(system.id, None)

    def _ensure_data_coordinate_systems(
        self,
        scene_id: UUID,
        data_store: Any,
        visual_model: Any = None,
        channel_axis: int | None = None,
    ) -> None:
        """Give *data_store* coordinate systems if it does not have its own.

        A store that can say what its axes are -- an OME-Zarr reader, or any
        store constructed with ``data_coordinate_systems=`` -- already carries
        them, and this is a no-op.  A bare ``ImageMemoryStore(data=arr)``
        cannot say, so it takes the trailing axes of the scene's world: their
        names, types and units, with fresh ids.

        That is not a silent default (an axis type is never defaulted).  The
        world was declared explicitly by the caller, axis types included;
        inheriting from it is what makes the ``data -> world`` transform
        typecheck by construction rather than by luck.
        """
        if data_store.data_coordinate_systems:
            install_level_transforms(data_store)
            # A store restored or built with its transforms already set skips
            # the install, and with it the check: run it here.
            validate_store_levels(data_store)
            self._register_coordinate_systems(*data_store.data_coordinate_systems)
            return
        ndim = getattr(data_store, "ndim", None)
        if ndim is None:
            return
        world = self._model.scenes[scene_id].dims.world_coordinate_system
        # A store wider than its world has axes the world does not model at
        # all, and for a multichannel visual the widest one is the channel
        # axis -- which the visual is the only object to know about.  When the
        # world does have room for every data axis, it says what they are and
        # nothing is declared: a world that already carries a channel axis
        # must be the one the store's channel axis maps to.
        declared: dict[int, tuple[str, str]] = {}
        if channel_axis is None:
            channel_axis = getattr(visual_model, "channel_axis", None)
        if channel_axis is not None and int(ndim) > world.ndim:
            declared[int(channel_axis)] = ("c", "channel")
        systems = level_coordinate_systems(
            data_store.id,
            data_axes_from_world(world, int(ndim), declared),
            int(getattr(data_store, "n_levels", 1)),
            data_store.name,
        )
        data_store.data_coordinate_systems = systems
        # The pyramid's numbers are the store's; the systems are what makes
        # them transforms, and they only exist now.
        install_level_transforms(data_store)
        self._register_coordinate_systems(*systems)

    def _prepare_transform(
        self,
        scene_id: UUID,
        data_store: Any,
        transform: Any,
        channel_axis: int | None = None,
    ) -> AffineTransform | None:
        """Resolve what a visual's ``data -> world`` transform should be.

        Called by every ``add_*`` before the visual model is built: it
        installs the store's coordinate systems, supplies the default when no
        transform was given, and checks that a supplied one names the store's
        and the scene's own systems rather than a look-alike pair.

        Parameters
        ----------
        scene_id : UUID
            The scene the visual is going into.
        data_store : Any
            The store it reads from.
        transform : Any
            A transform (passed through after its endpoints are checked), or
            ``None`` (the identity between the two systems).
        channel_axis : int or None
            For a multichannel visual, the data axis it composites.

        Returns
        -------
        AffineTransform or None
            ``None`` only when the store cannot say what its axes are, in
            which case nothing downstream can place it either.
        """
        self._ensure_data_coordinate_systems(
            scene_id, data_store, channel_axis=channel_axis
        )
        if not data_store.data_coordinate_systems:
            return transform
        world = self._model.scenes[scene_id].dims.world_coordinate_system
        level_zero = data_store.data_coordinate_systems[0]
        if transform is None:
            return default_data_to_world(level_zero, world)
        if transform.input_coordinate_system != level_zero.id:
            raise ValueError(
                f"This transform maps out of coordinate system "
                f"{transform.input_coordinate_system}, but the store's level-0 "
                f"system is {level_zero.id} ('{level_zero.name}').  Build it "
                f"against the store's own system -- a transform names its "
                f"endpoints, so one built elsewhere describes a different space."
            )
        if transform.output_coordinate_system != world.id:
            raise ValueError(
                f"This transform maps into coordinate system "
                f"{transform.output_coordinate_system}, but the scene's world "
                f"is {world.id} ('{world.name}').  Build it against the "
                f"scene's own world."
            )
        return transform

    def _build_rendered(
        self, scene_id: UUID, canvas_id: UUID
    ) -> tuple[RenderedCoordinateSystem, AffineTransform]:
        """Build one canvas's rendered system and its embedding into the world.

        The rendered system is built in **cellier displayed order**: for a
        ``TZYX`` world displayed as ``ZYX`` its axes are ``("Z", "Y", "X")``,
        so ``displayed_axes``, the ``slice_indices`` keys, the GUI sliders and
        ``axis_names()`` all agree.  The
        ``(z, y, x) -> (x, y, z)`` reversal is not carried here; it stays at
        the pygfx boundary.

        The embedding is built by `_build_rendered_embedding`.
        """
        scene = self._model.scenes[scene_id]
        world = scene.dims.world_coordinate_system
        displayed_axes = tuple(scene.dims.selection.displayed_axes)
        rendered = RenderedCoordinateSystem.from_world(
            world,
            [world.axes[axis].id for axis in displayed_axes],
            canvas_id,
        )
        return rendered, self._build_rendered_embedding(scene_id, rendered)

    def _build_rendered_embedding(
        self, scene_id: UUID, rendered: RenderedCoordinateSystem
    ) -> AffineTransform:
        """Build the ``rendered -> world`` embedding of an existing system.

        The embedding's linear block is a selection matrix, and every world
        axis the canvas does not display is a ``constant_output_axes`` entry
        -- never a broadcast one.  A sliced axis sits at its slice position.

        Takes the rendered system rather than building one: its axis ids are
        fresh on every ``from_world`` call, so an embedding built from a new
        system would not start at the one the canvas and its visuals hold.
        """
        scene = self._model.scenes[scene_id]
        world = scene.dims.world_coordinate_system
        selection = scene.dims.selection
        displayed_axes = tuple(selection.displayed_axes)
        constant: dict[Any, float] = {}
        for axis in range(world.ndim):
            if axis in displayed_axes:
                continue
            constant[world.axes[axis].id] = float(
                getattr(selection, "slice_indices", {}).get(axis, 0.0)
            )
        embedding = AffineTransform.from_axis_map(
            rendered,
            world,
            axis_map={
                rendered.axes[index].id: world.axes[axis].id
                for index, axis in enumerate(displayed_axes)
            },
            constant_output_axes=constant,
            name="rendered_to_world",
        )
        return embedding

    def _rebuild_rendered(self, scene_id: UUID) -> None:
        """Rebuild the rendered system and embedding for every canvas on a scene.

        The trigger is a ``displayed_axes`` change, a **pure reorder
        included**: a transpose is a different rendered system with a
        different axis order, even though it fetches identical data.
        """
        for canvas_id in self._scene_to_canvases.get(scene_id, []):
            previous = self._rendered.get(canvas_id)
            if previous is not None:
                self._forget_coordinate_systems(previous[0])
            rendered, embedding = self._build_rendered(scene_id, canvas_id)
            self._rendered[canvas_id] = (rendered, embedding)
            self._register_coordinate_systems(rendered)
            # Before the camera switch that follows a displayed-axes change,
            # so a first fit in 3D already has the orientation for the new
            # axes.
            self._push_fit_orientation(scene_id, canvas_id)

    def _resolve_fit_orientation_3d(
        self,
        scene_id: UUID,
        canvas_id: UUID,
        view_direction: AxisVector | None = None,
        up: AxisVector | None = None,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """A 3D fit's view direction and up vector, in pygfx ``(x, y, z)`` order.

        Each vector is the argument when it lies on the displayed axes, else
        the canvas model's, else the default; see
        `resolve_fit_orientation`.
        The scene must display three axes.
        """
        scene = self._model.scenes[scene_id]
        world = scene.dims.world_coordinate_system
        canvas_model = scene.canvases[canvas_id]
        resolved_view_direction, resolved_up = resolve_fit_orientation(
            [view_direction, canvas_model.fit_view_direction_3d],
            [up, canvas_model.fit_up_3d],
            [world.axes[axis].id for axis in scene.dims.selection.displayed_axes],
        )
        # Displayed order is cellier's; pygfx's is the reverse.
        return resolved_view_direction[::-1], resolved_up[::-1]

    def _push_fit_orientation(self, scene_id: UUID, canvas_id: UUID) -> None:
        """Give a canvas the 3D fit orientation for the displayed axes.

        Does nothing while the scene displays two axes: the orientation is
        pushed when it next displays three, before the camera is fitted.
        """
        canvas_view = self._render_manager._canvases.get(canvas_id)
        scene = self._model.scenes[scene_id]
        if canvas_view is None or len(scene.dims.selection.displayed_axes) != 3:
            return
        canvas_view.set_fit_orientation_3d(
            *self._resolve_fit_orientation_3d(scene_id, canvas_id)
        )

    def _rebuild_rendered_embedding(self, scene_id: UUID) -> None:
        """Refresh only the ``rendered -> world`` half after a slice move.

        The rendered system itself is unchanged -- same axes, same ids -- so
        it is reused rather than rebuilt, which is what keeps axis ids stable
        across a slider drag.  The new embedding is built against that same
        system, so the pair keeps agreeing on its ids.
        """
        for canvas_id in self._scene_to_canvases.get(scene_id, []):
            entry = self._rendered.get(canvas_id)
            if entry is None:
                continue
            rendered = entry[0]
            embedding = self._build_rendered_embedding(scene_id, rendered)
            self._rendered[canvas_id] = (rendered, embedding)

    def _forget_rendered(self, canvas_id: UUID) -> None:
        """Drop a canvas's rendered system."""
        entry = self._rendered.pop(canvas_id, None)
        if entry is not None:
            self._forget_coordinate_systems(entry[0])

    def _retained_data_axes(
        self, visual_id: UUID, level_zero: Any, scene: Any
    ) -> list[int]:
        """The data axes a visual's geometry keeps, ascending.

        Which data axis a displayed **world** axis names is a question only the
        visual's ``data -> world`` transform can answer.  Subtracting a
        trailing-alignment offset gets the same answer whenever the transform
        preserves axis order, which is nearly always -- and gets a wrong one,
        or an out-of-range one, when it does not: a ``zyx`` store broadcast
        into a ``czyx`` world would be asked for data axis 3, and a store whose
        transform permutes its axes would hand over the wrong columns without
        complaint.  So the correspondence is read off the matrix, and the
        offset is only the fallback for a visual with no transform yet.

        Ascending data-axis order, never ``displayed_axes`` order:
        ``axis_selections`` is assembled per data axis ascending and numpy
        returns an array whose axes are ascending, so a display permutation
        lives in the transform and never in the data.
        """
        displayed = getattr(scene.dims.selection, "displayed_axes", ())
        visual = self._model_visual_or_none(visual_id)
        transform = getattr(visual, "transform", None)
        if self._brick_route_axes(visual_id) is not None:
            # A 2D slice node: the data axes its three world axes read.
            return list(self._slice_route_entry(visual_id)[2])
        classification = (
            self.view_classification(visual_id) if transform is not None else None
        )
        if (
            classification is not None
            and classification.alignment is SliceAlignment.OBLIQUE
            and not isinstance(visual, _RASTER_VISUALS)
        ):
            # A geometry visual in a view that tilts its slice: it is drawn
            # in the world frame from every data axis a displayed world
            # axis reads, so those are the ones it keeps.
            return list(transform.data_axes_feeding(displayed))
        if classification is not None:
            return list(retained_raster_axes(transform, classification, displayed))
        offset = scene.dims.world_coordinate_system.ndim - level_zero.ndim
        return sorted(
            axis - offset for axis in displayed if 0 <= axis - offset < level_zero.ndim
        )

    def _rebuild_visual_space(
        self, visual_id: UUID, render_mode: str, data_store: Any
    ) -> None:
        """Build the space one visual's geometry is uploaded in, for one mode.

        See `_retained_data_axes` for why the axis correspondence is read
        off the transform rather than assumed positional.
        """
        if not data_store.data_coordinate_systems:
            return
        level_zero = data_store.data_coordinate_systems[0]
        scene_id = self._visual_to_scene.get(visual_id)
        if scene_id is None:
            return
        key = (visual_id, render_mode)
        previous = self._visual_spaces.get(key)
        if not self._view_draws(visual_id):
            # Nothing places geometry in a view that cannot draw it.
            if previous is not None:
                self._forget_coordinate_systems(previous)
                del self._visual_spaces[key]
            return
        retained = self._retained_data_axes(
            visual_id, level_zero, self._model.scenes[scene_id]
        )
        if not retained:
            return
        if previous is not None:
            self._forget_coordinate_systems(previous)
        space = VisualCoordinateSystem.from_data(
            level_zero,
            [level_zero.axes[axis].id for axis in retained],
            visual_id,
            name=f"visual_{render_mode}",
        )
        self._visual_spaces[key] = space
        self._register_coordinate_systems(space)

    def render_spaces(self, visual_id: UUID) -> RenderSpaces | None:
        """The systems a visual's render-layer counterpart places geometry with.

        ``None`` when the visual is not placeable yet -- its store has no
        coordinate systems, or the scene has no canvas and so no rendered
        system -- or the view does not draw it.  On the brick route they are
        the 2D slice node's own systems.

        Parameters
        ----------
        visual_id : UUID
            The visual to ask about.

        Returns
        -------
        RenderSpaces or None
            The systems, or ``None`` as above.
        """
        scene_id = self._visual_to_scene.get(visual_id)
        if scene_id is None:
            return None
        visual_model = self._get_visual_model(visual_id)
        store = self._model.data.stores.get(UUID(visual_model.data_store_id))
        if store is None or not store.data_coordinate_systems:
            return None
        scene = self._model.scenes[scene_id]
        displayed_axes = scene.dims.selection.displayed_axes
        space = self._visual_spaces.get(
            (visual_id, self._space_mode(visual_id, displayed_axes))
        )
        if space is None:
            return None
        if not self._view_draws(visual_id):
            return None
        slice_axes = self._brick_route_axes(visual_id)
        if slice_axes is not None:
            return self._slice_render_spaces(visual_id, slice_axes, space, store)
        rendered = self._scene_rendered(scene_id)
        if rendered is None:
            return None
        rendered_cs, rendered_to_world = rendered
        level_zero = store.data_coordinate_systems[0]
        retained = self._retained_data_axes(visual_id, level_zero, scene)
        return build_render_spaces(
            level_zero,
            space,
            scene.dims.world_coordinate_system,
            rendered_cs,
            rendered_to_world,
            visual_model.transform,
            retained,
            data_levels=store.data_coordinate_systems,
            level_transforms=store_level_transforms(store),
            classification=self.view_classification(visual_id),
        )

    def value_render_spaces(self, visual_id: UUID) -> RenderSpaces | None:
        """The value side's systems for a MaskedImage.

        Keyed by the MaskedImage's own id: the value side has no id of its
        own.  The route, the rendered system and its embedding are the
        mask's (one canvas draws both); the value store's own
        classification, retained axes, visual system and levels come from
        its world transform, ``transform @ value_to_mask``.

        Parameters
        ----------
        visual_id : UUID
            The MaskedImage.

        Returns
        -------
        RenderSpaces or None
            ``None`` whenever `render_spaces` is (the view does not
            draw the visual, no canvas yet, ...), so the two sides cannot
            disagree about whether the visual is placed; also for a visual
            that is not a MaskedImage.
        """
        visual = self._model_visual_or_none(visual_id)
        if not isinstance(visual, MaskedImageVisual):
            return None
        mask_spaces = self.render_spaces(visual_id)
        value_store = self._model.data.stores.get(UUID(visual.value_store_id))
        if (
            mask_spaces is None
            or value_store is None
            or not value_store.data_coordinate_systems
        ):
            self._forget_value_space(visual_id)
            return None
        scene = self._model.scenes[self._visual_to_scene[visual_id]]
        displayed = tuple(scene.dims.selection.displayed_axes)
        level_zero = value_store.data_coordinate_systems[0]
        transform = value_world_transform(
            visual.transform,
            visual.value_to_mask,
            level_zero,
            scene.dims.world_coordinate_system,
        )
        route_axes = self._brick_route_axes(visual_id)
        classification = classify_view(transform, displayed)
        if route_axes is not None:
            retained = _slice_layout(classification.effective_transform, route_axes)
            classification = classify_view(transform, route_axes)
            mode = "slice"
        else:
            retained = retained_raster_axes(transform, classification, displayed)
            mode = _render_mode_for(displayed)
        if not retained:
            self._forget_value_space(visual_id)
            return None
        cached = self._value_spaces.get(visual_id)
        if cached is not None and cached[0] == mode and cached[1] == retained:
            space = cached[2]
        else:
            self._forget_value_space(visual_id)
            space = VisualCoordinateSystem.from_data(
                level_zero,
                [level_zero.axes[axis].id for axis in retained],
                visual_id,
                name=f"value_{mode}",
            )
            self._register_coordinate_systems(space)
            self._value_spaces[visual_id] = (mode, retained, space)
        return build_render_spaces(
            level_zero,
            space,
            mask_spaces.world,
            mask_spaces.rendered,
            mask_spaces.rendered_to_world,
            transform,
            list(retained),
            data_levels=value_store.data_coordinate_systems,
            level_transforms=store_level_transforms(value_store),
            classification=classification,
        )

    def _set_render_spaces(self, gfx_visual: Any, visual_id: UUID) -> None:
        """Hand a render visual its systems; a MaskedImage gets both sides'."""
        spaces = self.render_spaces(visual_id)
        if isinstance(gfx_visual, GFXMaskedImageVisual):
            gfx_visual.set_render_spaces(spaces, self.value_render_spaces(visual_id))
        else:
            gfx_visual.set_render_spaces(spaces)

    @staticmethod
    def _pick_axes_paired(
        transform: Any, displayed_axes: Sequence[int], data_axis_of_world: dict
    ) -> bool:
        """Whether a pick's displayed coordinates pair with data axes one to one.

        True for an axis-aligned view, where the decode keeps the order it
        always had; false when the displayed block is rotated or sheared.
        """
        return all(
            axis in data_axis_of_world or not transform.axis_coupling()[axis].any()
            for axis in displayed_axes
        )

    # ------------------------------------------------------------------
    # View alignment and draw status
    # ------------------------------------------------------------------

    def view_classification(self, visual_id: UUID) -> ViewClassification | None:
        """How a visual's transform lines up with its scene's current view.

        See `cellier.transform.classify_view`.  Cached on the
        transform object and the displayed axes.

        Parameters
        ----------
        visual_id : UUID
            The visual.

        Returns
        -------
        ViewClassification or None
            ``None`` when the visual is not in a scene or has no transform.
        """
        scene_id = self._visual_to_scene.get(visual_id)
        visual = self._model_visual_or_none(visual_id)
        transform = getattr(visual, "transform", None)
        if scene_id is None or transform is None:
            return None
        displayed = tuple(self._model.scenes[scene_id].dims.selection.displayed_axes)
        cached = self._classifications.get(visual_id)
        if cached is not None and cached[0] is transform and cached[1] == displayed:
            return cached[2]
        classification = classify_view(transform, displayed)
        self._classifications[visual_id] = (transform, displayed, classification)
        return classification

    def _compute_draw_status(self, visual: BaseVisual) -> DrawStatus | None:
        """A visual's draw status in its scene's current view, uncached."""
        scene_id = self._visual_to_scene.get(visual.id)
        classification = self.view_classification(visual.id)
        if scene_id is None or classification is None:
            return None
        family = _visual_family(visual)
        alignment = classification.alignment
        if isinstance(visual, MaskedImageVisual):
            refusal = self._masked_image_fit_refusal(visual)
            if refusal is not None:
                # An in-memory side that grew past its budget draws nothing,
                # never part of the image.
                return DrawStatus(
                    visual_id=visual.id,
                    scene_id=scene_id,
                    name=visual.name,
                    alignment=alignment.value,
                    drawable=False,
                    reason=refusal,
                )
        if isinstance(visual, MultiscaleGaussianSplatVisual):
            refusal = self._gaussian_splat_view_refusal(scene_id, visual)
            if refusal is not None:
                return DrawStatus(
                    visual_id=visual.id,
                    scene_id=scene_id,
                    name=visual.name,
                    alignment=alignment.value,
                    drawable=False,
                    reason=refusal,
                )
        decision = self._slice_route(visual.id)
        route = self._slice_routes.get(visual.id)
        if decision is not None and decision.route is SliceRoute.NONE:
            # The route table refuses it.
            reason = _route_refusal_reason(
                family, decision, route is not None and route.projection is not None
            )
            if isinstance(visual, MaskedImageVisual) and alignment in _NOT_OBLIQUE:
                # An aligned view refused by the masked route: no single
                # sliced space axis is its normal.
                reason = (
                    f"this view slices {decision.dimension} space axes; a masked "
                    "image's 2D view slices exactly one"
                )
            return DrawStatus(
                visual_id=visual.id,
                scene_id=scene_id,
                name=visual.name,
                alignment=alignment.value,
                drawable=False,
                reason=reason,
            )
        drawable = alignment in _DRAWABLE[family] or (
            decision is not None
            and decision.route is SliceRoute.BRICK
            and family in _BRICK_ROUTE_FAMILIES
        )
        reason = None if drawable else _undrawable_reason(family, alignment)
        if drawable and route is not None and route.refusal is not None:
            # The plane is drawn, with why it does not project.
            reason = _projection_refusal_reason(route.refusal)
        return DrawStatus(
            visual_id=visual.id,
            scene_id=scene_id,
            name=visual.name,
            alignment=alignment.value,
            drawable=drawable,
            reason=reason,
        )

    def _gaussian_splat_view_refusal(
        self, scene_id: UUID, visual: MultiscaleGaussianSplatVisual
    ) -> str | None:
        """Why this view draws nothing of *visual*, or ``None``."""
        store = self._model.data.stores[UUID(visual.data_store_id)]
        displayed = list(self._model.scenes[scene_id].dims.selection.displayed_axes)
        coupling = visual.transform.axis_coupling()
        for row in displayed:
            columns = {int(c) for c in np.flatnonzero(coupling[row])}
            if columns and columns <= set(store.sliced_axes):
                names = [store.axes[c].axis.name for c in sorted(columns)]
                return (
                    f"this view displays a sliced axis ({', '.join(names)}), and "
                    "localizations are drawn one step at a time"
                )
        linear = linear_part(
            visual.transform, store.downsampled_axes, store.sliced_axes
        )
        if np.linalg.matrix_rank(linear[displayed]) < 2:
            return (
                "this view displays fewer than two dimensions of the "
                "localizations, which would be drawn as a line"
            )
        return None

    # ------------------------------------------------------------------
    # The brick route
    # ------------------------------------------------------------------

    def _slice_route_entry(
        self, visual_id: UUID
    ) -> tuple[RouteDecision, tuple[int, int, int] | None, tuple[int, ...]] | None:
        """``(decision, slice axes, retained data axes)`` for a raster visual.

        ``None`` for a visual that is not raster, not in a scene, has no
        transform, or is in a 3D view.  Cached on the transform object and
        the displayed axes, as the classification is.

        **Sticky**: while a scope that moves the visual is open, a visual
        on the brick route stays on it when the table would now pick the
        planar path, with the same layout axes, as long as its three world
        axes still read those data axes.  A tilt through a different three
        axes re-lays it out.  The scope's end drops the entry
        (`_release_sticky_route`).
        """
        visual = self._model_visual_or_none(visual_id)
        if not isinstance(visual, _RASTER_VISUALS):
            return None
        classification = self.view_classification(visual_id)
        if classification is None:
            return None
        scene_id = self._visual_to_scene[visual_id]
        displayed = tuple(self._model.scenes[scene_id].dims.selection.displayed_axes)
        if len(displayed) != 2:
            return None
        transform = visual.transform
        scene = self._model.scenes[scene_id]
        key = _projection_key(visual, scene)
        cached = self._slice_routes.get(visual_id)
        if (
            cached is not None
            and cached.transform is transform
            and cached.displayed == displayed
            and cached.projection_key == key
        ):
            return cached.decision, cached.axes, cached.retained
        effective = classification.effective_transform
        projection, refusal = self._projection_of(
            visual, scene, displayed, classification
        )
        decision = choose_slice_route(classification, projection)
        if decision.route is SliceRoute.PLANAR and isinstance(
            visual, MaskedImageVisual
        ):
            # Every 2D view of a MaskedImage is drawn by the slice node:
            # the normal is the one sliced world axis of type space (a time
            # axis is sliced too).
            world = scene.dims.world_coordinate_system
            sliced_space = [
                axis
                for axis, world_axis in enumerate(world.axes)
                if world_axis.axis_type == "space" and axis not in displayed
            ]
            if len(sliced_space) == 1:
                decision = RouteDecision(
                    SliceRoute.BRICK, normal_world_axis=sliced_space[0]
                )
            else:
                # Without one, the tile path would draw the mask as a
                # plain image: refused instead.
                decision = RouteDecision(
                    SliceRoute.NONE,
                    RouteRefusalReason.NORMAL_NOT_ONE_AXIS,
                    len(sliced_space),
                )
        axes: tuple[int, int, int] | None = None
        retained: tuple[int, ...] = ()
        if (
            decision.route is SliceRoute.PLANAR
            and cached is not None
            and cached.displayed == displayed
            and cached.axes is not None
            and self._route_held(visual_id)
            and _slice_layout(effective, cached.axes) == cached.retained
        ):
            # Held on the route by an open scope: the aligned transient
            # -- or a thickness drag through zero -- keeps the slice
            # node and its layout.
            decision = RouteDecision(SliceRoute.BRICK, normal_world_axis=cached.axes[0])
        if decision.route is SliceRoute.BRICK:
            axes = (decision.normal_world_axis, displayed[0], displayed[1])
            retained = _slice_layout(effective, axes)
            if len(retained) != 3:
                # The slice node's three world axes read a different number
                # of data axes than it can lay out (a displayed axis that
                # also reads a pinned one): nothing it can draw.
                decision = RouteDecision(
                    SliceRoute.NONE,
                    RouteRefusalReason.VARYING_AXES_NOT_THREE,
                    len(retained),
                )
                axes = None
                retained = ()
        self._slice_routes[visual_id] = _RouteEntry(
            transform,
            displayed,
            key,
            decision,
            axes,
            retained,
            projection,
            refusal,
        )
        return decision, axes, retained

    def _projection_of(
        self,
        visual: BaseVisual,
        scene: Any,
        displayed: tuple[int, ...],
        classification: ViewClassification,
    ) -> tuple[Any, Any]:
        """``(ProjectionGeometry or None, ProjectionRefusal or None)``.

        Images only (labels never project).  A projection along a world
        axis the data does not vary along (``DepthAlignment.CONSTANT``: a
        flat store, or a broadcast axis) reads one value per ray, so it
        draws the plane, silently.
        """
        appearance = getattr(visual, "appearance", None)
        if not isinstance(visual, BaseImageVisual) or appearance is None:
            return None, None
        world = scene.dims.world_coordinate_system
        axis = projection_axis(
            appearance.slab_projection,
            appearance.projection_axes,
            world.axis_names(),
            displayed,
            scene.dims.selection.thickness,
        )
        if isinstance(axis, ProjectionRefusal):
            return None, axis
        if axis is None:
            return None, None
        try:
            geometry = classify_projection(
                classification.effective_transform, displayed, axis
            )
        except (ValueError, NonAffineTransformError):
            return None, None
        if geometry.depth_alignment is DepthAlignment.CONSTANT:
            return None, None
        return geometry, None

    def _slice_route(self, visual_id: UUID) -> RouteDecision | None:
        """Which path draws a raster visual in its 2D view.

        Parameters
        ----------
        visual_id : UUID
            The visual.

        Returns
        -------
        RouteDecision or None
            ``None`` for a visual that is not an image or labels visual, or
            is not in a 2D view; otherwise the planar path, the brick route, or
            nothing with a reason.
        """
        entry = self._slice_route_entry(visual_id)
        return None if entry is None else entry[0]

    def _brick_route_axes(self, visual_id: UUID) -> tuple[int, int, int] | None:
        """The slice node's world axes when the visual is drawn on the route.

        The slice normal's world axis, then the two displayed axes in the
        view's order; ``None`` on the planar path, when the route refuses the
        view, or when the family does not draw the route yet.
        """
        entry = self._slice_route_entry(visual_id)
        if entry is None or entry[1] is None:
            return None
        visual = self._model_visual_or_none(visual_id)
        if _visual_family(visual) not in _BRICK_ROUTE_FAMILIES:
            return None
        return entry[1]

    def _space_mode(self, visual_id: UUID, displayed_axes: Sequence[int]) -> str:
        """The key of a visual's space: ``"slice"`` on the brick route."""
        if self._brick_route_axes(visual_id) is not None:
            return "slice"
        return _render_mode_for(displayed_axes)

    def _slice_render_spaces(
        self,
        visual_id: UUID,
        axes: tuple[int, int, int],
        space: VisualCoordinateSystem,
        store: Any,
    ) -> RenderSpaces | None:
        """The systems a 2D slice node is placed with.

        Its rendered system is 3D: the slice normal's world axis, then the
        two displayed axes, so pygfx ``z`` is the normal.  The embedding
        carries the slice position on the normal (``rendered depth = world
        a - s``), so the slice is at depth 0 and a scrub changes only this
        embedding; every other world axis is constant at its slice position.
        """
        scene_id = self._visual_to_scene[visual_id]
        canvases = self._scene_to_canvases.get(scene_id, [])
        if not canvases:
            return None
        canvas_id = canvases[0]
        scene = self._model.scenes[scene_id]
        world = scene.dims.world_coordinate_system
        cached = self._slice_rendered.get(visual_id)
        if cached is None or cached[0] != axes or cached[1] != canvas_id:
            if cached is not None:
                self._forget_coordinate_systems(cached[2])
            rendered = RenderedCoordinateSystem.from_world(
                world, [world.axes[axis].id for axis in axes], canvas_id
            )
            self._register_coordinate_systems(rendered)
            self._slice_rendered[visual_id] = (axes, canvas_id, rendered)
        else:
            rendered = cached[2]
        positions = getattr(scene.dims.selection, "slice_indices", {})
        normal = axes[0]
        embedding = AffineTransform.from_axis_map(
            rendered,
            world,
            axis_map={
                rendered.axes[index].id: world.axes[axis].id
                for index, axis in enumerate(axes)
            },
            translation={rendered.axes[0].id: float(positions.get(normal, 0.0))},
            constant_output_axes={
                world.axes[axis].id: float(positions.get(axis, 0.0))
                for axis in range(world.ndim)
                if axis not in axes
            },
            name="rendered_to_world",
        )
        visual_model = self._get_visual_model(visual_id)
        # An in-memory visual's slice node reads its two-level brick
        # pyramid; a multiscale one its store's levels.
        scene_manager = self._render_manager._scenes.get(scene_id)
        gfx_visual = (
            None if scene_manager is None else scene_manager.get_visual(visual_id)
        )
        levels = getattr(gfx_visual, "brick_source", None)
        data_levels = (
            store.data_coordinate_systems
            if levels is None
            else levels.data_coordinate_systems
        )
        level_transforms = (
            store_level_transforms(store)
            if levels is None
            else list(levels.level_transforms)
        )
        _, _, retained = self._slice_route_entry(visual_id)
        return build_render_spaces(
            data_levels[0],
            space,
            world,
            rendered,
            embedding,
            visual_model.transform,
            list(retained),
            data_levels=data_levels,
            level_transforms=level_transforms,
            classification=classify_view(visual_model.transform, axes),
        )

    def _forget_slice_route(self, visual_id: UUID) -> None:
        """Drop a visual's route cache and its slice node's rendered system."""
        self._slice_routes.pop(visual_id, None)
        cached = self._slice_rendered.pop(visual_id, None)
        if cached is not None:
            self._forget_coordinate_systems(cached[2])

    def _give_brick_source(
        self, scene_id: UUID, visual_model: Any, gfx_visual: Any, data_store: Any
    ) -> None:
        """Give an in-memory visual its brick pyramid and start its build.

        The coarse level is built on a worker when the visual is added; a
        visual on the brick route is resliced when it lands, which plans its
        backstop.
        """
        world = self._model.scenes[scene_id].dims.world_coordinate_system
        transform = getattr(visual_model, "transform", None)
        systems = getattr(data_store, "data_coordinate_systems", None)
        if (
            transform is None
            or not systems
            or getattr(data_store, "data", None) is None
        ):
            return
        source = InMemoryBrickSource(
            data_store,
            labels=isinstance(visual_model, LabelMemoryVisual),
            downsample=downsampled_axes(
                effective_transform(transform), world, systems[0]
            ),
        )
        gfx_visual.set_brick_source(source)
        visual_id = visual_model.id
        # Weakly: the build's callback must not keep a closed controller.
        controller = weakref.ref(self)

        def _built() -> None:
            alive = controller()
            if alive is not None:
                alive._on_brick_source_built(visual_id, source)

        source.start_build(on_built=_built)

    def _refresh_brick_source(self, scene_id: UUID, visual_id: UUID) -> None:
        """Rebuild an in-memory visual's brick pyramid after its shape changed.

        An ``"extent"`` change can change the array's shape, so the coarse
        level and the layout are built again.  A visual on the route leaves
        it and takes it again with the new source.
        """
        scene_manager = self._render_manager._scenes.get(scene_id)
        if scene_manager is None:
            return
        gfx_visual = scene_manager.get_visual(visual_id)
        if not isinstance(gfx_visual, BrickRouteHost):
            return
        was_routed = gfx_visual.slice_axes is not None
        if was_routed:
            gfx_visual.set_slice_route(None)
            self._render_manager._slice_coordinator.forget_visual(visual_id)
        visual_model = self._get_visual_model(visual_id)
        store = self._model.data.stores[UUID(visual_model.data_store_id)]
        self._give_brick_source(scene_id, visual_model, gfx_visual, store)
        if was_routed:
            self._apply_slice_route(scene_manager, visual_id)
            self._set_render_spaces(gfx_visual, visual_id)
            self._push_slice_footprint(scene_manager, visual_id)

    def _on_brick_source_built(self, visual_id: UUID, source: Any) -> None:
        """A coarse level landed: a visual on the route now plans its backstop."""
        if visual_id not in self._visual_to_scene:
            return
        scene_manager = self._render_manager._scenes.get(
            self._visual_to_scene[visual_id]
        )
        if scene_manager is None or (
            getattr(scene_manager.get_visual(visual_id), "brick_source", None)
            is not source
        ):
            return
        if self._brick_route_axes(visual_id) is None:
            return
        self.reslice_visual(visual_id)
        self._request_draw_for_visual(visual_id)

    def _camera_sensitive(self, visual: BaseVisual) -> bool:
        """Whether a camera move reslices *visual* in its view.

        A visual that says so (``requires_camera_reslice``), or one a 2D view
        draws on the brick route -- an in-memory visual too, whose model
        says ``False`` because the planar path loads whole slices.
        """
        if visual.requires_camera_reslice:
            return True
        return self._brick_route_axes(visual.id) is not None

    def _on_projection_changed(self, visual_id: UUID) -> None:
        """A projection field changed: re-route the image and reslice it."""
        scene_id = self._visual_to_scene.get(visual_id)
        if scene_id is None:
            return
        if self._reroute_visual(scene_id, visual_id):
            self._refresh_draw_status(scene_id)
        else:
            self._refresh_draw_status(scene_id)
        self.reslice_visual(visual_id)
        self._request_draw_for_visual(visual_id)

    def _route_held(self, visual_id: UUID) -> bool:
        """Whether a scope that moves the visual holds its route.

        A drag of its transform, or a scrub of its scene's dims.
        """
        if self._transform_interaction_driver.is_active(visual_id):
            return True
        scene_id = self._visual_to_scene.get(visual_id)
        return scene_id is not None and self._dims_driver.is_active(scene_id)

    def _release_sticky_route(self, visual_id: UUID) -> bool:
        """Re-choose a visual's route once the scope holding it has ended.

        Returns
        -------
        bool
            Whether the route changed; the visual is then placed again (its
            node swapped, its spaces pushed) and needs a plan.
        """
        cached = self._slice_routes.pop(visual_id, None)
        if cached is None or visual_id not in self._visual_to_scene:
            return False
        entry = self._slice_route_entry(visual_id)
        if (
            entry is not None
            and entry[1] == cached.axes
            and entry[0] == cached.decision
        ):
            self._push_slab_for(visual_id)
            return False
        scene_id = self._visual_to_scene[visual_id]
        visual = self._get_visual_model(visual_id)
        store = self._model.data.stores.get(UUID(visual.data_store_id))
        if store is not None:
            displayed = self._model.scenes[scene_id].dims.selection.displayed_axes
            self._rebuild_visual_space(
                visual_id, self._space_mode(visual_id, displayed), store
            )
        self._refresh_draw_status(scene_id)
        self._push_render_spaces(scene_id)
        self._request_draw_for_scene(scene_id)
        return True

    def _candidate_slice_axes(self, visual_id: UUID) -> tuple[int, int, int] | None:
        """The slice node's world axes a tilt of this 2D view would most likely use.

        The visual's own on the route; otherwise the last sliced world axis
        whose row reads the data, then the displayed axes.  A guess for
        preparing the atlas: a tilt through another axis re-lays the layout
        out but keeps the atlas.
        """
        axes = self._brick_route_axes(visual_id)
        if axes is not None:
            return axes
        visual = self._model_visual_or_none(visual_id)
        scene_id = self._visual_to_scene.get(visual_id)
        if visual is None or scene_id is None:
            return None
        displayed = tuple(self._model.scenes[scene_id].dims.selection.displayed_axes)
        transform = getattr(visual, "transform", None)
        if len(displayed) != 2 or transform is None:
            return None
        coupling = effective_transform(transform).axis_coupling()
        sliced = [
            axis
            for axis in range(coupling.shape[0])
            if axis not in displayed and coupling[axis].any()
        ]
        if not sliced:
            return None
        return (sliced[-1], displayed[0], displayed[1])

    def _prepare_slice_route(self, visual_id: UUID) -> None:
        """Prepare a visual's brick atlas before its first switch."""
        visual = self._model_visual_or_none(visual_id)
        if visual is None or not isinstance(visual, _RASTER_VISUALS):
            return
        if _visual_family(visual) not in _BRICK_ROUTE_FAMILIES:
            return
        scene_manager = self._render_manager._scenes.get(
            self._visual_to_scene.get(visual_id)
        )
        if scene_manager is None:
            return
        gfx_visual = scene_manager.get_visual(visual_id)
        prepare = getattr(gfx_visual, "prepare_slice_route", None)
        axes = self._candidate_slice_axes(visual_id)
        if prepare is not None and axes is not None:
            prepare(axes)

    def _apply_slice_route(self, scene_manager: Any, visual_id: UUID) -> None:
        """Give a visual its route, and swap its node in if the route changed.

        Before its render spaces are pushed: the planar path's 2D placement must
        never see a tilted raster view.
        """
        gfx_visual = scene_manager.get_visual(visual_id)
        setter = getattr(gfx_visual, "set_slice_route", None)
        if setter is None:
            return
        axes = self._brick_route_axes(visual_id)
        if setter(axes):
            # Off the route the visual's atlases leave its ``residencies()``,
            # so the next plan's cache sync forgets them; its whole-slice
            # caches keep what they hold.
            scene_id = self._visual_to_scene[visual_id]
            displayed = tuple(
                self._model.scenes[scene_id].dims.selection.displayed_axes
            )
            scene_manager.swap_node(visual_id, gfx_visual.get_node_for_dims(displayed))
            if axes is not None:
                # The atlas goes on the GPU now, zero-filled, rather than
                # uploading on the first frame.
                gfx_visual.prepare_slice_route(axes)
            visual = self._model_visual_or_none(visual_id)
            if visual is not None and int(visual.outline.slot) >= 1:
                # The outline's depth range follows the route.
                self._push_visual_outline(visual)
        self._push_slab_for(visual_id)

    def _push_slice_footprint(self, scene_manager: Any, visual_id: UUID) -> None:
        """Hand a slice node its footprint (bounds, fit, outline; 5.5)."""
        gfx_visual = scene_manager.get_visual(visual_id)
        if getattr(gfx_visual, "slice_axes", None) is None:
            return
        scene_id = self._visual_to_scene[visual_id]
        rendered = self._scene_rendered(scene_id)
        classification = self.view_classification(visual_id)
        store = self._model.data.stores.get(
            UUID(self._get_visual_model(visual_id).data_store_id)
        )
        if rendered is None or classification is None or store is None:
            return
        scene = self._model.scenes[scene_id]
        route = self._slice_routes.get(visual_id)
        projection = None if route is None else route.projection
        slab_axis = None if projection is None else projection.projection_world_axis
        selection = scene.dims.to_selection(*rendered).with_planes_at_slice(
            [axis for axis in classification.sliced_world_axes if axis != slab_axis]
        )
        polygon = slice_footprint(
            store.level_shapes[0],
            classification,
            selection,
            projection_world_axis=slab_axis,
        )
        gfx_visual.set_slice_footprint(polygon)

    def _push_slab_for(self, visual_id: UUID) -> None:
        """Give a visual's slice node the slab it projects, or none."""
        scene_id = self._visual_to_scene.get(visual_id)
        scene_manager = self._render_manager._scenes.get(scene_id)
        if scene_manager is None:
            return
        setter = getattr(scene_manager.get_visual(visual_id), "set_slab", None)
        if setter is None:
            return
        route = self._slice_routes.get(visual_id)
        projection = None if route is None else route.projection
        if projection is None or self._brick_route_axes(visual_id) is None:
            setter(None)
            return
        appearance = self._get_visual_model(visual_id).appearance
        thickness = self._model.scenes[scene_id].dims.selection.thickness
        setter(
            SlabSettings(
                op=SLAB_OPS[appearance.slab_projection],
                half_extent=float(thickness.get(projection.projection_world_axis, 0.0)),
                along_axis=projection.depth_alignment is DepthAlignment.ALONG_AXIS,
                steps_per_voxel=float(appearance.projection_steps_per_voxel),
            )
        )

    def _reroute_visual(self, scene_id: UUID, visual_id: UUID) -> bool:
        """Re-choose one raster visual's route after its slab may have changed.

        A projection's route follows the thickness (crossing zero) and the
        appearance's projection fields.  The visual is placed again if its
        route changed; a slice node is re-placed either way (its embedding
        carries the slice) and given its slab.

        Returns
        -------
        bool
            Whether the route changed.
        """
        scene_manager = self._render_manager._scenes.get(scene_id)
        if scene_manager is None:
            return False
        gfx_visual = scene_manager.get_visual(visual_id)
        if not hasattr(gfx_visual, "set_slice_route"):
            return False
        before = gfx_visual.slice_axes
        axes = self._brick_route_axes(visual_id)
        changed = axes != before
        if changed:
            visual = self._get_visual_model(visual_id)
            store = self._model.data.stores.get(UUID(visual.data_store_id))
            if store is not None:
                displayed = self._model.scenes[scene_id].dims.selection.displayed_axes
                self._rebuild_visual_space(
                    visual_id, self._space_mode(visual_id, displayed), store
                )
            self._apply_slice_route(scene_manager, visual_id)
        else:
            self._push_slab_for(visual_id)
        if changed or axes is not None:
            self._set_render_spaces(gfx_visual, visual_id)
            self._push_slice_footprint(scene_manager, visual_id)
        return changed

    def _push_slice_route_spaces(self, scene_id: UUID) -> None:
        """After a slice or thickness move, re-place every slice node on a scene.

        The planar path's 2D nodes keep their matrix across a scrub; a slice node's
        embedding carries the slice position, so it is pushed again. A thickness
        change can move a projecting image onto the route or off it, and changes
        its slab.
        """
        if scene_id not in self._render_manager._scenes:
            return
        changed = False
        for visual_model in self._model.scenes[scene_id].visuals:
            changed |= self._reroute_visual(scene_id, visual_model.id)
        if changed:
            self._refresh_draw_status(scene_id)

    def draw_status(self, visual_id: UUID) -> DrawStatus | None:
        """Whether a visual's scene draws it in its current view, and why not.

        A view that cannot draw a visual -- a 2D view whose slice cuts an
        image at an angle, say -- draws nothing of it rather than something
        wrong: the visual is not sliced and its nodes are out of the scene
        until a view or transform that draws it arrives. Each change is
        announced by a `DrawStatusChangedEvent`
        (`on_draw_status_changed`) and each change into "not drawn" is
        logged once as a warning on the ``cellier.draw_status`` logger.

        Parameters
        ----------
        visual_id : UUID
            The visual.

        Returns
        -------
        DrawStatus or None
            ``None`` when the visual is not in a scene or has no transform.
        """
        visual = self._model_visual_or_none(visual_id)
        if visual is None:
            return None
        return self._compute_draw_status(visual)

    def _view_draws(self, visual_id: UUID) -> bool:
        """Whether the scene's current view draws *visual_id* (default yes)."""
        status = self.draw_status(visual_id)
        return status is None or status.drawable

    def on_draw_status_changed(
        self,
        scene_id: UUID,
        callback: Callable[[DrawStatusChangedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a visual's draw status changes.

        Parameters
        ----------
        scene_id :
            The scene whose visuals to watch.
        callback :
            Called with the `DrawStatusChangedEvent`.
        owner_id :
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            DrawStatusChangedEvent,
            callback,
            entity_id=scene_id,
            owner_id=owner_id,
            weak=weak,
        )

    def _refresh_draw_status(self, scene_id: UUID) -> None:
        """Recompute every visual's draw status on a scene, and act on changes.

        A visual the view does not draw is taken out of the scene graph (it
        neither draws nor picks, whatever it last loaded); a change emits a
        `DrawStatusChangedEvent`; a change into "not drawn" logs one
        warning.
        """
        scene = self._model.scenes.get(scene_id)
        if scene is None:
            return
        scene_manager = self._render_manager._scenes.get(scene_id)
        for visual in scene.visuals:
            status = self._compute_draw_status(visual)
            if status is None:
                continue
            if scene_manager is not None:
                scene_manager.set_visual_suppressed(visual.id, not status.drawable)
            previous = self._draw_status.get(visual.id)
            if previous == status:
                continue
            self._draw_status[visual.id] = status
            if not status.drawable and (previous is None or previous.drawable):
                _DRAW_STATUS_LOGGER.warning(
                    "%r is not drawn in this view: %s", status.name, status.reason
                )
            self._outgoing_events.emit(
                DrawStatusChangedEvent(
                    source_id=self._id,
                    scene_id=scene_id,
                    visual_id=visual.id,
                    status=status,
                )
            )
            # The status overlay (and a suppressed node) show on next frame.
            self._request_draw_for_scene(scene_id)

    def paint_refusal(self, visual_id: UUID) -> str | None:
        """Why a labels visual cannot be painted in its current view, or ``None``.

        The brush is a ball of data voxels round the pulled-back pick.  Under
        a rotation times a per-axis scale it is anisotropic in world, as on
        an unrotated anisotropic dataset; a shear would paint a slanted shape
        the user did not ask for.  So painting is allowed where the view
        draws the visual and is ``AXIS_ALIGNED``, or ``IN_PLANE`` with
        mutually orthogonal columns in the displayed block ``L[D, R]``.

        Parameters
        ----------
        visual_id : UUID
            The visual.

        Returns
        -------
        str or None
            A sentence naming the alignment, or ``None`` when painting is
            allowed.
        """
        status = self.draw_status(visual_id)
        if status is not None and not status.drawable:
            return f"this view does not draw it ({status.reason})"
        classification = self.view_classification(visual_id)
        if classification is None:
            return None
        alignment = classification.alignment
        if alignment is SliceAlignment.AXIS_ALIGNED:
            return None
        if alignment is SliceAlignment.IN_PLANE:
            from cellier.render.visuals._image import _displayed_linear_block

            scene_id = self._visual_to_scene[visual_id]
            displayed = tuple(
                self._model.scenes[scene_id].dims.selection.displayed_axes
            )
            transform = self._model_visual_or_none(visual_id).transform
            block = _displayed_linear_block(transform, displayed)
            gram = block.T @ block
            off_diagonal = gram - np.diag(np.diag(gram))
            scale = float(np.abs(gram).max(initial=0.0))
            if np.abs(off_diagonal).max(initial=0.0) <= 1e-9 * scale:
                return None
            return (
                "its transform shears the displayed axes in this view "
                "(IN_PLANE with non-orthogonal axes), so a round brush would "
                "paint a slanted shape; painting needs an axis-aligned view or "
                "a rotation with per-axis scale"
            )
        return (
            f"its transform is {alignment.name} in this view; painting needs "
            f"an axis-aligned view or a rotation with per-axis scale"
        )

    def _draw_status_lines(self, scene_id: UUID) -> list[str]:
        """One line per visual on *scene_id* its view does not draw."""
        scene = self._model.scenes.get(scene_id)
        if scene is None:
            return []
        lines = []
        for visual in scene.visuals:
            status = self._draw_status.get(visual.id)
            if status is not None and not status.drawable:
                lines.append(f"Not shown: {status.name} ({status.alignment.upper()})")
            elif status is not None and status.reason:
                # Drawn, with a caveat: a projection that draws the plane.
                lines.append(f"{status.name}: {status.reason}")
        return lines

    def _check_transform_assignable(
        self, scene_id: UUID, visual: BaseVisual, transform: Any, data_store: Any
    ) -> None:
        """Refuse a transform no view of the scene could draw.

        Two things are refused at assignment, everything else is decided per
        view: a channel axis coupled to any other axis, on either side, and
        a singular block (data axes the transform collapses onto fewer world
        dimensions).

        Raises
        ------
        ValueError
            On either.
        """
        if transform is None:
            return
        coupling = transform.axis_coupling()
        world = self._model.scenes[scene_id].dims.world_coordinate_system
        systems = getattr(data_store, "data_coordinate_systems", None) or []
        data_axes = systems[0].axes if systems else ()
        channel_columns = {
            index
            for index, axis in enumerate(data_axes)
            if axis.axis_type == "channel" and index < coupling.shape[1]
        }
        channel_axis = getattr(visual, "channel_axis", None)
        if channel_axis is not None and 0 <= channel_axis < coupling.shape[1]:
            channel_columns.add(int(channel_axis))
        channel_rows = {
            index
            for index, axis in enumerate(world.axes)
            if axis.axis_type == "channel" and index < coupling.shape[0]
        }
        for column in sorted(channel_columns):
            rows = np.flatnonzero(coupling[:, column])
            if rows.size > 1 or any(coupling[row].sum() > 1 for row in rows):
                raise ValueError(
                    f"Data axis {column} of {visual.name!r} is a channel axis, "
                    f"and its transform couples it with other axes (world axes "
                    f"{rows.tolist()}).  Space and time may be rotated, sheared "
                    f"or drifted, but a channel axis must map to one world axis "
                    f"alone."
                )
        for row in sorted(channel_rows):
            columns = np.flatnonzero(coupling[row])
            if columns.size > 1 or any(coupling[:, c].sum() > 1 for c in columns):
                raise ValueError(
                    f"World axis {row} ({world.axes[row].name!r}) is a channel "
                    f"axis, and the transform of {visual.name!r} feeds it from "
                    f"data axes {columns.tolist()}, coupled with others.  A "
                    f"channel axis must be fed by one data axis alone."
                )
        used = [int(c) for c in np.flatnonzero(coupling.any(axis=0))]
        if isinstance(visual, MultiscaleGaussianSplatVisual):
            try:
                linear_part(
                    transform, data_store.downsampled_axes, data_store.sliced_axes
                )
            except NonAffineTransformError as error:
                raise ValueError(
                    f"The transform of {visual.name!r} is not affine on a "
                    f"downsampled axis, and splats are drawn with one matrix."
                ) from error
        rank = _rank_of_rows(transform, range(coupling.shape[0]))
        if rank < len(used):
            raise ValueError(
                f"The transform of {visual.name!r} is singular: its {len(used)} "
                f"data axes that reach the world span only {rank} world "
                f"dimensions, so no view can draw it."
            )

    def _scene_rendered(
        self, scene_id: UUID
    ) -> tuple[RenderedCoordinateSystem, AffineTransform] | None:
        """The rendered system node matrices on this scene are expressed in.

        A node matrix lives on a pygfx node, and there is one pygfx scene per
        cellier scene shared by every canvas showing it.  Those canvases all
        display the same axes, so their rendered systems differ only by id and
        any one of them yields the same matrix; the first is used.

        ``None`` when the scene has no canvas yet, which is also when nothing
        needs placing.
        """
        for canvas_id in self._scene_to_canvases.get(scene_id, []):
            entry = self._rendered.get(canvas_id)
            if entry is not None:
                return entry
        return None

    def _push_render_spaces(self, scene_id: UUID) -> None:
        """Hand every visual on a scene its rebuilt systems."""
        scene_manager = self._render_manager._scenes.get(scene_id)
        if scene_manager is None:
            return
        for visual_model in self._model.scenes[scene_id].visuals:
            gfx_visual = scene_manager.get_visual(visual_model.id)
            # The route first.
            self._apply_slice_route(scene_manager, visual_model.id)
            if getattr(gfx_visual, "set_render_spaces", None) is None:
                continue
            self._set_render_spaces(gfx_visual, visual_model.id)
            self._push_slice_footprint(scene_manager, visual_model.id)

    def _rebuild_visual_spaces(self, scene_id: UUID) -> None:
        """Rebuild every visual space on a scene after a displayed_axes change.

        Only the mode the scene is actually in.  There is one
        ``displayed_axes`` per scene, so the *other* mode's axes are not known
        here -- the 2D and 3D nodes of one visual are genuinely different
        spaces, and inventing the idle one would put a wrong answer in the
        cache rather than no answer.  Its entry is built when the scene
        switches into it, which is this same trigger.
        """
        displayed = self._model.scenes[scene_id].dims.selection.displayed_axes
        for visual_model in self._model.scenes[scene_id].visuals:
            store = self._model.data.stores.get(UUID(visual_model.data_store_id))
            if store is None:
                continue
            self._rebuild_visual_space(
                visual_model.id, self._space_mode(visual_model.id, displayed), store
            )

    def _forget_visual_spaces(self, visual_id: UUID) -> None:
        """Drop every render mode's visual space for one visual."""
        for key in [key for key in self._visual_spaces if key[0] == visual_id]:
            self._forget_coordinate_systems(self._visual_spaces.pop(key))
        self._forget_value_space(visual_id)

    def _forget_value_space(self, visual_id: UUID) -> None:
        """Drop a MaskedImage's value-side visual system."""
        cached = self._value_spaces.pop(visual_id, None)
        if cached is not None:
            self._forget_coordinate_systems(cached[2])

    @staticmethod
    def _slice_signature(selection: Any) -> tuple:
        """A comparable snapshot of where the slice sits and how thick it is.

        Compared rather than the whole selection because ``displayed_axes``
        has its own, coarser, invalidation: this one rebuilds only the
        embedding.  Only the **sliced** axes count: a displayed axis keeps a
        stored position that nothing is sliced at.
        """
        displayed = set(getattr(selection, "displayed_axes", ()))
        return (
            tuple(
                sorted(
                    (axis, position)
                    for axis, position in getattr(
                        selection, "slice_indices", {}
                    ).items()
                    if axis not in displayed
                )
            ),
            tuple(
                sorted(
                    (axis, half)
                    for axis, half in getattr(selection, "thickness", {}).items()
                    if axis not in displayed
                )
            ),
        )

    def _dims_state_for_scene(self, scene_id: UUID) -> DimsState:
        """Derive a DimsState from the scene's DimsManager."""
        return self._model.scenes[scene_id].dims.to_state()

    def _n_displayed_dims(self, scene_id: UUID) -> int:
        """How many dimensions the scene's views display: 2 or 3."""
        return len(self._model.scenes[scene_id].dims.selection.displayed_axes)

    # ------------------------------------------------------------------
    # psygnal bridges
    # ------------------------------------------------------------------

    def _wire_dims_model(self, scene: Scene) -> None:
        """Subscribe to all field changes on a scene's DimsManager."""
        self._dims_cache[scene.id] = scene.dims.selection.displayed_axes
        self._slice_cache[scene.id] = self._slice_signature(scene.dims.selection)
        self._register_coordinate_systems(scene.dims.world_coordinate_system)
        handler = self._make_dims_handler(scene.id)
        scene.dims.events.connect(handler)
        self._scene_psygnal_handlers.setdefault(scene.id, []).append(
            (scene.dims.events, handler)
        )
        # ``Scene.slider_axes`` is derived, so its change detection hangs off
        # every model signal that can move it.  A whole-list reassignment of
        # ``scene.visuals`` arrives here; the controller's own add and remove
        # mutate the list in place, which emits nothing, so they call
        # ``_check_slider_axes`` themselves.
        self._slider_axes_cache[scene.id] = scene.slider_axes
        visuals_handler = self._make_slider_axes_check(scene.id)
        scene.events.visuals.connect(visuals_handler)
        self._scene_psygnal_handlers[scene.id].append(
            (scene.events.visuals, visuals_handler)
        )

    def _wire_scene_background(self, scene: Scene) -> None:
        """Bridge a scene's background model to the render layer and the bus.

        Two connections, for the same reason ``_wire_trail`` needs two:

        1. ``scene.background.events`` for per-field changes.  psygnal does
           not propagate a nested ``EventedModel``'s field changes to the
           parent's event group, which is also why ``_wire_dims_model``
           connects to ``scene.dims.events``.
        2. ``scene.events.background`` for wholesale replacement
           (``scene.background = BackgroundAppearance(...)``), which has to
           move connection 1 onto the new object.
        """
        self._connect_background_bridge(scene.id, scene.background)
        assigned_handler = self._make_background_assigned_handler(scene.id)
        scene.events.background.connect(assigned_handler)
        self._scene_psygnal_handlers.setdefault(scene.id, []).append(
            (scene.events.background, assigned_handler)
        )

    def _connect_background_bridge(
        self, scene_id: UUID, background: BackgroundAppearance
    ) -> None:
        """Attach the per-field background bridge for *scene_id* to *background*."""
        handler = self._make_background_handler(scene_id)
        background.events.connect(handler)
        self._scene_background_bridges[scene_id] = (background, handler)
        self._scene_psygnal_handlers.setdefault(scene_id, []).append(
            (background.events, handler)
        )

    def _make_background_assigned_handler(self, scene_id: UUID) -> Callable:
        """Return a handler that moves the bridge onto a replaced background model.

        ``scene.events.background`` also fires for nested field changes (the
        ``Scene`` relay re-emits it), so the identity check against the object
        the bridge is attached to is what distinguishes an actual replacement
        -- and what keeps this from duplicating the per-field path.
        """

        def _on_background_assigned(background: BackgroundAppearance) -> None:
            wired, handler = self._scene_background_bridges[scene_id]
            if background is wired:
                return
            wired.events.disconnect(handler)
            self._scene_psygnal_handlers[scene_id].remove((wired.events, handler))
            self._connect_background_bridge(scene_id, background)
            self._push_background(scene_id, background, field_name=None, new_value=None)

        return _on_background_assigned

    def _make_background_handler(self, scene_id: UUID) -> Callable:
        """Return a psygnal catch-all handler for a scene's background model."""

        def _on_background_psygnal(info: EmissionInfo) -> None:
            self._push_background(
                scene_id,
                self._model.scenes[scene_id].background,
                field_name=info.signal.name,
                new_value=info.args[0],
            )

        return _on_background_psygnal

    def _push_background(
        self,
        scene_id: UUID,
        background: BackgroundAppearance,
        *,
        field_name: str | None,
        new_value: Any,
    ) -> None:
        """Apply *background* to the render layer and announce the change.

        The whole model goes to the render layer -- the background modes take
        different numbers of colors, so a per-field push would have to
        reconstruct the rest anyway -- while the bus event also carries the
        delta so widgets can echo-filter and update one control.
        """
        self._render_manager.set_scene_background(scene_id, background)
        resolved_source_id = _background_source_id_override.get() or self._id
        _SOURCE_ID_LOGGER.debug(
            "bridge  handler=_on_background_psygnal  scene=%s  field=%s"
            "  resolved_source=%s  override_active=%s",
            scene_id,
            field_name,
            resolved_source_id,
            _background_source_id_override.get() is not None,
        )
        self._outgoing_events.emit(
            BackgroundChangedEvent(
                source_id=resolved_source_id,
                scene_id=scene_id,
                background=background,
                field_name=field_name,
                new_value=new_value,
            )
        )
        # The background is not a visual and does not reslice, so nothing else
        # on this path asks for a frame.
        self._request_draw_for_scene(scene_id)

    def _make_slider_axes_check(self, scene_id: UUID) -> Callable:
        """Return a psygnal handler that re-checks a scene's slider axes."""

        def _on_slider_axes_input(*_args: Any) -> None:
            self._check_slider_axes(scene_id)
            # The same signal carries a wholesale ``scene.visuals``
            # reassignment, which changes the scene's extent.
            self._on_scene_box_changed(scene_id)

        return _on_slider_axes_input

    def _check_slider_axes(self, scene_id: UUID) -> None:
        """Emit ``SliderAxesChangedEvent`` if ``Scene.slider_axes`` moved.

        Called after every model change that can alter the derived set: a
        visual added or removed, a transform replaced, an image's composite
        flag, or a slider override.  Recomputes, compares with the last
        value emitted for the scene, and emits only on change.

        Parameters
        ----------
        scene_id : UUID
            The scene to check.  A scene that is no longer registered is
            ignored.
        """
        scene = self._model.scenes.get(scene_id)
        if scene is None or scene_id not in self._slider_axes_cache:
            return
        slider_axes = scene.slider_axes
        if slider_axes == self._slider_axes_cache[scene_id]:
            return
        self._slider_axes_cache[scene_id] = slider_axes
        self._outgoing_events.emit(
            SliderAxesChangedEvent(
                source_id=_source_id_override.get() or self._id,
                scene_id=scene_id,
                slider_axes=slider_axes,
            )
        )

    def _make_dims_handler(self, scene_id: UUID) -> Callable:
        """Return a psygnal catch-all handler for a scene's DimsManager."""

        def _on_dims_psygnal(info: EmissionInfo) -> None:
            if info.signal.name == "slider_overrides":
                # Overrides change which sliders are shown, not what is
                # sliced: no reslice and no DimsChangedEvent.
                self._check_slider_axes(scene_id)
                return
            selection = self._model.scenes[scene_id].dims.selection
            new_state = self._model.scenes[scene_id].dims.to_state()
            prev_axes = self._dims_cache[scene_id]
            new_axes = new_state.selection.displayed_axes
            displayed_axes_changed = prev_axes != new_axes
            self._dims_cache[scene_id] = new_axes
            prev_slice = self._slice_cache.get(scene_id)
            new_slice = self._slice_signature(selection)
            self._slice_cache[scene_id] = new_slice
            if displayed_axes_changed:
                # The rendered system and every visual space are rebuilt for a
                # reorder as well as a set change: a transpose is a different
                # rendered system even though the fetch is identical.  The
                # geometry rebuild and camera switch below keep their existing
                # trigger; narrowing them to a set change is the separate
                # optimisation 3.14 describes.
                self._rebuild_rendered(scene_id)
                if set(prev_axes) != set(new_axes):
                    self._rebuild_visual_spaces(scene_id)
                self._push_render_spaces(scene_id)
                self._rebuild_visuals_geometry(
                    scene_id, new_state.selection.displayed_axes
                )
                self._refresh_draw_status(scene_id)
                self._switch_canvas_cameras(
                    scene_id, new_state.selection.displayed_axes
                )
                self._on_scene_box_changed(scene_id, replan=False)
            elif prev_slice != new_slice:
                self._rebuild_rendered_embedding(scene_id)
                self._push_slice_route_spaces(scene_id)
            region_changed = displayed_axes_changed or prev_slice != new_slice
            resolved_source_id = _source_id_override.get() or self._id
            _SOURCE_ID_LOGGER.debug(
                "bridge  handler=_on_dims_psygnal  scene=%s"
                "  resolved_source=%s  override_active=%s",
                scene_id,
                resolved_source_id,
                _source_id_override.get() is not None,
            )
            self._outgoing_events.emit(
                DimsChangedEvent(
                    source_id=resolved_source_id,
                    scene_id=scene_id,
                    dims_state=new_state,
                    displayed_axes_changed=displayed_axes_changed,
                    slice_indices=dict(selection.slice_indices),
                    region_changed=region_changed,
                    interactive=self._dims_ticks.get(scene_id, False),
                )
            )

        return _on_dims_psygnal

    def _level_shapes_for(self, visual_model) -> list[tuple[int, ...]]:
        """Return the level shapes for *visual_model* from its data store."""
        data_store_id = getattr(visual_model, "data_store_id", None)
        if data_store_id:
            store = self._model.data.stores.get(UUID(data_store_id))
            if store is not None:
                # Single-node memory stores (points/lines/mesh) have no levels;
                # only image/label stores expose ``level_shapes``.
                return list(getattr(store, "level_shapes", []))
        return []

    def _rebuild_visuals_geometry(
        self, scene_id: UUID, displayed_axes: tuple[int, ...]
    ) -> None:
        """Swap each visual's active node after a displayed_axes change.

        Uses the GFXVisual protocol: calls ``build_node`` on the first visit
        to a mode (passing the model so the renderer reads appearance at call
        time without caching it), or ``rebuild_node_geometry`` when the node
        already exists.  Single-node visuals (mesh, lines) handle both as
        no-ops and return the same node, so ``swap_node`` is a no-op too.
        """
        mode = "3d" if len(displayed_axes) == 3 else "2d"
        scene = self._model.scenes[scene_id]
        scene_manager = self._render_manager._scenes[scene_id]

        for visual_model in scene.visuals:
            gfx_visual = scene_manager.get_visual(visual_model.id)
            level_shapes = self._level_shapes_for(visual_model)
            level_transforms = list(getattr(visual_model, "level_transforms", []))
            if not gfx_visual.has_node(mode):
                new_node = gfx_visual.build_node(
                    mode, visual_model, displayed_axes, level_shapes, level_transforms
                )
            else:
                new_node = gfx_visual.rebuild_node_geometry(
                    mode, displayed_axes, level_shapes, level_transforms
                )
            scene_manager.swap_node(visual_model.id, new_node)

    def _switch_canvas_cameras(
        self, scene_id: UUID, displayed_axes: tuple[int, ...]
    ) -> None:
        """Switch cameras on all canvases attached to *scene_id*.

        Fits the canvases that are being activated for the first time in the
        new dimensionality to the scene's data box.
        """
        new_dim = "3d" if len(displayed_axes) == 3 else "2d"
        box = self._displayed_scene_box(scene_id)
        for canvas_id in self._scene_to_canvases.get(scene_id, []):
            canvas_view = self._render_manager._canvases[canvas_id]
            first_visit = canvas_view.switch_dim(new_dim)
            if first_visit:
                if box is None:
                    # No data to fit to yet: fitted when the scene first has
                    # a box (`_on_scene_box_changed`).
                    self._canvases_awaiting_fit.add(canvas_id)
                else:
                    self._fit_canvas(canvas_id, box)
            # The switch replaces the view, so a motion in progress is
            # cancelled, and a first-visit fit is reported here instead of
            # being seen as motion on the next frame.  Neither reslices: the
            # displayed-axes change that brought us here plans the scene,
            # after this, from the fitted camera.
            self._announce_camera_move(canvas_id, interactive=False)
            self._camera_driver.cancel(canvas_id, canvas_id)

    def _wire_transform(
        self,
        visual: BaseVisual,
        scene_id: UUID,
    ) -> None:
        """Subscribe to transform field changes on a visual model."""
        handler = self._make_transform_handler(visual.id, scene_id)
        visual.events.transform.connect(handler)
        self._visual_psygnal_handlers.setdefault(visual.id, []).append(
            (visual.events.transform, handler)
        )

    def _check_clipping_planes(self, visual: BaseVisual, planes: Any) -> None:
        """Refuse planes that are not in *visual*'s level-0 data system.

        Raises
        ------
        ValueError
            If a plane names another coordinate system, or has another rank,
            or two planes share an id.
        """
        if not planes:
            return
        ids = [item.id for item in planes]
        if len(set(ids)) != len(ids):
            raise ValueError(
                f"Two clipping planes of visual {visual.name!r} share an id.  "
                "Each plane of a visual needs its own."
            )
        if isinstance(visual, MultiscaleGaussianSplatVisual):
            check_clip_count(planes)
        store = self._model.data.stores[UUID(str(visual.data_store_id))]
        system = store.data_coordinate_system
        for index, item in enumerate(planes):
            if item.plane.coordinate_system != system.id:
                raise ValueError(
                    f"Clipping plane {index} of visual {visual.name!r} is not in "
                    "the visual's data coordinate system.  Build it from "
                    "store.data_coordinate_systems[0] of the store the visual "
                    "reads."
                )
            if item.plane.ndim != system.ndim:
                raise ValueError(
                    f"Clipping plane {index} of visual {visual.name!r} has "
                    f"{item.plane.ndim} components; its data has {system.ndim} "
                    f"axes {system.axis_names()}."
                )

    def _wire_clipping_planes(self, visual: BaseVisual) -> None:
        """Carry a replaced ``clipping_planes`` tuple to the render layer.

        The render visual reduces the planes for its view and writes them to
        its materials (a uniform update, or one shader compile when the
        number of planes changed).  A visual whose reads depend on the
        planes is resliced.  Emits ``ClippingPlanesChangedEvent``.

        A change of the planes' outlines alone is not a move: it is
        announced and drawn, and nothing is read again.

        A tuple that fails the check is put back to the last good one and
        the error raised.
        """
        visual_id = visual.id
        accepted: list[tuple] = [visual.clipping_planes]

        def _on_clipping_planes(planes: tuple) -> None:
            try:
                self._check_clipping_planes(visual, planes)
            except ValueError:
                with visual.events.clipping_planes.blocked():
                    visual.clipping_planes = accepted[0]
                raise
            previous, accepted[0] = accepted[0], planes
            moved = without_outlines(previous) != without_outlines(planes)
            source_id = _clipping_source_id_override.get() or self._id
            if moved:
                # A tick of a drag while a scope is open; otherwise a jump.
                # The tracker hears of it first, so a drag's start is
                # announced ahead of its first change.
                self._plane_interaction_driver.tick(
                    visual_id, source_id, interactive=False
                )
            self._outgoing_events.emit(
                ClippingPlanesChangedEvent(
                    source_id=source_id,
                    visual_id=visual_id,
                    clipping_planes=planes,
                )
            )
            if visual_id in self._visual_to_scene:
                if moved and self._render_manager.clipping_planes_affect_request(
                    visual_id
                ):
                    # A tick of a drag keeps the last plan when the view
                    # plans coarsest while moving; the drag's end plans.
                    if not self._hold_plan_for_plane_drag(visual):
                        self.reslice_visual(visual_id)
                self._request_draw_for_visual(visual_id)
            if moved:
                # No event loop means no timer: the drag ends here.
                self._plane_interaction_driver.settle_without_loop(visual_id)

        visual.events.clipping_planes.connect(_on_clipping_planes)
        self._visual_psygnal_handlers.setdefault(visual_id, []).append(
            (visual.events.clipping_planes, _on_clipping_planes)
        )

    # ------------------------------------------------------------------
    # Render planes
    # ------------------------------------------------------------------

    def _check_render_planes(
        self, visual: BaseVisual, planes: Any, *, scene_id: UUID | None = None
    ) -> None:
        """Refuse render planes the visual cannot carry.

        Parameters
        ----------
        visual : BaseVisual
            An image or labels visual.
        planes : tuple[RenderPlane, ...]
            The tuple to check.
        scene_id : UUID or None
            The visual's scene, for a visual not registered yet.

        Raises
        ------
        ValueError
            If there are more than ``MAX_RENDER_PLANES`` planes, two share
            an id, a plane is not on three axes of the scene's world
            coordinate system, or the visual's transform does not map a
            plane's axes by a per-axis scale and translation.
        """
        if not planes:
            return
        if len(planes) > MAX_RENDER_PLANES:
            raise ValueError(
                f"Visual {visual.name!r} was given {len(planes)} render "
                f"planes; a visual draws at most {MAX_RENDER_PLANES}."
            )
        ids = [plane.id for plane in planes]
        if len(set(ids)) != len(ids):
            raise ValueError(
                f"Two render planes of visual {visual.name!r} share an id.  "
                "Each plane of a visual needs its own."
            )
        if scene_id is None:
            scene_id = self._visual_to_scene[visual.id]
        world = self._model.scenes[scene_id].dims.world_coordinate_system
        for index, plane in enumerate(planes):
            if plane.coordinate_system != world.id:
                raise ValueError(
                    f"Render plane {index} of visual {visual.name!r} is not in "
                    "the scene's world coordinate system.  Build it from the "
                    "scene's dims.world_coordinate_system."
                )
            try:
                axes = [world.resolve(axis) for axis in plane.axes]
            except (KeyError, ValueError) as error:
                raise ValueError(
                    f"Render plane {index} of visual {visual.name!r} names an "
                    f"axis that is not one axis of the scene's world "
                    f"{world.axis_names()}: {error}"
                ) from error
            if len(set(axes)) != 3:
                raise ValueError(
                    f"Render plane {index} of visual {visual.name!r} names a "
                    "world axis more than once."
                )
            self._check_render_plane_transform(visual, index, axes, world)

    @staticmethod
    def _check_render_plane_transform(
        visual: BaseVisual, index: int, axes: list[int], world: Any
    ) -> None:
        """Refuse a plane on world axes a view of which cannot draw the visual.

        A plane is drawn in a 3D view of its own three axes.  The plane
        planner reads the full linear block off the camera pull-back, so a
        rotation or shear is fine: what a plane needs is data behind each of
        its axes, a linear block to read, and a view of its three axes that
        the visual's family draws (``_DRAWABLE``).
        """
        transform = visual.transform
        ok = getattr(transform, "linear", None) is not None
        if ok:
            coupling = transform.axis_coupling()
            ok = all(coupling[row].any() for row in axes)
        if ok:
            classification = classify_view(transform, axes)
            ok = (
                len(classification.retained_data_axes) >= 3
                and classification.alignment in _DRAWABLE[_visual_family(visual)]
            )
        if not ok:
            names = tuple(world.axes[axis].name for axis in axes)
            raise ValueError(
                f"Render plane {index} of visual {visual.name!r} is on world "
                f"axes {names}, which a 3D view of those axes cannot draw this "
                f"visual in.  A render plane needs the data behind each of its "
                f"axes through an affine block -- a scale and a translation per "
                f"axis, or any rotation or shear of them -- in a view the "
                f"visual draws (see CellierController.draw_status)."
            )

    def _draws_planes(self, visual: BaseVisual) -> bool:
        """Whether *visual* is in plane mode in a 3D view.

        In a 2D view the mode and the planes are ignored: the visual shows
        its normal slice.
        """
        if not isinstance(visual, _PLANE_VISUALS):
            return False
        scene_id = self._visual_to_scene.get(visual.id)
        if scene_id is None or self._n_displayed_dims(scene_id) != 3:
            return False
        return visual.plane_mode()

    def _split_render_planes(
        self, scene_id: UUID, planes: Iterable[RenderPlane]
    ) -> tuple[tuple[RenderPlane, ...], tuple[RenderPlane, ...]]:
        """The enabled *planes*: those on the scene's displayed axes, and the rest."""
        dims = self._model.scenes[scene_id].dims
        world = dims.world_coordinate_system
        displayed = set(dims.selection.displayed_axes)
        drawable: list[RenderPlane] = []
        elsewhere: list[RenderPlane] = []
        for plane in planes:
            if not plane.enabled:
                continue
            try:
                axes = {world.resolve(axis) for axis in plane.axes}
            except (KeyError, ValueError):
                axes = set()
            (drawable if axes == displayed else elsewhere).append(plane)
        return tuple(drawable), tuple(elsewhere)

    def _plane_mode_draws_nothing(self, scene_id: UUID, visual: BaseVisual) -> bool:
        """Whether *visual* is in plane mode in a 3D view with no plane to draw.

        Then it draws nothing: it is not sliced and loads no backstop, and
        it is resliced when a plane appears.
        """
        if not isinstance(visual, _PLANE_VISUALS) or not visual.plane_mode():
            return False
        if self._n_displayed_dims(scene_id) != 3:
            return False
        drawable, _ = self._split_render_planes(scene_id, visual.render_planes)
        return not drawable

    def _warn_render_planes_not_displayed(self, visual: BaseVisual) -> None:
        """Warn, once per visual, that a plane's axes are not the displayed ones.

        Such a plane is not drawn.  The warning is armed again once every
        enabled plane of the visual is on the displayed axes.
        """
        if not self._draws_planes(visual):
            return
        scene_id = self._visual_to_scene[visual.id]
        _, elsewhere = self._split_render_planes(scene_id, visual.render_planes)
        if not elsewhere:
            self._render_plane_axes_warned.discard(visual.id)
            return
        if visual.id in self._render_plane_axes_warned:
            return
        self._render_plane_axes_warned.add(visual.id)
        dims = self._model.scenes[scene_id].dims
        world = dims.world_coordinate_system
        displayed = tuple(world.axes[i].name for i in dims.selection.displayed_axes)
        warnings.warn(
            f"Visual {visual.name!r} is in 'plane' render mode with "
            f"{len(elsewhere)} render plane(s) on axes other than the "
            f"displayed {displayed}; they are not drawn.  A render plane is "
            "drawn only in a 3D view of its own three axes.",
            UserWarning,
            stacklevel=2,
        )

    def _refresh_plane_mode(self, visual_id: UUID, *, reslice: bool = True) -> None:
        """Act on a change of whether a 3D view shows a visual in plane mode.

        Called after a render mode, ``composite``, ``channels`` or
        displayed-axes change.  Entering or leaving plane mode changes what
        the visual reads, so it is resliced: a jump.

        Parameters
        ----------
        visual_id : UUID
            The visual.
        reslice : bool
            ``False`` when the caller reslices anyway.
        """
        if visual_id not in self._visual_to_scene:
            return
        visual = self.get_visual_model(visual_id)
        shown = self._draws_planes(visual)
        was = self._plane_mode_shown.get(visual_id, False)
        self._plane_mode_shown[visual_id] = shown
        if shown:
            self._warn_render_planes_not_displayed(visual)
        else:
            self._render_plane_axes_warned.discard(visual_id)
            # A gizmo edits a plane that is drawn.
            self._close_render_plane_gizmos(visual_id)
        if shown != was and reslice:
            self.reslice_visual(visual_id)
            self._request_draw_for_visual(visual_id)
        self._refresh_plane_outlines(self._visual_to_scene[visual_id])

    def _refresh_plane_outlines(self, scene_id: UUID) -> None:
        """Tell the render layer which visuals show their planes' outlines.

        In a 3D view a visible visual shows the outlines of its clipping
        planes, and of its render planes while it is drawn in plane mode.
        A 2D view shows none.  What an outline looks like, and where it is,
        the render layer follows by itself: this is called when what is
        *shown* may have changed (a visual added, shown or hidden; a render
        mode; the displayed axes).

        Parameters
        ----------
        scene_id : UUID
            The scene.  An unregistered scene is ignored.
        """
        if scene_id not in self._model.scenes:
            return
        kinds: dict[UUID, tuple[str, ...]] = {}
        if self._n_displayed_dims(scene_id) == 3:
            for visual_id, visual_scene_id in self._visual_to_scene.items():
                if visual_scene_id != scene_id:
                    continue
                visual = self.get_visual_model(visual_id)
                appearance = getattr(visual, "appearance", None)
                if not getattr(appearance, "visible", True):
                    continue
                kinds[visual_id] = (
                    ("clipping", "render")
                    if self._draws_planes(visual)
                    else ("clipping",)
                )
        self._render_manager.set_plane_outline_kinds(scene_id, kinds)

    def _wire_render_planes(self, visual: BaseVisual) -> None:
        """Act on a replaced ``render_planes`` tuple.

        Emits ``RenderPlanesChangedEvent``, which carries the planes to the
        render visual.  While a 3D view shows the visual in plane mode the
        change is also a tick of the visual's plane interaction tracker,
        and a multiscale visual is resliced: at once for a jump, at the
        drag's end when the view plans coarsest while moving.  Otherwise the
        tuple is stored and announced and nothing else happens.

        A change of the planes' outlines alone is not a move: it is
        announced and drawn, and nothing is read again.

        A tuple that fails the check is put back to the last good one and
        the error raised.
        """
        visual_id = visual.id
        accepted: list[tuple] = [visual.render_planes]
        self._plane_mode_shown[visual_id] = self._draws_planes(visual)

        def _on_render_planes(planes: tuple) -> None:
            try:
                self._check_render_planes(visual, planes)
            except ValueError:
                with visual.events.render_planes.blocked():
                    visual.render_planes = accepted[0]
                raise
            previous, accepted[0] = accepted[0], planes
            moved = without_outlines(previous) != without_outlines(planes)
            source_id = _render_planes_source_id_override.get() or self._id
            drawn = self._draws_planes(visual)
            if drawn and moved:
                # The tracker hears of it first, so a drag's start is
                # announced ahead of its first change.
                self._plane_interaction_driver.tick(
                    visual_id, source_id, interactive=False
                )
            self._outgoing_events.emit(
                RenderPlanesChangedEvent(
                    source_id=source_id,
                    visual_id=visual_id,
                    render_planes=planes,
                )
            )
            if not drawn:
                return
            if not moved:
                self._request_draw_for_visual(visual_id)
                return
            self._warn_render_planes_not_displayed(visual)
            scene_id = self._visual_to_scene[visual_id]
            if isinstance(visual, (MultiscaleImageVisual, MultiscaleLabelVisual)):
                # What a multiscale visual reads follows its planes.
                if not self._hold_plan_for_plane_drag(visual):
                    self.reslice_visual(visual_id)
            elif (
                not self._split_render_planes(scene_id, previous)[0]
                and self._split_render_planes(scene_id, planes)[0]
            ):
                # An in-memory visual with no plane to draw was not sliced.
                self.reslice_visual(visual_id)
            self._request_draw_for_visual(visual_id)
            # No event loop means no timer: the drag ends here.
            self._plane_interaction_driver.settle_without_loop(visual_id)

        visual.events.render_planes.connect(_on_render_planes)
        self._visual_psygnal_handlers.setdefault(visual_id, []).append(
            (visual.events.render_planes, _on_render_planes)
        )

    def _wire_render_config(self, visual: BaseVisual) -> None:
        """Reslice a multiscale visual whose ``render_config.loading`` changed.

        ``loading`` (the backstop settings) is read on every plan, so a
        replaced ``render_config`` that differs only there needs a reslice
        and nothing else: the atlases are kept.  The other fields size GPU
        resources when the visual is added and do not apply at runtime.
        """
        if not isinstance(
            visual,
            (
                MultiscaleImageVisual,
                MultiscaleLabelVisual,
                ImageVisual,
                LabelMemoryVisual,
                MultiscaleGaussianSplatVisual,
            ),
        ):
            return
        visual_id = visual.id
        # What is read on every plan; the rest sizes GPU resources.
        live = ("loading",)
        if isinstance(visual, MultiscaleGaussianSplatVisual):
            live = ("loading", "max_rows")
        # The field signal carries only the new value.
        last = [visual.render_config]

        def _on_render_config(new: Any) -> None:
            old, last[0] = last[0], new
            kept = {name: getattr(old, name) for name in live}
            if new.model_copy(update=kept) != old:
                _CACHE_LOGGER.warning(
                    "render_config  visual=%s: only %s applies at "
                    "runtime; the other fields take effect when the visual is "
                    "added",
                    visual_id,
                    " and ".join(repr(name) for name in live),
                )
            if all(getattr(new, name) == value for name, value in kept.items()):
                return
            if "max_rows" in live:
                scene = self._render_manager._scenes[self._visual_to_scene[visual_id]]
                scene.get_visual(visual_id).on_render_config_changed(new)
            if new.loading != old.loading:
                self._outgoing_events.emit(
                    LoadingConfigChangedEvent(
                        source_id=_loading_source_id_override.get() or self._id,
                        visual_id=visual_id,
                        loading=new.loading,
                    )
                )
            if not self._suppress_reslice:
                self.reslice_visual(visual_id)

        visual.events.render_config.connect(_on_render_config)
        self._visual_psygnal_handlers.setdefault(visual.id, []).append(
            (visual.events.render_config, _on_render_config)
        )

    def _make_transform_handler(self, visual_id: UUID, scene_id: UUID) -> Callable:
        """Return a handler that emits TransformChangedEvent and triggers reslice.

        The reslice is skipped when ``_suppress_reslice`` is True, which is
        managed by the `suppress_reslice` context manager.
        """

        def _on_transform(new_transform: AffineTransform) -> None:
            visual_model = self._model_visual_or_none(visual_id)
            store = (
                self._model.data.stores.get(UUID(visual_model.data_store_id))
                if visual_model is not None
                else None
            )
            if visual_model is not None:
                try:
                    self._check_transform_assignable(
                        scene_id, visual_model, new_transform, store
                    )
                except ValueError:
                    # Refused: put the accepted transform back without
                    # running this handler again, then raise.
                    previous = self._accepted_transforms.get(visual_id)
                    with visual_model.events.transform.blocked():
                        visual_model.transform = previous
                    raise
                self._accepted_transforms[visual_id] = new_transform
            # A tick of a drag while a scope is open; otherwise a jump.
            # Heard first, so the route stays where a drag holds it and the
            # plan mode below is the drag's.
            self._transform_interaction_driver.tick(
                visual_id, self._id, interactive=False
            )
            # A replaced transform can change which data axes the view
            # retains and whether the view draws the visual at all, which the
            # render spaces read back off the matrix -- and which decides the
            # world axes this visual wants sliders for.
            if store is not None:
                displayed = self._model.scenes[scene_id].dims.selection.displayed_axes
                self._rebuild_visual_space(
                    visual_id, self._space_mode(visual_id, displayed), store
                )
            self._refresh_draw_status(scene_id)
            self._push_render_spaces(scene_id)
            self._check_slider_axes(scene_id)
            self._on_scene_box_changed(scene_id)
            self._outgoing_events.emit(
                TransformChangedEvent(
                    source_id=self._id,
                    scene_id=scene_id,
                    visual_id=visual_id,
                    transform=new_transform,
                )
            )
            if not self._suppress_reslice:
                held = visual_model is not None and self._hold_plan_for_transform_drag(
                    visual_model
                )
                if held:
                    # A 3D view keeps its last plan: the bricks move with
                    # the node matrix, and the drag's end plans.
                    others = frozenset(
                        visual.id
                        for visual in self._model.scenes[scene_id].visuals
                        if visual.id != visual_id
                    )
                    if others:
                        self._render_manager.reslice_scene(
                            scene_id=scene_id,
                            dims_state=self._dims_state_for_scene(scene_id),
                            visual_configs=self._build_visual_configs_for_scene(
                                scene_id
                            ),
                            target_visual_ids=others,
                            selections=self._selections_for_scene(scene_id),
                        )
                else:
                    self.reslice_scene(scene_id)
            # A transform moves the visual whether or not it reslices, and the
            # reslice path would only redraw once its data commits.
            self._request_draw_for_scene(scene_id)
            # No event loop means no timer: the drag ends here.
            self._transform_interaction_driver.settle_without_loop(visual_id)

        return _on_transform

    def _wire_appearance(
        self,
        visual: BaseVisual,
    ) -> None:
        """Subscribe to all field changes on a visual's appearance model."""
        check = None
        if isinstance(visual, (GaussianSplatVisual, MultiscaleGaussianSplatVisual)):
            check = self._make_splat_appearance_check(visual)
        handler = self._make_appearance_handler(visual.id, check)
        visual.appearance.events.connect(handler)
        self._visual_psygnal_handlers.setdefault(visual.id, []).append(
            (visual.appearance.events, handler)
        )

    def _wire_image(self, visual: BaseImageVisual) -> None:
        """Bridge an image visual's mode, single and channel models.

        Four connections:

        1. ``events.composite`` -- emits ``ImageCompositeChangedEvent``,
           re-checks the scene's slider axes and reslices.  On the model event,
           so a direct ``visual.composite = ...`` behaves like
           `set_image_composite`.
        2. ``single.events`` -- per-field ``SingleAppearanceChangedEvent``.
        3. ``events.single`` -- a replaced ``single`` model: moves connection 2
           and emits one event with ``field_name=None``.
        4. ``events.channels`` -- a replaced ``channels`` dict: rewires the
           per-channel handlers and reslices when the key set changed.
        """
        visual_id = visual.id
        handlers = self._visual_psygnal_handlers.setdefault(visual_id, [])

        def _on_composite(new_value: bool) -> None:
            resolved_source_id = _source_id_override.get() or self._id
            self._outgoing_events.emit(
                ImageCompositeChangedEvent(
                    source_id=resolved_source_id,
                    visual_id=visual_id,
                    composite=bool(new_value),
                )
            )
            scene_id = self._visual_to_scene.get(visual_id)
            if scene_id is None:
                return
            self._check_slider_axes(scene_id)
            self._end_plane_drag_by_jump(visual_id, resolved_source_id)
            self._refresh_plane_mode(visual_id, reslice=False)
            self.reslice_visual(visual_id)
            self._request_draw_for_visual(visual_id)

        visual.events.composite.connect(_on_composite)
        handlers.append((visual.events.composite, _on_composite))

        self._connect_single_bridge(visual)

        def _on_single_replaced(new_single: Any) -> None:
            wired = self._single_bridges.get(visual_id)
            if wired is not None and wired[0] is new_single:
                return
            self._connect_single_bridge(visual)
            self._outgoing_events.emit(
                SingleAppearanceChangedEvent(
                    source_id=_source_id_override.get() or self._id,
                    visual_id=visual_id,
                    field_name=None,
                    new_value=new_single,
                )
            )
            self._end_plane_drag_by_jump(
                visual_id, _source_id_override.get() or self._id
            )
            self._refresh_plane_mode(visual_id)
            self._request_draw_for_visual(visual_id)

        visual.events.single.connect(_on_single_replaced)
        handlers.append((visual.events.single, _on_single_replaced))

        self._wire_channels(visual)
        known_keys = {"keys": set(visual.channels)}

        def _on_channels_replaced(new_channels: dict) -> None:
            # The model has already refused channels that do not share one
            # render mode (``BaseImageVisual``), so nothing to check here.
            self._wire_channels(visual)
            keys = set(new_channels)
            changed = keys != known_keys["keys"]
            known_keys["keys"] = keys
            if visual_id not in self._visual_to_scene:
                return
            self._end_plane_drag_by_jump(
                visual_id, _source_id_override.get() or self._id
            )
            self._refresh_plane_mode(visual_id, reslice=not changed)
            if changed:
                self.reslice_visual(visual_id)
            self._request_draw_for_visual(visual_id)

        visual.events.channels.connect(_on_channels_replaced)
        handlers.append((visual.events.channels, _on_channels_replaced))

    def _connect_single_bridge(self, visual: BaseImageVisual) -> None:
        """Attach the per-field bridge to *visual*'s current ``single`` model."""
        previous = self._single_bridges.pop(visual.id, None)
        if previous is not None:
            model, handler = previous
            model.events.disconnect(handler)
        visual_id = visual.id

        def _on_single_field(info: EmissionInfo) -> None:
            if info.signal.name == "render_mode":
                # A jump: it ends a drag of the visual's planes.
                self._end_plane_drag_by_jump(
                    visual_id, _source_id_override.get() or self._id
                )
            self._outgoing_events.emit(
                SingleAppearanceChangedEvent(
                    source_id=_source_id_override.get() or self._id,
                    visual_id=visual_id,
                    field_name=info.signal.name,
                    new_value=info.args[0],
                )
            )
            if info.signal.name == "render_mode":
                self._refresh_plane_mode(visual_id)
            self._on_surface_field(visual_id, info.signal.name)
            self._request_draw_for_visual(visual_id)

        visual.single.events.connect(_on_single_field)
        self._single_bridges[visual_id] = (visual.single, _on_single_field)

    def _wire_channels(self, visual: BaseImageVisual) -> None:
        """(Re)subscribe to field changes on every channel appearance of *visual*.

        One psygnal handler per channel.  Called at registration and again
        whenever ``channels`` is replaced, so a channel added later is heard
        from too; the previous handlers are disconnected first.
        """
        for signal, handler in self._channel_psygnal_handlers.pop(visual.id, []):
            signal.disconnect(handler)
        wired = []
        for channel_index, appearance in visual.channels.items():
            handler = self._make_channel_appearance_handler(visual.id, channel_index)
            appearance.events.connect(handler)
            wired.append((appearance.events, handler))
        self._channel_psygnal_handlers[visual.id] = wired
        self._channel_render_modes[visual.id] = {
            index: channel.render_mode for index, channel in visual.channels.items()
        }

    def _make_channel_appearance_handler(
        self, visual_id: UUID, channel_index: int
    ) -> Callable:
        """Return a psygnal catch-all handler for one channel appearance."""

        def _on_channel_appearance_psygnal(info: EmissionInfo) -> None:
            field_name: str = info.signal.name
            new_value = info.args[0]
            resolved_source_id = _source_id_override.get() or self._id
            syncing = visual_id in self._render_mode_sync
            if field_name == "render_mode":
                if not syncing:
                    self._accept_channel_render_mode(
                        visual_id, channel_index, new_value
                    )
                # A jump: it ends a drag of the visual's planes.
                self._end_plane_drag_by_jump(visual_id, resolved_source_id)
            self._outgoing_events.emit(
                ChannelAppearanceChangedEvent(
                    source_id=resolved_source_id,
                    visual_id=visual_id,
                    channel_index=channel_index,
                    field_name=field_name,
                    new_value=new_value,
                )
            )
            # A hidden channel is left out of every slice request, so showing
            # it needs a load.
            resliced = (
                field_name == "visible"
                and new_value
                and visual_id in self._visual_to_scene
            )
            # ``set_image_render_mode`` refreshes once, after its last channel.
            if field_name in ("render_mode", "visible") and not syncing:
                self._refresh_plane_mode(visual_id, reslice=not resliced)
            if resliced:
                self.reslice_visual(visual_id)
            self._request_draw_for_visual(visual_id)

        return _on_channel_appearance_psygnal

    def _accept_channel_render_mode(
        self, visual_id: UUID, channel_index: int, new_value: str
    ) -> None:
        """Refuse a render mode assigned to one channel alone; put it back.

        Every channel of an image visual has the same render mode.  A direct
        assignment to one channel breaks that unless the visual has one
        channel, so it is undone and the error raised.

        Raises
        ------
        ValueError
            Naming `set_image_render_mode`.
        """
        visual = self.get_visual_model(visual_id)
        modes = self._channel_render_modes.setdefault(visual_id, {})
        try:
            check_channels_share_render_mode(visual.channels, visual.name)
        except ValueError:
            channel = visual.channels[channel_index]
            with channel.events.render_mode.blocked():
                channel.render_mode = modes.get(channel_index, new_value)
            raise ValueError(
                f"Channel {channel_index} of image {visual.name!r} cannot have "
                f"render mode {new_value!r} alone: every channel of an image "
                "has the same render mode.  Use "
                "CellierController.set_image_render_mode to set them together."
            ) from None
        modes[channel_index] = new_value

    def _wire_aabb(self, visual: BaseVisual) -> None:
        """Subscribe to all field changes on a visual's aabb model."""
        handler = self._make_aabb_handler(visual.id)
        visual.aabb.events.connect(handler)
        self._visual_psygnal_handlers.setdefault(visual.id, []).append(
            (visual.aabb.events, handler)
        )

    def _make_aabb_handler(self, visual_id: UUID) -> Callable:
        """Return a psygnal catch-all handler for a visual's AABBParams."""

        def _on_aabb_psygnal(info: EmissionInfo) -> None:
            field_name: str = info.signal.name
            new_value = info.args[0]
            resolved_source_id = _aabb_source_id_override.get() or self._id
            _SOURCE_ID_LOGGER.debug(
                "bridge  handler=_on_aabb_psygnal  visual=%s  field=%s"
                "  resolved_source=%s  override_active=%s",
                visual_id,
                field_name,
                resolved_source_id,
                _aabb_source_id_override.get() is not None,
            )
            self._outgoing_events.emit(
                AABBChangedEvent(
                    source_id=resolved_source_id,
                    visual_id=visual_id,
                    field_name=field_name,
                    new_value=new_value,
                )
            )
            # See _make_appearance_handler: toggling the box changes only
            # scene-graph flags, so nothing else asks for a frame.
            self._request_draw_for_visual(visual_id)

        return _on_aabb_psygnal

    def _wire_section(self, visual: BaseMeshVisual) -> None:
        """Subscribe to all field changes on a mesh visual's section config."""
        handler = self._make_section_handler(visual.id)
        visual.section.events.connect(handler)
        self._visual_psygnal_handlers.setdefault(visual.id, []).append(
            (visual.section.events, handler)
        )

    def _wire_lod(self, visual: MultiscaleMeshVisual) -> None:
        """Carry a replaced ``lod`` config to the render layer.

        ``dims_drag_draw`` and ``camera_motion`` choose among levels that
        are already loaded, so they apply in the next frame with no read.
        ``dims_drag`` is read by the next plan.  Emits
        ``LodConfigChangedEvent``.
        """
        visual_id = visual.id

        def _on_lod(lod: GeometryLodConfig) -> None:
            self._outgoing_events.emit(
                LodConfigChangedEvent(
                    source_id=_lod_source_id_override.get() or self._id,
                    visual_id=visual_id,
                    lod=lod,
                )
            )
            self._render_manager.set_visual_lod(visual_id, lod)
            scene_id = self._visual_to_scene.get(visual_id)
            for canvas_id in self._scene_to_canvases.get(scene_id, ()):
                self._render_manager.request_frame(canvas_id)

        visual.events.lod.connect(_on_lod)
        self._visual_psygnal_handlers.setdefault(visual_id, []).append(
            (visual.events.lod, _on_lod)
        )

    def _make_section_handler(self, visual_id: UUID) -> Callable:
        """Return a psygnal catch-all handler for a mesh's section config.

        ``mode``, ``outline`` and ``fill`` are part of what the mesh reads
        (the request key), so a change reslices the visual; the mesh is not
        drawn until the new section has loaded.  ``outline_width`` is a
        material setting and only asks for a frame.
        """

        def _on_section_psygnal(info: EmissionInfo) -> None:
            field_name: str = info.signal.name
            new_value = info.args[0]
            resolved_source_id = _section_source_id_override.get() or self._id
            self._outgoing_events.emit(
                MeshSectionChangedEvent(
                    source_id=resolved_source_id,
                    visual_id=visual_id,
                    field_name=field_name,
                    new_value=new_value,
                )
            )
            if field_name in SECTION_RESLICE_FIELDS:
                if visual_id in self._visual_to_scene:
                    self.reslice_visual(visual_id)
            self._request_draw_for_visual(visual_id)

        return _on_section_psygnal

    def _wire_visual_render(self, visual: BaseVisual) -> None:
        """Bridge a visual's screen-space render settings to bus and renderer.

        Three sources feed one event: the ``outline`` sub-model, the
        ``ambient_occlusion`` field, and -- on labels visuals only -- the
        ``outline_selected_labels`` map.  The sub-model reports which of its
        fields changed, so it gets the catch-all handler; the two plain
        fields each know their own name.  A labels visual's ``outline_mode``
        and ``outline_depth_range`` are plain fields too.
        """
        handlers = self._visual_psygnal_handlers.setdefault(visual.id, [])

        outline_handler = self._make_visual_outline_handler(visual.id)
        visual.outline.events.connect(outline_handler)
        handlers.append((visual.outline.events, outline_handler))

        ao_handler = self._make_visual_render_handler(visual.id, "ambient_occlusion")
        visual.events.ambient_occlusion.connect(ao_handler)
        handlers.append((visual.events.ambient_occlusion, ao_handler))

        if isinstance(visual, BaseLabelsVisual):
            label_handler = self._make_visual_render_handler(
                visual.id, "outline_selected_labels"
            )
            visual.events.outline_selected_labels.connect(label_handler)
            handlers.append((visual.events.outline_selected_labels, label_handler))

            mode_handler = self._make_visual_render_handler(visual.id, "outline_mode")
            visual.events.outline_mode.connect(mode_handler)
            handlers.append((visual.events.outline_mode, mode_handler))

            range_handler = self._make_visual_render_handler(
                visual.id, "outline_depth_range"
            )
            visual.events.outline_depth_range.connect(range_handler)
            handlers.append((visual.events.outline_depth_range, range_handler))

    def _make_visual_outline_handler(self, visual_id: UUID) -> Callable:
        """Return a catch-all handler for a visual's ``VisualOutline``."""

        def _on_outline(info: EmissionInfo) -> None:
            visual = self._model_visual_or_none(visual_id)
            if (
                isinstance(visual, (MultiscaleGaussianSplatVisual, GaussianSplatVisual))
                and visual.outline.slot
            ):
                # Put back without running this handler again.
                with visual.outline.events.slot.blocked():
                    visual.outline.slot = 0
                raise ValueError(_GAUSSIAN_SPLAT_OUTLINE)
            self._push_visual_render_change(
                visual_id, f"outline.{info.signal.name}", info.args[0]
            )

        return _on_outline

    def _make_visual_render_handler(self, visual_id: UUID, field_name: str) -> Callable:
        """Return a handler for one named render field on a visual."""

        def _on_change(new_value: Any) -> None:
            self._push_visual_render_change(visual_id, field_name, new_value)

        return _on_change

    def _push_visual_render_change(
        self, visual_id: UUID, field_name: str, new_value: Any
    ) -> None:
        """Apply one changed render field, then announce it."""
        visual = self._model_visual_or_none(visual_id)
        if visual is None:
            return
        self._apply_visual_render_field(visual, field_name, new_value)
        resolved_source_id = _visual_render_source_id_override.get() or self._id
        _SOURCE_ID_LOGGER.debug(
            "bridge  handler=_visual_render  visual=%s  field=%s  source=%s",
            visual_id,
            field_name,
            resolved_source_id,
        )
        self._outgoing_events.emit(
            VisualRenderChangedEvent(
                source_id=resolved_source_id,
                visual_id=visual_id,
                field_name=field_name,
                new_value=new_value,
            )
        )
        self._request_draw_for_visual(visual_id)

    def visuals_outlined_beyond(self, n_slots: int) -> list[tuple[str, int]]:
        """Return ``(name, slot)`` for visuals outlined past *n_slots*.

        The slots a palette of *n_slots* entries cannot colour.  Useful to a
        GUI before it shrinks the palette, and to the palette route after.

        Parameters
        ----------
        n_slots : int
            The palette size to check against.

        Returns
        -------
        list[tuple[str, int]]
            The visual's name and its outline slot, for every outlined visual
            whose slot is greater than ``n_slots``.  Empty when all fit.
        """
        return [
            (visual.name, visual.outline.slot)
            for scene in self._model.scenes.values()
            for visual in scene.visuals
            if visual.outline.slot > n_slots
        ]

    def slot_usage(self) -> dict[int, int]:
        """Return ``{slot: how many visuals use it}``, for slots 1 and up.

        What lets a palette editor show that slot 2 is three visuals rather
        than leaving the user to hold it in their head.
        """
        usage: dict[int, int] = {}
        for scene in self._model.scenes.values():
            for visual in scene.visuals:
                slot = visual.outline.slot
                if slot >= 1:
                    usage[slot] = usage.get(slot, 0) + 1
        return usage

    def _seed_visual_render(self, visual: BaseVisual) -> None:
        """Push a newly added visual's render settings to the render layer.

        The render layer's flag map is a *cache* derived from the models, so
        it has to be primed when a visual joins -- otherwise a visual
        constructed with ``outline=VisualOutline(slot=1)`` would draw
        unoutlined until something happened to touch the field.
        """
        if visual.outline.slot >= 1:
            self._push_visual_outline(visual)
        if visual.ambient_occlusion is not None:
            self._render_manager.set_visual_ambient_occlusion(
                visual.id, visual.ambient_occlusion
            )
        if isinstance(visual, BaseLabelsVisual) and visual.outline_selected_labels:
            self._push_label_selection(visual)

    def update_visual_render_field(
        self,
        visual_id: UUID,
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one screen-space render field on a visual.

        The seam a GUI drives, and the twin of
        `update_render_config_field` for the per-visual half.  Writes
        the model; the psygnal bridge does the rest.

        Parameters
        ----------
        visual_id :
            Target visual.
        field :
            One of ``"outline.slot"``,
            ``"outline.placement"``, ``"ambient_occlusion"``,
            ``"pick_write"`` and, on a labels visual,
            ``"outline_selected_labels"``, ``"outline_mode"`` and
            ``"outline_depth_range"``.
        value :
            New value for the field.
        source_id :
            UUID to stamp on the emitted ``VisualRenderChangedEvent``.  GUI
            widgets should pass their ``widget_id`` so their own
            subscription can ignore the echo.

        Raises
        ------
        ValueError
            If *field* is not a settable per-visual render field, if it is
            a labels field and the visual is not a labels visual, or if
            *value* is not a valid ``outline_mode`` or
            ``outline_depth_range``.
        """
        if field not in VISUAL_RENDER_FIELDS:
            close = difflib.get_close_matches(field, VISUAL_RENDER_FIELDS, n=1)
            suggestion = f" Did you mean {close[0]!r}?" if close else ""
            raise ValueError(
                f"{field!r} is not a settable per-visual render field."
                f"{suggestion} Valid fields: {list(VISUAL_RENDER_FIELDS)}."
            )
        visual = self._get_visual_model(visual_id)
        if field in _LABELS_ONLY_RENDER_FIELDS and not isinstance(
            visual, BaseLabelsVisual
        ):
            raise ValueError(
                f"{field} is only available on labels visuals; "
                f"a {type(visual).__name__} is outlined as one silhouette."
            )
        # The labels model does not validate on assignment, and a bad value
        # would fail later, inside the handler that pushes it to the renderer.
        if field == "outline_mode":
            _check_outline_mode(value)
        elif field == "outline_depth_range":
            from cellier.visuals._label_memory import validate_outline_depth_range

            value = validate_outline_depth_range(value)
        target = visual.outline if field.startswith("outline.") else visual
        leaf = field.split(".")[-1]
        token = _visual_render_source_id_override.set(source_id)
        try:
            setattr(target, leaf, value)
        finally:
            _visual_render_source_id_override.reset(token)

    def set_loading_config(
        self,
        visual_id: UUID,
        *,
        source_id: UUID | None = None,
        **fields: Any,
    ) -> ProgressiveLoadingConfig:
        """Change how a multiscale visual loads, while it is shown.

        Merges *fields* into the visual's current
        ``render_config.loading`` and applies the result at once: the visual
        replans with the new settings and keeps what it has loaded.  Emits
        ``LoadingConfigChangedEvent``.  Nothing happens when the merged
        config equals the current one.

        Parameters
        ----------
        visual_id :
            A multiscale image or labels visual, or a Gaussian splat visual.
        source_id :
            UUID to stamp on the emitted ``LoadingConfigChangedEvent``.  GUI
            widgets pass their ``widget_id`` so their own subscription can
            ignore the echo.
        **fields :
            ``ProgressiveLoadingConfig`` fields: ``backstop_level``,
            ``backstop_extent``, ``backstop_max_slot_fraction``,
            ``intermediate_offsets``, ``intermediate_max_slot_fraction``.

        Returns
        -------
        ProgressiveLoadingConfig
            The visual's config after the call.

        Raises
        ------
        TypeError
            If the visual is not a multiscale image or labels visual, or a
            Gaussian splat visual.
        ValueError
            If a field name is unknown, or the merged config is invalid
            (e.g. ``backstop_level=0``).  The visual is left unchanged;
            nothing is corrected.
        """
        visual = self._get_visual_model(visual_id)
        if not isinstance(
            visual,
            (
                MultiscaleImageVisual,
                MultiscaleLabelVisual,
                MultiscaleGaussianSplatVisual,
            ),
        ):
            raise TypeError(
                "Only multiscale image and labels visuals and localizations load "
                "progressively; "
                f"got a {type(visual).__name__}."
            )
        valid = ProgressiveLoadingConfig.model_fields
        unknown = [name for name in fields if name not in valid]
        if unknown:
            close = difflib.get_close_matches(unknown[0], valid, n=1)
            suggestion = f" Did you mean {close[0]!r}?" if close else ""
            raise ValueError(
                f"{unknown[0]!r} is not a ProgressiveLoadingConfig field."
                f"{suggestion} Valid fields: {list(valid)}."
            )
        current = visual.render_config.loading
        # Validation errors (a ValueError) propagate unchanged.
        loading = ProgressiveLoadingConfig(**{**current.model_dump(), **fields})
        if loading == current:
            return current
        token = _loading_source_id_override.set(source_id)
        try:
            visual.render_config = visual.render_config.model_copy(
                update={"loading": loading}
            )
        finally:
            _loading_source_id_override.reset(token)
        return loading

    def _on_loading_config_update(self, event: LoadingConfigUpdateEvent) -> None:
        self.set_loading_config(
            event.visual_id, source_id=event.source_id, **{event.field: event.value}
        )

    def _on_visual_render_update(self, event: VisualRenderUpdateEvent) -> None:
        self.update_visual_render_field(
            event.visual_id, event.field, event.value, source_id=event.source_id
        )

    def update_visual_trail(
        self,
        visual_id: UUID,
        axis: int,
        config: TrailConfig | None,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set or clear the trail window on one axis of a graph visual.

        The seam a GUI drives.  An axis that already has a window is edited
        in place, one field event per field that differs, so nudging one spin
        box reslices once rather than rebuilding the whole trail.  Adding or
        removing an axis replaces ``visual.trail`` as a whole (one
        ``TrailChangedEvent`` with ``field_name=None``).

        Parameters
        ----------
        visual_id :
            Target graph visual.
        axis :
            The data-axis index the window is keyed by.
        config :
            The complete window for *axis*, or ``None`` to remove it.  When
            the axis has no window yet the object itself is adopted, so pass
            one no other visual holds.
        source_id :
            UUID to stamp on the emitted ``TrailChangedEvent``.  GUI widgets
            should pass their ``widget_id`` so their own subscription can
            ignore the echo.

        Raises
        ------
        TypeError
            If the visual is not a graph visual.
        ValueError
            If *axis* is out of range for the graph's store.
        """
        visual = self._get_visual_model(visual_id)
        if not isinstance(visual, GraphVisual):
            raise TypeError(
                f"Only graph visuals have a trail; got a {type(visual).__name__}."
            )
        existing = visual.trail.get(axis)
        token = _source_id_override.set(source_id)
        try:
            if config is None:
                if existing is not None:
                    visual.trail = {
                        key: value for key, value in visual.trail.items() if key != axis
                    }
            elif existing is None:
                data_store = self._model.data.stores[UUID(visual.data_store_id)]
                # Checked here so a bad axis raises a plain ValueError rather
                # than psygnal's EmitLoopError from inside the dict handler.
                self._validate_trail_axes({axis: config}, data_store)
                visual.trail = {**visual.trail, axis: config}
            else:
                differing = {
                    name: getattr(config, name)
                    for name in type(existing).model_fields
                    if getattr(config, name) != getattr(existing, name)
                }
                if differing:
                    existing.update(differing)
        finally:
            _source_id_override.reset(token)

    def _on_trail_update(self, event: TrailUpdateEvent) -> None:
        self.update_visual_trail(
            event.visual_id, event.axis, event.config, source_id=event.source_id
        )

    def _model_visual_or_none(self, visual_id: UUID) -> BaseVisual | None:
        """Return the visual model, or ``None`` if it has been removed."""
        try:
            return self._get_visual_model(visual_id)
        except KeyError:
            return None

    def _apply_visual_render_field(
        self, visual: BaseVisual, field_name: str, new_value: Any
    ) -> None:
        """Push one changed render field onto the render layer, with warnings."""
        if field_name in ("outline.slot", "outline.placement"):
            self._push_visual_outline(visual)
        elif field_name == "ambient_occlusion":
            if new_value is False and not visual.pick_write:
                warnings.warn(
                    f"{_AO_PICK_WRITE_REQUIRED} pick_write set to True",
                    RuntimeWarning,
                    stacklevel=2,
                )
                visual.pick_write = True
            self._render_manager.set_visual_ambient_occlusion(visual.id, new_value)
        elif field_name == "outline_selected_labels":
            self._push_label_selection(visual)
        elif field_name == "outline_mode":
            # The mode is carried in the LUT entry (its ``kind``, and whether
            # it has a depth range), so re-pushing the outline covers the
            # shader side -- no material rebuild.  The selection goes with it
            # because ``all_boundaries`` and ``depth_threshold`` suppress it
            # on the GPU: entering such a mode has to clear it and leaving
            # has to put it back.
            self._push_visual_outline(visual)
            self._push_label_selection(visual)
        elif field_name == "outline_depth_range":
            # Carried in the LUT entry too.  In a mode that does not send it
            # the entry comes out unchanged and nothing is uploaded.
            self._push_visual_outline(visual)

    def _push_visual_outline(self, visual: BaseVisual) -> None:
        """Send a visual's outline assignment to the render layer.

        Warns rather than silently doing nothing for the three ways an
        outline can be configured and still not appear.
        """
        slot = int(visual.outline.slot)
        if slot >= 1:
            if not visual.pick_write:
                warnings.warn(
                    f"{_PICK_WRITE_REQUIRED} pick_write set to True",
                    RuntimeWarning,
                    stacklevel=2,
                )
                # Set it on the model, not the material: the
                # PickWriteChangedEvent wiring propagates it for us.
                visual.pick_write = True
            if not self.render_config.outline.enabled:
                warnings.warn(
                    "the outline pass is off, so this outline will not draw; "
                    "set controller.outline_enabled = True",
                    RuntimeWarning,
                    stacklevel=2,
                )
            palette = self.render_config.outline.palette
            if slot > len(palette):
                warnings.warn(
                    f"outline slot {slot} has no palette entry (the palette "
                    f"holds {len(palette)}), so the outline draws transparent",
                    RuntimeWarning,
                    stacklevel=2,
                )
        placement = visual.outline.placement or _default_placement(visual)
        kind = _outline_kind(visual)
        depth_range = _outline_depth_range(visual)
        if depth_range is not None and self._brick_route_axes(visual.id) is not None:
            # A 2D slice node draws one plane: ``depth_threshold`` acts as
            # ``all_boundaries`` there.
            depth_range = None
        self._render_manager.set_visual_outline(
            visual.id,
            slot=slot,
            placement=placement,
            kind=kind,
            depth_range=depth_range,
        )

    def _push_label_selection(self, visual: BaseVisual) -> None:
        """Send a labels visual's per-label selection to the render layer.

        In ``all_boundaries`` and ``depth_threshold`` mode the selection is
        suppressed on the GPU rather than pushed.  It is not only a colour
        there: a selected label's outline key *is* its slot number, so two
        touching labels sharing a slot would share a key and lose the
        boundary between them -- in the modes whose purpose is showing
        every boundary.  The model field is left untouched, so switching
        back to ``per_label`` restores the selection exactly.
        """
        selection = (
            {}
            if visual.outline_mode in _LABELS_SLOT_COLOUR_MODES
            else dict(visual.outline_selected_labels)
        )
        self._render_manager.set_label_selection(visual.id, selection)

    def _wire_pick_write(self, visual: BaseVisual) -> None:
        """Subscribe to pick_write field changes on a visual model."""
        handler = self._make_pick_write_handler(visual.id)
        visual.events.pick_write.connect(handler)
        self._visual_psygnal_handlers.setdefault(visual.id, []).append(
            (visual.events.pick_write, handler)
        )

    def _make_pick_write_handler(self, visual_id: UUID) -> Callable:
        """Return a handler that emits PickWriteChangedEvent on pick_write changes."""

        def _on_pick_write(new_value: bool) -> None:
            visual = self._model_visual_or_none(visual_id)
            if visual is not None and not new_value:
                # The other half of the conflict.  The user's decision about
                # picking stands -- the most recent explicit action wins --
                # but the feature it silently disables says so.
                if visual.outline.slot >= 1:
                    warnings.warn(_PICK_WRITE_REQUIRED, RuntimeWarning, stacklevel=2)
                if visual.ambient_occlusion is False:
                    warnings.warn(_AO_PICK_WRITE_REQUIRED, RuntimeWarning, stacklevel=2)
            self._outgoing_events.emit(
                PickWriteChangedEvent(
                    source_id=self._id,
                    visual_id=visual_id,
                    pick_write=new_value,
                )
            )
            # Outlines and ambient occlusion are made from the pick ids.
            self._request_draw_for_visual(visual_id)

        return _on_pick_write

    def _make_splat_appearance_check(
        self, visual: GaussianSplatVisual | MultiscaleGaussianSplatVisual
    ) -> Callable[[str, Any], None]:
        """Return a check of a splat visual's appearance changes.

        What the store cannot serve is put back, and the error raised: an
        ``extra_sigma`` that has not one number per axis, and colours per
        splat from a multiscale store without colours.
        """
        store = self._model.data.stores[UUID(visual.data_store_id)]
        appearance = visual.appearance

        def _sigma(value: Any) -> None:
            if isinstance(visual, GaussianSplatVisual):
                check_extra_sigma(value, store.ndim, "axes")
            else:
                check_extra_sigma(value, len(store.downsampled_axes))

        def _color(value: Any) -> None:
            if isinstance(visual, MultiscaleGaussianSplatVisual):
                check_color_mode(value, store)

        checks = {"extra_sigma": _sigma, "color_mode": _color}
        good = {name: getattr(appearance, name) for name in checks}

        def _check(field_name: str, new_value: Any) -> None:
            if field_name not in checks:
                return
            try:
                checks[field_name](new_value)
            except ValueError:
                with getattr(appearance.events, field_name).blocked():
                    setattr(appearance, field_name, good[field_name])
                raise
            good[field_name] = new_value

        return _check

    def _make_appearance_handler(
        self, visual_id: UUID, check: Callable[[str, Any], None] | None = None
    ) -> Callable:
        """Return a psygnal catch-all handler for any visual's appearance model.

        Routes field changes to one of two bus events: ``visible`` field changes
        become ``VisualVisibilityChangedEvent``; all other fields become
        ``AppearanceChangedEvent`` with ``requires_reslice=True`` for fields in
        ``_RESLICE_FIELDS``.  *check*, called first with the field and its new
        value, raises for a value to refuse, after putting the old one back.
        """

        def _on_appearance_psygnal(info: EmissionInfo) -> None:
            field_name: str = info.signal.name
            new_value = info.args[0]
            if check is not None:
                check(field_name, new_value)
            resolved_source_id = _source_id_override.get() or self._id
            _SOURCE_ID_LOGGER.debug(
                "bridge  handler=_on_appearance_psygnal  visual=%s  field=%s"
                "  resolved_source=%s  override_active=%s",
                visual_id,
                field_name,
                resolved_source_id,
                _source_id_override.get() is not None,
            )
            if field_name in ("visible", "render_mode"):
                # A jump: it ends a drag of the visual's planes.
                self._end_plane_drag_by_jump(visual_id, resolved_source_id)
            if field_name == "visible":
                self._outgoing_events.emit(
                    VisualVisibilityChangedEvent(
                        source_id=resolved_source_id,
                        visual_id=visual_id,
                        visible=new_value,
                    )
                )
                # A hidden image skipped every reslice while hidden, so what
                # it holds is from its last visible slice.
                if (
                    new_value
                    and visual_id in self._visual_to_scene
                    and isinstance(self.get_visual_model(visual_id), _SKIP_WHEN_HIDDEN)
                ):
                    self.reslice_visual(visual_id)
                if visual_id in self._visual_to_scene:
                    # A hidden visual's planes have no outline.
                    self._refresh_plane_outlines(self._visual_to_scene[visual_id])
            else:
                self._outgoing_events.emit(
                    AppearanceChangedEvent(
                        source_id=resolved_source_id,
                        visual_id=visual_id,
                        field_name=field_name,
                        new_value=new_value,
                        requires_reslice=(field_name in _RESLICE_FIELDS),
                    )
                )
                if field_name in _RESLICE_FIELDS:
                    self.reslice_visual(visual_id)
                elif field_name == "render_mode":
                    self._refresh_plane_mode(visual_id)
                elif field_name in _PROJECTION_FIELDS:
                    self._on_projection_changed(visual_id)

            # An appearance change repaints the same data, so it triggers no
            # reslice (only the _RESLICE_FIELDS do) and nothing else in
            # the pipeline asks for a frame.  Measured in a headless harness,
            # every appearance write requested zero draws.
            #
            # This also discards the canvas's accumulation history, without
            # which the frame would be an average with the pre-change picture
            # -- see CanvasView.invalidate_accumulation.
            self._request_draw_for_visual(visual_id)

        return _on_appearance_psygnal

    def reslice_all(self) -> None:
        """Trigger a data load for all visuals across all scenes."""
        for scene_id in self._model.scenes:
            self.reslice_scene(scene_id)

    def _selections_for_scene(self, scene_id: UUID) -> dict[UUID, RegionSelection]:
        """The region each of a scene's canvases is showing.

        ``DimsManager`` is the editor and emits the artifact, but it needs
        the canvas's rendered system, which is per canvas and is not model
        state.  Both halves meet here: the controller owns the rendered
        systems and hands one to the model, and the model layer never reaches
        into the render layer.
        """
        scene = self._model.scenes.get(scene_id)
        if scene is None:
            return {}
        selections: dict[UUID, RegionSelection] = {}
        for canvas_id in self._scene_to_canvases.get(scene_id, []):
            entry = self._rendered.get(canvas_id)
            if entry is None:
                continue
            rendered, embedding = entry
            selections[canvas_id] = scene.dims.to_selection(rendered, embedding)
        return selections

    def reslice_scene(self, scene_id: UUID) -> None:
        """Trigger a data load for all visuals in one scene.

        To be called back once the loaded data is on the GPU, use
        `on_scene_ready`, which starts the same reslice.

        Parameters
        ----------
        scene_id : UUID
            ID of the scene to reslice.
        """
        dims_state = self._dims_state_for_scene(scene_id)
        visual_configs = self._build_visual_configs_for_scene(scene_id)
        selections = self._selections_for_scene(scene_id)
        self._render_manager.reslice_scene(
            scene_id, dims_state, visual_configs, selections=selections
        )

    def _notify_when_resliced(
        self,
        scene_id: UUID,
        callback: Callable[[], None],
        owner_id: UUID,
        trigger: Callable[[], None],
    ) -> SubscriptionHandle:
        """Arm a one-shot quiescence tracker, then run *trigger* to reslice.

        The tracker holds the set of visuals a ``ResliceStartedEvent`` of
        *scene_id* has named and that have not completed since; *callback*
        fires once the set is empty.  A visual leaves the set on its first
        ``ResliceCompletedEvent``: the coordinator answers every start
        announced for a visual at once, when its latest pass is resident, so
        one completion means all of them.  A visual also leaves the set when
        it is removed from the scene (``VisualRemovedEvent``), since a
        removed visual never completes.

        Because planning and the synchronous ``ResliceStartedEvent``
        emissions all run inside *trigger* on a synchronous bus, the set is
        fully known the instant *trigger* returns -- so the "armed" flag
        suppresses any premature fire from synchronous empty-batch
        completions until it is.

        The tracker is three subscriptions; removing any of them (through the
        returned handle, by owner, or by `remove_scene`, which cancels the
        scene's trackers before it removes the visuals) removes the others
        and disarms the callback.  The returned handle is the
        ``ResliceStartedEvent`` one: it is active until the callback fires or
        is cancelled.
        """
        pending: set[UUID] = set()
        state = {"armed": True, "fired": False}
        handles: list[SubscriptionHandle] = []

        def _cancel() -> None:
            state["fired"] = True
            for handle in handles:
                self._outgoing_events.unsubscribe(handle)
            trackers = self._readiness_trackers.get(scene_id)
            if trackers is not None:
                trackers.discard(handles[0])
                if not trackers:
                    del self._readiness_trackers[scene_id]

        def _finish() -> None:
            if state["fired"]:
                return
            _cancel()
            callback()

        def _maybe_fire() -> None:
            if not state["armed"] and not state["fired"] and not pending:
                _finish()

        def _on_started(event: ResliceStartedEvent) -> None:
            pending.update(event.visual_ids)

        def _on_completed(event: ResliceCompletedEvent) -> None:
            if event.scene_id != scene_id:
                return
            pending.discard(event.visual_id)
            _maybe_fire()

        def _on_visual_removed(event: VisualRemovedEvent) -> None:
            pending.discard(event.visual_id)
            _maybe_fire()

        handles.append(
            self._outgoing_events.subscribe(
                ResliceStartedEvent,
                _on_started,
                entity_id=scene_id,
                owner_id=owner_id,
                on_remove=_cancel,
            )
        )
        # ResliceCompletedEvent routes by visual_id, so subscribe as a
        # catch-all and filter on scene_id inside the handler.
        handles.append(
            self._outgoing_events.subscribe(
                ResliceCompletedEvent,
                _on_completed,
                owner_id=owner_id,
                on_remove=_cancel,
            )
        )
        handles.append(
            self._outgoing_events.subscribe(
                VisualRemovedEvent,
                _on_visual_removed,
                entity_id=scene_id,
                owner_id=owner_id,
                on_remove=_cancel,
            )
        )
        self._readiness_trackers.setdefault(scene_id, set()).add(handles[0])

        trigger()

        # All ResliceStartedEvents for this generation have now been emitted
        # synchronously, so the pending set is complete.  Close the arming
        # window and fire immediately if there was nothing to load.
        state["armed"] = False
        _maybe_fire()
        return handles[0]

    def reslice_visual(self, visual_id: UUID) -> None:
        """Trigger a data load for one visual.

        Not needed after changing a store: stores announce their own changes
        (reassigning a data field, or ``store.notify_changed``) and the
        controller reslices every visual reading them.

        Parameters
        ----------
        visual_id : UUID
            The visual to reload, on every canvas showing its scene.
        """
        scene_id = self._visual_to_scene[visual_id]
        dims_state = self._dims_state_for_scene(scene_id)
        cfg = self._render_config_for(scene_id, self.get_visual_model(visual_id))
        self._render_manager.reslice_visual(
            visual_id, dims_state, cfg, selections=self._selections_for_scene(scene_id)
        )

    @contextmanager
    def suppress_reslice(self) -> Generator[None, None, None]:
        """Context manager that blocks reslice_scene inside transform handlers.

        Use this when updating a visual's transform without needing to reload
        its underlying data — for example, repositioning a static-geometry mesh
        by translation only.

        Not reentrant: the block sets one flag and clears it on exit, so
        when blocks nest (or overlap across async tasks), leaving the inner
        one turns reslicing back on for the rest of the outer one.
        """
        self._suppress_reslice = True
        try:
            yield
        finally:
            self._suppress_reslice = False

    def data_to_world(
        self,
        scene_id: UUID,
        data_store: Any,
        scale: Sequence[float] | None = None,
        translation: Sequence[float] | None = None,
    ) -> AffineTransform:
        """Build a ``data -> world`` transform from a per-axis scale and offset.

        A transform names the two coordinate systems it maps between, and only
        the viewer knows both: the store's level-0 system and the scene's
        world.  This is the short way to say "this dataset is 4 um in z and
        sits 10 um along it" without assembling an axis map by hand.

        Parameters
        ----------
        scene_id : UUID
            The scene whose world the transform maps into.
        data_store : Any
            The store whose voxel space it maps from.  Given its coordinate
            systems if it does not have them.
        scale : Sequence[float] or None
            Per-data-axis scale.  ``None`` is all ones.
        translation : Sequence[float] or None
            Per-data-axis offset, in world units.  ``None`` is all zeros.

        Returns
        -------
        AffineTransform
            Ready to hand to any ``add_*`` or to
            `set_visual_transform`.

        Raises
        ------
        ValueError
            If the store and the world disagree about how many axes they
            have: the correspondence here is positional, so there is nothing
            to infer.  Use ``AffineTransform.from_axis_map`` to state it.
        """
        self._ensure_data_coordinate_systems(scene_id, data_store)
        data = data_store.data_coordinate_system
        world = self._model.scenes[scene_id].dims.world_coordinate_system
        factors = tuple(scale) if scale is not None else (1.0,) * data.ndim
        return scale_and_translation_transform(data, world, factors, translation)

    def set_visual_transform(
        self,
        visual_id: UUID,
        transform: AffineTransform,
        *,
        reslice: bool = True,
    ) -> None:
        """Update the data-to-world transform of a visual.

        Assigns *transform* to the live visual model, which fires its psygnal
        field event and propagates the change to the render layer via the
        event bus.

        Parameters
        ----------
        visual_id : UUID
            ID of the visual to update.
        transform : AffineTransform
            New data-to-world transform.
        reslice : bool
            If True (default), a full reslice is triggered after the transform
            is applied — required for image visuals where the transform changes
            which data falls in the current slab.  Pass False for
            static-geometry visuals (mesh, points, lines) where the transform
            only repositions the node and the underlying data is unchanged.
        """
        visual_model = self.get_visual_model(visual_id)
        if reslice:
            visual_model.transform = transform
        else:
            with self.suppress_reslice():
                visual_model.transform = transform

    def _on_dims_changed_bus(self, event: DimsChangedEvent) -> None:
        """Bus handler -- reslice the scene when what it shows changed.

        The plan modes come from the scene's dims tracker (see
        `_render_config_for`): during a scrub, visuals with
        ``plans_coarse_while_moving`` plan backstop-only and the scrub's end
        plans them in full; otherwise everything plans in full at once.

        A tick made through `update_slice_indices` has already been
        given to the tracker.  A displayed-axes change cancels a scrub.  Any
        other region change (a thickness, a direct model write) is a tick
        with no ``interactive`` flag: a jump, unless a scope is open.
        """
        if not event.region_changed:
            return
        scene_id = event.scene_id
        tracked = scene_id in self._dims_ticks
        if event.displayed_axes_changed:
            self._dims_driver.cancel(scene_id, event.source_id)
            # The reslice below plans every visual, so no drag end needs to.
            scene = self._model.scenes.get(scene_id)
            for visual in scene.visuals if scene is not None else ():
                self._replan_on_plane_end.discard(visual.id)
                self._plane_interaction_driver.cancel(visual.id, event.source_id)
                self._refresh_plane_mode(visual.id, reslice=False)
        elif not tracked:
            self._dims_driver.tick(scene_id, event.source_id, interactive=False)
        self.reslice_scene(scene_id)
        # A read that lands within the hold is drawn with no blank frame.
        self._render_manager.hold_draws(scene_id)
        if not tracked:
            self._dims_driver.settle_without_loop(scene_id)

    def _on_dims_transition(self, scene_id: UUID, transition: Transition) -> None:
        """Announce a scrub's start or end, and plan in full at its end.

        An end by release or stillness plans the visuals that planned coarse
        during the scrub.  An end by a jump or a cancel plans nothing here:
        the jump's or the displayed-axes change's own full reslice follows.
        """
        axes = frozenset(self._dims_scrub_axes.get(scene_id, ()))
        pending: set[UUID] = set()
        # Before the reslice this transition causes: what a frame draws of a
        # visual with levels of detail depends on it.
        self._render_manager.set_dims_scrubbing(scene_id, transition.phase == "start")
        if transition.phase == "end":
            self._dims_scrub_axes.pop(scene_id, None)
            pending = self._replan_on_dims_end.pop(scene_id, set())
            # The finest level returns in the next frame, with no input.
            for canvas_id in self._scene_to_canvases.get(scene_id, ()):
                self._render_manager.request_frame(canvas_id)
        self._outgoing_events.emit(
            DimsInteractionEvent(
                source_id=transition.source_id,
                scene_id=scene_id,
                phase=transition.phase,
                reason=transition.reason,
                axes=axes,
            )
        )
        rerouted: set[UUID] = set()
        if transition.phase == "end":
            # The scrub no longer holds the routes.
            scene = self._model.scenes.get(scene_id)
            for visual in scene.visuals if scene is not None else ():
                if self._release_sticky_route(visual.id):
                    rerouted.add(visual.id)
        if transition.phase != "end" or transition.reason in ("jump", "cancel"):
            return
        scene = self._model.scenes.get(scene_id)
        if scene is None:
            return
        live = {visual.id: visual for visual in scene.visuals}
        target = (pending | rerouted) & set(live)
        if self._scene_camera_moving(scene_id):
            # Planned now, the camera-sensitive ones would issue target reads
            # from a camera that is still moving, for a view its end
            # replaces.  They keep their backstop until that end plans them.
            handed = {vid for vid in target if self._camera_sensitive(live[vid])}
            if handed:
                self._replan_on_camera_end.setdefault(scene_id, set()).update(handed)
                target -= handed
        # A visual whose planes are still dragged keeps its backstop: the
        # target is planned when every motion has stopped.
        target -= self._leave_to_plane_drags(live[vid] for vid in target)
        if not target:
            return
        _SCHEDULER_LOGGER.info(
            "dims_scrub_end  scene=%s reason=%s visuals=%d: planning the target",
            scene_id,
            transition.reason,
            len(target),
        )
        self._render_manager.reslice_scene(
            scene_id=scene_id,
            dims_state=self._dims_state_for_scene(scene_id),
            visual_configs=self._build_visual_configs_for_scene(scene_id),
            target_visual_ids=frozenset(target),
            selections=self._selections_for_scene(scene_id),
        )

    def _forget_dims_interaction(self, scene_id: UUID) -> None:
        """Drop *scene_id*'s scrub state; no event, and its timer is cancelled."""
        self._dims_driver.drop(scene_id)
        self._render_manager.set_dims_scrubbing(scene_id, False)
        self._replan_on_dims_end.pop(scene_id, None)
        self._dims_scrub_axes.pop(scene_id, None)

    # ------------------------------------------------------------------
    # Dims interaction (scrubbing)
    # ------------------------------------------------------------------

    def begin_dims_interaction(self, scene_id: UUID, *, source_id: UUID) -> None:
        """Open a dims interaction scope on a scene.

        While any scope is open, every slice-position change on the scene is
        a scrub tick, whatever its ``interactive`` flag: visuals that opted
        in plan coarse, and plan in full when the scrub ends.  Opening a
        scope starts nothing by itself; the first tick does.  Holding still
        for ``SchedulerConfig.dims_settle_s`` still ends a scrub, and the
        next tick starts a new one.

        A slider calls this when it is pressed.  Scripts normally use
        `dims_interaction`.

        Parameters
        ----------
        scene_id : UUID
            The scene whose dims are about to be scrubbed.
        source_id : UUID
            Who holds the scope.  One scope is counted per source.

        Raises
        ------
        KeyError
            If *scene_id* is not registered.
        """
        if scene_id not in self._model.scenes:
            raise KeyError(f"No scene with id {scene_id}")
        self._dims_driver.begin_scope(scene_id, source_id)

    def end_dims_interaction(self, scene_id: UUID, *, source_id: UUID) -> None:
        """Close a dims interaction scope opened by *source_id*.

        Closing the last open scope ends a scrub at once (``"release"``):
        the visuals that planned coarse plan in full without waiting for the
        stillness time.  Closing a scope that is not open does nothing.

        Parameters
        ----------
        scene_id : UUID
            The scene the scope was opened on.
        source_id : UUID
            The source that opened it.
        """
        self._dims_driver.end_scope(scene_id, source_id)

    @contextmanager
    def dims_interaction(self, scene_id: UUID) -> Generator[None, None, None]:
        """Scrub a scene's dims for the length of a ``with`` block.

        Every `update_slice_indices` inside the block is a scrub tick,
        so a player or a scripted sweep loads coarse while it runs and in
        full when the block exits:

            with controller.dims_interaction(scene_id):
                for t in frames:
                    controller.update_slice_indices(scene_id, {0: t})

        Parameters
        ----------
        scene_id : UUID
            The scene to scrub.
        """
        source_id = uuid4()
        self.begin_dims_interaction(scene_id, source_id=source_id)
        try:
            yield
        finally:
            self.end_dims_interaction(scene_id, source_id=source_id)

    def dims_interaction_state(self, scene_id: UUID) -> Literal["idle", "active"]:
        """Whether *scene_id*'s dims are being scrubbed.

        Parameters
        ----------
        scene_id : UUID
            The scene to query.

        Returns
        -------
        {"idle", "active"}
        """
        return self._dims_driver.state(scene_id).value

    # ------------------------------------------------------------------
    # Model mutation with source-ID threading
    # ------------------------------------------------------------------

    def update_slice_indices(
        self,
        scene_id: UUID,
        slice_indices: Mapping[int, float],
        *,
        source_id: UUID | None = None,
        interactive: bool = False,
    ) -> None:
        """Move the slice position of one or more world axes on a scene.

        **Merges** into the scene's positions: axes absent from
        *slice_indices* keep theirs.  Every world axis has a position whether
        or not it is displayed, so this never adds or removes one.

        Tags the emitted bus event with *source_id*.
        GUI widgets should pass their ``widget_id`` so their own
        ``DimsChangedEvent`` subscription can ignore the echo.

        By default the move is a **jump**: every visual plans in full at
        once, and a scrub in progress on the scene ends.  With
        ``interactive=True``, or inside an open scope
        (`dims_interaction`), it is a tick of a **scrub**: visuals
        that opted in (``coarsest_while_moving_3d`` or ``_2d``) plan coarse, and plan in
        full when the scrub ends, on release or after
        ``SchedulerConfig.dims_settle_s`` of stillness.  A call that moves no
        sliced axis is neither.

        Parameters
        ----------
        scene_id :
            Target scene.
        slice_indices :
            Mapping of world axis index -> world slice position.
        source_id :
            UUID to stamp on the emitted ``DimsChangedEvent``.  Defaults
            to the controller's own ID.
        interactive :
            Whether the move is a tick of a scrub.  Sliders pass ``True``.

        Raises
        ------
        ValueError
            If a key is not an axis of the scene's world.  Nothing is changed.
        """
        dims = self._model.scenes[scene_id].dims
        unknown = sorted(set(slice_indices) - set(range(dims.ndim)))
        if unknown:
            raise ValueError(
                f"slice_indices names axes {unknown} outside the scene's "
                f"world {dims.axis_labels} (ndim={dims.ndim})."
            )
        merged = dict(dims.selection.slice_indices)
        merged.update(
            {int(axis): float(value) for axis, value in slice_indices.items()}
        )
        current = dims.selection.slice_indices
        if merged == current:
            return
        resolved_source_id = source_id if source_id is not None else self._id
        _SOURCE_ID_LOGGER.debug(
            "set  scene=%s  source=%s",
            scene_id,
            resolved_source_id,
        )
        # Only a sliced axis changes what the scene shows, so only that is a
        # tick.  The tracker hears of it before the positions change: a
        # scrub's start event then reaches its listeners (the ortho mirror)
        # ahead of the tick's own consequences.
        displayed = set(dims.selection.displayed_axes)
        ticked = {
            axis
            for axis, value in merged.items()
            if axis not in displayed and current.get(axis) != value
        }
        if ticked:
            if interactive or self._dims_driver.scope_open(scene_id):
                self._dims_scrub_axes.setdefault(scene_id, set()).update(ticked)
            self._dims_driver.tick(
                scene_id, resolved_source_id, interactive=interactive
            )
            self._dims_ticks[scene_id] = self._dims_driver.is_active(scene_id)
        token = _source_id_override.set(source_id)
        try:
            dims.selection.slice_indices = merged
        finally:
            _source_id_override.reset(token)
            self._dims_ticks.pop(scene_id, None)
            _SOURCE_ID_LOGGER.debug("reset  scene=%s", scene_id)
        if ticked:
            # No event loop means no timer: the scrub ends here.
            self._dims_driver.settle_without_loop(scene_id)

    def update_thickness(
        self,
        scene_id: UUID,
        thickness: Mapping[int, float],
        *,
        source_id: UUID | None = None,
        interactive: bool = False,
    ) -> None:
        """Replace a scene's per-axis half-thicknesses.

        A change on a sliced axis is a tick of the scene's dims tracker, as a
        slice move is: inside `dims_interaction`, or with
        *interactive*, it is a tick of a drag -- visuals that plan coarse
        while moving load their backstop only, and plan in full when the drag
        ends (``dims_settle_s`` after the last tick, without a scope).
        Otherwise it is a jump.  A thickness box's stepped changes are sent
        this way; a typed value is a jump.

        Parameters
        ----------
        scene_id :
            Target scene.
        thickness :
            World axis index -> half-thickness in world units.  An axis
            absent from the mapping slices a plane.
        source_id :
            UUID to stamp on the emitted ``DimsChangedEvent``.
        interactive :
            Whether the change is a tick of a drag.  Default ``False``.

        Raises
        ------
        ValueError
            If a key is not an axis of the scene's world.
        """
        dims = self._model.scenes[scene_id].dims
        unknown = sorted(set(thickness) - set(range(dims.ndim)))
        if unknown:
            raise ValueError(
                f"thickness names axes {unknown} outside the scene's "
                f"world {dims.axis_labels} (ndim={dims.ndim})."
            )
        new = {int(axis): float(value) for axis, value in thickness.items()}
        old = dims.selection.thickness
        if new == old:
            return
        resolved_source_id = source_id if source_id is not None else self._id
        displayed = set(dims.selection.displayed_axes)
        ticked = {
            axis
            for axis in set(new) | set(old)
            if axis not in displayed and new.get(axis, 0.0) != old.get(axis, 0.0)
        }
        if ticked:
            if interactive or self._dims_driver.scope_open(scene_id):
                self._dims_scrub_axes.setdefault(scene_id, set()).update(ticked)
            self._dims_driver.tick(
                scene_id, resolved_source_id, interactive=interactive
            )
            self._dims_ticks[scene_id] = self._dims_driver.is_active(scene_id)
        token = _source_id_override.set(source_id)
        try:
            dims.selection.thickness = new
        finally:
            _source_id_override.reset(token)
            self._dims_ticks.pop(scene_id, None)
        if ticked:
            # No event loop means no timer: the drag ends here.
            self._dims_driver.settle_without_loop(scene_id)

    def set_slider_override(
        self,
        scene_id: UUID,
        axis: int,
        value: bool | None,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Force a world axis's slider shown or hidden, or return it to automatic.

        Parameters
        ----------
        scene_id :
            Target scene.
        axis :
            World axis index.
        value :
            ``True`` force-shows the slider, ``False`` force-hides it, and
            ``None`` removes the override so the visuals decide.
        source_id :
            UUID to stamp on the ``SliderAxesChangedEvent`` this may emit.

        Raises
        ------
        ValueError
            If *axis* is not an axis of the scene's world.
        """
        dims = self._model.scenes[scene_id].dims
        if not 0 <= int(axis) < dims.ndim:
            raise ValueError(
                f"axis {axis} is outside the scene's world {dims.axis_labels}."
            )
        overrides = dict(dims.slider_overrides)
        if value is None:
            overrides.pop(int(axis), None)
        else:
            overrides[int(axis)] = bool(value)
        if overrides == dims.slider_overrides:
            return
        token = _source_id_override.set(source_id)
        try:
            dims.slider_overrides = overrides
        finally:
            _source_id_override.reset(token)

    def update_appearance_field(
        self,
        visual_id: UUID,
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one field on a visual's appearance model.

        Tags the emitted bus event with *source_id*.
        GUI widgets should pass their ``widget_id`` so their own
        ``AppearanceChangedEvent`` subscription can ignore the echo.

        Parameters
        ----------
        visual_id :
            Target visual.
        field :
            Attribute name on the appearance model, e.g. ``"clim"``.
        value :
            New value for the field.
        source_id :
            UUID to stamp on the emitted ``AppearanceChangedEvent``.  Defaults
            to the controller's own ID.
        """
        visual = self.get_visual_model(visual_id)
        resolved_source_id = source_id if source_id is not None else self._id
        _SOURCE_ID_LOGGER.debug(
            "set  field=%s  visual=%s  source=%s",
            field,
            visual_id,
            resolved_source_id,
        )
        token = _source_id_override.set(source_id)
        try:
            setattr(visual.appearance, field, value)
        finally:
            _source_id_override.reset(token)
            _SOURCE_ID_LOGGER.debug("reset  field=%s  visual=%s", field, visual_id)

    def update_background_field(
        self,
        scene_id: UUID,
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one field on a scene's background appearance model.

        Tags the emitted bus event with *source_id*.  GUI widgets should pass
        their ``widget_id`` so their own ``BackgroundChangedEvent``
        subscription can ignore the echo.

        Parameters
        ----------
        scene_id :
            Target scene.
        field :
            Attribute name on the background model, e.g. ``"top_color"``.
        value :
            New value for the field.
        source_id :
            UUID to stamp on the emitted ``BackgroundChangedEvent``.  Defaults
            to the controller's own ID.
        """
        background = self._model.scenes[scene_id].background
        resolved_source_id = source_id if source_id is not None else self._id
        _SOURCE_ID_LOGGER.debug(
            "set  background_field=%s  scene=%s  source=%s",
            field,
            scene_id,
            resolved_source_id,
        )
        token = _background_source_id_override.set(source_id)
        try:
            setattr(background, field, value)
        finally:
            _background_source_id_override.reset(token)
            _SOURCE_ID_LOGGER.debug(
                "reset  background_field=%s  scene=%s", field, scene_id
            )

    def set_background(
        self,
        scene_id: UUID,
        background: BackgroundAppearance,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Replace a scene's background appearance model wholesale.

        Emits a single ``BackgroundChangedEvent`` with ``field_name=None``.
        Assigning ``scene.background`` directly does the same thing; this
        method exists to stamp a *source_id* on the resulting event.

        Parameters
        ----------
        scene_id :
            Target scene.
        background :
            The background appearance to apply.
        source_id :
            UUID to stamp on the emitted ``BackgroundChangedEvent``.
        """
        token = _background_source_id_override.set(source_id)
        try:
            self._model.scenes[scene_id].background = background
        finally:
            _background_source_id_override.reset(token)

    def update_appearance_group_field(
        self,
        visual_ids: list[UUID],
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one appearance field across a group of visuals in lock-step.

        Fan-out over `update_appearance_field` so every visual in the
        group -- the per-panel visuals of an ``OrthoViewer``, say -- receives
        the same change.  This is the programmatic write-side companion to the
        widget subscribe-to-all read side, matching
        `update_channel_group_field`.

        Parameters
        ----------
        visual_ids :
            Target visuals, kept equal.
        field :
            Attribute name on each appearance model, e.g. ``"clim"``.
        value :
            New value for the field.
        source_id :
            UUID to stamp on each emitted event.  Defaults to the
            controller's own ID.
        """
        for visual_id in visual_ids:
            self.update_appearance_field(visual_id, field, value, source_id=source_id)

    def update_aabb_group_field(
        self,
        visual_ids: list[UUID],
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one AABB field across a group of visuals in lock-step.

        The AABB is **not** an appearance field: it lives on ``visual.aabb``
        and travels on ``AABBChangedEvent``, so it needs its own group helper
        rather than riding on `update_appearance_group_field`.

        Parameters
        ----------
        visual_ids :
            Target visuals, kept equal.
        field :
            Attribute name on each AABB model, e.g. ``"enabled"``.
        value :
            New value for the field.
        source_id :
            UUID to stamp on each emitted ``AABBChangedEvent``.  Defaults to
            the controller's own ID.
        """
        for visual_id in visual_ids:
            self.update_aabb_field(visual_id, field, value, source_id=source_id)

    def update_channel_appearance_field(
        self,
        visual_id: UUID,
        channel_index: int,
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one field on one channel of an image visual.

        Tags the emitted bus event with *source_id*.  GUI widgets should pass
        their ``widget_id`` so their own ``ChannelAppearanceChangedEvent``
        subscription can ignore the echo.

        This mutates a single visual only.  When a channel is shared in
        lock-step across several panels (e.g. an ``OrthoViewer``), calling this
        on one panel's visual leaves the sibling panels unequal until they are
        written too; use ``update_channel_group_field`` to keep the group in
        lock-step.

        A ``pydantic.ValidationError`` from a malformed *value* is allowed to
        propagate (matching ``update_appearance_field``).

        ``render_mode`` is the exception to "one channel": every channel of
        an image has the same render mode, so setting it here sets it on all
        of them, as `set_image_render_mode` does.  *source_id* is
        stamped on this channel's event only; the other channels' events
        carry the controller's id, so the caller's echo filter lets them
        through.

        Parameters
        ----------
        visual_id :
            Target visual.
        channel_index :
            Index into ``visual.channels`` selecting the channel appearance.
        field :
            Attribute name on the channel appearance model, e.g. ``"clim"``.
        value :
            New value for the field.
        source_id :
            UUID to stamp on the emitted ``ChannelAppearanceChangedEvent``.
            Defaults to the controller's own ID.
        """
        visual = self.get_visual_model(visual_id)
        resolved_source_id = source_id if source_id is not None else self._id
        if field == "render_mode":
            visual.channels[channel_index]  # KeyError for an unknown channel
            self._set_channels_render_mode(visual, value, {channel_index: source_id})
            return
        _SOURCE_ID_LOGGER.debug(
            "set  channel=%d  field=%s  visual=%s  source=%s",
            channel_index,
            field,
            visual_id,
            resolved_source_id,
        )
        token = _source_id_override.set(source_id)
        try:
            setattr(visual.channels[channel_index], field, value)
        finally:
            _source_id_override.reset(token)
            _SOURCE_ID_LOGGER.debug(
                "reset  channel=%d  field=%s  visual=%s",
                channel_index,
                field,
                visual_id,
            )

    def update_channel_group_field(
        self,
        visual_ids: list[UUID],
        channel_index: int,
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one channel field across a group of visuals in lock-step.

        Fan-out over ``update_channel_appearance_field`` so every visual in the
        group (e.g. the per-panel visuals of an ``OrthoViewer``) receives the
        same channel change.  This is the programmatic write-side companion to
        the widget subscribe-to-all read side.

        Parameters
        ----------
        visual_ids :
            Target visuals sharing the channel set.
        channel_index :
            Index into each visual's ``channels`` mapping.
        field :
            Attribute name on the channel appearance model.
        value :
            New value for the field.
        source_id :
            UUID to stamp on each emitted ``ChannelAppearanceChangedEvent``.
            Defaults to the controller's own ID.
        """
        for visual_id in visual_ids:
            self.update_channel_appearance_field(
                visual_id, channel_index, field, value, source_id=source_id
            )

    def set_gaussian_splat_highlight(
        self,
        visual_id: UUID,
        highlight: GaussianSplatHighlight | None,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Replace a Gaussian splat visual's highlight.

        Parameters
        ----------
        visual_id :
            Target Gaussian splat visual.
        highlight :
            The new highlight; ``None`` removes it.
        source_id :
            UUID to stamp on the ``GaussianSplatHighlightChangedEvent``.
        """
        visual = self._gaussian_splat_visual(visual_id)
        token = _source_id_override.set(source_id)
        try:
            visual.highlight = highlight
        finally:
            _source_id_override.reset(token)

    def fit_gaussian_splat_contrast(
        self,
        visual_ids: UUID | Sequence[UUID],
        *,
        percentile: float = 99.5,
    ) -> dict[int, tuple[float, float]]:
        """Set contrast limits from what is drawn now.

        Of each visible channel, and of a highlight, the lit pixels of the
        last frame of every canvas that shows a visual are put together.  The
        limits become 0 and the density that *percentile* of them stay below.
        A channel that lights no pixel keeps its limits.  Nothing calls this
        on its own.

        Parameters
        ----------
        visual_ids :
            A Gaussian splat visual, or several that share their channels (the
            panels of an `OrthoViewer`), which then get the same limits.
        percentile :
            Over 0, at most 100.

        Returns
        -------
        dict[int, tuple[float, float]]
            The new limits by channel.
        """
        if isinstance(visual_ids, UUID):
            visual_ids = [visual_ids]
        if not 0 < percentile <= 100:
            raise ValueError(
                f"percentile must be over 0, at most 100; got {percentile}."
            )
        lit: dict[int | None, list[np.ndarray]] = {}
        for visual_id in visual_ids:
            self._gaussian_splat_visual(visual_id)
            scene_id = self._visual_to_scene[visual_id]
            gfx_visual = self._render_manager._scenes[scene_id].get_visual(visual_id)
            for canvas_id in self.get_canvas_ids(scene_id):
                densities = self.get_canvas_view(canvas_id).splat_densities(
                    gfx_visual.node
                )
                if densities is None:
                    continue
                for slot, channel in enumerate(gfx_visual.slot_channels):
                    values = densities[..., slot]
                    lit.setdefault(channel, []).append(
                        gfx_visual.data_density(values[values > 0])
                    )
        limits = {
            channel: (0.0, float(np.percentile(np.concatenate(values), percentile)))
            for channel, values in lit.items()
            if sum(len(v) for v in values)
        }
        for visual_id in visual_ids:
            visual = self._gaussian_splat_visual(visual_id)
            for channel, value in limits.items():
                if channel is None:
                    if visual.highlight is not None and visual.highlight.color:
                        visual.highlight = visual.highlight.model_copy(
                            update={"contrast_limits": value}
                        )
                elif channel in visual.channels:
                    visual.channels[channel].contrast_limits = value
        limits.pop(None, None)
        return limits

    def _gaussian_splat_visual(self, visual_id: UUID) -> MultiscaleGaussianSplatVisual:
        visual = self._get_visual_model(visual_id)
        if not isinstance(visual, MultiscaleGaussianSplatVisual):
            raise TypeError(
                f"expected a Gaussian splat visual; got a {type(visual).__name__}."
            )
        return visual

    def _on_gaussian_splat_highlight_update(
        self, event: GaussianSplatHighlightUpdateEvent
    ) -> None:
        self.set_gaussian_splat_highlight(
            event.visual_id, event.highlight, source_id=event.source_id
        )

    def _on_gaussian_splat_contrast_fit(
        self, event: GaussianSplatContrastFitUpdateEvent
    ) -> None:
        self.fit_gaussian_splat_contrast(event.visual_ids, percentile=event.percentile)

    def update_single_appearance_field(
        self,
        visual_id: UUID,
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one field on an image visual's single-mode appearance.

        A ``pydantic.ValidationError`` from a malformed *value* propagates.

        Parameters
        ----------
        visual_id :
            Target image visual.
        field :
            Attribute name on ``visual.single``, e.g. ``"clim"``.
        value :
            New value for the field.
        source_id :
            UUID to stamp on the emitted ``SingleAppearanceChangedEvent``.
        """
        visual = self.get_visual_model(visual_id)
        token = _source_id_override.set(source_id)
        try:
            setattr(visual.single, field, value)
        finally:
            _source_id_override.reset(token)

    def update_single_group_field(
        self,
        visual_ids: list[UUID],
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one single-mode field across a group of image visuals in lock-step.

        Parameters
        ----------
        visual_ids :
            Target visuals, kept equal -- an ``OrthoViewer``'s panel siblings.
        field :
            Attribute name on each ``single`` model.
        value :
            New value for the field.
        source_id :
            UUID to stamp on each emitted event.
        """
        for visual_id in visual_ids:
            self.update_single_appearance_field(
                visual_id, field, value, source_id=source_id
            )

    def set_image_render_mode(
        self,
        visual_id: UUID,
        render_mode: str,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set the render mode of every channel of an image visual.

        Every entry of ``visual.channels`` has the same ``render_mode``, so
        the mode is set here, on all of them at once.  Assigning it to one
        channel of several is refused.  ``single.render_mode``, which single
        mode draws with, is separate and is not touched.

        One ``ChannelAppearanceChangedEvent`` is emitted per channel whose
        mode changed.  Entering or leaving ``"plane"`` mode reslices the
        visual once.

        Parameters
        ----------
        visual_id :
            Target visual: an image visual.
        render_mode :
            The new mode, e.g. ``"mip"`` or ``"plane"``.
        source_id :
            UUID to stamp on the emitted events.  Defaults to the
            controller's own ID.

        Raises
        ------
        TypeError
            If the visual is not an image visual.
        pydantic.ValidationError
            If *render_mode* is not a mode of the visual's channels.  Nothing
            is changed.
        """
        visual = self.get_visual_model(visual_id)
        if not isinstance(visual, BaseImageVisual):
            raise TypeError(f"Visual {visual_id} is not an image visual.")
        self._set_channels_render_mode(
            visual, render_mode, dict.fromkeys(visual.channels, source_id)
        )

    def _set_channels_render_mode(
        self,
        visual: BaseImageVisual,
        render_mode: str,
        source_ids: dict[int, UUID | None],
    ) -> None:
        """Set *render_mode* on every channel of *visual*, as one change.

        Parameters
        ----------
        visual : BaseImageVisual
            The image visual.
        render_mode : str
            The new mode.
        source_ids : dict[int, UUID or None]
            Per channel index, the source to stamp on its event.  A channel
            left out, or mapped to ``None``, is stamped with the
            controller's id.
        """
        visual_id = visual.id
        channels = dict(visual.channels)
        if not channels:
            return
        # Refuse an unknown mode before any channel changes.
        first = next(iter(channels.values()))
        type(first).__pydantic_validator__.validate_assignment(
            first.model_copy(), "render_mode", render_mode
        )
        self._render_mode_sync.add(visual_id)
        try:
            for index, channel in channels.items():
                token = _source_id_override.set(source_ids.get(index))
                try:
                    channel.render_mode = render_mode
                finally:
                    _source_id_override.reset(token)
        finally:
            self._render_mode_sync.discard(visual_id)
        self._channel_render_modes[visual_id] = dict.fromkeys(channels, render_mode)
        self._refresh_plane_mode(visual_id)

    def set_image_composite(
        self,
        visual_id: UUID,
        composite: bool,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Switch an image visual between single and composite mode.

        Validates, then assigns.  The reslice, ``ImageCompositeChangedEvent``
        and any ``SliderAxesChangedEvent`` come from the ``composite`` model
        bridge, so a direct ``visual.composite = ...`` gets them too -- but a
        direct assignment skips the checks below.

        Parameters
        ----------
        visual_id :
            Target image visual.
        composite :
            ``True`` for composite mode.
        source_id :
            UUID to stamp on the emitted ``ImageCompositeChangedEvent``.

        Raises
        ------
        ValueError
            If *composite* is ``True`` and the visual has no ``channel_axis``,
            or its channel axis is displayed.  The model is unchanged.
        """
        visual = self.get_visual_model(visual_id)
        if not isinstance(visual, BaseImageVisual):
            raise TypeError(f"Visual {visual_id} is not an image visual.")
        composite = bool(composite)
        if composite == visual.composite:
            return
        if composite:
            if visual.channel_axis is None:
                raise ValueError(
                    f"Visual {visual_id} has no channel_axis, so it cannot composite."
                )
            scene_id = self._visual_to_scene[visual_id]
            world_axis = visual.transform.exclusive_axis_correspondence().get(
                visual.channel_axis
            )
            displayed = self._model.scenes[scene_id].dims.selection.displayed_axes
            if world_axis in displayed:
                raise ValueError(
                    f"Cannot composite channel_axis={visual.channel_axis}: it "
                    f"maps to world axis {world_axis}, which the scene "
                    f"displays {tuple(displayed)}."
                )
        token = _source_id_override.set(source_id)
        try:
            visual.composite = composite
        finally:
            _source_id_override.reset(token)

    def set_image_composite_group(
        self,
        visual_ids: list[UUID],
        composite: bool,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Switch a group of image visuals' mode in lock-step.

        Every visual is validated before any is changed, so the group is
        never left split between the two modes.

        Parameters
        ----------
        visual_ids :
            Target visuals -- an ``OrthoViewer``'s panel siblings.
        composite :
            ``True`` for composite mode.
        source_id :
            UUID to stamp on each emitted event.

        Raises
        ------
        ValueError
            As `set_image_composite`, for any visual in the group.
        """
        if composite:
            for visual_id in visual_ids:
                visual = self.get_visual_model(visual_id)
                if visual.channel_axis is None:
                    raise ValueError(
                        f"Visual {visual_id} has no channel_axis, so it cannot "
                        "composite."
                    )
                scene_id = self._visual_to_scene[visual_id]
                world_axis = visual.transform.exclusive_axis_correspondence().get(
                    visual.channel_axis
                )
                displayed = self._model.scenes[scene_id].dims.selection.displayed_axes
                if world_axis in displayed:
                    raise ValueError(
                        f"Cannot composite visual {visual_id}: world axis "
                        f"{world_axis} is displayed {tuple(displayed)}."
                    )
        for visual_id in visual_ids:
            self.set_image_composite(visual_id, composite, source_id=source_id)

    def update_section_field(
        self,
        visual_id: UUID,
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one field of a mesh visual's 2D section config.

        ``mode``, ``outline`` and ``fill`` change what the mesh reads, so
        the mesh loads again and is not drawn until it has;
        ``outline_width`` applies at once.

        Parameters
        ----------
        visual_id :
            Target mesh visual.
        field :
            Attribute name on ``MeshSectionConfig``: ``"mode"``,
            ``"outline"``, ``"fill"`` or ``"outline_width"``.
        value :
            New value for the field.
        source_id :
            UUID to stamp on the emitted ``MeshSectionChangedEvent``, so a
            GUI widget can ignore its own echo.  Defaults to the
            controller's own ID.

        Raises
        ------
        TypeError
            If the visual is not a mesh.
        """
        visual = self.get_visual_model(visual_id)
        if not isinstance(visual, BaseMeshVisual):
            raise TypeError(
                f"Visual {visual_id} is a {type(visual).__name__}; only a mesh "
                "visual has a section config."
            )
        token = _section_source_id_override.set(source_id)
        try:
            setattr(visual.section, field, value)
        finally:
            _section_source_id_override.reset(token)

    def set_lod_config(
        self,
        visual_id: UUID,
        *,
        source_id: UUID | None = None,
        **fields: Any,
    ) -> GeometryLodConfig:
        """Change the level-of-detail settings of a multiscale mesh.

        ``dims_drag_draw`` and ``camera_motion`` choose among the levels
        already loaded: they apply in the next frame, with nothing read.
        ``dims_drag`` decides what the next dims scrub loads.  Emits
        ``LodConfigChangedEvent``.  Nothing happens when the merged config
        equals the current one.

        Parameters
        ----------
        visual_id :
            Target visual.
        source_id :
            UUID to stamp on the emitted ``LodConfigChangedEvent``.  GUI
            widgets pass their ``widget_id`` so their own subscription
            can ignore the echo.
        **fields :
            ``GeometryLodConfig`` fields to replace: ``dims_drag``,
            ``dims_drag_draw``, ``camera_motion``.

        Returns
        -------
        GeometryLodConfig
            The visual's new config.

        Raises
        ------
        TypeError
            If the visual has no levels of detail.
        ValueError
            If a field is unknown or its value invalid, or if
            ``coarse_level`` is changed: which coarse level is kept is
            fixed when the visual is added.
        """
        visual = self.get_visual_model(visual_id)
        if not isinstance(visual, MultiscaleMeshVisual):
            raise TypeError(
                f"Visual {visual_id} is a {type(visual).__name__}; only a "
                "multiscale mesh has a level-of-detail config."
            )
        unknown = set(fields) - set(GeometryLodConfig.model_fields)
        if unknown:
            raise ValueError(
                f"Unknown GeometryLodConfig field(s) {sorted(unknown)}; "
                f"expected any of {sorted(GeometryLodConfig.model_fields)}."
            )
        new = GeometryLodConfig.model_validate({**visual.lod.model_dump(), **fields})
        if new.coarse_level != visual.lod.coarse_level:
            raise ValueError(
                "coarse_level cannot be changed on a visual that is in a "
                "scene: remove the visual and add it again with the new lod."
            )
        if new == visual.lod:
            return new
        token = _lod_source_id_override.set(source_id)
        try:
            visual.lod = new
        finally:
            _lod_source_id_override.reset(token)
        return new

    def set_clipping_planes(
        self,
        visual_id: UUID,
        clipping_planes: Sequence[ClippingPlane],
        *,
        source_id: UUID | None = None,
    ) -> tuple[ClippingPlane, ...]:
        """Replace a visual's clipping planes.

        The same as assigning ``visual.clipping_planes``, with the check
        made before anything changes and a *source_id* for echo filtering.
        Emits ``ClippingPlanesChangedEvent``; nothing happens when the tuple
        equals the current one.

        Parameters
        ----------
        visual_id :
            Target visual.
        clipping_planes :
            The complete new sequence of ``ClippingPlane``, in the visual's
            level-0 data coordinates.  Empty removes them all.
        source_id :
            UUID to stamp on the emitted ``ClippingPlanesChangedEvent``.
            GUI widgets pass their ``widget_id`` so their own
            subscription can ignore the echo.

        Returns
        -------
        tuple[ClippingPlane, ...]
            The visual's new planes.

        Raises
        ------
        ValueError
            If a plane is not in the visual's data coordinate system or has
            the wrong number of components.
        """
        visual = self.get_visual_model(visual_id)
        planes = validate_clipping_planes(clipping_planes)
        self._check_clipping_planes(visual, planes)
        token = _clipping_source_id_override.set(source_id)
        try:
            visual.clipping_planes = planes
        finally:
            _clipping_source_id_override.reset(token)
        return visual.clipping_planes

    def get_clipping_plane(self, visual_id: UUID, plane_id: UUID) -> ClippingPlane:
        """Return one clipping plane of a visual, by the plane's id.

        Parameters
        ----------
        visual_id : UUID
            The visual the plane clips.
        plane_id : UUID
            The plane's ``id``.

        Returns
        -------
        ClippingPlane
            The plane model.  It is frozen: change it with
            `set_clipping_planes`.

        Raises
        ------
        KeyError
            If the visual has no plane with that id.
        """
        plane_id = UUID(str(plane_id))
        for item in self.get_visual_model(visual_id).clipping_planes:
            if item.id == plane_id:
                return item
        raise KeyError(f"Visual {visual_id} has no clipping plane {plane_id}.")

    def set_clipping_plane(
        self,
        visual_id: UUID,
        plane_id: UUID,
        plane: Plane,
        *,
        source_id: UUID | None = None,
    ) -> ClippingPlane:
        """Move one clipping plane of a visual; the others stay.

        The plane keeps its id, its place in the tuple and its ``enabled``
        flag.  Goes through `set_clipping_planes`, so it emits
        ``ClippingPlanesChangedEvent`` and does nothing for an equal plane.

        Parameters
        ----------
        visual_id :
            Target visual.
        plane_id :
            The ``id`` of the ``ClippingPlane`` to move.
        plane :
            Its new plane, in the visual's level-0 data coordinates.
        source_id :
            UUID to stamp on the emitted ``ClippingPlanesChangedEvent``.

        Returns
        -------
        ClippingPlane
            The moved plane.

        Raises
        ------
        KeyError
            If the visual has no plane with that id.
        ValueError
            If *plane* is not in the visual's data coordinate system or has
            the wrong number of components.
        """
        plane_id = UUID(str(plane_id))
        moved = self.get_clipping_plane(visual_id, plane_id).model_copy(
            update={"plane": plane}
        )
        current = self.get_visual_model(visual_id).clipping_planes
        self.set_clipping_planes(
            visual_id,
            tuple(moved if item.id == plane_id else item for item in current),
            source_id=source_id,
        )
        return moved

    # ------------------------------------------------------------------
    # Render planes
    # ------------------------------------------------------------------

    def set_render_planes(
        self,
        visual_id: UUID,
        render_planes: Sequence[RenderPlane],
        *,
        source_id: UUID | None = None,
    ) -> tuple[RenderPlane, ...]:
        """Replace an image or labels visual's render planes.

        The same as assigning ``visual.render_planes``, with the check made
        before anything changes and a *source_id* for echo filtering.  Emits
        ``RenderPlanesChangedEvent``; nothing happens when the tuple equals
        the current one.

        The planes are drawn only in a 3D view, and only while the visual's
        render mode is ``"plane"``; otherwise the tuple is stored and
        announced and nothing else happens.  Inside
        `plane_interaction` the change is a tick of a drag.

        Parameters
        ----------
        visual_id :
            Target visual: an image or labels visual.
        render_planes :
            The complete new sequence of ``RenderPlane``, in the scene's
            world space.  At most four.  Empty removes them all.
        source_id :
            UUID to stamp on the emitted ``RenderPlanesChangedEvent``.  GUI
            widgets pass their ``widget_id`` so their own subscription
            can ignore the echo.

        Returns
        -------
        tuple[RenderPlane, ...]
            The visual's new planes.

        Raises
        ------
        TypeError
            If the visual is not an image or labels visual.
        ValueError
            If there are more than four planes, two share an id, a plane is
            not on three axes of the scene's world coordinate system, or
            the visual's transform does not map a plane's axes by a scale
            and a translation per axis.
        """
        visual = self.get_visual_model(visual_id)
        if not isinstance(visual, _PLANE_VISUALS):
            raise TypeError(
                f"Visual {visual.name!r} ({type(visual).__name__}) has no render "
                "planes: only image and labels visuals do."
            )
        planes = validate_render_planes(render_planes)
        self._check_render_planes(visual, planes)
        token = _render_planes_source_id_override.set(source_id)
        try:
            visual.render_planes = planes
        finally:
            _render_planes_source_id_override.reset(token)
        return visual.render_planes

    def get_render_plane(self, visual_id: UUID, plane_id: UUID) -> RenderPlane:
        """Return one render plane of a visual, by the plane's id.

        Parameters
        ----------
        visual_id : UUID
            The visual that draws the plane.
        plane_id : UUID
            The plane's ``id``.

        Returns
        -------
        RenderPlane
            The plane model.

        Raises
        ------
        KeyError
            If the visual has no render plane with that id.
        """
        plane_id = UUID(str(plane_id))
        for plane in getattr(self.get_visual_model(visual_id), "render_planes", ()):
            if plane.id == plane_id:
                return plane
        raise KeyError(f"Visual {visual_id} has no render plane {plane_id}.")

    def visual_world_extent(self, visual_id: UUID) -> list[tuple[float, float]]:
        """The box a visual's data occupies, per world axis of its scene.

        Parameters
        ----------
        visual_id : UUID
            The visual.

        Returns
        -------
        list[tuple[float, float]]
            ``(low, high)`` per world axis, in the world system's order.
            ``(nan, nan)`` on an axis the visual has no extent on (one it
            broadcasts over) and for a store with no data yet.

        Raises
        ------
        KeyError
            If *visual_id* is not registered.
        """
        from cellier.scene._bounds import visual_world_bounds

        visual = self.get_visual_model(visual_id)
        scene_id = self._visual_to_scene[visual_id]
        world = self._model.scenes[scene_id].dims.world_coordinate_system
        store = self.get_data_store(UUID(str(visual.data_store_id)))
        extents = store.axis_extents
        transform = getattr(visual, "transform", None)
        if extents is None or transform is None:
            return [(float("nan"), float("nan"))] * world.ndim
        low, high = visual_world_bounds(transform, extents, world)
        return [(float(a), float(b)) for a, b in zip(low, high, strict=True)]

    def default_render_plane(self, visual_id: UUID) -> RenderPlane:
        """A new render plane for a visual: centred, unbounded.

        The plane a control adds: through the centre of the visual's data
        box, on the three world axes the scene displays, facing the first
        of them, unbounded on every side.

        Parameters
        ----------
        visual_id : UUID
            The visual the plane is for.  It is not given the plane.

        Returns
        -------
        RenderPlane

        Raises
        ------
        KeyError
            If *visual_id* is not registered.
        ValueError
            If the visual's scene does not display three axes.
        """
        scene_id = self._visual_to_scene[visual_id]
        dims = self._model.scenes[scene_id].dims
        world = dims.world_coordinate_system
        displayed = tuple(dims.selection.displayed_axes)
        if len(displayed) != 3:
            raise ValueError(
                "A render plane is on the three world axes a 3D view "
                f"displays; the scene displays {len(displayed)}."
            )
        extent = self.visual_world_extent(visual_id)
        centre = [
            0.5 * (extent[axis][0] + extent[axis][1])
            if np.isfinite(extent[axis]).all()
            else 0.0
            for axis in displayed
        ]
        return RenderPlane.from_point_normal(
            world,
            centre,
            (1.0, 0.0, 0.0),
            axes=tuple(world.axes[axis].id for axis in displayed),
        )

    def render_planes_blocked(self, visual_id: UUID) -> str:
        """Why a visual's render planes are not drawn now, or ``""`` if they are.

        A sentence a control can show: the visual is not in the ``"plane"``
        render mode, or its scene is shown in 2D (where a visual in plane
        mode shows its normal slice).

        Parameters
        ----------
        visual_id : UUID
            The visual.

        Returns
        -------
        str
        """
        try:
            visual = self.get_visual_model(visual_id)
            scene_id = self._visual_to_scene[visual_id]
        except KeyError as error:
            return str(error.args[0]) if error.args else "Not available."
        if not isinstance(visual, _PLANE_VISUALS):
            return "This visual has no render planes."
        if self._n_displayed_dims(scene_id) != 3:
            return "Render planes are drawn in a 3D view; this one is 2D."
        if not visual.plane_mode():
            return "Set the render mode to 'plane' to draw on render planes."
        return ""

    def _give_plane_mode_a_plane(self, visual_id: UUID, field: str, value: Any) -> None:
        """Add a centred render plane when a control chose ``"plane"`` with none.

        Called for a GUI's request only (an appearance update event): a
        control that selects the mode on a visual with no planes would
        otherwise blank it.  The model does not switch itself: assigning
        the mode from code adds nothing.
        """
        if field != "render_mode" or value != PLANE_RENDER_MODE:
            return
        if visual_id not in self._visual_to_scene:
            return
        visual = self.get_visual_model(visual_id)
        if not isinstance(visual, _PLANE_VISUALS) or visual.render_planes:
            return
        if not self._draws_planes(visual):
            return
        self.set_render_planes(visual_id, (self.default_render_plane(visual_id),))

    def set_render_plane(
        self,
        visual_id: UUID,
        plane_id: UUID,
        plane: RenderPlane,
        *,
        source_id: UUID | None = None,
    ) -> RenderPlane:
        """Replace one render plane of a visual; the others stay.

        The plane keeps its id and its place in the tuple; its pose, extents
        and ``enabled`` flag are taken from *plane*.  Goes through
        `set_render_planes`, so it emits ``RenderPlanesChangedEvent``
        and does nothing for an equal plane.

        Parameters
        ----------
        visual_id :
            Target visual.
        plane_id :
            The ``id`` of the ``RenderPlane`` to replace.
        plane :
            Its new state.  Its own ``id`` is ignored.
        source_id :
            UUID to stamp on the emitted ``RenderPlanesChangedEvent``.

        Returns
        -------
        RenderPlane
            The plane now in the tuple.

        Raises
        ------
        KeyError
            If the visual has no render plane with that id.
        ValueError
            As `set_render_planes`.
        """
        plane_id = UUID(str(plane_id))
        self.get_render_plane(visual_id, plane_id)  # KeyError if absent
        moved = plane.model_copy(update={"id": plane_id})
        current = self.get_visual_model(visual_id).render_planes
        self.set_render_planes(
            visual_id,
            tuple(moved if item.id == plane_id else item for item in current),
            source_id=source_id,
        )
        return moved

    def _on_plane_transition(self, visual_id: UUID, transition: Transition) -> None:
        """Announce the start or end of a drag of a visual's planes.

        An end by release or stillness plans a visual the drag left without
        a plan.  An end by a jump or a cancel plans nothing here: the change
        that caused it does.
        """
        self._outgoing_events.emit(
            PlaneInteractionEvent(
                source_id=transition.source_id,
                visual_id=visual_id,
                phase=transition.phase,
                reason=transition.reason,
            )
        )
        if transition.phase != "end":
            return
        needs_plan = visual_id in self._replan_on_plane_end
        self._replan_on_plane_end.discard(visual_id)
        if needs_plan and transition.reason in ("release", "settle"):
            self._plan_after_plane_drag(visual_id)

    def _plane_drag_holds_plan(self, visual: BaseVisual) -> bool:
        """Whether a drag of *visual*'s planes keeps its last plan.

        ``True`` for a multiscale image or labels visual in a 3D view with
        ``coarsest_while_moving_3d`` on.  Everything else plans on every
        tick: a 2D view's only motion is a dims scrub, and an in-memory
        visual plans nothing view-dependent.
        """
        if not isinstance(
            visual,
            (
                MultiscaleImageVisual,
                MultiscaleLabelVisual,
                MultiscaleGaussianSplatVisual,
            ),
        ):
            return False
        scene_id = self._visual_to_scene.get(visual.id)
        if scene_id is None or self._n_displayed_dims(scene_id) != 3:
            return False
        return visual.appearance.coarsest_while_moving_3d

    def _hold_plan_for_plane_drag(self, visual: BaseVisual) -> bool:
        """Whether to skip a plan of *visual* because its planes are dragged.

        When ``True`` the visual needs a plan, made when the drag ends
        (`_on_plane_transition`).  The last plan stays the desired set
        meanwhile, so the bricks already loaded are still drawn; a
        ``BACKSTOP_ONLY`` plan would drop them.
        """
        if not self._plane_interaction_driver.is_active(visual.id):
            return False
        if not self._plane_drag_holds_plan(visual):
            return False
        self._replan_on_plane_end.add(visual.id)
        return True

    def _leave_to_plane_drags(self, visuals: Iterable[BaseVisual]) -> set[UUID]:
        """Ids of *visuals* whose plan a drag holds; each is planned at its end.

        A drag of the visual's planes, or of its transform in a 3D view.
        """
        return {
            visual.id
            for visual in visuals
            if self._hold_plan_for_plane_drag(visual)
            or self._hold_plan_for_transform_drag(visual)
        }

    def _plan_after_plane_drag(self, visual_id: UUID) -> None:
        """Plan a visual's target once a drag of its planes has ended.

        Only when every motion of the visual has stopped: while its scene's
        dims are scrubbed the scrub's end plans it, and while a camera of the
        scene moves the camera's end does.
        """
        scene_id = self._visual_to_scene.get(visual_id)
        if scene_id is None:
            return
        visual = self.get_visual_model(visual_id)
        if self._dims_driver.is_active(scene_id) and visual.plans_coarse_while_moving(
            self._n_displayed_dims(scene_id)
        ):
            self._replan_on_dims_end.setdefault(scene_id, set()).add(visual_id)
            return
        if (
            self._camera_sensitive(visual)
            and self._render_manager.config.camera.reslice_enabled
            and self._scene_camera_moving(scene_id)
        ):
            return
        self.reslice_visual(visual_id)
        self._request_draw_for_visual(visual_id)

    def _end_plane_drag_by_jump(self, visual_id: UUID, source_id: UUID) -> None:
        """End a drag of a visual's planes because the visual jumped.

        A visibility or render mode change is a jump.  If the drag left the
        visual without a plan it is planned now, in full.
        """
        needs_plan = visual_id in self._replan_on_plane_end
        self._replan_on_plane_end.discard(visual_id)
        self._plane_interaction_driver.cancel(visual_id, source_id)
        if needs_plan and visual_id in self._visual_to_scene:
            self.reslice_visual(visual_id)

    def begin_plane_interaction(self, visual_id: UUID, *, source_id: UUID) -> None:
        """Open a plane interaction scope on a visual.

        While any scope is open, every change of the visual's
        ``clipping_planes``, or of its ``render_planes`` while a 3D view
        draws them, is a tick of one drag, announced by a
        ``PlaneInteractionEvent`` at its start and its end.  Opening a
        scope starts nothing by itself; the first change does.  Holding
        still for ``SchedulerConfig.dims_settle_s`` ends a drag, and the
        next change starts a new one.

        A multiscale image or labels visual in a 3D view with
        ``appearance.coarsest_while_moving_3d`` on (the default) plans
        nothing during a drag: it keeps drawing the bricks it has, and the
        backstop where the planes reveal more.  Its target is planned when
        the drag ends, once its scene's dims and cameras are still too.
        With the setting off, and for every other visual, a plane change
        inside a drag plans as it does outside one.

        A plane gizmo calls this when a handle is grabbed.
        Scripts normally use `plane_interaction`.

        Parameters
        ----------
        visual_id : UUID
            The visual whose planes are about to be dragged.
        source_id : UUID
            Who holds the scope.  One scope is counted per source.

        Raises
        ------
        KeyError
            If *visual_id* is not registered.
        """
        if visual_id not in self._visual_to_scene:
            raise KeyError(f"No visual with id {visual_id}")
        self._plane_interaction_driver.begin_scope(visual_id, source_id)

    def end_plane_interaction(self, visual_id: UUID, *, source_id: UUID) -> None:
        """Close a plane interaction scope opened by *source_id*.

        Closing the last open scope ends a drag at once (``"release"``).
        Closing a scope that is not open does nothing.

        Parameters
        ----------
        visual_id : UUID
            The visual the scope was opened on.
        source_id : UUID
            The source that opened it.
        """
        self._plane_interaction_driver.end_scope(visual_id, source_id)

    @contextmanager
    def plane_interaction(self, visual_id: UUID) -> Generator[None, None, None]:
        """Drag a visual's planes for the length of a ``with`` block.

        Every change of ``clipping_planes`` or ``render_planes`` inside the
        block belongs to one drag:

            with controller.plane_interaction(visual.id):
                for offset in offsets:
                    controller.set_clipping_plane(visual.id, plane_id, ...)

        Parameters
        ----------
        visual_id : UUID
            The visual whose planes are dragged.
        """
        source_id = uuid4()
        self.begin_plane_interaction(visual_id, source_id=source_id)
        try:
            yield
        finally:
            self.end_plane_interaction(visual_id, source_id=source_id)

    def plane_interaction_state(self, visual_id: UUID) -> Literal["idle", "active"]:
        """Whether *visual_id*'s clipping or render planes are being dragged.

        Parameters
        ----------
        visual_id : UUID
            The visual to query.

        Returns
        -------
        {"idle", "active"}
        """
        return self._plane_interaction_driver.state(visual_id).value

    # ------------------------------------------------------------------
    # Transform drags
    # ------------------------------------------------------------------

    def _transform_drag_plans_coarse(self, visual: BaseVisual) -> bool:
        """Whether a drag of *visual*'s transform plans it ``BACKSTOP_ONLY``.

        In a 2D view, while the drag is on, for a visual whose 2D moving
        setting is on (the 2D motion rule).
        """
        if not self._transform_interaction_driver.is_active(visual.id):
            return False
        scene_id = self._visual_to_scene.get(visual.id)
        if scene_id is None or self._n_displayed_dims(scene_id) != 2:
            return False
        return visual.plans_coarse_while_moving(2)

    def _hold_plan_for_transform_drag(self, visual: BaseVisual) -> bool:
        """Whether to skip a plan of *visual* because its transform is dragged.

        ``True`` for a multiscale image or labels visual in a 3D view with
        ``coarsest_while_moving_3d`` on, while the drag is on: it keeps
        drawing the bricks it has, which move with the node matrix, and
        needs a plan, made when the drag ends.
        """
        if not self._transform_interaction_driver.is_active(visual.id):
            return False
        if not self._plane_drag_holds_plan(visual):
            return False
        self._replan_on_transform_end.add(visual.id)
        return True

    def _on_transform_transition(self, visual_id: UUID, transition: Transition) -> None:
        """Announce a transform drag's start or end; at the end, settle it.

        A drag's end re-chooses the visual's route (a sticky route
        is let go) and, by release or stillness, plans the target of a
        visual the drag planned coarse or held.  An end by a jump or a
        cancel plans nothing here: the change that caused it does.
        """
        self._outgoing_events.emit(
            TransformInteractionEvent(
                source_id=transition.source_id,
                visual_id=visual_id,
                phase=transition.phase,
                reason=transition.reason,
            )
        )
        if transition.phase != "end":
            return
        needs_plan = visual_id in self._replan_on_transform_end
        self._replan_on_transform_end.discard(visual_id)
        rerouted = self._release_sticky_route(visual_id)
        if transition.reason not in ("release", "settle"):
            return
        if needs_plan or rerouted:
            self._plan_after_transform_drag(visual_id)

    def _plan_after_transform_drag(self, visual_id: UUID) -> None:
        """Plan a visual's target once a drag of its transform has ended.

        Only when every motion of the visual has stopped, as after a plane
        drag (`_plan_after_plane_drag`).
        """
        if self._plane_interaction_driver.is_active(visual_id):
            visual = self._model_visual_or_none(visual_id)
            if visual is not None and self._plane_drag_holds_plan(visual):
                self._replan_on_plane_end.add(visual_id)
                return
        self._plan_after_plane_drag(visual_id)

    def begin_transform_interaction(self, visual_id: UUID, *, source_id: UUID) -> None:
        """Open a transform interaction scope on a visual.

        While any scope is open, every change of the visual's ``transform``
        is a tick of one drag, announced by a ``TransformInteractionEvent``
        at its start and its end.  Opening a scope starts nothing by
        itself; the first change does.  Holding still for
        ``SchedulerConfig.dims_settle_s`` ends a drag, and the next change
        starts a new one.

        Inside a drag, a 2D view of a visual with
        ``appearance.coarsest_while_moving_2d`` on plans only its backstop,
        and a 3D view of a multiscale image or labels visual with
        ``appearance.coarsest_while_moving_3d`` on keeps its last plan.  The
        target is planned when the drag ends, once the scene's dims and
        cameras are still too.  A visual a drag moves onto the brick route
        of a tilted 2D view stays on it until the drag ends, and opening the
        scope prepares that route's brick atlas, so the first switch is
        about one frame.

        A rotation slider calls this when it is pressed.  Scripts normally
        use `transform_interaction`.

        Parameters
        ----------
        visual_id : UUID
            The visual whose transform is about to be dragged.
        source_id : UUID
            Who holds the scope.  One scope is counted per source.

        Raises
        ------
        KeyError
            If *visual_id* is not registered.
        """
        if visual_id not in self._visual_to_scene:
            raise KeyError(f"No visual with id {visual_id}")
        self._prepare_slice_route(visual_id)
        self._transform_interaction_driver.begin_scope(visual_id, source_id)

    def end_transform_interaction(self, visual_id: UUID, *, source_id: UUID) -> None:
        """Close a transform interaction scope opened by *source_id*.

        Closing the last open scope ends a drag at once (``"release"``).
        Closing a scope that is not open does nothing.

        Parameters
        ----------
        visual_id : UUID
            The visual the scope was opened on.
        source_id : UUID
            The source that opened it.
        """
        self._transform_interaction_driver.end_scope(visual_id, source_id)

    @contextmanager
    def transform_interaction(self, visual_id: UUID) -> Generator[None, None, None]:
        """Drag a visual's transform for the length of a ``with`` block.

        Every assignment of the visual's ``transform`` inside the block
        belongs to one drag:

            with controller.transform_interaction(visual.id):
                for angle in angles:
                    controller.set_visual_transform(visual.id, rotated(angle))

        Parameters
        ----------
        visual_id : UUID
            The visual whose transform is dragged.
        """
        source_id = uuid4()
        self.begin_transform_interaction(visual_id, source_id=source_id)
        try:
            yield
        finally:
            self.end_transform_interaction(visual_id, source_id=source_id)

    def transform_interaction_state(self, visual_id: UUID) -> Literal["idle", "active"]:
        """Whether *visual_id*'s transform is being dragged.

        Parameters
        ----------
        visual_id : UUID
            The visual to query.

        Returns
        -------
        {"idle", "active"}
        """
        return self._transform_interaction_driver.state(visual_id).value

    # ------------------------------------------------------------------
    # Clipping plane gizmo
    # ------------------------------------------------------------------

    def add_clipping_plane_gizmo(
        self,
        visual_id: UUID,
        canvas_id: UUID,
        plane_id: UUID,
        *,
        source_id: UUID | None = None,
        screen_size: float = 100.0,
    ) -> ClippingPlaneGizmoController:
        """Put a gizmo on one clipping plane of a visual, in a 3D canvas.

        Dragging the gizmo moves and tilts the plane; a plane changed from
        anywhere else moves the gizmo.  A canvas has one gizmo at a time:
        the one it had is closed.  The gizmo closes itself when its plane or
        its visual is removed, when the canvas leaves 3D, and when the plane
        gains a component on an axis the view does not show.

        The canvas's one gizmo serves both kinds of plane: a gizmo on a
        render plane (`add_render_plane_gizmo`) is closed too.

        Emits ``PlaneGizmoChangedEvent`` with ``kind="clipping"``.

        Parameters
        ----------
        visual_id : UUID
            The visual the plane belongs to.
        canvas_id : UUID
            A 3D canvas of the visual's scene.
        plane_id : UUID
            The ``id`` of the ``ClippingPlane`` to edit.  The plane may be
            disabled.
        source_id : UUID or None
            Stamped on the emitted ``PlaneGizmoChangedEvent``.
        screen_size : float
            The gizmo's size on screen, in logical pixels.

        Returns
        -------
        ClippingPlaneGizmoController
            The session.  ``close()`` ends it.

        Raises
        ------
        KeyError
            If the canvas or the visual is not registered, or the visual
            has no plane with that id.
        ValueError
            If the canvas is in 2D, the visual is not in the canvas's
            scene, or the plane has a component on an axis the view does
            not show.  The canvas keeps the gizmo it had.
        """
        return self._open_plane_gizmo(
            ClippingPlaneGizmoController,
            visual_id,
            canvas_id,
            plane_id,
            source_id,
            screen_size,
        )

    def add_render_plane_gizmo(
        self,
        visual_id: UUID,
        canvas_id: UUID,
        plane_id: UUID,
        *,
        source_id: UUID | None = None,
        screen_size: float = 100.0,
    ) -> RenderPlaneGizmoController:
        """Put a gizmo on one render plane of a visual, in a 3D canvas.

        The gizmo carries the plane's whole pose.  Dragging a translate
        handle moves the plane's ``origin``, a rotation ring turns its
        in-plane axes, and a scale handle on an in-plane axis multiplies
        that axis's extent about the origin (an axis with an unbounded side
        has no scale handle).  A plane changed from anywhere else moves the
        gizmo.  Each drag is one plane interaction on the visual.

        A canvas has one gizmo at a time, whatever the kind of plane: the
        one it had is closed.  The gizmo closes itself when its plane or
        its visual is removed, when the canvas leaves 3D, when the visual
        leaves the ``"plane"`` render mode, and when the plane's axes stop
        being the displayed ones.

        Emits ``PlaneGizmoChangedEvent`` with ``kind="render"``.

        Parameters
        ----------
        visual_id : UUID
            The visual the plane belongs to.  It must be in the
            ``"plane"`` render mode.
        canvas_id : UUID
            A 3D canvas of the visual's scene.
        plane_id : UUID
            The ``id`` of the ``RenderPlane`` to edit.  The plane may be
            disabled.
        source_id : UUID or None
            Stamped on the emitted ``PlaneGizmoChangedEvent``.
        screen_size : float
            The gizmo's size on screen, in logical pixels.

        Returns
        -------
        RenderPlaneGizmoController
            The session.  ``close()`` ends it.

        Raises
        ------
        KeyError
            If the canvas or the visual is not registered, or the visual
            has no render plane with that id.
        ValueError
            If the canvas is in 2D, the visual is not in the canvas's scene
            or not in the ``"plane"`` render mode, or the plane's axes are
            not the ones the view displays.  The canvas keeps the gizmo it
            had.
        """
        return self._open_plane_gizmo(
            RenderPlaneGizmoController,
            visual_id,
            canvas_id,
            plane_id,
            source_id,
            screen_size,
        )

    def _open_plane_gizmo(
        self,
        session_type: type[PlaneGizmoController],
        visual_id: UUID,
        canvas_id: UUID,
        plane_id: UUID,
        source_id: UUID | None,
        screen_size: float,
    ) -> Any:
        """Open a gizmo session on a canvas, replacing the one it had."""
        # Built first: a refusal leaves the canvas the gizmo it had.
        session = session_type(
            self,
            visual_id,
            canvas_id,
            plane_id,
            screen_size=screen_size,
            on_closed=self._on_plane_gizmo_closed,
        )
        previous = self._plane_gizmos.get(canvas_id)
        if previous is not None:
            # One event for a replacement: the new plane, not "none" first.
            self._plane_gizmo_replacing = True
            try:
                previous.close()
            finally:
                self._plane_gizmo_replacing = False
        self._plane_gizmos[canvas_id] = session
        self._emit_plane_gizmo(canvas_id, source_id)
        return session

    def clipping_plane_gizmo_blocked(
        self, visual_id: UUID, canvas_id: UUID, plane_id: UUID
    ) -> str:
        """Why a plane cannot have a gizmo in a canvas now, or ``""`` if it can.

        What `add_clipping_plane_gizmo` would refuse, as a sentence a
        control can show: the canvas is in 2D, or the plane has a component
        on an axis the 3D view does not show.

        Parameters
        ----------
        visual_id : UUID
            The visual the plane belongs to.
        canvas_id : UUID
            The canvas the gizmo would be drawn in.
        plane_id : UUID
            The ``id`` of the ``ClippingPlane``.

        Returns
        -------
        str
        """
        try:
            item = self.get_clipping_plane(visual_id, plane_id)
            if self._render_manager.canvas_dim(canvas_id) != "3d":
                return "A gizmo needs a 3D view; this one is 2D."
            hidden = self._render_manager.clipping_plane_hidden_axes(visual_id, item)
        except (KeyError, ValueError) as error:
            return str(error.args[0]) if error.args else "Not available."
        if not hidden:
            return ""
        store_id = UUID(str(self.get_visual_model(visual_id).data_store_id))
        names = self._model.data.stores[store_id].data_coordinate_system.axis_names()
        shown = ", ".join(str(names[axis]) for axis in hidden)
        return (
            f"The plane has a component on {shown}, which the 3D view does "
            "not show; a gizmo cannot move it."
        )

    def render_plane_gizmo_blocked(
        self, visual_id: UUID, canvas_id: UUID, plane_id: UUID
    ) -> str:
        """Why a render plane cannot have a gizmo in a canvas now, or ``""``.

        What `add_render_plane_gizmo` would refuse, as a sentence a
        control can show: the canvas is in 2D, the visual is not in the
        ``"plane"`` render mode, or the plane's axes are not the displayed
        ones.

        Parameters
        ----------
        visual_id : UUID
            The visual the plane belongs to.
        canvas_id : UUID
            The canvas the gizmo would be drawn in.
        plane_id : UUID
            The ``id`` of the ``RenderPlane``.

        Returns
        -------
        str
        """
        try:
            plane = self.get_render_plane(visual_id, plane_id)
            if self._render_manager.canvas_dim(canvas_id) != "3d":
                return "A gizmo needs a 3D view; this one is 2D."
            visual = self.get_visual_model(visual_id)
            if not visual.plane_mode():
                return "A gizmo needs the visual in the 'plane' render mode."
            scene_id = self._visual_to_scene[visual_id]
            drawable, _ = self._split_render_planes(
                scene_id, (plane.model_copy(update={"enabled": True}),)
            )
        except (KeyError, ValueError) as error:
            return str(error.args[0]) if error.args else "Not available."
        if drawable:
            return ""
        return (
            "The plane is on axes other than the ones the 3D view displays; "
            "a gizmo cannot move it."
        )

    def get_plane_gizmo(self, canvas_id: UUID) -> PlaneGizmoController | None:
        """The plane gizmo of a canvas, or ``None`` if it has none.

        Its ``kind`` is ``"clipping"`` or ``"render"``.

        Parameters
        ----------
        canvas_id : UUID
            The canvas to ask about.

        Returns
        -------
        PlaneGizmoController or None
            The canvas's gizmo, if it has one.
        """
        return self._plane_gizmos.get(canvas_id)

    def remove_plane_gizmo(
        self, canvas_id: UUID, *, source_id: UUID | None = None
    ) -> None:
        """Close a canvas's plane gizmo, of either kind; nothing if it has none.

        Emits ``PlaneGizmoChangedEvent`` stamped with *source_id*.

        Parameters
        ----------
        canvas_id : UUID
            The canvas whose gizmo to close.
        source_id : UUID or None
            UUID to stamp on the emitted event.  Defaults to the controller's
            own ID.
        """
        session = self._plane_gizmos.get(canvas_id)
        if session is None:
            return
        self._plane_gizmo_source = source_id
        try:
            session.close()
        finally:
            self._plane_gizmo_source = None

    def _on_plane_gizmo_closed(self, session: PlaneGizmoController) -> None:
        canvas_id = session.canvas_id
        if self._plane_gizmos.get(canvas_id) is not session:
            return
        del self._plane_gizmos[canvas_id]
        if not self._plane_gizmo_replacing:
            self._emit_plane_gizmo(canvas_id, self._plane_gizmo_source)

    def _emit_plane_gizmo(self, canvas_id: UUID, source_id: UUID | None) -> None:
        session = self._plane_gizmos.get(canvas_id)
        self._outgoing_events.emit(
            PlaneGizmoChangedEvent(
                source_id=source_id or self._id,
                canvas_id=canvas_id,
                visual_id=None if session is None else session.visual_id,
                kind=None if session is None else session.kind,
                plane_id=None if session is None else session.plane_id,
            )
        )

    def _close_render_plane_gizmos(self, visual_id: UUID) -> None:
        """Close the render plane gizmos on a visual that left plane mode."""
        for session in list(self._plane_gizmos.values()):
            if session.kind == "render" and session.visual_id == visual_id:
                session.close()

    def _on_plane_gizmo_update(self, event: PlaneGizmoUpdateEvent) -> None:
        if event.kind not in ("clipping", "render"):
            raise ValueError(
                f"Unknown plane gizmo kind {event.kind!r}; expected "
                '"clipping" or "render".'
            )
        if event.enabled:
            add = (
                self.add_render_plane_gizmo
                if event.kind == "render"
                else self.add_clipping_plane_gizmo
            )
            add(
                event.visual_id,
                event.canvas_id,
                event.plane_id,
                source_id=event.source_id,
            )
            return
        session = self._plane_gizmos.get(event.canvas_id)
        if (
            session is not None
            and session.kind == event.kind
            and session.visual_id == event.visual_id
            and session.plane_id == UUID(str(event.plane_id))
        ):
            self.remove_plane_gizmo(event.canvas_id, source_id=event.source_id)

    def _on_clipping_planes_update(self, event: ClippingPlanesUpdateEvent) -> None:
        self.set_clipping_planes(
            event.visual_id, event.clipping_planes, source_id=event.source_id
        )

    def _on_render_planes_update(self, event: RenderPlanesUpdateEvent) -> None:
        self.set_render_planes(
            event.visual_id, event.render_planes, source_id=event.source_id
        )

    def _on_lod_config_update(self, event: LodConfigUpdateEvent) -> None:
        self.set_lod_config(
            event.visual_id, source_id=event.source_id, **{event.field: event.value}
        )

    def update_aabb_field(
        self,
        visual_id: UUID,
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one field on a visual's AABB params model.

        Tags the emitted bus event with *source_id*.
        GUI widgets should pass their ``widget_id`` so their own
        ``AABBChangedEvent`` subscription can ignore the echo.

        Parameters
        ----------
        visual_id :
            Target visual.
        field :
            Attribute name on the AABB model, e.g. ``"enabled"``.
        value :
            New value for the field.
        source_id :
            UUID to stamp on the emitted ``AABBChangedEvent``.  Defaults
            to the controller's own ID.
        """
        visual = self.get_visual_model(visual_id)
        resolved_source_id = source_id if source_id is not None else self._id
        _SOURCE_ID_LOGGER.debug(
            "set  field=%s  visual=%s  source=%s",
            field,
            visual_id,
            resolved_source_id,
        )
        token = _aabb_source_id_override.set(source_id)
        try:
            setattr(visual.aabb, field, value)
        finally:
            _aabb_source_id_override.reset(token)
            _SOURCE_ID_LOGGER.debug("reset  field=%s  visual=%s", field, visual_id)

    def update_displayed_axes(
        self,
        scene_id: UUID,
        displayed_axes: tuple[int, ...],
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set ``displayed_axes`` on a scene's dims.

        Tags the emitted bus event with *source_id*.
        GUI widgets should pass their ``widget_id`` so their own
        ``DimsChangedEvent`` subscription can ignore the echo.

        Parameters
        ----------
        scene_id :
            Target scene.
        displayed_axes :
            Tuple of axis indices to display; length 2 for 2D, 3 for 3D.
        source_id :
            UUID to stamp on the emitted ``DimsChangedEvent``.  Defaults
            to the controller's own ID.
        """
        scene = self._model.scenes[scene_id]
        for visual in scene.visuals:
            world_axis = self._composited_world_axis(visual)
            if world_axis is not None and world_axis in displayed_axes:
                raise ValueError(
                    f"Cannot display world axis {world_axis}: image visual "
                    f"'{visual.name}' composites it.  Switch it to single mode "
                    f"first."
                )
        token = _source_id_override.set(source_id)
        try:
            scene.dims.selection.displayed_axes = displayed_axes
        finally:
            _source_id_override.reset(token)

    def set_displayed_axes(
        self,
        scene_id: UUID,
        displayed_axes: tuple[int, ...],
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set displayed axes on a scene's dims (preferred public API).

        Equivalent to `update_displayed_axes`.  When the axes change, every
        visual in the scene is rebuilt for the new axes, and when their count
        changes the scene's canvases switch between their 2D and 3D cameras.

        Parameters
        ----------
        scene_id :
            Target scene.
        displayed_axes :
            Tuple of axis indices to display; length 2 for 2D, 3 for 3D.
        source_id :
            UUID stamped on the emitted ``DimsChangedEvent``.
        """
        self.update_displayed_axes(scene_id, displayed_axes, source_id=source_id)

    # ------------------------------------------------------------------
    # IncomingEventBus handlers
    # ------------------------------------------------------------------

    def _on_appearance_update(self, event: AppearanceUpdateEvent) -> None:
        self.update_appearance_field(
            event.visual_id, event.field, event.value, source_id=event.source_id
        )
        self._give_plane_mode_a_plane(event.visual_id, event.field, event.value)

    def _on_dims_update(self, event: DimsUpdateEvent) -> None:
        # No ordering between the two: every axis keeps a position whether or
        # not it is displayed, so neither write can leave one uncovered.
        if event.slice_indices is not None:
            self.update_slice_indices(
                event.scene_id,
                event.slice_indices,
                source_id=event.source_id,
                interactive=event.interactive,
            )
        if event.displayed_axes is not None:
            self.update_displayed_axes(
                event.scene_id, event.displayed_axes, source_id=event.source_id
            )
        if event.thickness is not None:
            # Merged: a spin box names only its own axis.
            current = self._model.scenes[event.scene_id].dims.selection.thickness
            self.update_thickness(
                event.scene_id,
                {**current, **event.thickness},
                source_id=event.source_id,
                interactive=event.interactive,
            )

    def _on_dims_interaction_update(self, event: DimsInteractionUpdateEvent) -> None:
        if event.phase == "begin":
            self.begin_dims_interaction(event.scene_id, source_id=event.source_id)
        else:
            self.end_dims_interaction(event.scene_id, source_id=event.source_id)

    def _on_slider_override_update(self, event: SliderOverrideUpdateEvent) -> None:
        self.set_slider_override(
            event.scene_id, event.axis, event.value, source_id=event.source_id
        )

    def _on_section_update(self, event: MeshSectionUpdateEvent) -> None:
        self.update_section_field(
            event.visual_id, event.field, event.value, source_id=event.source_id
        )

    def _on_aabb_update(self, event: AABBUpdateEvent) -> None:
        self.update_aabb_field(
            event.visual_id, event.field, event.value, source_id=event.source_id
        )

    def _on_background_update(self, event: BackgroundUpdateEvent) -> None:
        self.update_background_field(
            event.scene_id, event.field, event.value, source_id=event.source_id
        )

    def _on_single_appearance_update(self, event: SingleAppearanceUpdateEvent) -> None:
        self.update_single_appearance_field(
            event.visual_id, event.field, event.value, source_id=event.source_id
        )
        self._give_plane_mode_a_plane(event.visual_id, event.field, event.value)

    def _on_image_composite_update(self, event: ImageCompositeUpdateEvent) -> None:
        self.set_image_composite(
            event.visual_id, event.composite, source_id=event.source_id
        )

    def _on_channel_appearance_update(
        self, event: ChannelAppearanceUpdateEvent
    ) -> None:
        self.update_channel_appearance_field(
            event.visual_id,
            event.channel_index,
            event.field,
            event.value,
            source_id=event.source_id,
        )
        self._give_plane_mode_a_plane(event.visual_id, event.field, event.value)

    # ------------------------------------------------------------------
    # Camera reslicing
    # ------------------------------------------------------------------

    @property
    def camera_reslice_enabled(self) -> bool:
        """Whether camera movement triggers automatic reslicing.

        While ``False`` the camera trackers still run and still emit
        ``CameraInteractionEvent``; only the reslices at a motion's end and
        at a programmatic jump are skipped.
        """
        return self._render_manager.config.camera.reslice_enabled

    @camera_reslice_enabled.setter
    def camera_reslice_enabled(self, value: bool) -> None:
        self._render_manager.config.camera.reslice_enabled = value
        if not value:
            self._cancel_queued_camera_reslices()

    def _cancel_queued_camera_reslices(self) -> None:
        """Cancel and forget every camera reslice queued from a draw."""
        for task in self._camera_reslice_tasks.values():
            if not task.done():
                task.cancel()
        self._camera_reslice_tasks.clear()
        self._camera_reslices_after_draw.clear()

    @property
    def render_config(self) -> RenderManagerConfig:
        """Live rendering configuration.

        Mutating a field here changes the model but not the GPU state, and
        notifies no widget.  `update_render_config_field` and the
        dedicated properties (``ambient_occlusion_power`` and friends) do all three in
        one step, and are what a GUI should drive.
        """
        return self._render_manager.config

    def set_max_fps(self, max_fps: float) -> None:
        """Draw every canvas at most *max_fps* frames a second.

        Parameters
        ----------
        max_fps : float
            Frames a second, above 0.  Stored as ``render_config.max_fps``,
            so canvases made later use it too.

        Raises
        ------
        ValueError
            If *max_fps* is not above 0.
        """
        if not max_fps > 0:
            raise ValueError(f"max_fps must be above 0; got {max_fps}.")
        self._render_manager.set_max_fps(float(max_fps))

    def set_update_mode(self, update_mode: UpdateMode) -> None:
        """Draw every canvas only when something changed, or all the time.

        Parameters
        ----------
        update_mode : {"ondemand", "continuous"}
            See ``RenderManagerConfig.update_mode``.  Stored as
            ``render_config.update_mode``, so canvases made later use it
            too.

        Raises
        ------
        ValueError
            If *update_mode* is neither of the two.
        """
        modes = get_args(UpdateMode)
        if update_mode not in modes:
            raise ValueError(
                f"update_mode must be one of {list(modes)}; got {update_mode!r}."
            )
        self._render_manager.set_update_mode(update_mode)

    def request_draw(self, scene_id: UUID | None = None) -> None:
        """Ask the canvases of one scene, or every canvas, for a new frame.

        Cellier asks by itself for every change made through it.  This is
        for a change it cannot see, such as one made to a pygfx object
        directly: with ``update_mode="ondemand"`` nothing else would draw
        it.  Returns at once; requests made before the next frame give one
        frame.  Temporal accumulation restarts, so the frame is not blended
        with the picture from before the change.

        Parameters
        ----------
        scene_id : UUID or None
            The scene whose canvases redraw.  ``None`` (the default) redraws
            every canvas.

        Raises
        ------
        KeyError
            If no scene has that id.
        """
        if scene_id is not None:
            self.get_scene(scene_id)
        self._render_manager.request_draw(scene_id)

    @property
    def render_manager(self) -> RenderManager:
        """The render manager owning the canvases and the GPU-side state."""
        return self._render_manager

    def update_render_config_field(
        self,
        section: str,
        field: str,
        value: Any,
        *,
        source_id: UUID | None = None,
    ) -> None:
        """Set one field of the render configuration and apply it.

        The single seam every render-config write goes through: it updates
        the model, pushes the change to the GPU by whichever route that
        field needs, asks every canvas for a frame, and emits a
        ``RenderConfigChangedEvent`` so subscribed widgets follow along.
        Which fields recompile a shader and which are plain uniforms is a
        property of the field, recorded once in the controller, so no caller
        has to know.

        Parameters
        ----------
        section :
            ``"outline"``, ``"ambient_occlusion"``, ``"temporal"`` or
            ``"reduce_canvas_resolution_while_moving"``.
        field :
            Dotted attribute path within the section, e.g. ``"power"`` or
            ``"selection.inward_thickness"``.
        value :
            New value for the field.
        source_id :
            UUID to stamp on the emitted ``RenderConfigChangedEvent``.  GUI
            widgets should pass their ``widget_id`` so their own
            subscription can ignore the echo.  Defaults to the controller's
            own ID.

        Raises
        ------
        ValueError
            If *section* or *field* is not a settable render-config field.
        """
        route = _resolve_render_config_route(section, field)
        config_section = getattr(self.render_config, section)

        # Write through the section model first so pydantic validates the
        # value before any of it reaches the GPU.
        target = config_section
        *parents, leaf = field.split(".")
        for name in parents:
            target = getattr(target, name)
        setattr(target, leaf, value)

        route.apply(self, getattr(target, leaf))
        self.request_draw()

        resolved_source_id = source_id if source_id is not None else self._id
        _SOURCE_ID_LOGGER.debug(
            "set  render_config=%s.%s  source=%s", section, field, resolved_source_id
        )
        self._outgoing_events.emit(
            RenderConfigChangedEvent(
                source_id=resolved_source_id,
                section=section,
                config=config_section,
                field_name=field,
                new_value=getattr(target, leaf),
            )
        )

    def _on_render_config_update(self, event: RenderConfigUpdateEvent) -> None:
        self.update_render_config_field(
            event.section, event.field, event.value, source_id=event.source_id
        )

    # -- Outlines ------------------------------------------------------

    @property
    def outline_enabled(self) -> bool:
        """Whether the screen-space outline pass is active."""
        return self._render_manager.outline_enabled

    @outline_enabled.setter
    def outline_enabled(self, value: bool) -> None:
        self.update_render_config_field("outline", "enabled", value)

    @property
    def outline_boundaries_enabled(self) -> bool:
        """Whether the boundaries layer (every outlined region) draws."""
        return self._render_manager.outline_boundaries_enabled

    @outline_boundaries_enabled.setter
    def outline_boundaries_enabled(self, value: bool) -> None:
        self.update_render_config_field("outline", "boundaries.enabled", value)

    @property
    def outline_selection_enabled(self) -> bool:
        """Whether the selection layer (regions with a palette slot) draws."""
        return self._render_manager.outline_selection_enabled

    @outline_selection_enabled.setter
    def outline_selection_enabled(self, value: bool) -> None:
        self.update_render_config_field("outline", "selection.enabled", value)

    # -- Ambient occlusion ---------------------------------------------

    @property
    def ambient_occlusion_enabled(self) -> bool:
        """Whether the screen-space ambient occlusion pass is active.

        Ambient occlusion darkens creases by sampling the depth buffer, and
        is the cheapest shape cue available for cellier's default unlit
        isosurfaces.  It runs in 3D only.
        """
        return self._render_manager.ambient_occlusion_enabled

    @ambient_occlusion_enabled.setter
    def ambient_occlusion_enabled(self, value: bool) -> None:
        self.update_render_config_field("ambient_occlusion", "enabled", value)

    @property
    def ambient_occlusion_radius(self) -> float | None:
        """Occlusion hemisphere radius in scene units, or ``None`` for auto.

        ``None`` derives the radius from the scene bounding box diagonal
        (`ambient_occlusion_auto_radius_fraction`, 2 percent by default), which is
        the only default that means anything across cellier's coordinate
        systems.  `ambient_occlusion_effective_radius` reports what that came to.
        """
        return self._render_manager.ambient_occlusion_radius

    @ambient_occlusion_radius.setter
    def ambient_occlusion_radius(self, value: float | None) -> None:
        self.update_render_config_field("ambient_occlusion", "radius", value)

    @property
    def ambient_occlusion_auto_radius_fraction(self) -> float:
        """Fraction of the scene bounding box diagonal used when radius is auto."""
        return self._render_manager.ambient_occlusion_auto_radius_fraction

    @ambient_occlusion_auto_radius_fraction.setter
    def ambient_occlusion_auto_radius_fraction(self, value: float) -> None:
        self.update_render_config_field(
            "ambient_occlusion", "auto_radius_fraction", value
        )

    @property
    def ambient_occlusion_effective_radius(self) -> float | None:
        """The occlusion radius actually in use, in scene units.

        The explicit `ambient_occlusion_radius` when one is set, otherwise the
        auto-derived value.  Read-only, and the number worth showing next to
        the radius control: a radius means nothing until it can be compared
        with the scale of the thing being rendered.  ``None`` when there is
        no canvas to ask.
        """
        return self._render_manager.ambient_occlusion_effective_radius

    @property
    def ambient_occlusion_strength(self) -> float:
        """How far the occlusion is applied, 0 (off) to 1 (full)."""
        return self._render_manager.ambient_occlusion_strength

    @ambient_occlusion_strength.setter
    def ambient_occlusion_strength(self, value: float) -> None:
        self.update_render_config_field("ambient_occlusion", "strength", value)

    @property
    def ambient_occlusion_power(self) -> float:
        """Contrast exponent applied to the occlusion before the multiply."""
        return self._render_manager.ambient_occlusion_power

    @ambient_occlusion_power.setter
    def ambient_occlusion_power(self, value: float) -> None:
        self.update_render_config_field("ambient_occlusion", "power", value)

    @property
    def ambient_occlusion_bias(self) -> float:
        """Depth-comparison bias, as a fraction of the effective radius.

        Dimensionless on purpose: an absolute bias tuned for one coordinate
        system self-occludes a flat plane in another.
        """
        return self._render_manager.ambient_occlusion_bias

    @ambient_occlusion_bias.setter
    def ambient_occlusion_bias(self, value: float) -> None:
        self.update_render_config_field("ambient_occlusion", "bias", value)

    @property
    def ambient_occlusion_n_samples(self) -> int:
        """Hemisphere samples per pixel.  Changing this recompiles the shader."""
        return self._render_manager.ambient_occlusion_n_samples

    @ambient_occlusion_n_samples.setter
    def ambient_occlusion_n_samples(self, value: int) -> None:
        self.update_render_config_field("ambient_occlusion", "n_samples", value)

    @property
    def ambient_occlusion_blur_radius(self) -> int:
        """Occlusion box-blur half-width in internal pixels.  Recompiles."""
        return self._render_manager.ambient_occlusion_blur_radius

    @ambient_occlusion_blur_radius.setter
    def ambient_occlusion_blur_radius(self, value: int) -> None:
        self.update_render_config_field("ambient_occlusion", "blur_radius", value)

    # -- Temporal accumulation -----------------------------------------

    @property
    def temporal_enabled(self) -> bool:
        """Whether the temporal accumulation pass is active.

        The pass averages successive jittered frames, which is what lets the
        volume raymarcher and the occlusion kernel use few samples per frame
        and still settle to a clean image when the camera stops.  It is off
        in 2D whatever this says.
        """
        return self._render_manager.temporal_enabled

    @temporal_enabled.setter
    def temporal_enabled(self, value: bool) -> None:
        self.update_render_config_field("temporal", "enabled", value)

    @property
    def temporal_blend_weight(self) -> float:
        """Minimum EMA blend weight for the current frame, in ``(0, 1]``.

        Lower values give a smoother settled image and take longer to get
        there after a camera move.
        """
        return self._render_manager.temporal_blend_weight

    @temporal_blend_weight.setter
    def temporal_blend_weight(self, value: float) -> None:
        self.update_render_config_field("temporal", "blend_weight", value)

    def reset_temporal_accumulation(self) -> None:
        """Discard the accumulated history on every canvas, and redraw.

        The next frame is shown raw and accumulation restarts from it.
        Cellier already does this on every camera and content change; this
        is for a caller who has changed something cellier cannot see.
        """
        self._render_manager.reset_temporal_accumulation()
        self.request_draw()

    def apply_ambient_occlusion_config(self) -> None:
        """Push ``render_config.ambient_occlusion`` onto every canvas's occlusion pass.

        Needed after mutating the config model in place.  ``n_samples`` and
        ``blur_radius`` are shader template vars, so changing them
        recompiles; the rest are uniforms and do not.
        """
        self._render_manager.apply_ambient_occlusion_config()
        self.request_draw()

    def apply_outline_config(self) -> None:
        """Push ``render_config.outline`` onto every canvas's outline pass.

        Call this after mutating thicknesses or colours in place.  Changing
        a thickness recompiles the outline shader; enables, colours and the
        palette do not.
        """
        self._render_manager.apply_outline_config()
        self.request_draw()

    @property
    def camera_settle_threshold_s(self) -> float:
        """Stillness, in seconds, after which a camera motion ends.

        ``CameraConfig.settle_threshold_s``: the camera tracker's stillness
        time.  A motion driven by the camera controller normally ends sooner,
        when the controller stops driving the camera.
        """
        return self._render_manager.config.camera.settle_threshold_s

    @camera_settle_threshold_s.setter
    def camera_settle_threshold_s(self, value: float) -> None:
        self._render_manager.config.camera.settle_threshold_s = value

    def _on_canvas_size_changed(self, event: CanvasSizeChangedEvent) -> None:
        """Write a canvas's new size to its model, and plan for it once it stays.

        The size sets the detail level, and in a 2D view how much of the world
        is in view, so what was loaded for the old size does not fit the new
        one.  The new plan waits until the size has been still for the time a
        camera motion waits, ``camera_settle_threshold_s``.
        """
        scene_id = self._canvas_to_scene.get(event.canvas_id)
        if scene_id is None:
            return
        canvas_model = self._model.scenes[scene_id].canvases.get(event.canvas_id)
        if canvas_model is None:
            return
        canvas_model.size = (event.width, event.height)
        # Also for a size equal to the model's: that one may be the size asked
        # for when the canvas was made, and not the one last planned for.
        self._resize_driver.tick(event.canvas_id, event.canvas_id, interactive=True)
        self._resize_driver.settle_without_loop(event.canvas_id)

    def _on_resize_transition(self, canvas_id: UUID, transition: Transition) -> None:
        """Plan the scene for its canvases' sizes once a resize has ended."""
        if transition.phase == "start":
            return
        scene_id = self._canvas_to_scene.get(canvas_id)
        # A camera in motion plans the scene when it stops.
        if scene_id is not None and not self._scene_camera_moving(scene_id):
            self._camera_reslice(scene_id, queue=self._drawing())

    def _on_camera_changed(self, event: CameraChangedEvent) -> None:
        """Bus handler: a canvas reported that its camera changed.

        Writes the model camera and ticks the canvas's camera tracker.  A
        change detected between frames is interactive: nothing is resliced
        until the motion ends.  A change that is not interactive and not
        inside a scope is a jump, and reslices (from the loop, because this
        runs inside a draw).
        """
        if self._announcing_camera_move:
            return  # this controller's own programmatic move: already handled
        # The user placed the camera: a fit waiting for data must not undo it.
        self._canvases_awaiting_fit.discard(event.source_id)
        self._update_camera_model(event.scene_id, event.source_id, event.camera_state)
        canvas_id = event.source_id
        interactive = event.interactive or self._camera_driver.scope_open(canvas_id)
        self._camera_driver.tick(canvas_id, canvas_id, interactive=interactive)
        if interactive:
            self._camera_driver.settle_without_loop(canvas_id)
        else:
            self._camera_reslice(event.scene_id, queue=True)

    def _on_camera_controller_event(self, event: _CameraControllerEvent) -> None:
        """Map "the camera controller is driving the camera" to a scope.

        The scope covers a drag while it is held, its damped tail after the
        button is released, and a wheel or key animation, so the motion ends
        (``"release"``) one frame after the camera stops.
        """
        if event.driving:
            self._camera_driver.begin_scope(event.canvas_id, event.canvas_id)
        else:
            self._camera_driver.end_scope(event.canvas_id, event.canvas_id)

    def _on_camera_transition(self, canvas_id: UUID, transition: Transition) -> None:
        """Announce a camera motion's start or end, and reslice at its end.

        An end by release or stillness reslices the scene's camera-sensitive
        visuals.  An end by a jump leaves that to the jump, and a cancel to
        the displayed-axes change that caused it.
        """
        moving = transition.phase == "start"
        # At once, whatever follows: the frame being drawn reads it.
        self._render_manager.set_camera_moving(canvas_id, moving)
        scene_id = self._canvas_to_scene.get(canvas_id)
        if scene_id is None:
            return
        _CAMERA_LOGGER.debug(
            "camera_motion  canvas=%s  scene=%s  phase=%s  reason=%s",
            canvas_id,
            scene_id,
            transition.phase,
            transition.reason,
        )
        self._outgoing_events.emit(
            CameraInteractionEvent(
                source_id=transition.source_id,
                scene_id=scene_id,
                canvas_id=canvas_id,
                phase=transition.phase,
                reason=transition.reason,
            )
        )
        if moving:
            return
        # A visual with no camera reslice gets no commit at the end, and so
        # no draw: without this its still picture would wait for the next
        # input.  Not ``CanvasView.request_draw``, which resets accumulation.
        self._render_manager.request_frame(canvas_id)
        if transition.reason == "cancel":
            self._replan_on_camera_end.pop(scene_id, None)
        elif transition.reason != "jump":
            self._camera_reslice(scene_id, queue=self._drawing())

    def _drawing(self) -> bool:
        """Whether any canvas is inside its draw callback right now."""
        return any(
            canvas_view._drawing
            for canvas_view in self._render_manager._canvases.values()
        )

    def _scene_camera_moving(self, scene_id: UUID) -> bool:
        """Whether the camera of any canvas of *scene_id* is in motion."""
        return any(
            self._camera_driver.is_active(canvas_id)
            for canvas_id in self._scene_to_canvases.get(scene_id, ())
        )

    def _camera_reslice(self, scene_id: UUID, *, queue: bool) -> None:
        """Reslice *scene_id* for its cameras, now or from the loop.

        Parameters
        ----------
        scene_id : UUID
            The scene whose camera moved.
        queue : bool
            ``True`` when called from inside a draw or a commit round, where
            planning must not run.  The reslice is then a task on the loop,
            one per scene.  With no loop it runs when the frame being drawn
            has rendered, or at once if no frame is being drawn.
        """
        if not queue:
            self._run_camera_reslice(scene_id)
            return
        existing = self._camera_reslice_tasks.get(scene_id)
        if existing is not None and not existing.done():
            return  # it reads the cameras when it runs
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            if self._drawing():
                if scene_id not in self._camera_reslices_after_draw:
                    self._camera_reslices_after_draw.append(scene_id)
            else:
                self._run_camera_reslice(scene_id)
            return
        self._camera_reslice_tasks[scene_id] = loop.create_task(
            self._camera_reslice_later(scene_id)
        )

    async def _camera_reslice_later(self, scene_id: UUID) -> None:
        self._camera_reslice_tasks.pop(scene_id, None)
        self._run_camera_reslice(scene_id)

    def _on_frame_rendered_run_reslices(self, _event: FrameRenderedEvent) -> None:
        """Run the camera reslices a draw queued when there is no event loop."""
        if not self._camera_reslices_after_draw:
            return
        scene_ids, self._camera_reslices_after_draw = (
            self._camera_reslices_after_draw,
            [],
        )
        for scene_id in scene_ids:
            self._run_camera_reslice(scene_id)

    def _run_camera_reslice(self, scene_id: UUID) -> None:
        """Plan the scene's camera-sensitive visuals for its current cameras.

        One request per canvas of the scene, not only the one that moved:
        chunk residency is per visual and the last pass wins, so a reslice
        of one canvas would replace what the others want.  The plan modes
        come from the scene's dims tracker, so this plans coarse during a
        scrub.

        With camera reslicing disabled only the visuals a scrub handed over
        are planned: they still need their full plan.
        """
        scene = self._model.scenes.get(scene_id)
        if scene is None:
            return
        handed = self._replan_on_camera_end.pop(scene_id, set())
        if self._render_manager.config.camera.reslice_enabled:
            target_ids = frozenset(
                visual.id for visual in scene.visuals if self._camera_sensitive(visual)
            )
        else:
            target_ids = frozenset(
                visual.id for visual in scene.visuals if visual.id in handed
            )
        # A camera end during a drag of a visual's planes leaves that
        # visual's target to the drag's end.
        target_ids -= self._leave_to_plane_drags(
            visual for visual in scene.visuals if visual.id in target_ids
        )
        if not target_ids:
            return
        _CAMERA_LOGGER.info(
            "camera_reslice  scene=%s  visuals=%d",
            scene_id,
            len(target_ids),
        )
        self._render_manager.reslice_scene(
            scene_id=scene_id,
            dims_state=self._dims_state_for_scene(scene_id),
            visual_configs=self._build_visual_configs_for_scene(scene_id),
            target_visual_ids=target_ids,
            selections=self._selections_for_scene(scene_id),
        )

    def _announce_camera_move(self, canvas_id: UUID, *, interactive: bool) -> bool:
        """Report a programmatic move of a canvas's pygfx camera.

        Takes the camera's state as the canvas's baseline, so the next draw
        does not see the move as motion; writes the model camera; and emits
        ``CameraChangedEvent`` for outside listeners.

        Returns
        -------
        bool
            ``False`` if the camera did not move, in which case nothing was
            written or emitted.
        """
        canvas_view = self._render_manager._canvases.get(canvas_id)
        scene_id = self._canvas_to_scene.get(canvas_id)
        if canvas_view is None or scene_id is None:
            return False
        if not canvas_view.accept_camera_state():
            return False
        state = canvas_view.last_camera_state
        self._update_camera_model(scene_id, canvas_id, state)
        self._announcing_camera_move = True
        try:
            self._outgoing_events.emit(
                CameraChangedEvent(
                    source_id=canvas_id,
                    scene_id=scene_id,
                    camera_state=state,
                    interactive=interactive,
                )
            )
        finally:
            self._announcing_camera_move = False
        return True

    def _after_programmatic_camera_move(
        self, canvas_id: UUID, *, interactive: bool = False, queue: bool = False
    ) -> None:
        """The one path every controller call that moves a pygfx camera takes.

        A move that leaves the camera unchanged stops at once: no tick and
        no reslice.  Otherwise the move is reported
        (`_announce_camera_move`) and given to the canvas's camera
        tracker.  Interactive (flagged, or inside a scope) it is a tick of a
        motion; if not it is a jump, which reslices now.

        Parameters
        ----------
        canvas_id : UUID
            The canvas whose camera was moved.
        interactive : bool
            Whether the caller asked for a motion tick.
        queue : bool
            ``True`` when called from inside a draw or a commit round; the
            jump's reslice is then queued (see `_camera_reslice`).
        """
        # A camera placed on purpose is not waiting for a fit any more.
        self._canvases_awaiting_fit.discard(canvas_id)
        interactive = interactive or self._camera_driver.scope_open(canvas_id)
        if not self._announce_camera_move(canvas_id, interactive=interactive):
            return
        self._camera_driver.tick(canvas_id, canvas_id, interactive=interactive)
        if interactive:
            self._camera_driver.settle_without_loop(canvas_id)
        else:
            self._camera_reslice(self._canvas_to_scene[canvas_id], queue=queue)

    def _forget_camera_interaction(self, canvas_id: UUID) -> None:
        """Drop *canvas_id*'s motion and resize state; no event, timers cancelled."""
        self._camera_driver.drop(canvas_id)
        self._resize_driver.drop(canvas_id)

    def _forget_scene_camera_reslices(self, scene_id: UUID) -> None:
        """Drop what is queued or waiting for *scene_id*'s cameras to stop."""
        self._replan_on_camera_end.pop(scene_id, None)
        task = self._camera_reslice_tasks.pop(scene_id, None)
        if task is not None and not task.done():
            task.cancel()
        if scene_id in self._camera_reslices_after_draw:
            self._camera_reslices_after_draw.remove(scene_id)

    # ------------------------------------------------------------------
    # Camera interaction (motion)
    # ------------------------------------------------------------------

    def begin_camera_interaction(self, canvas_id: UUID, *, source_id: UUID) -> None:
        """Open a camera interaction scope on a canvas.

        While any scope is open, every camera move on the canvas is a tick
        of a motion, programmatic ones included: nothing is resliced until
        the motion ends.  Opening a scope starts nothing by itself; the
        first move does.  Holding still for ``CameraConfig.settle_threshold_s``
        still ends a motion, and the next move starts a new one.

        The canvas's own camera controller holds a scope while it drives the
        camera.  Scripts normally use `camera_interaction`.

        Parameters
        ----------
        canvas_id : UUID
            The canvas whose camera is about to move.
        source_id : UUID
            Who holds the scope.  One scope is counted per source.

        Raises
        ------
        KeyError
            If *canvas_id* is not registered.
        """
        if canvas_id not in self._canvas_to_scene:
            raise KeyError(f"No canvas with id {canvas_id}")
        self._camera_driver.begin_scope(canvas_id, source_id)

    def end_camera_interaction(self, canvas_id: UUID, *, source_id: UUID) -> None:
        """Close a camera interaction scope opened by *source_id*.

        Closing the last open scope ends a motion at once (``"release"``):
        the scene's camera-sensitive visuals reslice without waiting for the
        stillness time.  Closing a scope that is not open does nothing.

        Parameters
        ----------
        canvas_id : UUID
            The canvas the scope was opened on.
        source_id : UUID
            The source that opened it.
        """
        self._camera_driver.end_scope(canvas_id, source_id)

    @contextmanager
    def camera_interaction(self, canvas_id: UUID) -> Generator[None, None, None]:
        """Move a canvas's camera as one motion for the length of a ``with`` block.

        Every programmatic move inside the block is a tick of a motion, so a
        fly-through reslices once, when the block exits, instead of at every
        pose:

            with controller.camera_interaction(canvas_id):
                for pose in path:
                    controller.set_camera_state(canvas_id, pose)

        Parameters
        ----------
        canvas_id : UUID
            The canvas whose camera moves.
        """
        source_id = uuid4()
        self.begin_camera_interaction(canvas_id, source_id=source_id)
        try:
            yield
        finally:
            self.end_camera_interaction(canvas_id, source_id=source_id)

    def camera_interaction_state(self, canvas_id: UUID) -> Literal["idle", "active"]:
        """Whether *canvas_id*'s camera is in motion.

        Parameters
        ----------
        canvas_id : UUID
            The canvas to query.

        Returns
        -------
        {"idle", "active"}
        """
        return self._camera_driver.state(canvas_id).value

    def set_camera_state(
        self, canvas_id: UUID, state: CameraState, *, interactive: bool = False
    ) -> None:
        """Move a canvas's camera to *state*.

        By default the move is a **jump**: the scene's camera-sensitive
        visuals (multiscale image and labels) reslice at once, and a motion
        in progress on the canvas ends.  With ``interactive=True``, or inside
        `camera_interaction`, it is a tick of a **motion**: nothing is
        resliced until the motion ends, on release or after
        ``CameraConfig.settle_threshold_s`` of stillness.  A state equal to
        the camera's current one does nothing.

        Parameters
        ----------
        canvas_id : UUID
            ID of a registered canvas.
        state : CameraState
            The state to apply; `get_camera_state` returns one.  Its
            ``camera_type`` must match the canvas's active camera.
        interactive : bool
            Whether the move is a tick of a motion.

        Raises
        ------
        KeyError
            If *canvas_id* is not registered.
        ValueError
            If *state* is for the other kind of camera, or its
            ``controller_state`` is for the other kind of controller.
        """
        self.get_canvas_view(canvas_id).set_camera_state(state)
        self._after_programmatic_camera_move(canvas_id, interactive=interactive)

    def _update_camera_model(
        self, scene_id: UUID, canvas_id: UUID, camera_state: CameraState
    ) -> None:
        """Write a CameraState snapshot back into the model-layer camera.

        Branches on the actual model type: ``PerspectiveCamera`` writes
        ``up_direction`` and ``fov``; both write ``width`` and ``height``
        (``extent``; on the perspective camera the size of the view at the
        orbit point).

        Parameters
        ----------
        scene_id : UUID
            Scene that owns the canvas.
        canvas_id : UUID
            The specific canvas whose camera moved (``event.source_id``).
        camera_state : CameraState
            Snapshot to write back.
        """
        scene = self._model.scenes[scene_id]
        canvas_model = scene.canvases.get(canvas_id)
        if canvas_model is None:
            return
        canvas_view = self._render_manager._canvases.get(canvas_id)
        if canvas_view is not None:
            active_dim = canvas_view._dim
        else:
            # No render-layer canvas (e.g. headless tests): infer from type.
            active_dim = "2d" if camera_state.camera_type == "orthographic" else "3d"
        camera_model = canvas_model.cameras.get(active_dim)
        if camera_model is None:
            return
        # The writes mirror the live camera; they are not assignments for
        # the camera-model handler to apply back to it.
        with camera_model._mirror_writes():
            self._write_camera_model(camera_model, camera_state)
            if isinstance(camera_model, PerspectiveCamera) and canvas_view is not None:
                camera_model.frustum = canvas_view.camera_frustum(active_dim)

    @staticmethod
    def _write_camera_model(
        camera_model: PerspectiveCamera | OrthographicCamera,
        camera_state: CameraState,
    ) -> None:
        """Copy *camera_state* into *camera_model*'s fields."""
        # Common fields present on both camera model types.
        camera_model.position = np.array(camera_state.position, dtype=np.float32)
        camera_model.rotation = np.array(camera_state.rotation, dtype=np.float32)
        # An automatic range has no planes to write; the model keeps the
        # ones it was configured with.
        if camera_state.depth_range is not None:
            camera_model.near_clipping_plane = camera_state.depth_range[0]
            camera_model.far_clipping_plane = camera_state.depth_range[1]

        # Type-specific fields.
        if isinstance(camera_model, PerspectiveCamera):
            camera_model.up_direction = np.array(camera_state.up, dtype=np.float32)
            camera_model.fov = camera_state.fov
            # The size of the view at the orbit point, which places the
            # point.  A state without one (captured before 3D extents were
            # recorded) leaves the model's.
            width, height = camera_state.extent
            if width > 0 and height > 0:
                camera_model.width = float(width)
                camera_model.height = float(height)
        elif isinstance(camera_model, OrthographicCamera):
            camera_model.width = camera_state.extent[0]
            camera_model.height = camera_state.extent[1]

    # ------------------------------------------------------------------
    # Camera models -> live cameras
    # ------------------------------------------------------------------

    #: Camera-model fields that are part of the pose, and so place a camera.
    _CAMERA_POSE_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"position", "rotation", "width", "height", "up_direction"}
    )

    def _restore_camera_models(self, canvas_id: UUID, canvas_model: Canvas) -> None:
        """Start a new canvas's cameras from its camera models.

        Each camera's controller gets the model's ``enabled``.  A camera
        whose model has a pose (`BaseCamera.has_pose`) is placed at
        it and counts as fitted, so the first switch to its dim keeps it;
        one without is left to be fitted.  A placed camera takes its
        ``width`` and ``height`` too where the model has them (a 3D model
        saved before they were recorded has ``None``, and the camera keeps
        its own).  The 3D camera takes the model's ``fov`` whether or not it
        is placed (the canvas was built with the shown camera's), before
        its size.
        The depth ranges were applied when the canvas was built.
        """
        canvas_view = self._render_manager._canvases[canvas_id]
        for dim, camera_model in canvas_model.cameras.items():
            canvas_view.set_controller_enabled_for_dim(
                dim, camera_model.controller.enabled
            )
            if self._camera_field_applies(dim, camera_model, "fov"):
                canvas_view.set_camera_field(dim, "fov", camera_model.fov)
            if not camera_model.has_pose:
                continue
            # ``up_direction`` before the rotation: turning the camera to its
            # up moves it, and the rotation then puts it back.
            for name in ("up_direction", "width", "height"):
                if self._camera_field_applies(dim, camera_model, name):
                    canvas_view.set_camera_field(dim, name, getattr(camera_model, name))
            canvas_view.set_camera_field(dim, "position", camera_model.position)
            canvas_view.set_camera_field(dim, "rotation", camera_model.rotation)
            canvas_view.mark_placed(dim)
        # The placed camera is where the canvas starts, not a move.
        canvas_view.accept_camera_state()

    @staticmethod
    def _camera_field_applies(
        dim: str, camera_model: PerspectiveCamera | OrthographicCamera, name: str
    ) -> bool:
        """Whether *camera_model*'s field *name* is one *dim*'s camera has.

        The 2D camera is orthographic and the 3D one perspective, whatever
        the model under the key is; a field only the other kind has (and
        an all-zero ``up_direction``, which says nothing) is not applied.
        """
        if not hasattr(camera_model, name):
            return False
        if name in ("width", "height"):
            # A 3D model's is ``None`` until the live camera writes it.
            return getattr(camera_model, name) is not None
        if name == "fov":
            return dim == "3d"
        if name == "up_direction":
            return dim == "3d" and bool(np.any(camera_model.up_direction))
        return True

    def _canvas_camera_placed(self, canvas_id: UUID) -> bool:
        """Whether *canvas_id*'s shown camera was placed from its model.

        Startup (``fit=None``) keeps such a camera where it is.
        """
        canvas_view = self._render_manager._canvases.get(canvas_id)
        return canvas_view is not None and canvas_view.camera_placed

    def _connect_camera_models(self, canvas_id: UUID, canvas_model: Canvas) -> None:
        """Make assignments to *canvas_model*'s camera models move its cameras."""
        handlers = self._canvas_psygnal_handlers.setdefault(canvas_id, [])
        for dim, camera_model in canvas_model.cameras.items():
            handler = self._make_camera_model_handler(canvas_id, dim, camera_model)
            camera_model.events.connect(handler)
            handlers.append((camera_model.events, handler))

    def _disconnect_camera_models(self, canvas_id: UUID) -> None:
        """Undo `_connect_camera_models` for *canvas_id*."""
        for signal, handler in self._canvas_psygnal_handlers.pop(canvas_id, []):
            with suppress(Exception):
                signal.disconnect(handler)

    def _make_camera_model_handler(
        self,
        canvas_id: UUID,
        dim: str,
        camera_model: PerspectiveCamera | OrthographicCamera,
    ) -> Callable:
        """Return the psygnal handler applying *camera_model*'s assignments."""

        def _on_camera_model(info: EmissionInfo) -> None:
            if camera_model._mirroring:
                return
            self._apply_camera_model_field(
                canvas_id, dim, camera_model, info.signal.name
            )

        return _on_camera_model

    def _apply_camera_model_field(
        self,
        canvas_id: UUID,
        dim: str,
        camera_model: PerspectiveCamera | OrthographicCamera,
        name: str,
    ) -> None:
        """Apply an assignment to *camera_model*'s field *name* to the camera.

        A move of the camera shown is a jump (reslicing at once), reported
        as for `set_camera_state`, which also writes the model back.
        A move of the other camera only places it; its model is written
        back here, since nothing reports that camera.

        Assigning ``None`` to a 3D camera's ``width`` or ``height`` moves
        nothing; the model is given the live camera's value back.
        """
        canvas_view = self._render_manager._canvases.get(canvas_id)
        if canvas_view is None:
            return
        if name == "controller":
            canvas_view.set_controller_enabled_for_dim(
                dim, camera_model.controller.enabled
            )
            return
        if name in ("near_clipping_plane", "far_clipping_plane"):
            near = camera_model.near_clipping_plane
            far = camera_model.far_clipping_plane
            # An empty range is how an automatic one is saved.
            canvas_view.set_camera_field(
                dim, "depth_range", None if near == far else (near, far)
            )
        elif name in ("width", "height") and getattr(camera_model, name) is None:
            # Says nothing: the model gets the live camera's size back.
            state = canvas_view.capture_camera_state(dim)
            with camera_model._mirror_writes():
                setattr(camera_model, name, state.extent[0 if name == "width" else 1])
            return
        elif name in ("fov", *self._CAMERA_POSE_FIELDS):
            if not self._camera_field_applies(dim, camera_model, name):
                return
            canvas_view.set_camera_field(dim, name, getattr(camera_model, name))
        else:
            return
        if name in self._CAMERA_POSE_FIELDS:
            canvas_view.mark_placed(dim)
        if dim == canvas_view._dim:
            self._after_programmatic_camera_move(canvas_id)
            return
        # The other camera: write back what the change did to the rest of
        # its state (``up_direction`` turns it).
        state = canvas_view.capture_camera_state(dim)
        with camera_model._mirror_writes():
            self._write_camera_model(camera_model, state)
            if isinstance(camera_model, PerspectiveCamera):
                camera_model.frustum = canvas_view.camera_frustum(dim)

    # ------------------------------------------------------------------
    # Camera operations
    # ------------------------------------------------------------------

    def look_at_visual(
        self,
        visual_id: UUID,
        canvas_id: UUID,
        view_direction: Mapping[AxisRef, float] | None = None,
        up: Mapping[AxisRef, float] | None = None,
        *,
        interactive: bool = False,
    ) -> None:
        """Fit the camera to the box a visual's data occupies.

        The box is the visual's store extent mapped into the world and
        projected onto the displayed axes, as `fit_camera` measures the
        whole scene.  A 3D camera's far plane grows, if it is short, to keep
        the whole scene in view.  A visual with no data (an empty store)
        leaves the camera where it is.

        A **jump**, like `fit_camera`: camera-sensitive visuals
        reslice at once for the new view.

        Parameters
        ----------
        visual_id : UUID
            ID of the target visual.
        canvas_id : UUID
            ID of the canvas whose camera should be fitted.
        view_direction : Mapping[AxisRef, float] or None
            The direction the camera looks along, as the component along
            each named world axis, e.g. ``{"z": 1.0, "y": -1.0}`` (need not
            be normalized).  An axis left out has component 0.  ``None``
            (default) is the canvas's own ``fit_view_direction_3d``.

            Used only in a 3D view, and only when every axis it has a
            component on is displayed; otherwise the canvas's own is used,
            without a warning.  A 2D view always looks down on its plane.
        up : Mapping[AxisRef, float] or None
            The camera's up vector, given like *view_direction*.  ``None``
            (default) is the canvas's own ``fit_up_3d``.
        interactive : bool
            Whether the move is a tick of a camera motion instead of a jump;
            see `set_camera_state`.

        Raises
        ------
        TypeError
            If a vector is not a mapping.
        KeyError
            If a vector names an axis the scene's world does not have.
        ValueError
            If a vector is zero or not finite, or the two are parallel.
        """
        scene_id = self._canvas_to_scene[canvas_id]
        scene = self._model.scenes[scene_id]
        world = scene.dims.world_coordinate_system
        view_direction = normalize_axis_vector(world, view_direction, "view_direction")
        up = normalize_axis_vector(world, up, "up")
        check_not_parallel(view_direction, up)
        canvas_view = self._render_manager._canvases[canvas_id]
        displayed_axes = scene.dims.selection.displayed_axes
        extent = self.visual_world_extent(visual_id)
        box = project_bounds(
            (
                np.array([low for low, _ in extent], dtype=np.float64),
                np.array([high for _, high in extent], dtype=np.float64),
            ),
            displayed_axes,
        )
        if box is None:
            return  # no data on the displayed axes: nothing to look at
        orientation: dict[str, Any] = {}
        if canvas_view.dim == "3d" and len(displayed_axes) == 3:
            orientation["view_dir"], orientation["up"] = (
                self._resolve_fit_orientation_3d(
                    scene_id, canvas_id, view_direction, up
                )
            )
        canvas_view.fit_to_box(
            box, far_box=self._displayed_scene_box(scene_id), **orientation
        )
        self._after_programmatic_camera_move(canvas_id, interactive=interactive)

    def set_camera_depth_range(
        self,
        canvas_id: UUID,
        depth_range: tuple[float, float] | None,
        *,
        interactive: bool = False,
    ) -> None:
        """Set the near/far clip distances for a canvas camera.

        A **jump**, like `fit_camera`.

        Parameters
        ----------
        canvas_id : UUID
            ID of the target canvas.
        depth_range : tuple[float, float] or None
            ``(near, far)`` clip distances in world units.  ``None`` makes
            the range automatic.
        interactive : bool
            Whether the move is a tick of a camera motion instead of a jump;
            see `set_camera_state`.
        """
        self._render_manager.set_camera_depth_range(canvas_id, depth_range)
        self._after_programmatic_camera_move(canvas_id, interactive=interactive)

    # ------------------------------------------------------------------
    # Painting and removal
    # ------------------------------------------------------------------

    def add_paint_controller(
        self,
        visual_id: UUID,
        canvas_id: UUID,
        brush_value: int = 1,
        brush_radius_voxels: float = 2.0,
        history_depth: int = 100,
        autosave_interval_s: float | None = None,
    ):
        """Create and wire a paint controller for a labels visual.

        Only labels can be painted.  The controller is chosen by the visual's
        type -- a ``LabelMemoryVisual`` gets a ``SyncPaintController`` and a
        ``MultiscaleLabelVisual`` a ``MultiscalePaintController`` -- rather
        than by its store, because a multiscale labels visual may be backed
        by a generic ``MultiscaleZarrDataStore``.  Image visuals raise.

        Parameters
        ----------
        visual_id : UUID
            Visual to paint on.
        canvas_id : UUID
            Canvas to bind to.  Its camera is held still for the session
            (its camera models' ``controller.enabled`` is left as it is, so
            saving during the session saves the user's setting).  Pass
            ``controller.get_canvas_ids(scene_id)[0]`` for the common
            single-canvas case.
        brush_value : int
            Integer label ID written to every painted voxel.
        brush_radius_voxels : float
            Brush radius in level-0 voxel units.
        history_depth : int
            Maximum undoable strokes.
        autosave_interval_s : float | None
            Save paint to disk this many seconds after it was made, in the
            background (``MultiscalePaintController``).  ``None`` disables
            autosave.  Ignored for ``SyncPaintController``, which paints the
            array itself.

        Returns
        -------
        AbstractPaintController
            Fully wired; caller owns the object.

        Raises
        ------
        TypeError
            If the visual type has no registered paint controller.
        ValueError
            If the view or the transform does not allow painting
            (`paint_refusal`).
        """
        from cellier.visuals._label_memory import LabelMemoryVisual
        from cellier.visuals._labels import MultiscaleLabelVisual

        scene_id = self._visual_to_scene[visual_id]
        scene = self._model.scenes[scene_id]
        visual_model = next(v for v in scene.visuals if v.id == visual_id)
        if isinstance(visual_model, MaskedImageVisual):
            raise TypeError(
                f"Cannot paint {visual_model.name!r}: a MaskedImage draws a "
                "surface of one image coloured by another, and painting "
                "either is not supported."
            )
        data_store = self._model.data.stores[UUID(visual_model.data_store_id)]
        refusal = self.paint_refusal(visual_id)
        if refusal is not None:
            raise ValueError(f"Cannot paint {visual_model.name!r}: {refusal}.")

        if isinstance(visual_model, LabelMemoryVisual):
            from cellier.paint import SyncPaintController

            displayed_axes = scene.dims.selection.displayed_axes
            if len(displayed_axes) != 2:
                raise NotImplementedError(
                    "SyncPaintController currently only supports 2-D "
                    f"displayed-axis configurations; scene {scene_id} has "
                    f"displayed_axes={displayed_axes!r}."
                )
            return SyncPaintController(
                cellier_controller=self,
                visual_id=visual_id,
                scene_id=scene_id,
                canvas_id=canvas_id,
                data_store=data_store,
                displayed_axes=displayed_axes,
                brush_value=brush_value,
                brush_radius_voxels=brush_radius_voxels,
                history_depth=history_depth,
            )

        if isinstance(visual_model, MultiscaleLabelVisual):
            from cellier.paint import MultiscalePaintController

            displayed_axes = scene.dims.selection.displayed_axes
            if len(displayed_axes) != 2:
                raise NotImplementedError(
                    "MultiscalePaintController currently only supports 2-D "
                    f"displayed-axis configurations; scene {scene_id} has "
                    f"displayed_axes={displayed_axes!r}.  3-D paint "
                    "feedback is not supported yet."
                )

            block_size = visual_model.render_config.block_size
            return MultiscalePaintController(
                cellier_controller=self,
                visual_id=visual_id,
                scene_id=scene_id,
                canvas_id=canvas_id,
                data_store=data_store,
                visual_block_size=block_size,
                displayed_axes=displayed_axes,
                brush_value=brush_value,
                brush_radius_voxels=brush_radius_voxels,
                history_depth=history_depth,
                autosave_interval_s=autosave_interval_s,
            )

        raise TypeError(
            f"No PaintController implementation for visual type "
            f"{type(visual_model).__name__!r}.  "
            f"Supported: LabelMemoryVisual, MultiscaleLabelVisual."
        )

    def remove_scene(self, scene_id: UUID) -> None:
        """Remove a scene and all its visuals and canvases.

        Teardown order mirrors ``remove_visual`` for each child visual, then
        cleans up the scene-level maps and render layer.

        Parameters
        ----------
        scene_id : UUID
            ID of the scene to remove.

        Raises
        ------
        KeyError
            If ``scene_id`` is not registered.
        """
        scene = self._model.scenes[scene_id]

        # 0. Cancel pending readiness callbacks: removing the visuals below
        #    would otherwise empty their pending sets and fire them for a
        #    scene that is going away.
        for handle in list(self._readiness_trackers.pop(scene_id, ())):
            self._outgoing_events.unsubscribe(handle)

        # 1. Tear down all child visuals (psygnal + bus + render layer each).
        for visual_model in list(scene.visuals):
            self.remove_visual(visual_model.id)

        # 2. Drop the interaction state of the scene and its canvases: no
        #    event, and every timer and queued reslice is cancelled.
        for canvas_id in self._scene_to_canvases.get(scene_id, []):
            self._forget_camera_interaction(canvas_id)
        self._forget_scene_camera_reslices(scene_id)
        self._forget_dims_interaction(scene_id)

        # 3. Overlays drawn in this scene -- its own and its canvases' --
        #    lose their bridges and render objects with it.
        for overlay_id in [
            overlay_id
            for overlay_id, entry in self._overlays.items()
            if entry.scene_id == scene_id
        ]:
            self._forget_overlay(overlay_id)

        # 3b. Bus cleanup for canvases and the scene itself.
        for canvas_id in self._scene_to_canvases.pop(scene_id, []):
            self._disconnect_camera_models(canvas_id)
            self._outgoing_events.unsubscribe_all(canvas_id)
            self._remove_pick_subscriptions(canvas_id)
            self._canvas_to_scene.pop(canvas_id, None)
            self._canvases_awaiting_fit.discard(canvas_id)
            self._forget_rendered(canvas_id)
        self._outgoing_events.unsubscribe_all(scene_id)

        # 4. Disconnect the scene-level psygnal bridge, as remove_visual does
        #    for its own.
        for signal, handler in self._scene_psygnal_handlers.pop(scene_id, []):
            signal.disconnect(handler)

        # 5. Clean up controller-side scene maps.
        self._forget_coordinate_systems(scene.dims.world_coordinate_system)
        self._dims_cache.pop(scene_id, None)
        self._slice_cache.pop(scene_id, None)
        self._slider_axes_cache.pop(scene_id, None)
        self._scene_render_modes.pop(scene_id, None)
        self._scene_background_bridges.pop(scene_id, None)

        # 6. Remove from model layer.
        self._model.scenes.pop(scene_id)

        # 7. Render-layer teardown (drops gfx.Scene, canvas widgets, GPU refs).
        self._render_manager.remove_scene(scene_id)

        # 8. Notify external observers.
        self._outgoing_events.emit(
            SceneRemovedEvent(source_id=self._id, scene_id=scene_id)
        )

    def remove_canvas(self, canvas_id: UUID) -> None:
        """Remove a canvas from its scene, disconnecting all wiring.

        Teardown order mirrors ``remove_scene`` for the canvas-level steps:
        1. Drop the canvas's camera motion state.
        2. Remove bus subscriptions owned by this canvas.
        3. Update controller lookup maps.
        4. Remove from the model layer.
        5. Render-layer teardown (drops widget and GPU references).

        Parameters
        ----------
        canvas_id : UUID
            ID of the canvas to remove.

        Raises
        ------
        KeyError
            If ``canvas_id`` is not registered.
        """
        scene_id = self._canvas_to_scene[canvas_id]

        self.remove_plane_gizmo(canvas_id)
        # 1. Drop the canvas's camera motion state (no event; timer cancelled).
        self._forget_camera_interaction(canvas_id)

        # 2. Remove bus subscriptions owned by this canvas, and the camera
        #    model handlers.
        self._disconnect_camera_models(canvas_id)
        self._outgoing_events.unsubscribe_all(canvas_id)
        self._remove_pick_subscriptions(canvas_id)
        self._cancel_move_pick_read(canvas_id)

        # 3. Update controller lookup maps, dropping the canvas's overlays.
        draw_status = self._draw_status_overlays.pop(canvas_id, None)
        if draw_status is not None:
            draw_status[0].events.disconnect(draw_status[2])
        for overlay_id in [
            overlay_id
            for overlay_id, entry in self._overlays.items()
            if entry.kind == "canvas" and entry.owner_id == canvas_id
        ]:
            self._forget_overlay(overlay_id)
        self._canvas_to_scene.pop(canvas_id)
        self._canvases_awaiting_fit.discard(canvas_id)
        self._scene_to_canvases[scene_id].remove(canvas_id)
        self._forget_rendered(canvas_id)

        # 4. Remove from the model layer.
        self._model.scenes[scene_id].canvases.pop(canvas_id)

        # 5. Render-layer teardown.
        self._render_manager.remove_canvas(canvas_id)

    def remove_visual(self, visual_id: UUID) -> None:
        """Remove a visual from its scene, disconnecting all wiring.

        Teardown order:
        1. Psygnal bridge handlers disconnected first — prevents the
           bridge closures from firing during any subsequent model access.
        2. Bus subscriptions removed — prevents dangling GFX-layer handlers
           from receiving events after the node is gone from the scene graph.
        3. Render-layer removal — drops scene-graph node and GPU references.
        4. ``VisualRemovedEvent`` emitted for external observers.

        Parameters
        ----------
        visual_id : UUID
            ID of the visual to remove.

        Raises
        ------
        KeyError
            If ``visual_id`` is not registered.
        """
        scene_id = self._visual_to_scene[visual_id]
        scene = self._model.scenes[scene_id]
        visual_model = self.get_visual_model(visual_id)

        # 1. Remove from model layer.
        scene.visuals.remove(visual_model)

        # 2. Disconnect psygnal bridge handlers.
        for signal, handler in self._visual_psygnal_handlers.pop(visual_id, []):
            signal.disconnect(handler)
        for signal, handler in self._channel_psygnal_handlers.pop(visual_id, []):
            signal.disconnect(handler)
        single_bridge = self._single_bridges.pop(visual_id, None)
        if single_bridge is not None:
            single_bridge[0].events.disconnect(single_bridge[1])

        # 3. Remove bus subscriptions for this visual's GFX handlers, and
        #    cancel its pick value reads, press and release included.
        self._outgoing_events.unsubscribe_all(visual_id)
        self._cancel_visual_pick_reads(visual_id)
        self._plane_interaction_driver.drop(visual_id)
        self._replan_on_plane_end.discard(visual_id)
        self._transform_interaction_driver.drop(visual_id)
        self._replan_on_transform_end.discard(visual_id)
        self._plane_mode_shown.pop(visual_id, None)
        self._channel_render_modes.pop(visual_id, None)
        self._render_plane_axes_warned.discard(visual_id)

        # 4. Remove from controller lookup maps.
        self._visual_to_scene.pop(visual_id)
        self._forget_visual_spaces(visual_id)
        self._draw_status.pop(visual_id, None)
        self._classifications.pop(visual_id, None)
        self._forget_slice_route(visual_id)
        self._accepted_transforms.pop(visual_id, None)

        # 5. Render-layer teardown.
        self._render_manager.remove_visual(visual_id)
        self._check_slider_axes(scene_id)
        self._on_scene_box_changed(scene_id)

        # 6. Notify external observers.
        self._outgoing_events.emit(
            VisualRemovedEvent(
                source_id=self._id,
                scene_id=scene_id,
                visual_id=visual_id,
            )
        )
        # Removal happens after the visual left _visual_to_scene, so this has
        # to go through the scene rather than the (now unmapped) visual.
        self._request_draw_for_scene(scene_id)

    def remove_data_store(self, data_store_id: UUID) -> None:
        """Remove a data store from the model.

        Raises ``ValueError`` if any live visual still references the store.
        Call ``remove_visual`` for each referencing visual first.

        Parameters
        ----------
        data_store_id : UUID
            ID of the data store to remove.

        Raises
        ------
        ValueError
            If one or more visuals still reference the store.  The error
            message names each visual so the caller can identify them.
        KeyError
            If ``data_store_id`` is not registered.
        """
        referencing = [
            v
            for scene in self._model.scenes.values()
            for v in scene.visuals
            if data_store_id in visual_store_ids(v)
        ]
        if referencing:
            names = ", ".join(f"{v.name!r} ({v.id})" for v in referencing)
            raise ValueError(
                f"Cannot remove data store {data_store_id}: "
                f"still referenced by visuals: {names}"
            )
        store = self._model.data.stores.pop(data_store_id)
        self._forget_coordinate_systems(*store.data_coordinate_systems)
        connection = self._store_psygnal_handlers.pop(data_store_id, None)
        if connection is not None:
            connection[0].disconnect(connection[1])

    # ------------------------------------------------------------------
    # External event subscriptions
    # ------------------------------------------------------------------

    def on_dims_changed(
        self,
        scene_id: UUID,
        callback: Callable[[DimsChangedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired whenever the dims for *scene_id* change.

        The callback receives the full ``DimsChangedEvent``, which includes
        ``source_id`` for echo-filtering and ``dims_state`` for the new state.

        Parameters
        ----------
        scene_id :
            The scene to watch.
        callback :
            Called with the ``DimsChangedEvent`` on each dims change.
        owner_id :
            UUID under which this subscription is registered.  Pass the
            caller's own UUID so ``unsubscribe_owner(owner_id)`` removes it
            during teardown.
        weak :
            If True, hold only a weak reference to *callback*.  Use for
            transient widgets that may be destroyed outside the controller's
            teardown path.  Cannot be used with lambdas.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            DimsChangedEvent,
            callback,
            entity_id=scene_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_dims_interaction(
        self,
        scene_id: UUID,
        callback: Callable[[DimsInteractionEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a dims scrub starts or ends.

        The callback receives a ``DimsInteractionEvent``.  The start is
        emitted before the scrub's first tick changes the dims model.

        Parameters
        ----------
        scene_id :
            The scene to watch.
        callback :
            Called with the ``DimsInteractionEvent`` on each start and end.
        owner_id :
            UUID under which this subscription is registered.  Pass the
            caller's own UUID so ``unsubscribe_owner(owner_id)`` removes it
            during teardown.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            DimsInteractionEvent,
            callback,
            entity_id=scene_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_camera_changed(
        self,
        scene_id: UUID,
        callback: Callable[[CameraChangedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired whenever the camera for *scene_id* changes.

        The callback receives a ``CameraChangedEvent`` carrying the latest
        ``CameraState``, including ``extent`` (width, height) for
        ``OrthographicCamera`` scenes.

        Parameters
        ----------
        scene_id :
            The scene to watch.
        callback :
            Called with the ``CameraChangedEvent`` on each camera change.
        owner_id :
            UUID under which this subscription is registered.  Pass the
            caller's own UUID so ``unsubscribe_owner(owner_id)`` removes it
            during teardown.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            CameraChangedEvent,
            callback,
            entity_id=scene_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_camera_interaction(
        self,
        scene_id: UUID,
        callback: Callable[[CameraInteractionEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a camera motion starts or ends.

        The callback receives a ``CameraInteractionEvent`` for every canvas
        of *scene_id*; its ``canvas_id`` says which.

        Parameters
        ----------
        scene_id :
            The scene to watch.
        callback :
            Called with the ``CameraInteractionEvent`` on each start and end.
        owner_id :
            UUID under which this subscription is registered.  Pass the
            caller's own UUID so ``unsubscribe_owner(owner_id)`` removes it
            during teardown.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            CameraInteractionEvent,
            callback,
            entity_id=scene_id,
            owner_id=owner_id,
            weak=weak,
        )

    def _promote_pick_coordinate(
        self,
        displayed_data_coord: Sequence[float],
        *,
        displayed_axes: Sequence[int],
        slice_indices: Mapping[int, float],
        world_ndim: int,
        hit_visual_id: UUID | None,
        collapsed_data_indices: Sequence[tuple[int, int]] | None = None,
    ) -> tuple[float, ...]:
        """Join a partial pick coordinate into a level-0 data coordinate.

        The render layer decodes only the axes it drew.  The rest are the
        planes the visual collapsed, and it reports them itself in
        *collapsed_data_indices* -- read off the plan it last drew, so the
        answer is the slice on screen rather than the one the current dims
        state implies.  Those two differ while a reslice is in flight, and a
        pick is a question about the screen.

        **One convention throughout.** ``floor`` of every component gives the
        voxel index, displayed and collapsed alike.  The displayed components
        arrive that way already (``_pick`` adds the half-voxel).  A collapsed
        axis has no sub-voxel position -- the visual drew one plane -- so its
        component is the centre of that plane, ``index + 0.5``.  Emitting the
        raw pulled-back position instead would put the two halves of one tuple
        in two conventions, and ``floor`` would be right for one and wrong for
        the other whenever the slider sat past a voxel's midpoint.

        The fallback, for a visual that reported nothing, pulls the world
        slice positions back through the transform and rounds them the way the
        selection assembler does (``round_world_to_voxel``, half-up).  It lands
        on the same plane whenever no reslice is pending, and it keeps a
        headlessly constructed visual answerable.

        The result is in **data**-axis order and has the hit visual's rank: a
        world axis the data broadcasts over contributes nothing, because the
        data has no such axis.  A data axis with no world counterpart -- a
        multichannel store's composited channel axis -- is zero, since nothing
        in the pick says which channel was hit.

        Parameters
        ----------
        displayed_data_coord : Sequence[float]
            Level-0 data position on the drawn axes only, in pygfx
            ``(x, y[, z])`` order of the visual's texture: its drawn data
            axes ascending, last first, whatever the display order.
        displayed_axes : Sequence[int]
            The scene's displayed world axes, in the order the canvas draws
            them.
        slice_indices : Mapping[int, float]
            World slice position per non-displayed world axis.  Used only by
            the fallback.
        world_ndim : int
            The scene world's rank, used for the fallback below.
        hit_visual_id : UUID or None
            The visual that was hit.  When it cannot be resolved to a model
            with a transform -- a background miss, or a removed visual -- there
            is nothing to pull the world positions back through, so the world
            positions are returned on their world axes, unchanged.
        collapsed_data_indices : Sequence[tuple[int, int]] or None
            ``(data axis, level-0 voxel index)`` from the visual's last plan.

        Returns
        -------
        tuple[float, ...]
            One coordinate per data axis, ascending.
        """
        # The render layer decodes the texture index in pygfx (x, y[, z])
        # order.  The texture holds the drawn data axes ascending, so
        # reversing gives one value per drawn data axis, ascending.
        decoded = tuple(displayed_data_coord)[::-1]

        visual = (
            self._model_visual_or_none(hit_visual_id)
            if hit_visual_id is not None
            else None
        )
        transform = getattr(visual, "transform", None)
        if transform is None:
            coordinate = np.zeros(world_ndim, dtype=np.float64)
            for slot, world_axis in enumerate(sorted(displayed_axes)):
                coordinate[world_axis] = decoded[slot]
            for world_axis, world_position in slice_indices.items():
                coordinate[world_axis] = float(world_position)
            return tuple(float(value) for value in coordinate)

        # The uncoupled pairs.  Under an axis-aligned transform that is the
        # whole correspondence, and the displayed coordinates land as before.
        pairs = transform.exclusive_axis_correspondence()
        data_axis_of_world = {
            world_axis: data_axis for data_axis, world_axis in pairs.items()
        }
        coordinate = np.zeros(transform.input_ndim, dtype=np.float64)
        slice_axes = (
            self._brick_route_axes(hit_visual_id) if hit_visual_id is not None else None
        )
        if slice_axes is not None:
            # A 2D slice node: the decode is the three data axes of its
            # layout, ascending, all of them placed.
            retained = self._slice_route_entry(hit_visual_id)[2]
            for slot, data_axis in enumerate(retained[: len(decoded)]):
                coordinate[data_axis] = decoded[slot]
        elif self._pick_axes_paired(transform, displayed_axes, data_axis_of_world):
            # The texture is in fetch order (data axes ascending) whatever the
            # display order; only the node matrix permutes it.  So the decode
            # follows the paired data axes ascending, not ``displayed_axes``.
            paired = sorted(
                data_axis
                for data_axis in map(data_axis_of_world.get, displayed_axes)
                if data_axis is not None
            )
            for slot, data_axis in enumerate(paired[: len(decoded)]):
                coordinate[data_axis] = decoded[slot]
        else:
            # Rotated or sheared among the displayed axes: no displayed
            # world axis names a data axis, and the decoded position is in
            # the visual's own retained data axes, ascending.
            retained = classify_view(transform, displayed_axes).retained_data_axes
            for slot, data_axis in enumerate(retained[: len(decoded)]):
                coordinate[data_axis] = decoded[slot]

        if collapsed_data_indices is not None:
            # A slice node draws all three of its layout's axes, its depth
            # included (a slab's winning sample): none is collapsed.
            drawn = (
                set(self._slice_route_entry(hit_visual_id)[2])
                if slice_axes is not None
                else set()
            )
            for data_axis, index in collapsed_data_indices:
                if 0 <= data_axis < coordinate.size and data_axis not in drawn:
                    coordinate[data_axis] = float(index) + 0.5
            return tuple(float(value) for value in coordinate)

        # Fallback: the visual reported no plan, so derive the plane from the
        # dims state the way the selection assembler would have.
        #
        # Pulled back through imap_coordinates rather than by reading
        # .linear / .translation, so a non-affine data -> world transform
        # works here too.  Mapping the whole world point at once is exact
        # for the uncoupled axes this loop reads: each is fed by exactly one
        # world axis, so the axes this loop does not fill cannot perturb it.
        world_point = np.zeros(transform.output_ndim, dtype=np.float64)
        for world_axis, world_position in slice_indices.items():
            if 0 <= world_axis < world_point.size:
                world_point[world_axis] = float(world_position)
        try:
            data_point = np.asarray(transform.imap_coordinates(world_point))
        except NonInvertibleTransformError:
            # No left inverse: there is no data coordinate to report, and a
            # pick is not worth raising over.
            return tuple(float(value) for value in coordinate)
        for world_axis in slice_indices:
            data_axis = data_axis_of_world.get(world_axis)
            if data_axis is None:
                # The visual broadcasts over this world axis: it exists at
                # every position along it and has no coordinate of its own.
                continue
            position = float(data_point[data_axis])
            if not np.isfinite(position):
                # Outside this visual's extent on a bounded axis: it has no
                # data coordinate there at all.
                continue
            coordinate[data_axis] = float(np.floor(position + 0.5)) + 0.5
        return tuple(float(value) for value in coordinate)

    def _on_raw_pointer_event(self, event: _CanvasRawPointerEvent) -> None:
        """Emit the public mouse event, then the typed pick event for a hit.

        Reads displayed_axes and slice_indices from the scene model to fill
        the full world coordinate, emits the canvas mouse event, and then --
        for a hit that some ``on_pick`` subscriber wants -- the matching pick
        event.
        """
        from cellier.events._events import CanvasPickInfo

        scene_model = self._model.scenes[event.scene_id]
        dims = scene_model.dims
        displayed_axes = dims.selection.displayed_axes
        # A displayed axis keeps a stored position, but the pointer
        # supplies its coordinate; only the sliced axes come from dims.
        slice_indices = {
            axis: position
            for axis, position in dims.selection.slice_indices.items()
            if axis not in displayed_axes
        }
        axis_labels = dims.axis_labels
        n_dims = len(axis_labels)

        pick_info = CanvasPickInfo(hit_visual_id=event.hit_visual_id)
        world_coord: np.ndarray | None = None

        if event.camera_type == "2d":
            world_coord = np.empty(n_dims, dtype=np.float64)
            # position_2d is pygfx (x, y).  The canvas's rendered system is
            # the displayed axes in display order and pygfx reverses it, so
            # pygfx x is the last displayed axis and pygfx y the one before
            # (the same selection `_build_rendered_embedding` builds).
            for axis, value in zip(
                displayed_axes,
                event.position_2d[::-1],  # type: ignore[index]
                strict=True,
            ):
                world_coord[axis] = value
            for axis, idx in slice_indices.items():
                world_coord[axis] = float(idx)

            _CLS_2D = {
                "press": CanvasMousePress2DEvent,
                "move": CanvasMouseMove2DEvent,
                "release": CanvasMouseRelease2DEvent,
            }
            self._outgoing_events.emit(
                _CLS_2D[event.action](
                    source_id=event.canvas_id,
                    scene_id=event.scene_id,
                    world_coordinate=world_coord,
                    pick_info=pick_info,
                    button=event.button,
                    buttons=event.buttons,
                    modifiers=event.modifiers,
                    gesture_id=event.gesture_id,
                )
            )
        else:
            _CLS_3D = {
                "press": CanvasMousePress3DEvent,
                "move": CanvasMouseMove3DEvent,
                "release": CanvasMouseRelease3DEvent,
            }
            self._outgoing_events.emit(
                _CLS_3D[event.action](
                    source_id=event.canvas_id,
                    scene_id=event.scene_id,
                    ray=event.ray,
                    pick_info=pick_info,
                    button=event.button,
                    buttons=event.buttons,
                    modifiers=event.modifiers,
                    gesture_id=event.gesture_id,
                )
            )

        # A newer pointer event supersedes an in-flight ``move`` value read;
        # ``press`` and ``release`` reads always complete.
        self._cancel_move_pick_read(event.canvas_id)
        if event.hit_visual_id is not None and event.pick_details is not None:
            self._emit_pick_event(
                event,
                world_coordinate=world_coord,
                displayed_axes=displayed_axes,
                slice_indices=slice_indices,
                world_ndim=n_dims,
            )

    def _emit_pick_event(
        self,
        event: _CanvasRawPointerEvent,
        *,
        world_coordinate: np.ndarray | None,
        displayed_axes: tuple[int, ...],
        slice_indices: dict[int, float],
        world_ndim: int,
    ) -> None:
        """Emit the typed pick event for a hit, if its type has a subscriber.

        Points, lines, mesh and graph details are complete as decoded.  Image
        and labels picks are promoted to full-rank data coordinates first, and
        carry the values under them: read now from an in-memory store's array,
        or through the pick reader for any other store, in which case the
        event is emitted when the read completes.  The pick reader reads the
        pyramid level that was drawn at the hit, level 0 where the render layer
        cannot say which (an in-memory visual, or a table that changed since
        the frame was drawn).
        """
        from cellier.render.render_manager import (
            _ImageDisplayedDataCoord,
            _LabelsDisplayedDataCoord,
        )

        raw_pick = event.pick_details
        event_type = _pick_event_type(raw_pick)
        if event_type is ImagePickEvent and isinstance(
            self._model_visual_or_none(event.hit_visual_id), MaskedImageVisual
        ):
            event_type = MaskedImagePickEvent
        if event_type is None or not self._pick_event_counts.get(
            (event.canvas_id, event_type)
        ):
            return
        common = {
            "source_id": event.canvas_id,
            "scene_id": event.scene_id,
            "visual_id": event.hit_visual_id,
            "action": event.action,
            "camera_type": event.camera_type,
            "world_coordinate": world_coordinate,
            "ray": event.ray,
            "button": event.button,
            "buttons": event.buttons,
            "modifiers": event.modifiers,
            "gesture_id": event.gesture_id,
        }
        if isinstance(raw_pick, GaussianSplatPickInfo):
            self._read_localization_rows(
                event,
                lambda info: self._outgoing_events.emit(
                    event_type(**common, pick_info=info)
                ),
            )
            return
        if not isinstance(
            raw_pick, (_ImageDisplayedDataCoord, _LabelsDisplayedDataCoord)
        ):
            self._outgoing_events.emit(event_type(**common, pick_info=raw_pick))
            return

        visual = self._model_visual_or_none(event.hit_visual_id)
        store = (
            None
            if visual is None
            else self._model.data.stores.get(UUID(visual.data_store_id))
        )
        if store is None:
            return
        # The render layer decodes the displayed axes into level-0 data
        # coordinates; the other axes come from the plan the visual last drew,
        # or failing that from the dims state pulled back through the
        # visual's transform.
        coordinate = self._promote_pick_coordinate(
            raw_pick.displayed_data_coord,
            displayed_axes=displayed_axes,
            slice_indices=slice_indices,
            world_ndim=world_ndim,
            hit_visual_id=event.hit_visual_id,
            collapsed_data_indices=raw_pick.collapsed_data_indices,
        )
        if isinstance(visual, MaskedImageVisual):
            self._read_masked_pick(event, common, visual, store, coordinate)
            return
        shape = tuple(int(size) for size in store.level_shapes[0])

        scale_index = 0
        if isinstance(raw_pick, _LabelsDisplayedDataCoord):
            index = _voxel_index(coordinate, shape)
            # A hit is on the surface of the level that was drawn, which can
            # sit a voxel of that level off the level-0 surface: read the label
            # that level shows.
            if index is not None and (raw_pick.drawn_level or 1) > 1:
                coarse = _level_voxel_index(coordinate, store, raw_pick.drawn_level)
                if coarse is not None:
                    index, scale_index = coarse, raw_pick.drawn_level - 1
            reads = {} if index is None else {0: index}
            labels_coordinate = coordinate

            def build(values: dict) -> LabelsPickEvent:
                return LabelsPickEvent(
                    **common,
                    pick_info=LabelsPickInfo(
                        data_coordinate=labels_coordinate,
                        value=int(values.get(0, 0)),
                    ),
                )

        else:
            image_coordinate, positions = _image_pick_positions(
                visual, coordinate, raw_pick, event.camera_type
            )
            # Every channel is read at the level it is drawn at: a coarse
            # level's surface can sit a voxel from the level-0 one, and the
            # value under the cursor is the one on screen.  One level for a
            # visual that shows one channel at a time.
            levels = dict(raw_pick.drawn_levels)
            if not visual.composite and len(levels) == 1:
                levels = dict.fromkeys(positions, next(iter(levels.values())))
            reads = {}
            scale_index = {}
            for channel, position in positions.items():
                index = _voxel_index(position, shape)
                if index is None:
                    continue
                level = levels.get(channel) or 1
                if level > 1:
                    coarse = _level_voxel_index(position, store, level)
                    if coarse is not None:
                        index, scale_index[channel] = coarse, level - 1
                reads[channel] = index

            def build(values: dict) -> ImagePickEvent:
                return ImagePickEvent(
                    **common,
                    pick_info=ImagePickInfo(
                        data_coordinate=image_coordinate,
                        channel_values={
                            channel: float(values[channel])
                            for channel in sorted(values)
                        },
                    ),
                )

        self._read_pick_values(event, store, reads, build, scale_index=scale_index)

    def _read_masked_pick(
        self,
        event: _CanvasRawPointerEvent,
        common: dict,
        visual: MaskedImageVisual,
        mask_store: Any,
        coordinate: tuple[float, ...],
    ) -> None:
        """Read a MaskedImage pick in two passes and emit its event.

        The mask first: its value at the hit and, in 3D, the stencil that
        gives the normal.  Then the value image at the hit and along that
        normal.  Each pass is one read of one store, so the cancel-on-move
        rule applies to whichever is in flight.
        """
        from cellier._masked_image import MaskedPick

        value_store = self._model.data.stores.get(UUID(visual.value_store_id))
        if value_store is None:
            return
        pick = MaskedPick.for_visual(
            visual,
            coordinate,
            mask_store,
            value_store,
            three_d=event.camera_type == "3d",
        )

        def after_mask(mask_values: dict) -> None:
            def after_value(value_values: dict) -> None:
                self._outgoing_events.emit(
                    MaskedImagePickEvent(
                        **common, pick_info=pick.info(mask_values, value_values)
                    )
                )

            self._read_store_values(
                event, value_store, pick.value_reads(mask_values), after_value
            )

        self._read_store_values(event, mask_store, pick.mask_reads(), after_mask)

    def _read_pick_values(
        self,
        event: _CanvasRawPointerEvent,
        store: Any,
        reads: dict[int, tuple[int, ...]],
        build: Callable[[dict], Any],
        *,
        scale_index: int | dict[Any, int] = 0,
    ) -> None:
        """Read the voxels in *reads* from *store* and emit ``build(values)``.

        See `_read_store_values` for when the event is emitted and for
        *scale_index*.
        """

        def emit(values: dict) -> None:
            self._outgoing_events.emit(build(values))

        self._read_store_values(event, store, reads, emit, scale_index=scale_index)

    def _read_store_values(
        self,
        event: _CanvasRawPointerEvent,
        store: Any,
        reads: dict[Any, tuple[int, ...]],
        on_values: Callable[[dict], None],
        *,
        scale_index: int | dict[Any, int] = 0,
    ) -> None:
        """Read the voxels in *reads* from *store* and call ``on_values(values)``.

        An in-memory store holds a plain array, so the read and the call
        happen here.  Any other store is read through the render layer's
        cancellable pick reader, at level 0 unless *scale_index* names
        another (0-based) level whose indices *reads* holds (one level for
        every read, or a mapping from a read's key to its level, for the
        channels of an image drawn at different levels), and *on_values* is
        called when every value has arrived -- never, if the read is
        cancelled.
        """
        array = getattr(store, "data", None)
        if not reads or isinstance(array, np.ndarray):
            values = (
                {key: array[index] for key, index in reads.items()} if reads else {}
            )
            on_values(values)
            return

        from cellier.data.image._image_requests import ChunkRequest

        read_id = uuid4()
        keys: dict[UUID, int] = {}
        requests = []
        for key, index in reads.items():
            request = ChunkRequest(
                chunk_request_id=uuid4(),
                slice_request_id=read_id,
                scale_index=(
                    scale_index.get(key, 0)
                    if isinstance(scale_index, dict)
                    else scale_index
                ),
                axis_selections=index,
            )
            keys[request.chunk_request_id] = key
            requests.append(request)
        values: dict[int, Any] = {}
        canvas_id = event.canvas_id
        visual_id = event.hit_visual_id

        def on_batch(batch: list) -> None:
            for request, data in batch:
                values[keys[request.chunk_request_id]] = np.asarray(data).reshape(-1)[0]

        def on_complete() -> None:
            self._forget_pick_read(canvas_id, visual_id, read_id)
            on_values(values)

        self._render_manager.submit_pick_read(
            requests, store.get_data, on_batch, on_complete
        )
        self._pick_reads_by_visual.setdefault(visual_id, set()).add(read_id)
        if event.action == "move":
            self._move_pick_reads[canvas_id] = read_id

    def _read_localization_rows(
        self, event: _CanvasRawPointerEvent, emit: Callable[[Any], None]
    ) -> None:
        """Read the rows of a localization hit, then emit it with them.

        *emit* is called with the finished ``GaussianSplatPickInfo``, from the
        event loop, unless the pick is superseded (a hover move) or the visual
        is removed first.
        """
        info = event.pick_details
        visual_id = event.hit_visual_id
        visual = self._model_visual_or_none(visual_id)
        if visual is None:
            return
        store = self._model.data.stores[UUID(visual.data_store_id)]
        request = _RowsRequest(uuid4(), info.first_row, min(info.row_count, _PICK_ROWS))
        found: list[dict] = []

        async def fetch(r: _RowsRequest) -> dict | None:
            try:
                return await store.read_rows(0, r.first_row, r.row_count)
            except Exception:
                # What was hit is known all the same.
                _CACHE_LOGGER.exception("rows of a localization pick not read")
                return None

        def on_complete() -> None:
            self._forget_pick_read(event.canvas_id, visual_id, request.slice_request_id)
            emit(info._replace(rows=found[0] if found else None))

        self._render_manager.submit_pick_read(
            [request],
            fetch,
            lambda batch: found.extend(rows for _, rows in batch),
            on_complete,
        )
        read_id = request.slice_request_id
        self._pick_reads_by_visual.setdefault(visual_id, set()).add(read_id)
        if event.action == "move":
            self._move_pick_reads[event.canvas_id] = read_id

    def _forget_pick_read(
        self, canvas_id: UUID, visual_id: UUID, read_id: UUID
    ) -> None:
        """Drop a finished pick read from the bookkeeping."""
        reads = self._pick_reads_by_visual.get(visual_id)
        if reads is not None:
            reads.discard(read_id)
            if not reads:
                del self._pick_reads_by_visual[visual_id]
        if self._move_pick_reads.get(canvas_id) == read_id:
            del self._move_pick_reads[canvas_id]

    def _cancel_move_pick_read(self, canvas_id: UUID) -> None:
        """Cancel the canvas's in-flight ``move`` value read, if any."""
        read_id = self._move_pick_reads.pop(canvas_id, None)
        if read_id is None:
            return
        self._render_manager.cancel_pick_read(read_id)
        for visual_id, reads in list(self._pick_reads_by_visual.items()):
            reads.discard(read_id)
            if not reads:
                del self._pick_reads_by_visual[visual_id]

    def _cancel_visual_pick_reads(self, visual_id: UUID) -> None:
        """Cancel every in-flight value read for *visual_id*."""
        reads = self._pick_reads_by_visual.pop(visual_id, set())
        for read_id in reads:
            self._render_manager.cancel_pick_read(read_id)
        for canvas_id, read_id in list(self._move_pick_reads.items()):
            if read_id in reads:
                del self._move_pick_reads[canvas_id]

    def _add_pick_subscriber(
        self, canvas_id: UUID, event_type: type, handle: SubscriptionHandle
    ) -> None:
        """Count a new ``on_pick`` subscription.

        The canvas's first pick subscription turns on pick-detail extraction
        in the render layer.
        """
        handles = self._pick_subscriptions.setdefault(canvas_id, set())
        if not handles:
            self._render_manager.set_pick_details_enabled(canvas_id, True)
        handles.add(handle)
        key = (canvas_id, event_type)
        self._pick_event_counts[key] = self._pick_event_counts.get(key, 0) + 1

    def _release_pick_subscriber(
        self, canvas_id: UUID, event_type: type, handle: SubscriptionHandle
    ) -> None:
        """Uncount an ``on_pick`` subscription; its bus ``on_remove`` cleanup.

        The last subscription for an event type stops building that type's
        events (and the image and labels value reads); the canvas's last turns
        pick-detail extraction off.  Does nothing for a handle already
        released.
        """
        handles = self._pick_subscriptions.get(canvas_id)
        if handles is None or handle not in handles:
            return
        handles.discard(handle)
        key = (canvas_id, event_type)
        remaining = self._pick_event_counts.get(key, 0) - 1
        if remaining <= 0:
            self._pick_event_counts.pop(key, None)
        else:
            self._pick_event_counts[key] = remaining
        if not handles:
            del self._pick_subscriptions[canvas_id]
            self._render_manager.set_pick_details_enabled(canvas_id, False)

    def _remove_pick_subscriptions(self, canvas_id: UUID) -> None:
        """Remove every ``on_pick`` subscription watching *canvas_id*.

        For canvas removal: a subscription another owner made on the canvas
        could never fire again, so it is removed (its handle goes inactive)
        rather than left behind with the canvas's counters.
        """
        for handle in list(self._pick_subscriptions.get(canvas_id, ())):
            self._outgoing_events.unsubscribe(handle)
        self._pick_subscriptions.pop(canvas_id, None)
        for key in [key for key in self._pick_event_counts if key[0] == canvas_id]:
            del self._pick_event_counts[key]

    def on_pick(
        self,
        canvas_id: UUID,
        event_type: type,
        callback: Callable[[Any], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a visual of one kind is picked.

        Mouse events say *that* something was hit; pick events say *what*.  A
        pick event follows the mouse event for the same pointer event,
        carries the same ``gesture_id``, ``action``, button, buttons and
        modifiers, and is emitted only for hits.  Image and labels events
        carry the values under the pointer; for multiscale visuals those are
        read asynchronously, so match events by ``gesture_id`` and ``action``
        rather than by arrival order.

        Pick details are extracted while the canvas has any pick subscriber,
        and image and labels values are read only while that event type has
        one.

        Parameters
        ----------
        canvas_id : UUID
            The canvas to watch.
        event_type : type
            One of `cellier.events.PICK_EVENT_TYPES`: ``ImagePickEvent``,
            ``MaskedImagePickEvent``, ``LabelsPickEvent``, ``PointsPickEvent``,
            ``LinesPickEvent``, ``MeshPickEvent``, ``GraphPickEvent`` or
            ``GaussianSplatPickEvent``.  A MaskedImage emits
            ``MaskedImagePickEvent`` only, not ``ImagePickEvent``.
        callback : Callable
            Called with each pick event.
        owner_id : UUID
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.  However
            it is removed (the handle, `unsubscribe_owner`, a weak
            callback being collected, or the canvas being removed), the
            gating above is updated.

        Raises
        ------
        TypeError
            If *event_type* is not a pick event type.
        """
        if event_type not in PICK_EVENT_TYPES:
            names = ", ".join(t.__name__ for t in PICK_EVENT_TYPES)
            raise TypeError(
                f"on_pick takes a pick event type ({names}), got {event_type!r}."
            )

        def release() -> None:
            self._release_pick_subscriber(canvas_id, event_type, handle)

        handle = self._outgoing_events.subscribe(
            event_type,
            callback,
            entity_id=canvas_id,
            owner_id=owner_id,
            weak=weak,
            on_remove=release,
        )
        self._add_pick_subscriber(canvas_id, event_type, handle)
        return handle

    def on_mouse_press_2d(
        self,
        canvas_id: UUID,
        callback: Callable[[CanvasMousePress2DEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired on every pointer-down event on a 2D canvas.

        Parameters
        ----------
        canvas_id : UUID
            The canvas to watch.
        callback : Callable
            Called with the ``CanvasMousePress2DEvent`` on each press.
        owner_id : UUID
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        handle = self._outgoing_events.subscribe(
            CanvasMousePress2DEvent,
            callback,
            entity_id=canvas_id,
            owner_id=owner_id,
            weak=weak,
        )
        return handle

    def on_mouse_move_2d(
        self,
        canvas_id: UUID,
        callback: Callable[[CanvasMouseMove2DEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired on every pointer-move event on a 2D canvas.

        Parameters
        ----------
        canvas_id : UUID
            The canvas to watch.
        callback : Callable
            Called with the ``CanvasMouseMove2DEvent`` on each move.
        owner_id : UUID
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        handle = self._outgoing_events.subscribe(
            CanvasMouseMove2DEvent,
            callback,
            entity_id=canvas_id,
            owner_id=owner_id,
            weak=weak,
        )
        return handle

    def on_mouse_release_2d(
        self,
        canvas_id: UUID,
        callback: Callable[[CanvasMouseRelease2DEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired on every pointer-up event on a 2D canvas.

        Parameters
        ----------
        canvas_id : UUID
            The canvas to watch.
        callback : Callable
            Called with the ``CanvasMouseRelease2DEvent`` on each release.
        owner_id : UUID
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        handle = self._outgoing_events.subscribe(
            CanvasMouseRelease2DEvent,
            callback,
            entity_id=canvas_id,
            owner_id=owner_id,
            weak=weak,
        )
        return handle

    def on_mouse_press_3d(
        self,
        canvas_id: UUID,
        callback: Callable[[CanvasMousePress3DEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired on every pointer-down event on a 3D canvas.

        Parameters
        ----------
        canvas_id : UUID
            The canvas to watch.
        callback : Callable
            Called with the ``CanvasMousePress3DEvent`` on each press.
        owner_id : UUID
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        handle = self._outgoing_events.subscribe(
            CanvasMousePress3DEvent,
            callback,
            entity_id=canvas_id,
            owner_id=owner_id,
            weak=weak,
        )
        return handle

    def on_mouse_move_3d(
        self,
        canvas_id: UUID,
        callback: Callable[[CanvasMouseMove3DEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired on every pointer-move event on a 3D canvas.

        Parameters
        ----------
        canvas_id : UUID
            The canvas to watch.
        callback : Callable
            Called with the ``CanvasMouseMove3DEvent`` on each move.
        owner_id : UUID
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        handle = self._outgoing_events.subscribe(
            CanvasMouseMove3DEvent,
            callback,
            entity_id=canvas_id,
            owner_id=owner_id,
            weak=weak,
        )
        return handle

    def on_mouse_release_3d(
        self,
        canvas_id: UUID,
        callback: Callable[[CanvasMouseRelease3DEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired on every pointer-up event on a 3D canvas.

        Parameters
        ----------
        canvas_id : UUID
            The canvas to watch.
        callback : Callable
            Called with the ``CanvasMouseRelease3DEvent`` on each release.
        owner_id : UUID
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        handle = self._outgoing_events.subscribe(
            CanvasMouseRelease3DEvent,
            callback,
            entity_id=canvas_id,
            owner_id=owner_id,
            weak=weak,
        )
        return handle

    def set_camera_controller_enabled(self, canvas_id: UUID, enabled: bool) -> None:
        """Enable or disable the camera controller for one canvas.

        Sets ``controller.enabled`` on every camera model of the canvas,
        so both its 2D and 3D cameras follow, and applies it to the canvas.

        Parameters
        ----------
        canvas_id : UUID
            The canvas whose controller state should change.
        enabled : bool
            Whether mouse and keyboard input moves the camera.  This is the
            user's setting, saved with the canvas: a paint session holds the
            camera still without changing it, and the setting applies again
            when the session ends.
        """
        canvas_view = self._render_manager._canvases[canvas_id]
        canvas_model = self._model.scenes[self._canvas_to_scene[canvas_id]].canvases[
            canvas_id
        ]
        for camera_model in canvas_model.cameras.values():
            camera_model.controller.enabled = enabled
        canvas_view.set_controller_enabled(enabled)

    def _lock_camera_input(self, canvas_id: UUID, owner_id: UUID) -> None:
        """Hold *canvas_id*'s camera still for *owner_id* (a paint session).

        Runtime only: the camera models' ``controller.enabled`` -- the
        user's setting, which a saved file records -- is left alone, so
        saving during a session does not save a frozen camera, and the
        user's setting applies again on `_unlock_camera_input`.
        """
        self._render_manager._canvases[canvas_id]._lock_input(owner_id)

    def _unlock_camera_input(self, canvas_id: UUID, owner_id: UUID) -> None:
        """Release *owner_id*'s hold from `_lock_camera_input`.

        A no-op if the canvas has been removed or *owner_id* holds none.
        """
        canvas_view = self._render_manager._canvases.get(canvas_id)
        if canvas_view is not None:
            canvas_view._unlock_input(owner_id)

    def _invalidate_painted_regions(
        self, store_id: UUID, regions: tuple, *, keep_drawn: bool
    ) -> list[int]:
        """Load again what was painted over.

        Used by `MultiscalePaintController` after flushing a paint
        transaction.  Every atlas reading the store fetches its wanted bricks
        and tiles that overlap *regions* again, at every level.

        Parameters
        ----------
        store_id : UUID
            The painted store.
        regions : tuple of DataRegion
            Level-0 data regions, one ``(start, stop)`` per data axis each.
        keep_drawn : bool
            Draw the old bricks until the new ones are there.  For as long as
            the painted cover lies over them, the picture is right.

        Returns
        -------
        list[int]
            The atlases touched.
        """
        return self._render_manager.invalidate_store(
            store_id, regions, keep_drawn=keep_drawn
        )

    def _patch_painted_tiles_2d(
        self,
        visual_id: UUID,
        voxel_indices: np.ndarray,
        values: np.ndarray,
        displayed_axes: tuple[int, int],
    ) -> int:
        """Write paint into the visual's GPU paint cache (Phase-2 fast path).

        Used by `MultiscalePaintController._write_values` for
        sub-frame visible feedback in 2-D paint sessions.

        Parameters
        ----------
        visual_id :
            The painted multiscale visual.
        voxel_indices :
            Shape ``(N, ndim)`` int64.  Level-0 voxel indices in
            data-array axis order.
        values :
            Shape ``(N,)`` float32.  Brush values.
        displayed_axes :
            ``(row_axis, col_axis)`` for the 2-D display.

        Returns
        -------
        int
            Number of tiles successfully patched.  Returns 0 if the visual
            has no 2-D paint resources or every tile was rejected by the
            slot manager.
        """
        scene_id = self._visual_to_scene[visual_id]
        scene_manager = self._render_manager._scenes[scene_id]
        gfx_visual = scene_manager.get_visual(visual_id)
        if not hasattr(gfx_visual, "patch_paint_texture"):
            return 0
        n_patched = gfx_visual.patch_paint_texture(
            voxel_indices, values, displayed_axes
        )
        if n_patched:
            # Paint goes straight to the GPU: no reslice follows to ask.
            self._request_draw_for_visual(visual_id)
        return n_patched

    def _clear_painted_tiles_2d(self, visual_id: UUID) -> None:
        """Clear the GPU paint textures for *visual_id*.

        Called by `MultiscalePaintController` once saved paint is loaded, at
        ``abort``, and when another slice comes into view.
        """
        scene_id = self._visual_to_scene[visual_id]
        scene_manager = self._render_manager._scenes[scene_id]
        gfx_visual = scene_manager.get_visual(visual_id)
        if not hasattr(gfx_visual, "clear_paint_textures"):
            return
        gfx_visual.clear_paint_textures()
        self._request_draw_for_visual(visual_id)

    def on_appearance_changed(
        self,
        visual_id: UUID,
        callback: Callable[[AppearanceChangedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired whenever the appearance of *visual_id* changes.

        The callback receives the full ``AppearanceChangedEvent``, which
        includes ``source_id`` for echo-filtering, ``field_name``, and
        ``new_value``.

        Parameters
        ----------
        visual_id :
            The visual to watch.
        callback :
            Called with the ``AppearanceChangedEvent`` on each appearance change.
        owner_id :
            UUID under which this subscription is registered.  Pass the
            caller's own UUID so ``unsubscribe_owner(owner_id)`` removes it
            during teardown.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            AppearanceChangedEvent,
            callback,
            entity_id=visual_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_visibility_changed(
        self,
        visual_id: UUID,
        callback: Callable[[VisualVisibilityChangedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired whenever the visibility of *visual_id* changes.

        Parameters
        ----------
        visual_id :
            The visual to watch.
        callback :
            Called with the ``VisualVisibilityChangedEvent``.
        owner_id :
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            VisualVisibilityChangedEvent,
            callback,
            entity_id=visual_id,
            owner_id=owner_id,
            weak=weak,
        )

    def set_visual_visible(self, visual_id: UUID, visible: bool) -> None:
        """Show or hide a visual.

        Parameters
        ----------
        visual_id :
            Target visual.
        visible :
            ``True`` to show, ``False`` to hide.
        """
        self.update_appearance_field(visual_id, "visible", visible)

    def set_visual_outline(
        self,
        visual_id: UUID,
        slot: int = 1,
        placement: str | None = None,
    ) -> None:
        """Outline a visual with a screen-space contour.

        Requires ``render_config.outline.enabled`` (or
        ``controller.render_manager.outline_enabled = True``); the outline
        pass is off by default.

        Parameters
        ----------
        visual_id :
            Target visual.
        slot :
            ``0`` removes the outline.  ``1..15`` selects palette entry
            ``slot - 1`` from ``OutlineConfig.palette`` for the selection
            layer; any nonzero slot also makes the visual visible to the
            boundaries layer.
        placement :
            ``"inward"`` puts the band inside the region's own footprint,
            so the region never appears to grow but one thinner than twice
            the thickness is consumed entirely.  ``"outward"`` puts it
            outside, reading as a halo and leaving the region intact.
            Defaults by visual type: ``"outward"`` for lines and points,
            whose screen-space defaults (2 px thickness, 5 px marker size)
            are too thin to survive an inward band at any zoom level;
            ``"inward"`` for everything else.

        Raises
        ------
        ValueError
            If *slot* or *placement* is out of range, or the visual draws
            localizations, which cannot be outlined.

        Notes
        -----
        A nonzero *slot* sets ``pick_write = True`` on the visual, since
        outlines are derived from the pick buffer.  **This also enables
        mouse picking for that visual**, which is a side effect worth
        knowing about if you had deliberately turned picking off.

        On a labels visual what *slot* means depends on
        ``outline_mode``, and the default mode is ``"per_label"``: there
        the visual is outlined per label rather than as one silhouette, and
        **the colour comes from the label, not from** *slot* -- a nonzero
        *slot* only makes the visual eligible for the boundaries layer, and
        `set_label_selection` is what puts a palette colour on
        individual labels.  In ``"whole_object"`` and ``"all_boundaries"``
        mode *slot* is the colour, exactly as on every other visual.  Per
        label keys need the canvas to have been built with outlines
        enabled; without that the visual falls back to a silhouette.
        """
        visual = self._get_visual_model(visual_id)
        if slot and isinstance(
            visual, (MultiscaleGaussianSplatVisual, GaussianSplatVisual)
        ):
            raise ValueError(_GAUSSIAN_SPLAT_OUTLINE)
        # Write the model and let the bridge do the rest: the warnings, the
        # placement default, the push to the render layer and the event all
        # hang off the field change rather than off this method, so a direct
        # ``visual.outline.slot = 1`` behaves identically.
        if placement is not None:
            visual.outline.placement = placement
        visual.outline.slot = int(slot)

    def set_visual_ambient_occlusion(
        self, visual_id: UUID, enabled: bool | None = None
    ) -> None:
        """Choose whether one visual receives ambient occlusion.

        Requires ``render_config.ambient_occlusion.enabled`` (or
        ``controller.ambient_occlusion_enabled = True``); the occlusion pass is off by
        default, and off in 2D always.

        Parameters
        ----------
        visual_id :
            Target visual.
        enabled :
            ``None`` (the default) restores the automatic rule: excluded
            while the visual renders in a MIP-family mode (``mip``,
            ``attenuated_mip``, ``minip``), included otherwise, re-derived
            whenever the render mode changes.  ``True`` and ``False`` are
            explicit and survive a render-mode change.

        Notes
        -----
        A MIP-family mode writes the depth of the brightest sample along
        the ray rather than of a surface, and that depth jumps between
        neighbouring pixels, so occlusion computed from it shimmers.  That
        is what the automatic rule exists for; an explicit ``True`` is
        available for anyone who wants it anyway.

        Excluding a visual sets ``pick_write = True`` on it, because the
        occlusion pass identifies pixels through the pick buffer -- the
        same side effect `set_visual_outline` has, and worth knowing
        if you had deliberately turned picking off.  **The automatic rule
        needs picking too**: a MIP visual with ``pick_write = False``
        cannot be identified per pixel, so it receives occlusion despite
        the default.

        This controls whether the visual *receives* occlusion, not whether
        it *casts* it: the occlusion loop reads raw depth, so an excluded
        visual's depth still darkens its neighbours.
        """
        self._get_visual_model(visual_id).ambient_occlusion = enabled

    def get_visual_ambient_occlusion(self, visual_id: UUID) -> bool | None:
        """Return the explicit occlusion setting for *visual_id*.

        Parameters
        ----------
        visual_id :
            Target visual.

        Returns
        -------
        bool or None
            ``None`` when the visual is on the automatic rule, which is
            the default.
        """
        return self._get_visual_model(visual_id).ambient_occlusion

    def get_visual_outline(self, visual_id: UUID) -> tuple[int, str] | None:
        """Return ``(slot, placement)`` for *visual_id*, or ``None``.

        Parameters
        ----------
        visual_id :
            Target visual.

        Returns
        -------
        tuple[int, str] or None
            ``None`` when the visual is not outlined.
        """
        visual = self._get_visual_model(visual_id)
        if visual.outline.slot == 0:
            return None
        placement = visual.outline.placement or _default_placement(visual)
        return visual.outline.slot, placement

    def set_label_selection(self, visual_id: UUID, selection: dict[int, int]) -> None:
        """Choose which label values the selection layer outlines.

        Parameters
        ----------
        visual_id :
            A labels visual, already given an outline with
            `set_visual_outline`.
        selection :
            ``{label value: palette slot}``.  Slots are clamped into
            ``1..15`` and index ``OutlineConfig.palette`` as ``slot - 1``.
            An empty dict clears the selection, leaving the boundaries layer
            to draw every label boundary.

        Notes
        -----
        Selection is **exact**: the label key is range-partitioned, with
        ``1..15`` reserved for selected labels and everything above for
        unselected ones, so an unselected label can never be mistaken for a
        selected one.

        Requires a canvas built with outlines enabled -- the per-label key
        lives in a render target that is only allocated then.  Without it
        the visual still gets a whole-object silhouette.
        """
        visual = self._get_visual_model(visual_id)
        if not isinstance(visual, BaseLabelsVisual):
            raise ValueError(
                "set_label_selection is only available on labels visuals; "
                f"a {type(visual).__name__} is outlined as one silhouette."
            )
        # The model, not the material: a labels material can be rebuilt
        # underneath a selection written straight to the GPU, and the
        # multiscale visual rebuilds its materials whenever the displayed
        # level shapes change.
        visual.outline_selected_labels = dict(selection)

    def _on_reslice_completed_redraw(self, event: ResliceCompletedEvent) -> None:
        """Redraw once a reslice has committed its data to the GPU.

        Fires per visual per canvas at the end of a reslice round, so a
        progressive multiscale load still averages its intermediate levels
        together -- only the settled result is guaranteed a clean frame.
        """
        self._request_draw_for_visual(event.visual_id)

    def _request_draw_for_visual(self, visual_id: UUID) -> None:
        """Ask every canvas showing *visual_id*'s scene to redraw."""
        scene_id = self._visual_to_scene.get(visual_id)
        if scene_id is None:
            return
        self._request_draw_for_scene(scene_id)

    def _request_draw_for_scene(self, scene_id: UUID) -> None:
        """Ask every canvas showing *scene_id* to redraw.

        For changes that are not attributable to one visual's appearance --
        a visual added or removed, a transform, freshly committed data.
        ``CanvasView.request_draw`` also discards the accumulation history,
        which is what these need: they all change the image, and a frame
        averaged with the previous content would show the change fading in.
        """
        self._render_manager.request_draw(scene_id)

    def on_scene_added(
        self,
        scene_id: UUID,
        callback: Callable[[SceneAddedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when *scene_id* is added.

        Parameters
        ----------
        scene_id :
            The scene to watch.
        callback :
            Called with the ``SceneAddedEvent``.
        owner_id :
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            SceneAddedEvent,
            callback,
            entity_id=scene_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_scene_removed(
        self,
        scene_id: UUID,
        callback: Callable[[SceneRemovedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when *scene_id* is removed.

        Parameters
        ----------
        scene_id :
            The scene to watch.
        callback :
            Called with the ``SceneRemovedEvent``.
        owner_id :
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            SceneRemovedEvent,
            callback,
            entity_id=scene_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_visual_added(
        self,
        visual_id: UUID,
        callback: Callable[[VisualAddedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when *visual_id* is added.

        The bus routes this event by scene, so the subscription filters on
        the event's ``visual_id`` field instead.

        Parameters
        ----------
        visual_id :
            The visual to watch.
        callback :
            Called with the ``VisualAddedEvent``.
        owner_id :
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            VisualAddedEvent,
            callback,
            entity_id=visual_id,
            entity_field="visual_id",
            owner_id=owner_id,
            weak=weak,
        )

    def on_visual_removed(
        self,
        visual_id: UUID,
        callback: Callable[[VisualRemovedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when *visual_id* is removed.

        The bus routes this event by scene, so the subscription filters on
        the event's ``visual_id`` field instead.

        Parameters
        ----------
        visual_id :
            The visual to watch.
        callback :
            Called with the ``VisualRemovedEvent``.
        owner_id :
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            VisualRemovedEvent,
            callback,
            entity_id=visual_id,
            entity_field="visual_id",
            owner_id=owner_id,
            weak=weak,
        )

    def close(self) -> None:
        """Stop loading and close every canvas this viewer owns.

        Releases the render surfaces and GPU resources held by the controller.
        Closing is explicit because the canvases are owned by the GUI backend,
        not by Python refcounting, so dropping the controller alone leaks them
        (see `CanvasView.close`).

        Cancels the interaction timers, the queued camera reslices, the chunk
        scheduler's read tasks and timers and every pick read, so a closed
        controller holds no live ``asyncio.Task``.  A read already running
        in an executor thread cannot be cancelled; close does not wait for
        it, and its result is dropped.

        Waits for paint that is being saved.  Paint that is neither saved
        nor being saved is discarded: call ``commit`` on the paint controller
        first to keep it.

        Also disconnects the psygnal bridges from the model and clears the
        event buses.  Those hold the
        controller's own handlers, and psygnal keeps them **strongly**, so a
        closed-but-connected controller stays reachable from the models it was
        watching -- and keeps reacting to them.  ``remove_visual`` and
        ``remove_scene`` already do this for what they remove; this does it for
        whatever is left.

        Safe to call more than once; the controller must not be used afterwards.
        """
        # First: a paint session that is saving needs the viewer as it is.
        for session in list(self._paint_sessions.values()):
            session._viewer_closing()
        # Then off the screen, while the canvases are still there to take out.
        for callback in list(self._close_callbacks):
            callback()
        self._close_callbacks.clear()
        # Both of these cancel rather than await: close is synchronous, so a
        # task only observes its CancelledError once the loop runs again.  What
        # is guaranteed here is that nothing stays tracked and nothing is left
        # un-cancelled -- not that everything has already stopped.
        for session in list(self._plane_gizmos.values()):
            session.close()
        self._camera_driver.close()
        self._resize_driver.close()
        self._cancel_queued_camera_reslices()
        self._replan_on_camera_end.clear()
        self._dims_driver.close()
        self._plane_interaction_driver.close()
        self._replan_on_plane_end.clear()
        self._transform_interaction_driver.close()
        self._replan_on_transform_end.clear()
        self._replan_on_dims_end.clear()
        self._dims_scrub_axes.clear()
        for task in self._store_reslice_tasks.values():
            task.cancel()
        self._store_reslice_tasks.clear()
        self._store_reslice_extent.clear()
        for task in self._surface_replan_tasks.values():
            task.cancel()
        self._surface_replan_tasks.clear()
        self._surface_replan_at.clear()
        self._render_manager.close()
        self._scene_to_canvases.clear()
        self._canvases_awaiting_fit.clear()

        for registry in (
            self._visual_psygnal_handlers,
            self._scene_psygnal_handlers,
            self._canvas_psygnal_handlers,
        ):
            for handlers in registry.values():
                for signal, handler in handlers:
                    # A signal whose model is already gone, or a handler
                    # disconnected by an earlier remove_*, is not an error here.
                    with suppress(Exception):
                        signal.disconnect(handler)
            registry.clear()
        for overlay_id in list(self._overlays):
            with suppress(Exception):
                self._forget_overlay(overlay_id)
        for signal, handler in self._store_psygnal_handlers.values():
            with suppress(Exception):
                signal.disconnect(handler)
        self._store_psygnal_handlers.clear()

        # The buses hold strong references to every handler subscribed to
        # them -- render visuals, widgets, and the controller's own methods --
        # so dropping the controller without this leaves that whole graph
        # reachable through them.
        self._outgoing_events.clear()
        self._incoming_events.clear()
        # clear() skips the on_remove cleanups, so drop the pick state they
        # would have kept in step.
        self._pick_subscriptions.clear()
        self._pick_event_counts.clear()

    def on_section_changed(
        self,
        visual_id: UUID,
        callback: Callable[[MeshSectionChangedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a mesh's section config changes.

        Parameters
        ----------
        visual_id :
            The mesh visual to watch.
        callback :
            Called with the ``MeshSectionChangedEvent``: ``source_id`` for
            echo filtering, ``field_name`` and ``new_value``.
        owner_id :
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            MeshSectionChangedEvent,
            callback,
            entity_id=visual_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_plane_gizmo_changed(
        self,
        canvas_id: UUID,
        callback: Callable[[PlaneGizmoChangedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a canvas's plane gizmo changes.

        Parameters
        ----------
        canvas_id :
            The canvas to watch.
        callback :
            Called with the ``PlaneGizmoChangedEvent``: the visual, the
            kind (``"clipping"`` or ``"render"``) and the plane the
            canvas's gizmo is now on, or ``None`` for all three when it has
            none.
        owner_id :
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            PlaneGizmoChangedEvent,
            callback,
            entity_id=canvas_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_plane_interaction(
        self,
        visual_id: UUID,
        callback: Callable[[PlaneInteractionEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a plane drag starts or ends.

        Covers the visual's clipping planes and its render planes.

        Parameters
        ----------
        visual_id :
            The visual to watch.
        callback :
            Called with the ``PlaneInteractionEvent`` on each start and
            end.
        owner_id :
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            PlaneInteractionEvent,
            callback,
            entity_id=visual_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_clipping_planes_changed(
        self,
        visual_id: UUID,
        callback: Callable[[ClippingPlanesChangedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a visual's clipping planes change.

        Parameters
        ----------
        visual_id :
            The visual to watch.
        callback :
            Called with the ``ClippingPlanesChangedEvent``: ``source_id``
            for echo filtering, and ``clipping_planes``, the complete new
            tuple.
        owner_id :
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            ClippingPlanesChangedEvent,
            callback,
            entity_id=visual_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_render_planes_changed(
        self,
        visual_id: UUID,
        callback: Callable[[RenderPlanesChangedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a visual's render planes change.

        Parameters
        ----------
        visual_id :
            The visual to watch.
        callback :
            Called with the ``RenderPlanesChangedEvent``: ``source_id`` for
            echo filtering, and ``render_planes``, the complete new tuple.
        owner_id :
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            RenderPlanesChangedEvent,
            callback,
            entity_id=visual_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_lod_config_changed(
        self,
        visual_id: UUID,
        callback: Callable[[LodConfigChangedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a multiscale mesh's lod config changes.

        Parameters
        ----------
        visual_id :
            The multiscale mesh visual to watch.
        callback :
            Called with the ``LodConfigChangedEvent``: ``source_id`` for
            echo filtering, and ``lod``, the complete new config.
        owner_id :
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            LodConfigChangedEvent,
            callback,
            entity_id=visual_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_aabb_changed(
        self,
        visual_id: UUID,
        callback: Callable[[AABBChangedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired whenever the AABB params of *visual_id* change.

        The callback receives the full ``AABBChangedEvent``, which includes
        ``source_id`` for echo-filtering, ``field_name``, and ``new_value``.

        Parameters
        ----------
        visual_id :
            The visual to watch.
        callback :
            Called with the ``AABBChangedEvent`` on each AABB change.
        owner_id :
            UUID under which this subscription is registered.  Pass the
            caller's own UUID so ``unsubscribe_owner(owner_id)`` removes it
            during teardown.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            AABBChangedEvent,
            callback,
            entity_id=visual_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_reslice_started(
        self,
        scene_id: UUID,
        callback: Callable[[ResliceStartedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a reslice cycle begins for *scene_id*.

        Useful for showing a loading indicator.  Fired once per reslice
        submission, before any async data fetching starts.

        Parameters
        ----------
        scene_id :
            The scene to watch.
        callback :
            Called with the ``ResliceStartedEvent``.
        owner_id :
            UUID under which this subscription is registered.  Pass the
            caller's own UUID so ``unsubscribe_owner(owner_id)`` removes it
            during teardown.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            ResliceStartedEvent,
            callback,
            entity_id=scene_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_reslice_completed(
        self,
        visual_id: UUID,
        callback: Callable[[ResliceCompletedEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a reslice cycle completes for *visual_id*.

        Useful for hiding a loading indicator.  Fired once per visual per
        reslice cycle, after all bricks/tiles in the batch are committed.

        Parameters
        ----------
        visual_id :
            The visual to watch.
        callback :
            Called with the ``ResliceCompletedEvent``.
        owner_id :
            UUID under which this subscription is registered.  Pass the
            caller's own UUID so ``unsubscribe_owner(owner_id)`` removes it
            during teardown.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            ResliceCompletedEvent,
            callback,
            entity_id=visual_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_reslice_progress(
        self,
        visual_id: UUID,
        callback: Callable[[ResliceProgressEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired as a multiscale visual's data loads.

        Fired at most once per event-loop iteration: after each plan, each
        frame that commits the visual's data, a read given up, or an
        invalidation.  ``event.progress`` is a
        `LoadingProgress`.  Only multiscale visuals
        load progressively; others never fire it.

        Parameters
        ----------
        visual_id :
            The visual to watch.
        callback :
            Called with the ``ResliceProgressEvent``.
        owner_id :
            UUID under which this subscription is registered, for
            ``unsubscribe_owner(owner_id)``.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            ResliceProgressEvent,
            callback,
            entity_id=visual_id,
            owner_id=owner_id,
            weak=weak,
        )

    def on_backstop_complete(
        self,
        visual_id: UUID,
        callback: Callable[[BackstopCompleteEvent], None],
        *,
        owner_id: UUID,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback fired when a multiscale visual's backstop is loaded.

        From then on the view shows the current slice everywhere, possibly
        blurry, while finer data keeps loading.  Fired once per plan.

        Parameters
        ----------
        visual_id :
            The visual to watch.
        callback :
            Called with the ``BackstopCompleteEvent``.
        owner_id :
            UUID under which this subscription is registered, for
            ``unsubscribe_owner(owner_id)``.
        weak :
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.
        """
        return self._outgoing_events.subscribe(
            BackstopCompleteEvent,
            callback,
            entity_id=visual_id,
            owner_id=owner_id,
            weak=weak,
        )

    def loading_progress(self, visual_id: UUID) -> LoadingProgress | None:
        """A multiscale visual's current loading progress.

        The same counts the latest ``ResliceProgressEvent`` carried, read
        now.  ``None`` for a visual that is not multiscale, or that has not
        been planned yet (or draws nothing).

        Parameters
        ----------
        visual_id :
            The visual.

        Returns
        -------
        LoadingProgress or None
        """
        return self._render_manager.loading_progress(visual_id)

    def on_scene_ready(
        self,
        scene_id: UUID,
        callback: Callable[[], None],
        *,
        owner_id: UUID | None = None,
    ) -> SubscriptionHandle:
        """Reslice *scene_id* and fire *callback* once all its data is on the GPU.

        This triggers a reslice of every visual in the scene and invokes
        *callback* exactly once, after all visuals loaded by that reslice have
        committed to the GPU across every attached canvas.  Visuals with no
        data in the current view (frustum-culled, empty slab, or hidden) do not
        delay the callback.  A reslice of the scene that starts before the
        callback fires (a camera move, a dims change) adds its visuals to the
        wait, and a visual removed while it loads stops counting.  Removing
        the scene cancels the callback.

        Unlike `on_reslice_completed` (which fires per-visual on every
        cycle), this is a scene-level, one-shot readiness signal — the right
        hook for a screenshot or for hiding a startup spinner once a mixed
        scene of multiscale images, in-memory images, and geometry has fully
        loaded.  A camera fit does not need to wait for it: `fit_camera`
        measures the stores, so fit first and the reslice this starts
        plans from the fitted view.

        Parameters
        ----------
        scene_id : UUID
            ID of the scene to reslice and watch.
        callback : Callable[[], None]
            Zero-argument callback fired once the scene's data is resident.
        owner_id : UUID or None
            Owner under which the temporary subscriptions are registered;
            `unsubscribe_owner` with it cancels the callback too.  Defaults
            to the controller's own id.

        Returns
        -------
        SubscriptionHandle
            Active until *callback* fires.  Its ``unsubscribe()`` cancels the
            callback; the reslice itself still runs.  Already inactive when
            the scene had nothing to load and *callback* ran before this
            returned.
        """
        return self._notify_when_resliced(
            scene_id,
            callback,
            owner_id or self._id,
            lambda: self.reslice_scene(scene_id),
        )

    def on_canvas_connected(
        self,
        canvas_id: UUID,
        callback: Callable[[], None],
        *,
        owner_id: UUID | None = None,
    ) -> SubscriptionHandle:
        """Fire *callback* once *canvas_id*'s front end is live and able to draw.

        The weaker, earlier sibling of `on_canvas_first_frame`: it says
        the canvas *can* render, not that it *has*.  On Qt the two nearly
        coincide; on the anywidget backend the canvas exists in Python long
        before the browser mounts it, and a frame may never arrive at all --
        so work that only needs a usable canvas should wait on this instead.

        Fires immediately if the canvas has already connected.

        Parameters
        ----------
        canvas_id : UUID
            ID of the canvas to watch.
        callback : Callable[[], None]
            Zero-argument callback, fired once.
        owner_id : UUID or None
            Owner for the temporary subscription.  Defaults to the
            controller's own id.

        Returns
        -------
        SubscriptionHandle
            Active until *callback* fires; its ``unsubscribe()`` cancels the
            callback.  Already inactive when the canvas was connected and
            *callback* ran before this returned.
        """
        canvas_view = self._render_manager._canvases.get(canvas_id)
        if canvas_view is not None and canvas_view.connected:
            callback()
            # Never registered, so it reads as inactive.
            return SubscriptionHandle(self._outgoing_events)

        state: dict[str, Any] = {"fired": False, "handle": None}

        def _on_connected(event: CanvasConnectedEvent) -> None:
            if state["fired"]:
                return
            state["fired"] = True
            if state["handle"] is not None:
                self._outgoing_events.unsubscribe(state["handle"])
            callback()

        state["handle"] = self._outgoing_events.subscribe(
            CanvasConnectedEvent,
            _on_connected,
            entity_id=canvas_id,
            owner_id=owner_id or self._id,
        )
        return state["handle"]

    def on_canvas_first_frame(
        self,
        canvas_id: UUID,
        callback: Callable[[], None],
        *,
        owner_id: UUID | None = None,
    ) -> SubscriptionHandle:
        """Fire *callback* once *canvas_id* has rendered its first frame.

        The first rendered frame guarantees the canvas has reached its final
        logical size and its camera matrix has been applied — the precondition
        for fitting the camera and computing view-dependent (multiscale) slice
        requests at the correct level of detail.  This is a timer-free
        replacement for deferring startup work with ``QTimer.singleShot(0)``.

        A draw is requested immediately so the frame is guaranteed to arrive
        whether or not the event loop is already running.

        Parameters
        ----------
        canvas_id : UUID
            ID of the canvas to watch.
        callback : Callable[[], None]
            Zero-argument callback fired once, on the first frame.
        owner_id : UUID or None
            Owner under which the temporary subscription is registered.
            Defaults to the controller's own id.

        Returns
        -------
        SubscriptionHandle
            Active until *callback* fires; its ``unsubscribe()`` cancels the
            callback.
        """
        owner = owner_id or self._id
        state: dict[str, Any] = {"fired": False, "handle": None}

        def _on_frame(event: FrameRenderedEvent) -> None:
            if state["fired"]:
                return
            state["fired"] = True
            if state["handle"] is not None:
                self._outgoing_events.unsubscribe(state["handle"])
            callback()

        state["handle"] = self._outgoing_events.subscribe(
            FrameRenderedEvent,
            _on_frame,
            entity_id=canvas_id,
            owner_id=owner,
        )

        # Request a draw so a FrameRenderedEvent is guaranteed to be emitted.
        canvas_view = self._render_manager._canvases.get(canvas_id)
        if canvas_view is not None:
            canvas_view.request_draw()
        return state["handle"]

    def subscribe(
        self,
        event_type: type,
        callback: Callable[[Any], None],
        *,
        owner_id: UUID,
        entity_id: UUID | None = None,
        weak: bool = False,
    ) -> SubscriptionHandle:
        """Register a callback for any event the controller emits.

        The general form of the ``on_*`` methods, for the events that have
        none (``TransformChangedEvent``, ``BackgroundChangedEvent``,
        ``CanvasSizeChangedEvent``, ...).  An ``on_*`` method, where there is
        one, is the same subscription with the entity id named.

        Parameters
        ----------
        event_type : type
            An event class from ``cellier.events``.
        callback : Callable
            Called with each event of that type.
        owner_id : UUID
            UUID under which this subscription is registered, so
            `unsubscribe_owner` removes it with the rest of the owner's.
        entity_id : UUID or None
            Only events whose routing key equals this id reach *callback*.
            Each event class names its routing key (a ``scene_id``,
            ``visual_id``, ``canvas_id``, ...).  ``None`` (the default)
            receives every event of the type.
        weak : bool
            If True, hold only a weak reference to *callback*.

        Returns
        -------
        SubscriptionHandle
            Call its ``unsubscribe()`` to remove this subscription.

        Raises
        ------
        TypeError
            If *event_type* is a pick event (use `on_pick`, which also
            turns pick extraction on), an ``*UpdateEvent`` or anything else
            the controller does not emit.
        ValueError
            If *entity_id* is given for an event type with no routing key
            (``RenderConfigChangedEvent``: filter on its ``section``).
        """
        import typing

        from cellier.events._bus import _ENTITY_FIELD
        from cellier.events._events import CellierEventTypes

        if event_type in PICK_EVENT_TYPES:
            raise TypeError(
                f"Subscribe to {event_type.__name__} with on_pick, which also "
                "turns pick extraction on for the canvas."
            )
        if event_type not in typing.get_args(CellierEventTypes):
            name = getattr(event_type, "__name__", repr(event_type))
            raise TypeError(
                f"{name} is not an event the controller emits.  An "
                "*UpdateEvent is a request: emit it on incoming_events."
            )
        if entity_id is not None and event_type not in _ENTITY_FIELD:
            raise ValueError(
                f"{event_type.__name__} has no routing key, so it cannot be "
                "filtered by entity_id; pass entity_id=None."
            )
        return self._outgoing_events.subscribe(
            event_type,
            callback,
            entity_id=entity_id,
            owner_id=owner_id,
            weak=weak,
        )

    def get_subscribers(
        self, event_type: type, *, entity_id: UUID | None = None
    ) -> list[SubscriberInfo]:
        """List who is subscribed to an event the controller emits.

        For debugging: the controller's own handlers, render visuals and
        widgets show up alongside your callbacks.  See
        ``EventBus.get_subscribers``, which this reads from.

        Parameters
        ----------
        event_type : type
            The event class, e.g. ``DimsChangedEvent``.
        entity_id : UUID or None
            Only the subscriptions that would fire for this entity's events:
            those scoped to it and the unscoped ones.  ``None`` lists all.

        Returns
        -------
        list[SubscriberInfo]
            One entry per subscription, in registration order.
        """
        return self._outgoing_events.get_subscribers(event_type, entity_id=entity_id)

    def unsubscribe(self, handle: SubscriptionHandle) -> None:
        """Remove one subscription made by any ``on_*`` method.

        The same as ``handle.unsubscribe()``.  Does nothing when the
        subscription was already removed.

        Parameters
        ----------
        handle : SubscriptionHandle
            The handle an ``on_*`` method returned.
        """
        handle.unsubscribe()

    def unsubscribe_owner(self, owner_id: UUID) -> None:
        """Remove all event subscriptions registered under *owner_id*.

        GUI widgets should call this from their Qt ``closeEvent`` or
        ``destroyed`` signal handler to deterministically clean up their
        bus subscriptions.  To remove one subscription, use its handle's
        ``unsubscribe()`` (or `unsubscribe`).

        Parameters
        ----------
        owner_id :
            The UUID used as ``owner_id`` when the subscriptions were
            registered (for a widget wired by `connect_widget`, its
            ``widget_id``).
        """
        self._outgoing_events.unsubscribe_all(owner_id)

    def connect_widget(
        self,
        widget: WidgetView,
        *,
        subscription_specs: list[SubscriptionSpec] | None = None,
    ) -> None:
        """Wire a widget's signals to the controller and register its subscriptions.

        Widgets declare their intent through two psygnal signals and an optional
        list of ``SubscriptionSpec`` objects, so they never import or hold a
        reference to ``CellierController``.

        The caller builds the widget and passes the specs, usually
        ``widget.subscription_specs()``.

        Parameters
        ----------
        widget : WidgetView
            Any object exposing:

            * ``widget.widget_id``: a ``UUID`` identifying the widget.  The
              widget passes it as ``source_id`` on its changes, and it is
              the ``owner_id`` of the widget's subscriptions.
            * ``widget.changed``: a psygnal ``Signal`` that emits an
              ``*UpdateEvent`` when the user changes a value.  Connected to
              ``incoming_events.emit``.
            * ``widget.closed``: a psygnal ``Signal`` (no arguments) emitted
              when the widget is closed.  Removes every subscription
              registered for the widget (`unsubscribe_owner`).

        subscription_specs : list[SubscriptionSpec] or None
            The changed events the widget wants to receive, each registered
            with ``widget.widget_id`` as its owner.  Pass ``None`` (or omit the
            argument) for a widget that only sends requests.
        """
        widget.changed.connect(self._incoming_events.emit)
        owner_id = widget.widget_id
        widget.closed.connect(lambda: self.unsubscribe_owner(owner_id))
        for spec in subscription_specs or []:
            self._outgoing_events.subscribe(
                spec.event_type,
                spec.handler,
                entity_id=spec.entity_id,
                owner_id=owner_id,
                weak=spec.weak,
            )
