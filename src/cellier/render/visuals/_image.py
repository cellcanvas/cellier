"""GFXMultiscaleImageVisual -- render-layer visual for multiscale images."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pygfx as gfx

from cellier._weak_callback import weak_callback
from cellier.render._backstop import (
    backstop_bricks_3d,
    backstop_level,
    backstop_tiles_2d,
)
from cellier.render._clipping import (
    ClippingPlanesMixin,
    data_half_space_rows,
    drawn_materials,
)
from cellier.render._frustum import (
    bricks_in_frustum,
    frustum_planes_from_corners,
)
from cellier.render._gpu_lifetime import destroy_textures
from cellier.render._level_mapping import base_cell_range
from cellier.render._level_of_detail import (
    build_level_grids,
    cull_masks,
    orthographic_voxels_per_pixel,
    select_forced_level,
    select_level_orthographic,
    select_levels_from_cache,
    sort_bricks_by_distance,
)
from cellier.render._level_of_detail_2d import (
    build_tile_grids_2d,
    half_plane_cull_2d,
    select_lod_2d,
    sort_tiles_by_distance_2d,
    viewport_cull_2d,
)
from cellier.render._node_transform import set_node_matrix
from cellier.render._pick_layout import (
    PickBitLayout,
    pick_bit_layout,
    warn_if_pick_over_budget,
)
from cellier.render._plane_planning import (
    PlanePlanning,
    build_plane_planning,
    plan_plane_bricks,
    plane_cull_masks,
)
from cellier.render._render_planes import RenderPlanesMixin, SlabSettings
from cellier.render._spaces import (
    RenderSpaces,
    affine_for_node,
    axis_correspondence,
    cellier_to_pygfx_order,
    node_follows_slice,
    node_matrix,
    node_transform,
    pygfx_to_cellier_order,
    select_axes,
    swap_axes,
    visual_to_data_transform,
)
from cellier.render.block_cache import (
    BlockCache3D,
    compute_block_cache_parameters_3d,
)
from cellier.render.block_cache._block_cache_2d import BlockCache2D
from cellier.render.block_cache._cache_parameters_2d import (
    TILE_BORDER_2D,
    compute_block_cache_parameters_2d,
)
from cellier.render.lut_indirection import BlockLayout3D, LutIndirectionManager3D
from cellier.render.lut_indirection._layout_2d import BlockLayout2D
from cellier.render.lut_indirection._lut_buffers_2d import (
    build_block_scales_buffer_2d,
    build_lut_params_buffer_2d,
)
from cellier.render.lut_indirection._lut_indirection_manager_2d import (
    LutIndirectionManager2D,
)
from cellier.render.scheduling import ChunkClass, DesiredSet, PlanMode
from cellier.render.shaders._block_image import ImageBlockMaterial
from cellier.render.shaders._multiscale_volume_brick import (
    MultiscaleVolumeBrickMaterial,
    _norm_to_data_params,
    build_brick_scales_buffer,
    build_vol_params_buffer,
    compute_normalized_size,
    norm_full_extent_box,
)
from cellier.render.visuals._chunked import (
    backstop_cap_for,
    desired_bricks,
    log_backstop_cap_once,
    log_intermediate_cap_once,
    make_residency_2d,
    make_residency_3d,
    max_target_bricks,
    viewport_2d,
    viewport_prism,
)
from cellier.render.visuals._drawn_level import DrawnLevels
from cellier.render.visuals._image_memory import (
    _box_wireframe_positions,
    _make_aabb_line,
    _make_colormap,
    _rect_wireframe_positions,
)
from cellier.render.visuals._pick import (
    multiscale_image_data_coordinate,
    multiscale_volume_data_coordinate,
)
from cellier.render.visuals._slicing import (
    axis_selections_from_box,
    image_plane_selection,
)
from cellier.transform import SliceAlignment, classify_view, effective_transform
from cellier.visuals._image_memory import effective_transparency_mode
from cellier.visuals._render_plane import PLANE_RENDER_MODE

if TYPE_CHECKING:
    from uuid import UUID

    from pygfx.resources import Buffer

    from cellier.events._events import (
        AABBChangedEvent,
        AppearanceChangedEvent,
        ChannelAppearanceChangedEvent,
        DataStoreContentsChangedEvent,
        DataStoreMetadataChangedEvent,
        ImageCompositeChangedEvent,
        PickWriteChangedEvent,
        SingleAppearanceChangedEvent,
        TransformChangedEvent,
        VisualVisibilityChangedEvent,
    )
    from cellier.render._requests import ReslicingRequest
    from cellier.render._scene_config import VisualRenderConfig
    from cellier.render.block_cache._image_residency import (
        ImageResidency2D,
        ImageResidency3D,
    )
    from cellier.transform import AffineTransform, BaseTransform
    from cellier.visuals._image import MultiscaleImageVisual
    from cellier.visuals._loading import ProgressiveLoadingConfig

# Importing this module registers the shader class with pygfx via the
# @register_wgpu_render_function decorator.
import cellier.render.shaders._multiscale_volume_brick as _brick_reg  # noqa: F401

#: How far past a sample position each image path reads, in level-k voxels,
#: at the default ``ray_steps_per_voxel``: the brick-rule padding warning
#: subtracts it from the ghost border.  3D: the gradient probe (+-1.5)
#: outreaches one bisection step (1 at K = 1); 2D: linear filtering.
_IMAGE_SAMPLING_MARGIN_3D = 1.5
_IMAGE_SAMPLING_MARGIN_2D = 0.5


class NormSizedVolume(gfx.Volume):
    """gfx.Volume subclass with a norm_size-aware bounding box.

    The standard gfx.Volume derives its local bounding box from the proxy
    texture dimensions, which for a 2x2x2 dummy produces a box that has
    nothing to do with the data.  This subclass
    overrides get_bounding_box() to return the full voxel-extent box in
    normalized local space, i.e. the box that maps (via the node's
    norm->world matrix) to data ``[-0.5, N-0.5]`` so the corners sit on the
    *outer edges* of the boundary voxels (see ``norm_full_extent_box``).
    """

    def __init__(
        self,
        geometry,
        material,
        *,
        norm_size: np.ndarray | None = None,
        dataset_size: np.ndarray | None = None,
        **kwargs,
    ):
        super().__init__(geometry, material, **kwargs)
        self._norm_size: np.ndarray | None = (
            np.asarray(norm_size, dtype=np.float64) if norm_size is not None else None
        )
        # Voxel counts are constant across transform changes, so store once.
        self._dataset_size: np.ndarray | None = (
            np.asarray(dataset_size, dtype=np.float64)
            if dataset_size is not None
            else None
        )
        # The layout the brick shader writes the pick position with: the
        # visual builds this node after writing its ``u_vol_params`` from the
        # same dataset_size (``build_vol_params_buffer``).
        self.pick_layout: PickBitLayout | None = (
            pick_bit_layout(self._dataset_size)
            if self._dataset_size is not None
            else None
        )

    def update_norm_size(self, norm_size: np.ndarray) -> None:
        """Update the bounding box extents after a transform change."""
        self._norm_size = np.asarray(norm_size, dtype=np.float64)

    def get_bounding_box(self) -> np.ndarray | None:
        if self._norm_size is None or self._dataset_size is None:
            return super().get_bounding_box()
        return norm_full_extent_box(self._dataset_size, self._norm_size)

    def _wgpu_get_pick_info(self, pick_value: int) -> dict:
        """Decode the pick position the brick shader wrote.

        The inherited ``gfx.Volume._wgpu_get_pick_info`` normalises by
        ``tex.size`` (the 2x2x2 proxy), which destroys all positional
        information.  The brick shader instead writes three fields after the
        20-bit object id, laid out by ``pick_layout``
        (`cellier.render._pick_layout`, cellier.pick_encoding.wgsl): each the
        continuous level-0 voxel position in steps of ``2 ** -frac_bits``.
        This reads them back as step centres and converts them to centred
        normalised object space using ``self._norm_size``.

        The layout is this node's own, fixed when it was built: a change of
        the dataset size builds a new node.  The pick buffer names the node
        that drew each pixel, so a pick read after such a change, before the
        next frame, still decodes with the layout its frame was drawn with.

        Returns a dict with keys ``"world_object"``, ``"voxel_pos"`` and
        ``"norm_pos"``.  ``"voxel_pos"`` is the continuous level-0 voxel
        position in pygfx ``(x, y, z)`` order (voxel ``i`` spans
        ``[i, i + 1)``), inside this node's dataset size.  ``"norm_pos"`` is
        the same point in centred normalised object space (the space
        ``u_wobject.world_transform`` acts on).  Both are absent when the node
        has no dataset size to decode with.  ``"index"`` is intentionally
        absent so callers cannot accidentally use the wrong decode path.
        """
        from pygfx.utils import unpack_bitfield

        layout = self.pick_layout
        if layout is None:
            return {"world_object": self}
        w = layout.widths
        values = unpack_bitfield(pick_value, wobject_id=20, x=w[0], y=w[1], z=w[2])
        voxel = layout.decode([values["x"], values["y"], values["z"]])
        n = voxel / np.asarray(layout.dataset_size, dtype=np.float64)
        norm_size = self._norm_size if self._norm_size is not None else np.ones(3)
        px, py, pz = ((n - 0.5) * norm_size).tolist()
        return {
            "world_object": self,
            "voxel_pos": tuple(voxel.tolist()),
            "norm_pos": (px, py, pz),
        }


def _level_scale_and_translation(
    level_transforms: list[AffineTransform],
    fetch_axes: tuple[int, ...],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per-axis scale and translation of each level, over the fetch axes.

    ``level_transforms`` are **full rank**: one per level, mapping level-k
    voxel coordinates to level-0, over every data axis.  *fetch_axes* names
    the ascending data axes the brick grid is built over, and the vectors come
    back in that order -- which is the order the fetched array carries
    (`_fetch_order`).  Callers that feed these into shader-space
    geometry must reverse the local axis order via ``swap_axes`` first.

    The axis selection happens here rather than in a rank-reduced transform: a
    transform names its endpoints and cannot be rank-reduced without minting
    two coordinate systems that describe nothing.

    Parameters
    ----------
    level_transforms : list[AffineTransform]
        Full-rank per-level transforms, level-k voxel to level-0 voxel.
    fetch_axes : tuple[int, ...]
        The data axes to read, ascending.

    Returns
    -------
    scale_vecs : list[np.ndarray]
        ``(len(fetch_axes),)`` per level -- the diagonal entry per axis.
    translation_vecs : list[np.ndarray]
        ``(len(fetch_axes),)`` per level -- the translation entry per axis.
    """
    scale_vecs: list[np.ndarray] = []
    translation_vecs: list[np.ndarray] = []
    for transform in level_transforms:
        matrix = np.asarray(transform.matrix, dtype=np.float64)
        rank = matrix.shape[0] - 1
        scale_vecs.append(
            np.array([matrix[axis, axis] for axis in fetch_axes], dtype=np.float64)
        )
        translation_vecs.append(
            np.array([matrix[axis, rank] for axis in fetch_axes], dtype=np.float64)
        )
    return scale_vecs, translation_vecs


# ---------------------------------------------------------------------------
# Brick-shader transform helpers
# ---------------------------------------------------------------------------


def _brick_max_image(data: np.ndarray) -> float:
    """An image brick's MIP early-out value: its maximum."""
    return float(np.max(data)) if data.size else 0.0


def _norm_to_data_params_for(
    spaces: RenderSpaces, dataset_size: np.ndarray, norm_size: np.ndarray
) -> tuple[dict[int, float], dict[int, float]]:
    """The 3D node's ``visual -> data`` factors, keyed by data axis.

    The 3D node's geometry is a proxy box in **normalized** space, not in
    voxel indices, which is what ``VisualCoordinateSystem`` names.  Its
    transform into data space, ``norm_to_data``, follows from the box:
    the box ``[-norm/2, +norm/2]`` spans the voxel extent
    ``[-0.5, N - 0.5]``, so the scale is ``dataset_size / norm_size`` and
    the translation ``0.5 * dataset_size - 0.5``.  The ``-0.5`` is the
    existing centre-at-integer convention, unchanged.

    ``dataset_size`` and ``norm_size`` are in shader ``(x, y, z)`` order while
    the retained axes are ascending data axes, so the two are zipped in
    reverse.

    Parameters
    ----------
    spaces : RenderSpaces
        The systems this visual is placed with.
    dataset_size : np.ndarray
        Finest-level voxel counts in shader order.
    norm_size : np.ndarray
        Normalized physical extent in shader order.

    Returns
    -------
    tuple[dict[int, float], dict[int, float]]
        ``(scale, translation)``, both keyed by data axis.
    """
    scale_xyz, offset_xyz = _norm_to_data_params(dataset_size, norm_size)
    retained = spaces.retained_axes
    last = len(retained) - 1
    scale = {
        axis: float(scale_xyz[last - index]) for index, axis in enumerate(retained)
    }
    translation = {
        axis: float(offset_xyz[last - index]) for index, axis in enumerate(retained)
    }
    return scale, translation


def _general_displayed_submatrix(
    affine: AffineTransform, displayed_axes: tuple[int, ...]
) -> np.ndarray:
    """``_displayed_submatrix`` off the axis-aligned branch.

    Rows are the displayed world axes in display order; columns are the
    retained data axes ascending (``_displayed_linear_block``); the last
    column is the translation with every collapsed data axis at zero.  The
    2D planners read only the linear block, for the LOD.
    Float32, as the axis-aligned branch.
    """
    block = _displayed_linear_block(affine, displayed_axes)
    n = len(displayed_axes)
    if block.shape != (n, n):
        raise ValueError(
            f"World axes {tuple(displayed_axes)} are displayed but this "
            f"visual retains {block.shape[1]} data axes in that view, so "
            f"there is no square displayed block to plan with."
        )
    translation = np.asarray(affine.translation, dtype=np.float64)
    matrix = np.eye(n + 1, dtype=np.float64)
    matrix[:n, :n] = block
    matrix[:n, n] = translation[list(displayed_axes)]
    return matrix.astype(np.float32)


def _displayed_submatrix(
    transform: AffineTransform, displayed_axes: tuple[int, ...]
) -> np.ndarray:
    """The square displayed-axes block of a ``data -> world`` transform.

    The 2D planners (the image slot's and the multiscale labels' ``_view_2d``)
    read its linear block for the LOD's voxels per world unit
    (``_world_to_voxel_scale_2d``).  The camera and the viewport are pulled
    back by ``_to_level0_displayed`` instead, which carries the slice
    position; the translation column here holds the collapsed axes at zero.
    The block is narrowed to **float32**, as those callers expect.

    Row ``i`` is world axis ``displayed_axes[i]``, column ``j`` is the data
    axis that feeds world axis ``displayed_axes[j]``.  Unlike a plain sub-block
    read it does not read the homogeneous row when the ranks disagree -- it
    raises instead.

    Parameters
    ----------
    transform : AffineTransform
        The ``data -> world`` transform.
    displayed_axes : tuple[int, ...]
        The displayed **world** axes, in display order.

    Returns
    -------
    np.ndarray
        A square ``(n + 1, n + 1)`` homogeneous **float32** matrix, where
        ``n`` is ``len(displayed_axes)``.

    Raises
    ------
    ValueError
        If a displayed world axis has no data axis feeding it.
    """
    # Read the snapped matrix, as the classifier does.
    transform = effective_transform(transform)
    # ``.linear`` / ``.translation`` exist only on ``AffineTransform``; a
    # ``ByDimensionTransform`` (any visual sharing the time-axis leaf) has
    # neither.  Restricting to the displayed axes first gives back a plain
    # affine with world-axis numbering intact -- see
    # ``_restricted_affine_for_display``.  A no-op, and no behaviour change,
    # for the already-affine transforms every caller here was written
    # against.
    affine = _restricted_affine_for_display(transform, displayed_axes)
    if not _is_axis_aligned_view(transform, displayed_axes):
        # No data axis pairs with a displayed world axis: the block is read
        # whole, columns the retained data axes ascending (fetch order),
        # which is what every caller indexes its data by.
        return _general_displayed_submatrix(affine, displayed_axes)
    correspondence = axis_correspondence(affine)
    world_to_data = {world: data for data, world in correspondence.items()}
    linear = np.asarray(affine.linear)
    translation = np.asarray(affine.translation)
    missing = [axis for axis in displayed_axes if axis not in world_to_data]
    if missing:
        raise ValueError(
            f"World axes {missing} are displayed but no data axis of this "
            f"visual maps to them, so it has no extent along them."
        )
    n = len(displayed_axes)
    matrix = np.eye(n + 1, dtype=np.float64)
    for column, world_axis in enumerate(displayed_axes):
        data_axis = world_to_data[world_axis]
        for row, out_axis in enumerate(displayed_axes):
            matrix[row, column] = linear[out_axis, data_axis]
    for row, out_axis in enumerate(displayed_axes):
        matrix[row, n] = translation[out_axis]
    return matrix.astype(np.float32)


def _restricted_affine_for_display(
    transform: AffineTransform, displayed_axes: tuple[int, ...]
) -> AffineTransform:
    """The transform's affine form once every non-displayed axis is fixed.

    ``.linear`` / ``.translation`` exist only on ``AffineTransform``.  A
    ``ByDimensionTransform`` -- which is what any visual sharing a
    ``NonUniformAxisTransform`` time axis carries, broadcast or not -- has
    neither, even when every block it actually holds is affine.  Reading
    ``.linear`` off it directly fails for the plain reason that there is no
    matrix to read yet.

    The approach is the node matrix's, where the GPU still needs a matrix:
    every data axis this transform does *not* map to a displayed world axis
    is pinned via ``restrict`` -- the container's job, since it evaluates a
    fully-fixed non-affine block to a constant rather than delegating to the
    block's own ``restrict`` -- and what remains is asked for its affine
    form.  The value each axis is pinned to does not matter for the *scale*
    this is used to compute: an axis that feeds no displayed axis
    contributes only to translation, so ``0.0`` is as good as the real slice
    position.

    A transform that is already affine is returned unchanged.

    Parameters
    ----------
    transform : AffineTransform
        The visual's ``data -> world`` transform, of any concrete type.
    displayed_axes : tuple[int, ...]
        The displayed **world** axes.

    Returns
    -------
    AffineTransform
        Ready for ``.linear`` / ``.translation`` / ``axis_correspondence``,
        the last of which now answers in the restricted transform's own
        (renumbered) data-axis indices -- exactly what every caller here
        already re-derives via ``axis_correspondence`` rather than assuming.

    Raises
    ------
    NonAffineTransformError
        If a non-affine block reaches a *displayed* axis.  There is no
        matrix that expresses that, which is the honest outcome.
    """
    # Read the snapped matrix, as the classifier does.
    transform = effective_transform(transform)
    from cellier.transform import AffineTransform as _AffineTransform
    from cellier.transform import NonAffineTransformError

    if isinstance(transform, _AffineTransform):
        return transform
    if _is_axis_aligned_view(transform, displayed_axes):
        correspondence = axis_correspondence(transform)
        displayed_set = set(displayed_axes)
        fixed = {
            data_axis: 0.0
            for data_axis, world_axis in correspondence.items()
            if world_axis not in displayed_set
        }
    else:
        # Rotated or sheared: pin every data axis that feeds no displayed
        # world axis.  Renumbering keeps the rest ascending.
        feeding = set(transform.data_axes_feeding(displayed_axes))
        fixed = {
            axis: 0.0 for axis in range(transform.input_ndim) if axis not in feeding
        }
    affine = transform.restrict(fixed).to_affine()
    if affine is None:
        raise NonAffineTransformError(
            f"{type(transform).__name__} has a non-affine block reaching a "
            f"displayed axis (world axes {displayed_axes}); there is no "
            f"matrix for the multiscale brick shader to use.  Only a "
            f"collapsed (sliced) axis may be non-affine."
        )
    return affine


def _is_axis_aligned_view(
    transform: BaseTransform | None, displayed_axes: tuple[int, ...]
) -> bool:
    """Whether *transform* is ``AXIS_ALIGNED`` in the view of *displayed_axes*.

    The branch every placement helper here takes: the axis-aligned branch
    runs the expression it always ran, bit for bit, and only the other
    alignments take the general one.  An unplaced visual (``None``) counts
    as axis-aligned.
    """
    if transform is None:
        return True
    try:
        classification = classify_view(transform, displayed_axes)
    except ValueError:
        # Displayed axes the transform has no rows for: the axis-aligned
        # branch raises the explanation callers expect.
        return True
    if classification.alignment is not SliceAlignment.AXIS_ALIGNED:
        return False
    # Today's branch reads the bijection, which a transform coupling two
    # *sliced* axes (world ``t`` reading data ``z``, say) has not, though
    # the view is axis aligned; such a transform was refused before, so it
    # takes the general branch.
    try:
        classification.effective_transform.axis_correspondence()
    except ValueError:
        return False
    return True


def _displayed_linear_block(
    transform: BaseTransform, displayed_axes: tuple[int, ...]
) -> np.ndarray:
    """``L[D, R]`` of the effective transform, as one block.

    Rows are the displayed **world** axes in display order; columns are the
    retained data axes ascending, which is the order a fetched array carries
    them (``_fetch_order``).  Near-zero couplings are snapped to zero.
    Defined for every alignment, unlike the bijection
    ``axis_correspondence`` answers.

    Parameters
    ----------
    transform : BaseTransform
        The visual's ``data -> world`` transform.
    displayed_axes : tuple[int, ...]
        The displayed world axes, in display order.

    Returns
    -------
    np.ndarray
        ``(len(displayed_axes), len(R))`` float64.

    Raises
    ------
    NonAffineTransformError
        If a non-affine block reaches a displayed axis.
    """
    # Read the snapped matrix, as the classifier does.
    transform = effective_transform(transform)
    from cellier.transform import AffineTransform as _AffineTransform
    from cellier.transform import NonAffineTransformError

    classification = classify_view(transform, displayed_axes)
    effective = classification.effective_transform
    retained = list(classification.retained_data_axes)
    if isinstance(effective, _AffineTransform):
        linear = np.asarray(effective.linear, dtype=np.float64)
        return linear[np.ix_(list(displayed_axes), retained)]
    # A container: pin every collapsed axis (its value only moves the
    # translation) and read what remains, whose columns are the retained
    # axes renumbered in ascending order.
    fixed = dict.fromkeys(classification.collapsed_data_axes, 0.0)
    affine = effective.restrict(fixed).to_affine() if fixed else effective.to_affine()
    if affine is None:
        raise NonAffineTransformError(
            f"{type(transform).__name__} has a non-affine block reaching a "
            f"displayed axis (world axes {displayed_axes}); there is no "
            f"matrix for the multiscale shaders to use."
        )
    linear = np.asarray(affine.linear, dtype=np.float64)
    return linear[list(displayed_axes), :]


def _world_to_voxel_scale_2d(sub_2d: np.ndarray, axis_aligned: bool) -> float:
    """Level-0 voxels per world unit across a 2D view, for LOD selection.

    The geometric mean over the two displayed axes.  On the axis-aligned
    branch it is read off the diagonal of ``_displayed_submatrix``, as it
    always was.  Otherwise the diagonal is meaningless (a rotation by
    ``theta`` reads ``cos(theta)``), and the orientation-free equivalent is
    ``|det|^(-1/n)`` -- the geometric mean of the singular values, which
    equals the diagonal product for a scaled permutation.

    Parameters
    ----------
    sub_2d : np.ndarray
        The square homogeneous displayed block, ``(n + 1, n + 1)``.
    axis_aligned : bool
        Whether the view is ``AXIS_ALIGNED``.

    Returns
    -------
    float
        Voxels per world unit.
    """
    nd2 = sub_2d.shape[0] - 1
    if axis_aligned:
        world_units_per_voxel_2d = np.abs(np.diag(sub_2d[:nd2, :nd2]))
        return float(np.prod(1.0 / world_units_per_voxel_2d) ** (1.0 / nd2))
    block = np.asarray(sub_2d[:nd2, :nd2], dtype=np.float64)
    return float(abs(np.linalg.det(block)) ** (-1.0 / nd2))


def _norm_size_from_transform(
    transform: AffineTransform | None,
    displayed_axes: tuple[int, ...],
    dataset_size_xyz: np.ndarray,
) -> np.ndarray:
    """Compute normalised physical size from a scale+translation transform.

    Projects ``transform`` onto the 3 displayed data axes via
    ``select_axes``, extracts per-axis scale factors from the column
    norms of the linear submatrix (now in displayed-axis order over the
    3 displayed axes), reverses to shader order via ``swap_axes``,
    multiplies by ``dataset_size_xyz``, and normalises so the longest
    axis equals 1.0.

    For a pure diagonal (scale-only) transform the column norms equal the
    absolute diagonal values, so this is exact.

    Parameters
    ----------
    transform : AffineTransform or None
        The full data-to-world transform (any ``ndim >= 3``), any affine
        on the displayed axes.
    displayed_axes : tuple[int, ...]
        The 3 displayed data axes, in display order.
    dataset_size_xyz : ndarray, shape (3,)
        Finest-level voxel counts in shader order (x=W, y=H, z=D).

    Returns
    -------
    ndarray, shape (3,)
        Normalised physical size in shader order, with the longest axis
        equal to 1.0.
    """
    # Read the snapped matrix, as the classifier does.
    transform = effective_transform(transform)
    if len(displayed_axes) != 3:
        raise ValueError(
            f"_norm_size_from_transform requires 3 displayed axes, "
            f"got {len(displayed_axes)} ({displayed_axes})"
        )
    # The scale of one displayed world axis is the magnitude of the single
    # entry its data axis contributes.  On a square diagonal transform that is
    # the column norm of the displayed sub-block; unlike a sub-block it is well
    # defined when the two ranks differ, because it never asks for a square
    # sub-block that does not exist.
    if transform is None:
        # Unplaced: every axis is at unit scale, which is what a placed
        # identity would have given.
        return compute_normalized_size(dataset_size_xyz, np.ones(3))
    if not _is_axis_aligned_view(transform, displayed_axes):
        # Off the axis-aligned branch there is no single entry per axis.  A
        # retained data axis's world length per voxel is its column norm,
        # which makes every rotation times a scale a similarity of the proxy
        # box.  Columns come in fetch order (ascending data axes), the order
        # ``dataset_size_xyz`` reverses.
        block = _displayed_linear_block(transform, displayed_axes)
        column_norms = np.linalg.norm(block, axis=0)
        return compute_normalized_size(dataset_size_xyz, column_norms[::-1].copy())
    affine = _restricted_affine_for_display(transform, displayed_axes)
    correspondence = axis_correspondence(affine)
    world_to_data = {world: data for data, world in correspondence.items()}
    linear = np.asarray(affine.linear)
    scales = []
    for world_axis in displayed_axes:
        data_axis = world_to_data.get(world_axis)
        if data_axis is None:
            raise ValueError(
                f"World axis {world_axis} is displayed but no data axis maps "
                f"to it, so this visual has no extent along it and no scale "
                f"to normalise by."
            )
        scales.append(abs(float(linear[world_axis, data_axis])))
    # Convert displayed-axis order to shader order via explicit reversal.
    per_axis_scale_xyz = np.asarray(
        swap_axes(np.array(scales, dtype=np.float64), (2, 1, 0))
    )
    return compute_normalized_size(dataset_size_xyz, per_axis_scale_xyz)


def _general_world_axes_to_data_axes(
    transform: BaseTransform, displayed_axes: tuple[int, ...]
) -> tuple[int, ...]:
    """``_world_axes_to_data_axes`` off the axis-aligned branch.

    Under a rotation or shear no data axis pairs with a displayed world axis,
    only the **set** of retained data axes the view draws on, returned
    ascending -- the fetch order, which is all the callers use it for.  A
    view that does not draw the visual (an ``OBLIQUE`` raster view, whose
    retained set is too small) still sizes a placeholder geometry from here,
    so it gets the displayed rows' heaviest data axes instead; nothing is
    sliced into it.
    """
    coupling = transform.axis_coupling()
    missing = [axis for axis in displayed_axes if not coupling[axis].any()]
    if missing:
        raise ValueError(
            f"World axis/axes {missing} are displayed but no data axis of "
            f"this visual maps to them (they are broadcast).  A multiscale "
            f"visual has no data to render along a broadcast axis."
        )
    retained = classify_view(transform, displayed_axes).retained_data_axes
    retained = tuple(axis for axis in retained if coupling[:, axis].any())
    if len(retained) == len(displayed_axes):
        return retained
    from cellier.transform import AffineTransform as _AffineTransform

    if isinstance(transform, _AffineTransform):
        weights = np.abs(np.asarray(transform.linear, dtype=np.float64))
    else:
        weights = coupling.astype(np.float64)
    heaviest = np.argsort(-weights[list(displayed_axes), :].max(axis=0), kind="stable")
    return tuple(sorted(int(axis) for axis in heaviest[: len(displayed_axes)]))


def _world_axes_to_data_axes(
    transform: AffineTransform | None, displayed_axes: tuple[int, ...]
) -> tuple[int, ...]:
    """Translate WORLD displayed axes into this visual's own DATA axes.

    ``select_axes`` / ``_fetch_order`` index a **per-data-axis** sequence --
    a store's own ``level_shapes`` entry -- so they need this visual's data
    axis indices, not world ones.  The two coincide only when the data and
    the world share rank with no broadcast axis in between, which is the
    case every call site here was written against; a store with fewer axes
    than the world -- a ``tzyx`` labels volume broadcast over a world ``c``,
    say -- needs the translation this function performs, via the same
    ``axis_correspondence`` the already-migrated per-reslice helpers
    (``_norm_size_from_transform``, ``_displayed_submatrix``) already
    read.  Those take
    *world* axes deliberately and translate internally; this one exists
    because ``select_axes``/``_fetch_order`` do not, and cannot be taught
    to without knowing the transform themselves.

    ``transform=None`` (an unplaced visual) returns *displayed_axes*
    unchanged: there is no correspondence to consult yet, and the caller is
    only sizing a placeholder geometry that is rebuilt once the visual is
    placed.

    Parameters
    ----------
    transform : AffineTransform or None
        The visual's ``data -> world`` transform.
    displayed_axes : tuple[int, ...]
        The displayed **world** axes, in display order.

    Returns
    -------
    tuple[int, ...]
        The corresponding **data** axes, in the same order.

    Raises
    ------
    ValueError
        If a displayed world axis has no data axis feeding it -- a
        multiscale visual cannot render along a broadcast axis, since there
        is no data varying along it to draw.
    """
    # Read the snapped matrix, as the classifier does.
    transform = effective_transform(transform)
    if transform is None:
        return displayed_axes
    if not _is_axis_aligned_view(transform, displayed_axes):
        return _general_world_axes_to_data_axes(transform, displayed_axes)
    correspondence = axis_correspondence(transform)
    world_to_data = {world: data for data, world in correspondence.items()}
    missing = [axis for axis in displayed_axes if axis not in world_to_data]
    if missing:
        raise ValueError(
            f"World axis/axes {missing} are displayed but no data axis of "
            f"this visual maps to them (they are broadcast).  A multiscale "
            f"visual has no data to render along a broadcast axis."
        )
    return tuple(world_to_data[axis] for axis in displayed_axes)


# ---------------------------------------------------------------------------
# MultiscaleBrickLayout3D
# ---------------------------------------------------------------------------


class MultiscaleBrickLayout3D:
    """Pre-built metadata cache for a multiscale 3-D volume.

    Holds per-level ``BlockLayout3D`` objects and the precomputed coarse
    grid arrays used by the LOAD selection pipeline.  Never touches the
    live ``DataStore`` after construction.

    Parameters
    ----------
    level_shapes : list[tuple[int, ...]]
        Displayed-axis shape at each scale level, finest first.
        For 3D rendering this is ``(D, H, W)``; for 2D it is ``(H, W)``.
        The caller extracts the displayed dimensions before passing.
    level_transforms : list[AffineTransform]
        **Full-rank** per-level transforms mapping level-k voxel coords to
        level-0.  ``level_transforms[0]`` must be the identity.
    block_size : int
        Rendering brick side length in voxels.
    fetch_axes : tuple[int, ...]
        The ascending data axes this grid is built over, which is the order
        the fetched array carries (`_fetch_order`).  The transforms are
        projected onto them here.
    """

    def __init__(
        self,
        level_shapes: list[tuple[int, ...]],
        level_transforms: list[AffineTransform],
        block_size: int,
        fetch_axes: tuple[int, ...],
    ) -> None:
        self.level_transforms = list(level_transforms)
        self.fetch_axes = tuple(fetch_axes)
        self.block_size = block_size
        self.n_levels = len(level_shapes)

        identity = np.asarray(level_transforms[0].matrix, dtype=np.float64)
        assert np.allclose(identity, np.eye(identity.shape[0])), (
            "level_transforms[0] must be the identity"
        )

        # Vectors come back in fetch order over the displayed subset
        # (e.g. (z, y, x) when displayed_axes=(0, 1, 2)).
        sv_data, tv_data = _level_scale_and_translation(
            level_transforms, self.fetch_axes
        )
        self._scale_vecs_data = sv_data
        self._translation_vecs_data = tv_data

        # Shader / pygfx order is the reversal of displayed-axis order.
        # Always a full reversal of the local 3 axes, regardless of which
        # data axes were selected upstream in ``from_cellier_model``.
        _to_shader_3d = (2, 1, 0)
        self._scale_vecs_shader = [
            np.asarray(swap_axes(sv, _to_shader_3d)) for sv in sv_data
        ]
        self._translation_vecs_shader = [
            np.asarray(swap_axes(tv, _to_shader_3d)) for tv in tv_data
        ]

        # (n_levels, 3) arrays for vectorised hot-path lookups.
        self._scale_arr_shader = np.stack(self._scale_vecs_shader, axis=0)
        self._translation_arr_shader = np.stack(self._translation_vecs_shader, axis=0)

        # Scalar LOD factor per level (geometric mean of the 3 per-axis scales).
        self._level_scale_factors = [
            float(np.prod(sv) ** (1.0 / len(sv))) for sv in sv_data
        ]

        self._rebuild(level_shapes)

    def _rebuild(self, level_shapes: list[tuple[int, ...]]) -> None:
        self.level_shapes = list(level_shapes)
        self.layouts = [
            BlockLayout3D(volume_shape=shape, block_size=self.block_size)
            for shape in level_shapes
        ]
        self.base_layout = self.layouts[0]
        self._level_grids = build_level_grids(
            self.base_layout,
            self.n_levels,
            self._scale_vecs_shader,
            self._translation_vecs_shader,
            level_shapes=self.level_shapes,
        )

    def update(self, level_shapes: list[tuple[int, ...]]) -> None:
        """Rebuild from new level shapes after a DataStoreMutated event."""
        self._rebuild(level_shapes)


class MultiscaleTileLayout2D:
    """Pre-built metadata cache for a multiscale 2-D image.

    Analogous to ``MultiscaleBrickLayout3D`` but for 2D tile grids.

    Parameters
    ----------
    level_shapes : list[tuple[int, int]]
        Image shape ``(H, W)`` at each scale level, finest first.
        The caller extracts the two displayed dimensions before passing.
    block_size : int
        Tile side length in pixels.
    n_levels : int
        Number of LOD levels.
    level_transforms : list[AffineTransform]
        **Full-rank** per-level transforms mapping level-k voxel coords to
        level-0.
    fetch_axes : tuple[int, ...]
        The ascending data axes this grid is built over.  The transforms are
        projected onto them here.
    """

    def __init__(
        self,
        level_shapes: list[tuple[int, int]],
        block_size: int,
        n_levels: int,
        level_transforms: list[AffineTransform],
        fetch_axes: tuple[int, ...],
    ) -> None:
        self.block_size = block_size
        self.n_levels = n_levels
        self.level_shapes = list(level_shapes)
        self.level_transforms = list(level_transforms)
        self.fetch_axes = tuple(fetch_axes)

        # Vectors come back in fetch order over the 2 displayed axes
        # (e.g. (H, W) when displayed_axes=(1, 2)).
        sv_data, tv_data = _level_scale_and_translation(
            self.level_transforms, self.fetch_axes
        )
        self._scale_vecs_data = sv_data
        self._translation_vecs_data = tv_data

        # Shader order is the reversal of displayed-axis order.
        _to_shader_2d = (1, 0)
        self._scale_vecs_shader = [
            np.asarray(swap_axes(sv, _to_shader_2d)) for sv in sv_data
        ]
        self._translation_vecs_shader = [
            np.asarray(swap_axes(tv, _to_shader_2d)) for tv in tv_data
        ]

        self._scale_arr_shader = np.stack(self._scale_vecs_shader, axis=0)
        self._translation_arr_shader = np.stack(self._translation_vecs_shader, axis=0)

        # Scalar LOD factor per level (geometric mean of per-axis scales).
        self._level_scale_factors = [float(np.sqrt(np.prod(sv))) for sv in sv_data]

        # Build 2D base layout from finest level (H, W).
        self.base_layout = BlockLayout2D.from_shape(
            shape=tuple(level_shapes[0]),
            block_size=block_size,
        )
        self._level_grids = build_tile_grids_2d(
            self.base_layout,
            n_levels,
            level_shapes=self.level_shapes,
            scale_vecs_shader=self._scale_vecs_shader,
            translation_vecs_shader=self._translation_vecs_shader,
        )

    def update(self, level_shapes: list[tuple[int, int]]) -> None:
        """Rebuild from new level shapes after displayed axes change."""
        self.level_shapes = list(level_shapes)
        self.base_layout = BlockLayout2D.from_shape(
            shape=tuple(level_shapes[0]),
            block_size=self.block_size,
        )
        self._level_grids = build_tile_grids_2d(
            self.base_layout,
            self.n_levels,
            level_shapes=self.level_shapes,
            scale_vecs_shader=self._scale_vecs_shader,
            translation_vecs_shader=self._translation_vecs_shader,
        )


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------


_CARRIED_MATERIAL_FIELDS = (
    "opacity",
    "depth_test",
    "depth_write",
    "depth_compare",
    "alpha_mode",
)


def _carry_over_node_state(old_node, old_material, new_node, new_material) -> None:
    """Give a rebuilt node the draw state of the node it replaces.

    A geometry rebuild makes a new node and a new material.  Without this a
    change of the displayed pair reset the opacity, depth settings,
    visibility and render order to the constructor defaults.
    """
    for name in _CARRIED_MATERIAL_FIELDS:
        setattr(new_material, name, getattr(old_material, name))
    new_node.visible = old_node.visible
    new_node.render_order = old_node.render_order


def _geometry_fetch_axes(
    transform: BaseTransform | None, displayed_axes: tuple[int, ...], n_data: int
) -> tuple[int, ...]:
    """The data axes a geometry for *displayed_axes* is built over, ascending.

    Those the displayed world axes map to (`_world_axes_to_data_axes`)
    -- or, when one of them is a world axis the data does not reach, a
    placeholder: a 2D store seen edge-on is such a view, and draws nothing,
    but its geometry is still built.  The placeholder is the data axes the
    displayed rows read, then the lowest others, as many as there are
    displayed axes.
    """
    try:
        return _fetch_order(_world_axes_to_data_axes(transform, displayed_axes))
    except ValueError:
        coupling = effective_transform(transform).axis_coupling()
        rows = list(displayed_axes)
        fed = [axis for axis in range(n_data) if coupling[rows, axis].any()]
        rest = [axis for axis in range(n_data) if axis not in fed]
        return tuple(sorted((fed + rest)[: len(displayed_axes)]))


def _fetch_order(displayed_axes: tuple[int, ...]) -> tuple[int, ...]:
    """The displayed axes in the order the fetched array carries them.

    ``displayed_axes`` is a **display** order.  ``axis_selections`` is
    assembled per data axis ascending, and ``get_data`` hands back an array
    whose axes are therefore ascending -- numpy fixes that and nothing
    downstream can negotiate it.  So a brick grid, a level shape projection
    and a per-level transform projection all index the *fetch* order, and the
    display permutation lives entirely in the node matrix.

    A grid built in display order would rotate against its own uploaded array
    under a transposed tuple.

    Parameters
    ----------
    displayed_axes : tuple[int, ...]
        The displayed axes, in display order.

    Returns
    -------
    tuple[int, ...]
        The same axes, ascending.
    """
    return tuple(sorted(displayed_axes))


# ---------------------------------------------------------------------------
# GFXMultiscaleImageVisual
# ---------------------------------------------------------------------------


class MultiscaleRegionPlanner:
    """Pulls the selected region back to each pyramid level.

    Mixed into both multiscale families, which are near-copies of each other
    everywhere else too.

    The pull-back composes cleanly: level-0 first, through the visual's own
    ``data -> world``, then each level's own transform.  Every step is
    ``imap_region``, which is ``A^T`` on the normals and needs no inverse at
    all -- so this replaces ``_build_world_to_level_transforms`` and the
    precomputed ``inv_level_k @ inv_visual`` list it held.

    The per-level answer now falls out of the per-level transform rather than
    from a ``2 ** (level - 1)`` assumption applied to every axis.  That
    assumption is the one this repo has already paid for once, on a pyramid
    whose ``z`` was not downsampled.

    Boxes are memoised for the duration of one planning call: a frame plans
    hundreds of bricks across a handful of levels, and each level's answer is
    the same for all of them.
    """

    def _begin_region_planning(self, selection) -> None:
        """Start a planning call: adopt the selection and drop the memo."""
        self._selection = selection
        self._level0_region = None
        self._level_boxes = {}

    def _begin_plane_planning(self, selection, exempt_data_axes=()) -> None:
        """Start a planning call, applying the one-plane slicing rule first.

        The rule is decided on **level 0**: each sliced axis draws its nearest
        level-0 sample within the thickness, and if any sliced axis has none
        the visual draws nothing -- ``_slice_empty`` is set and the inner data
        nodes are hidden until a later plan lands in the data.

        Otherwise planning continues from a selection whose sliced slabs are
        planes at the slice position.  Level 0 rounds that position to the
        chosen sample; coarser levels keep their own rounding of it.  Image
        and labels visuals both plan this way: a slab never becomes a range
        of planes.

        Parameters
        ----------
        selection : RegionSelection or None
            The canvas's selection.
        exempt_data_axes : Collection[int]
            Data axes the rule skips (a composite's channel axis).
        """
        planned = selection
        empty = False
        if (
            selection is not None
            and self._spaces is not None
            and self._transform is not None
            and self._full_level_shapes
        ):
            planned = image_plane_selection(
                selection,
                self._transform,
                self._spaces,
                tuple(self._full_level_shapes[0]),
                exempt_data_axes=exempt_data_axes,
            )
            empty = planned is None
        self._slice_empty = empty
        for inner in (
            getattr(self, "_inner_node_2d", None),
            getattr(self, "_inner_node_3d", None),
        ):
            if inner is not None:
                inner.visible = not self._slice_empty
        MultiscaleRegionPlanner._begin_region_planning(
            self, selection if planned is None else planned
        )
        self._follow_slice()

    def _follow_slice(self) -> None:
        """Move the nodes with the slice in a view where the slice moves them.

        ``SLICE_SHIFT``: the planes this plan draws, per collapsed axis,
        become the node matrix's collapsed constants
        (``_node_collapsed_world``), and the nodes are placed again.
        ``_collapsed_indices`` stays empty -- it is the pick path's, and
        ``pick_collapsed_indices`` answers picks from the plan -- so the two
        cannot drift apart.  In any other view the nodes are not re-placed
        per plan and the constants stay at zero.
        """
        if not node_follows_slice(self._spaces):
            if self._node_collapsed_world:
                self._node_collapsed_world = {}
            return
        planned = self.pick_collapsed_indices() or {}
        constants = {axis: float(index) for axis, index in planned.items()}
        if constants == self._node_collapsed_world:
            return
        self._node_collapsed_world = constants
        if self._last_displayed_axes is not None:
            self._update_node_matrix(self._last_displayed_axes)

    def _node_constants(self) -> dict[int, float]:
        """The collapsed constants the node matrix holds."""
        source = (
            self._node_collapsed_world
            if node_follows_slice(self._spaces)
            else self._collapsed_indices
        )
        return {
            axis: float(source.get(axis, 0.0)) for axis in self._spaces.collapsed_axes
        }

    def _level_box(self, level_index: int):
        """The selection pulled back to level *level_index*, as a box.

        ``None`` when there is nothing to pull back -- no region, or a visual
        the controller has not placed -- in which case the caller falls back to
        the ``dims_state`` path.
        """
        selection = getattr(self, "_selection", None)
        spaces = self._spaces
        if selection is None or spaces is None or self._transform is None:
            return None
        if level_index >= len(spaces.level_transforms):
            return None
        cached = self._level_boxes.get(level_index)
        if cached is not None:
            return cached
        if self._level0_region is None:
            self._level0_region = self._transform.imap_region(
                selection.region, spaces.world
            )
        box = (
            spaces.level_transforms[level_index]
            .imap_region(self._level0_region, spaces.data)
            .simplify()
            .bounding_box()
        )
        self._level_boxes[level_index] = box
        return box

    def _level0_axis_selections(self) -> tuple[int | tuple[int, int], ...] | None:
        """The level-0 selection this plan fetches, per data axis.

        ``axis_selections_from_box`` on the memoised level-0 box, so the same
        round-half-up and the same clamp the fetch itself applies.

        Returns
        -------
        tuple[int | tuple[int, int], ...] or None
            One entry per data axis, ascending.  ``None`` when the visual has
            nothing planned.
        """
        box = self._level_box(0)
        if box is None:
            return None
        level_shape = getattr(self, "_full_level_shapes", None)
        if not level_shape:
            return None
        return axis_selections_from_box(box, tuple(level_shape[0]))

    def _block_key_slice_coord(self) -> tuple[tuple[int, int | tuple[int, int]], ...]:
        """Where this plan's collapsed axes sit, for the block cache key.

        Bricks from different slice positions must not collide in the cache,
        so the position is embedded in every ``BlockKey``.  The key is the
        level-0 selection the fetch actually uses on each collapsed axis -- an
        integer plane, or a ``(start, stop)`` window for a slab -- not the
        continuous pulled-back position.  Two slider positions that fetch the
        same plane therefore share a key and reuse each other's bricks.

        A continuous key re-fetched every visible brick on every sub-plane
        slider move; on a non-uniform time axis spanning hundreds of thousands
        of seconds over a few hundred frames that was nearly every move.  See
        ``docs/Explanations/multiscale_brick_lookup.md``.

        Returns
        -------
        tuple[tuple[int, int | tuple[int, int]], ...]
            ``(data axis, selection)`` pairs for the collapsed axes, sorted by
            axis.  Empty when the visual has nothing planned.
        """
        selections = self._level0_axis_selections()
        if selections is None or self._spaces is None:
            return ()
        retained = set(self._spaces.retained_axes)
        return tuple(
            (axis, value)
            for axis, value in enumerate(selections)
            if axis not in retained
        )

    def _level_slice_selection(
        self, level_index: int, fill: dict[int, int] | None = None
    ) -> tuple[int | tuple[int, int] | None, ...]:
        """The collapsed-axis selection level *level_index* fetches.

        What a brick key's slice id interns: the plane or slab the fetch
        reads on each collapsed axis at this level, ``None`` on the displayed
        axes (their windows come from the brick grid).  Per level, so two
        level-0 planes that read the same coarse plane share coarse bricks.

        Parameters
        ----------
        level_index : int
            0-based level.
        fill : dict[int, int] or None
            Per-axis overrides, e.g. a composite channel's own index on the
            channel axis.

        Returns
        -------
        tuple
            One entry per data axis.

        Raises
        ------
        RuntimeError
            If the level has no pulled-back region (no selection, or a visual
            not placed in a world): there is no fallback.
        """
        box = self._level_box(level_index)
        if box is None:
            raise RuntimeError(
                f"Level {level_index} of this visual has no pulled-back "
                f"region, so its bricks cannot be addressed.  Either the "
                f"visual has not been placed in a world or the reslicing "
                f"request carried no region."
            )
        selection = list(
            axis_selections_from_box(box, tuple(self._full_level_shapes[level_index]))
        )
        for axis in self._spaces.retained_axes:
            selection[axis] = None
        for axis, value in (fill or {}).items():
            selection[axis] = value
        return tuple(selection)

    # ── Clipping planes in the plan ──────────────────────────────────────

    #: Set by a composite image's wrapper: the channel this planner draws.
    _clip_channel: tuple[int, float] | None = None

    def _clip_rows(self) -> np.ndarray | None:
        """The enabled clipping planes as culling rows, or ``None``.

        In level-0 data coordinates of the retained axes, pygfx order: the
        space the frustum's rows and the viewport box are in.  The
        collapsed axes are substituted at the planes this plan draws.  The
        coarse fallback level is not culled with them.
        """
        planes = getattr(self, "_clipping_planes", ())
        spaces = self._spaces
        if not planes or spaces is None:
            return None
        planned = self.pick_collapsed_indices() or {}
        constants = {
            axis: float(planned.get(axis, 0.0)) for axis in spaces.collapsed_axes
        }
        if self._clip_channel is not None and self._clip_channel[0] in constants:
            constants[self._clip_channel[0]] = self._clip_channel[1]
        rows = data_half_space_rows(planes, spaces.retained_axes, constants)
        return rows if len(rows) else None

    def pick_collapsed_indices(self) -> dict[int, int] | None:
        """The level-0 planes this visual last drew, per collapsed data axis.

        Answers the pick path's question -- "which plane is the user looking
        at?" -- from the plan rather than from the dims state, so the answer
        cannot drift from the screen while a reslice is in flight.

        Derived from the level-0 box rather than stored, because these visuals
        plan per level and per brick; ``_level_box`` is already memoised for
        the planning call, and ``axis_selections_from_box`` applies the same
        round-half-up and the same clamp the fetch itself used.  The
        ``_collapsed_indices`` attribute both multiscale families declare is
        deliberately left alone: it feeds the node matrix, and populating it
        here would move geometry rather than answer a pick.

        Returns
        -------
        dict[int, int] or None
            Data axis to level-0 voxel index, for collapsed axes only.
            ``None`` when the visual has nothing planned to report.
        """
        selections = self._level0_axis_selections()
        if selections is None:
            return None
        return {
            axis: int(value)
            for axis, value in enumerate(selections)
            if not isinstance(value, tuple)
        }

    def _to_level0_displayed(self, points: np.ndarray) -> np.ndarray:
        """Map pygfx-order points to level-0 voxels on the displayed axes.

        Returns them back in pygfx order, which is what the LOD thresholds,
        the distance sort and the frustum culler take.

        The points are pulled back through the transform that places the
        level-0 node (``visual -> data -> world -> rendered``, the one
        ``node_matrix`` expresses), in float64.  That transform holds the
        collapsed axes at the planes this plan draws, so in a view where a
        sliced axis feeds a displayed one -- a shear ``x += s * z``, a drift
        ``x += v * t`` -- the point lands on the voxel that is drawn under
        it.  Pulling back through ``data -> world`` alone cannot: a rendered
        point carries no slice position, so the collapsed world axes would
        read as zero and the displayed ones would come back off by the shift.

        Raises
        ------
        RuntimeError
            If the visual has not been placed in a world.
        NonAffineTransformError
            If a non-affine block sits on a displayed axis, which the node
            cannot be placed with either.
        """
        spaces = self._spaces
        if spaces is None or self._transform is None:
            raise RuntimeError(
                "This visual has not been placed in a world, so a camera "
                "position cannot be pulled back to a voxel index.  A "
                "multiscale visual must be given its coordinate systems "
                "before it is planned."
            )
        constants = self._node_constants()
        placement = node_transform(
            spaces,
            affine_for_node(self._transform, constants),
            visual_to_data_transform(spaces, constants),
        )
        points = np.asarray(points, dtype=np.float64)
        flat = points.reshape(-1, points.shape[-1])
        level0 = placement.imap_coordinates(pygfx_to_cellier_order(flat))
        return cellier_to_pygfx_order(level0).reshape(points.shape)

    def _viewport_cells_from_view_bounds(
        self,
        view_min: np.ndarray | None,
        view_max: np.ndarray | None,
        block_size: int,
    ) -> tuple[int, int, int, int] | None:
        """Convert a data-space viewport AABB to base-grid cell bounds.

        Parameters
        ----------
        view_min, view_max : ndarray, shape (2,) or None
            Viewport AABB in level-0 voxel space, ``(gx, gy)`` order (as
            produced by the culling block).  ``None`` returns ``None``.
        block_size : int
            Finest-level tile side length in voxels.

        Returns
        -------
        tuple[int, int, int, int] or None
            Half-open cell bounds ``(gy0, gx0, gy1, gx1)`` clamped to the base
            grid, or ``None`` when no viewport is available.
        """
        if view_min is None or view_max is None:
            return None
        gh_grid, gw_grid = self._image_geometry_2d.base_layout.grid_dims
        (cx0, cy0), (cx1, cy1) = base_cell_range(view_min[:2], view_max[:2], block_size)
        return (
            max(0, int(cy0)),
            max(0, int(cx0)),
            min(gh_grid, int(cy1)),
            min(gw_grid, int(cx1)),
        )

    def _adopt_viewport_2d(
        self,
        camera_pos_world: np.ndarray,
        world_width: float,
        view_min_world: np.ndarray | None,
        view_max_world: np.ndarray | None,
    ) -> None:
        """Set the background clip for a plan that skips the target (2D).

        ``_plan_tiles_2d`` sets ``_current_viewport_cells`` as it culls; a
        backstop-only plan does not run it, so it takes the viewport here.
        """
        geo2d = self._image_geometry_2d
        if geo2d is None:
            return
        _, view_min, view_max, _ = self._view_2d(
            camera_pos_world, world_width, view_min_world, view_max_world
        )
        self._current_viewport_cells = self._viewport_cells_from_view_bounds(
            view_min, view_max, geo2d.block_size
        )

    def _plan_backstop_3d(
        self,
        camera_pos_world: np.ndarray,
        frustum_corners_world: np.ndarray | None,
        loading: ProgressiveLoadingConfig,
        render_planes: PlanePlanning | None = None,
    ) -> np.ndarray | None:
        """The backstop bricks for this view, nearest first.

        ``None`` before the 3D geometry exists.  Extent ``"view"`` culls to the
        request's frustum whether or not the target is frustum-culled.  With
        *render_planes* -- a 2D slice node's plane -- only the bricks the plane
        reaches are the backstop; 3D plane mode passes none and keeps the whole
        level.
        """
        geo = self._volume_geometry
        if geo is None:
            return None
        level = backstop_level(loading, geo.n_levels)
        keep = None
        if render_planes is not None:
            keep = plane_cull_masks(geo, render_planes, self._clip_rows())[level - 1]
        camera_pos_data = self._to_level0_displayed(
            np.asarray(camera_pos_world).reshape(1, -1)
        ).flatten()
        planes = None
        if loading.backstop_extent == "view" and frustum_corners_world is not None:
            planes = frustum_planes_from_corners(
                self._to_level0_displayed(frustum_corners_world)
            )
        return backstop_bricks_3d(
            geo._level_grids,
            level,
            camera_pos_data,
            geo.block_size,
            geo._scale_arr_shader,
            geo._translation_arr_shader,
            frustum_planes=planes,
            keep=keep,
        )

    def _plan_backstop_2d(
        self,
        camera_pos_world: np.ndarray,
        world_width: float,
        view_min_world: np.ndarray | None,
        view_max_world: np.ndarray | None,
        loading: ProgressiveLoadingConfig,
    ) -> np.ndarray | None:
        """The backstop tiles for this view, centre first.

        ``None`` before the 2D geometry exists.  Extent ``"view"`` culls to the
        viewport plus one backstop tile, whether or not the target is
        viewport-culled.
        """
        geo2d = self._image_geometry_2d
        if geo2d is None:
            return None
        camera_pos, view_min, view_max, _ = self._view_2d(
            camera_pos_world, world_width, view_min_world, view_max_world
        )
        if loading.backstop_extent != "view":
            view_min = view_max = None
        return backstop_tiles_2d(
            geo2d._level_grids,
            backstop_level(loading, geo2d.n_levels),
            camera_pos,
            geo2d.block_size,
            geo2d._scale_arr_shader,
            geo2d._translation_arr_shader,
            view_min=view_min,
            view_max=view_max,
        )


def _plan_stats(n_target: int, desired: DesiredSet) -> dict:
    """What one plan asked for: ``total_required`` target bricks, the rest kept.

    ``total_required`` counts the target before truncation; ``n_backstop``,
    ``n_intermediate`` and ``n_target`` count the desired set's classes
    after it (the intermediate stages together).
    """
    n_backstop = int((desired.cls == ChunkClass.BACKSTOP).sum())
    n_kept_target = int((desired.cls == ChunkClass.TARGET).sum())
    return {
        "total_required": int(n_target),
        "n_backstop": n_backstop,
        "n_intermediate": len(desired.keys) - n_backstop - n_kept_target,
        "n_target": n_kept_target,
        "n_truncated_target": desired.n_truncated_target,
        "n_truncated_backstop": desired.n_truncated_backstop,
        "n_truncated_intermediate": desired.n_truncated_intermediate,
    }


class _MultiscaleImageSlot(MultiscaleRegionPlanner):
    """One channel's GPU resources on a multiscale image visual.

    Owns GPU resources (brick caches, LUT textures, pygfx nodes) for both
    2D and 3D rendering, and the chunk scheduler's adapter for each atlas
    (``residency_3d`` / ``residency_2d``).  The public
    `GFXMultiscaleImageVisual` plans once and turns the plan into a
    desired set per drawn channel through its slots.  Appearance is
    applied by that wrapper: a slot builds its nodes with neutral
    defaults.

    Parameters
    ----------
    visual_model_id : UUID
        ID of the associated ``MultiscaleImageVisual`` model.
    volume_geometry : MultiscaleBrickLayout3D
        Pre-built metadata cache (level shapes, LOAD grids).
    render_modes : set[str]
        Which nodes to build: ``{"3d"}``, ``{"2d"}``, or
        ``{"2d", "3d"}``.  Non-applicable nodes are ``None``.
    colormap : gfx.TextureMap or None
        Colourmap for the volume.  Defaults to viridis.
    clim : tuple[float, float]
        Contrast limits passed to the material.
    threshold : float
        Isosurface threshold.
    interpolation : str
        Sampler filter (``"linear"`` or ``"nearest"``).
    gpu_budget_bytes_3d : int
        Maximum GPU memory for the 3D brick cache texture.
    gpu_budget_bytes_2d : int
        Maximum GPU memory for the 2D tile cache texture.
    visual_name : str
        The visual's name, for the warning given when the 3D volume is too
        large for a pick to name every voxel.
    """

    #: Applies the image slicing rule itself, so the scene manager's
    #: data-coverage pre-check does not skip it.
    decides_empty_slices: bool = True
    #: The 3D node's material class; a MaskedImage's mask side builds its
    #: own.
    _material_3d_class: type = MultiscaleVolumeBrickMaterial
    #: Whether the 3D atlas paints only the current slice's bricks.  An
    #: image keeps showing earlier views.
    _current_slice_only: bool = False
    #: Whether this slot warns when its 3D picks cannot name every voxel.
    #: A MaskedImage's value side is never drawn, so it does not.
    _warns_pick_budget: bool = True

    def __init__(
        self,
        visual_model_id: UUID,
        volume_geometry: MultiscaleBrickLayout3D | None,
        image_geometry_2d: MultiscaleTileLayout2D | None,
        render_modes: set[str],
        displayed_axes: tuple[int, ...] | None = None,
        colormap: gfx.TextureMap | None = None,
        clim: tuple[float, float] = (0.0, 1.0),
        threshold: float = 0.5,
        attenuation: float = 1.0,
        render_mode: str = "iso",
        interpolation: str = "nearest",
        gpu_budget_bytes_3d: int = 1 * 1024**3,
        gpu_budget_bytes_2d: int = 64 * 1024**2,
        transform: AffineTransform | None = None,
        full_level_transforms: list[AffineTransform] | None = None,
        full_level_shapes: list[tuple[int, ...]] | None = None,
        aabb_enabled: bool = False,
        aabb_color: str = "#ffffff",
        aabb_line_width: float = 2.0,
        render_order: int = 0,
        pick_write: bool = True,
        render_planes_buffer: gfx.Buffer | None = None,
        visual_name: str = "",
    ) -> None:
        self.visual_model_id = visual_model_id
        # Named in the warning for a volume too large to pick exactly.
        self._visual_name = visual_name
        # The owning visual's render planes, bound by the 3D material in
        # the "plane" render mode.  ``None`` leaves the material a buffer
        # of its own with no plane.
        self._render_planes_buffer = render_planes_buffer

        # ndim of the original data (not the displayed subspace).
        if full_level_shapes is not None:
            self._ndim = len(full_level_shapes[0])
        elif volume_geometry is not None:
            self._ndim = len(volume_geometry.level_shapes[0])
        elif image_geometry_2d is not None:
            self._ndim = len(image_geometry_2d.level_shapes[0])
        else:
            self._ndim = 3

        # The data -> world transform.  There is no coordinate-system-less
        # identity to fall back on; the controller supplies one.
        self._transform: AffineTransform | None = effective_transform(transform)
        # The systems this visual's geometry is placed with, pushed by the
        # controller.  ``None`` until the scene has a canvas.
        self._spaces: RenderSpaces | None = None
        # The collapsed voxel index per dropped data axis, refreshed on every
        # planned request.
        self._collapsed_indices: dict[int, float] = {}
        # The node matrix's collapsed constants in a view the slice moves
        # the data in; see ``_follow_slice``.
        self._node_collapsed_world: dict[int, float] = {}
        self.render_modes = render_modes
        self._volume_geometry = volume_geometry
        self._image_geometry_2d = image_geometry_2d

        # Full-ndim level transforms for composed world→level-k mapping.
        # These are always in the original data dimensionality, separate
        # from the displayed-subspace transforms on the geometry objects.
        if full_level_transforms is not None:
            self._level_transforms = list(full_level_transforms)
        elif volume_geometry is not None:
            self._level_transforms = volume_geometry.level_transforms
        elif image_geometry_2d is not None:
            self._level_transforms = image_geometry_2d.level_transforms
        else:
            self._level_transforms = []

        # Full-ndim level shapes, which ``axis_selections_from_box`` clamps
        # each collapsed axis against.
        if full_level_shapes is not None:
            self._full_level_shapes = list(full_level_shapes)
        elif volume_geometry is not None:
            self._full_level_shapes = list(volume_geometry.level_shapes)
        elif image_geometry_2d is not None:
            self._full_level_shapes = list(image_geometry_2d.level_shapes)
        else:
            self._full_level_shapes = []

        # Track displayed axes for node matrix updates.
        self._last_displayed_axes: tuple[int, ...] | None = displayed_axes
        self._gpu_budget_bytes = gpu_budget_bytes_3d
        self._frame_number = 0
        self._last_plan_stats: dict = {}
        # What the last plane-mode plan was made of (``plan_plane_bricks``).
        self._last_plane_plan: dict = {}
        # The chunk scheduler's view of the 3D atlas; rebuilt whenever the
        # atlas, its LUT or the displayed axes change (a new cache id).
        self._residency_3d: ImageResidency3D | None = None
        self._residency_axes: tuple[int, ...] | None = None
        # Called on this slot's first 3D brick (the wrapper reveals the
        # visual's one bounding box).
        self._data_ready_listener = None
        # The 2D atlas's adapter; rebuilt when the atlas or its LUT changes.
        self._residency_2d: ImageResidency2D | None = None
        self._data_ready_listener_2d = None

        # Data-ready flags: AABB visibility is suppressed until the first
        # brick/tile batch arrives.
        self._data_ready_3d: bool = False
        self._data_ready_2d: bool = False
        # On the brick route the 3D node is a 2D view's slice node: its box
        # wireframe would draw the whole volume's box projected, so the
        # visual outlines the slice's footprint instead.
        self._slice_mode: bool = False

        # Cache AABB params so on_aabb_changed can update them.
        self._aabb_enabled: bool = aabb_enabled
        self._aabb_color: str = aabb_color
        self._aabb_line_width: float = aabb_line_width

        # _visible is kept so that visibility set via on_visibility_changed
        # before a lazy-init'd node is built can be applied when it is built.
        # All other appearance values are read from the model at build time
        # via build_node / _lazy_init_*.
        self._visible: bool = True
        # Kept so a node built lazily on first entry into a mode writes pick.
        self._pick_write: bool = pick_write
        # True while a sliced axis selects no level-0 sample: the inner data
        # nodes are hidden and nothing is planned.
        self._slice_empty: bool = False
        # Data axes the image slicing rule skips.  A multichannel wrapper sets
        # its channel axis here, because each of its requests overwrites it.
        self._unsliced_data_axes: tuple[int, ...] = ()
        # Construction-time config: not appearance, not event-driven, safe to cache.
        self._block_size: int = (
            volume_geometry.block_size
            if volume_geometry is not None
            else image_geometry_2d.block_size
            if image_geometry_2d is not None
            else 32
        )
        self._gpu_budget_bytes_2d: int = gpu_budget_bytes_2d

        # ── 3D GPU resources (only when volume_geometry is provided) ───
        self._block_cache_3d: BlockCache3D | None = None
        self._lut_manager_3d: LutIndirectionManager3D | None = None
        # Which table version each canvas last drew with (pick_drawn_level).
        self._drawn_levels = DrawnLevels()
        if volume_geometry is not None:
            cache_parameters_3d = compute_block_cache_parameters_3d(
                block_size=volume_geometry.block_size,
                gpu_budget_bytes=gpu_budget_bytes_3d,
                overlap=3,
            )
            self._block_cache_3d = BlockCache3D(cache_parameters=cache_parameters_3d)
            self._lut_manager_3d = LutIndirectionManager3D(
                base_layout=volume_geometry.base_layout,
                n_levels=volume_geometry.n_levels,
                level_scale_vecs_data=volume_geometry._scale_vecs_data,
                level_translation_vecs_data=volume_geometry._translation_vecs_data,
                sampling_margin=_IMAGE_SAMPLING_MARGIN_3D,
                level_shapes=volume_geometry.level_shapes,
                border=cache_parameters_3d.overlap,
            )

        # ── 2D GPU resources (only when image_geometry_2d is provided) ─
        self._block_cache_2d: BlockCache2D | None = None
        self._lut_manager_2d: LutIndirectionManager2D | None = None
        self._lut_params_buffer_2d = None
        self._block_scales_buffer_2d = None
        # Viewport base-grid cell bounds (gy0, gx0, gy1, gx1), half-open, from the
        # most-recent plan.  Used to clip stale-slice background tiles out of the
        # LUT so out-of-view old data is not referenced.  None disables clipping.
        self._current_viewport_cells: tuple[int, int, int, int] | None = None
        # 3D equivalent: embeds non-displayed axis positions into BlockKey3D so
        # that bricks from different slice positions are not treated as cache hits.
        self._current_slice_coord_3d: tuple[tuple[int, int], ...] | None = None
        if image_geometry_2d is not None:
            cache_parameters_2d = compute_block_cache_parameters_2d(
                gpu_budget_bytes=gpu_budget_bytes_2d,
                block_size=image_geometry_2d.block_size,
                overlap=TILE_BORDER_2D,
            )
            self._block_cache_2d = BlockCache2D(cache_parameters=cache_parameters_2d)
            self._lut_manager_2d = LutIndirectionManager2D(
                base_layout=image_geometry_2d.base_layout,
                n_levels=image_geometry_2d.n_levels,
                scale_vecs_data=image_geometry_2d._scale_vecs_data,
                translation_vecs_data=image_geometry_2d._translation_vecs_data,
                sampling_margin=_IMAGE_SAMPLING_MARGIN_2D,
                level_shapes=image_geometry_2d.level_shapes,
                border=cache_parameters_2d.overlap,
            )
            self._lut_params_buffer_2d = build_lut_params_buffer_2d(
                image_geometry_2d.base_layout, cache_parameters_2d
            )
            self._block_scales_buffer_2d = build_block_scales_buffer_2d(
                level_scale_vecs_data=image_geometry_2d._scale_vecs_data,
                level_shapes=image_geometry_2d.level_shapes,
                block_size=image_geometry_2d.block_size,
                level_translation_vecs_data=image_geometry_2d._translation_vecs_data,
            )

        # ── Brick-shader-specific buffers (3D only) ──────────────────────
        self._vol_params_buffer: Buffer | None = None
        self._brick_scales_buffer: Buffer | None = None
        self._norm_size: np.ndarray | None = None
        self._dataset_size: np.ndarray | None = None
        self._norm_size_axes: tuple[int, ...] | None = None
        if volume_geometry is not None:
            # ``volume_geometry.level_shapes[0]`` is in displayed-axis order
            # over the 3 displayed axes (e.g. (D, H, W) when displayed=(0,1,2)).
            # Reverse to shader order (x=W, y=H, z=D) via ``swap_axes``.
            ds = volume_geometry.level_shapes[0]
            self._dataset_size = np.asarray(
                swap_axes(tuple(float(s) for s in ds), (2, 1, 0)),
                dtype=np.float64,
            )
            # 3D rendering requires 3 displayed axes.  ``displayed_axes`` is
            # set when constructed via ``from_cellier_model``; if a caller
            # uses the raw constructor with a 3D-equal-ndim transform, fall
            # back to the trailing 3 data axes (preserves prior behaviour).
            axes_for_norm = (
                displayed_axes
                if displayed_axes is not None and len(displayed_axes) == 3
                else tuple(range(self._ndim))[-3:]
            )
            self._norm_size = _norm_size_from_transform(
                self._transform, axes_for_norm, self._dataset_size
            )
            self._norm_size_axes = axes_for_norm
            self._vol_params_buffer = build_vol_params_buffer(
                norm_size=self._norm_size,
                dataset_size=self._dataset_size,
                base_layout=volume_geometry.base_layout,
                cache_info=self._block_cache_3d.info,
            )
            self._check_pick_budget()
            self._brick_scales_buffer = build_brick_scales_buffer(
                volume_geometry._scale_vecs_data,
                level_shapes=volume_geometry.level_shapes,
                block_size=volume_geometry.block_size,
                level_translation_vecs_data=volume_geometry._translation_vecs_data,
            )

        if colormap is None:
            colormap = gfx.cm.viridis

        # ── 3D node ─────────────────────────────────────────────────────
        self.node_3d: gfx.Group | None = None
        self._inner_node_3d: NormSizedVolume | None = None
        self.material_3d: MultiscaleVolumeBrickMaterial | None = None
        self._proxy_tex_3d: gfx.Texture | None = None
        self._aabb_line_3d: gfx.Line | None = None
        if "3d" in render_modes and volume_geometry is not None:
            inner, self.material_3d, self._proxy_tex_3d = self._build_3d_node(
                colormap=colormap,
                clim=clim,
                threshold=threshold,
                attenuation=attenuation,
                pick_write=pick_write,
            )
            self._inner_node_3d = inner
            self.material_3d.render_mode = render_mode
            self.node_3d = gfx.Group()
            self.node_3d.add(inner)
            # Build AABB line with known geometry (geometry available at construction).
            self._aabb_line_3d = self._build_aabb_line_3d()
            self.node_3d.add(self._aabb_line_3d)

        # ── 2D node ─────────────────────────────────────────────────────
        self.node_2d: gfx.Group | None = None
        self._inner_node_2d: gfx.Image | None = None
        self.material_2d: ImageBlockMaterial | None = None
        self._proxy_tex_2d: gfx.Texture | None = None
        self._aabb_line_2d: gfx.Line | None = None
        if "2d" in render_modes and image_geometry_2d is not None:
            inner, self.material_2d, self._proxy_tex_2d = self._build_2d_node(
                colormap=colormap,
                clim=clim,
                interpolation=interpolation,
                pick_write=pick_write,
            )
            self._inner_node_2d = inner
            self.node_2d = gfx.Group()
            self.node_2d.add(inner)
            # Build AABB line with known geometry (geometry available at construction).
            self._aabb_line_2d = self._build_aabb_line_2d()
            self.node_2d.add(self._aabb_line_2d)

        if self.node_3d is not None:
            self.node_3d.render_order = render_order
        if self.node_2d is not None:
            self.node_2d.render_order = render_order

        # Apply node matrices now if displayed_axes are already known.
        # Without this, the matrices stay at identity until the first
        # displayed-axes change, which may never happen in a fixed viewer.
        if self._last_displayed_axes is not None:
            self._update_node_matrix(self._last_displayed_axes)

    # ── Properties ─────────────────────────────────────────────────────

    @property
    def n_levels(self) -> int:
        """Number of LOD levels."""
        if self._volume_geometry is not None:
            return self._volume_geometry.n_levels
        if self._image_geometry_2d is not None:
            return self._image_geometry_2d.n_levels
        if self._full_level_shapes:
            return len(self._full_level_shapes)
        raise RuntimeError("No geometry available")

    # ── Node selection ───────────────────────────────────────────────

    def get_node_for_dims(self, displayed_axes: tuple[int, ...]) -> gfx.Group | None:
        """Rebuild geometry if needed and return the node for *displayed_axes*.

        Calls ``self.rebuild_geometry`` internally using the already-stored
        ``_full_level_shapes``, so the controller supplies no level shapes
        and never calls ``rebuild_geometry`` directly.

        Parameters
        ----------
        displayed_axes : tuple[int, ...]
            The new set of displayed axes.

        Returns
        -------
        gfx.Group or None
            The new active node after geometry rebuild, or ``None`` if the
            required render mode was not built.
        """
        _old_node, new_node = self.rebuild_geometry(
            self._full_level_shapes, displayed_axes
        )
        return new_node

    # ── Geometry rebuild ─────────────────────────────────────────────

    def rebuild_geometry(
        self,
        level_shapes: list[tuple[int, ...]],
        displayed_axes: tuple[int, ...],
    ) -> tuple[gfx.WorldObject | None, gfx.WorldObject | None]:
        """Rebuild geometry and GPU resources after a displayed_axes change.

        Returns ``(old_node, new_node)`` for the active node so the caller
        can swap it in the scene graph.  The geometry of the mode
        *displayed_axes* selects is replaced when its fetch axes changed
        (`_sync_geometry_3d`).

        Parameters
        ----------
        level_shapes : list[tuple[int, ...]]
            Full nD shape per level from the data store.
        displayed_axes : tuple[int, ...]
            The new set of displayed axes.  ``len == 3`` rebuilds the 3D
            geometry using exactly those axes; ``len == 2`` rebuilds the 2D
            geometry.  Also determines which node is the active one to swap.

        Returns
        -------
        tuple[old_node, new_node]
            The previous and replacement pygfx nodes (may be ``None``).
        """
        self._full_level_shapes = list(level_shapes)
        self._last_displayed_axes = displayed_axes

        old_node: gfx.WorldObject | None = None
        new_node: gfx.WorldObject | None = None

        if "3d" in self.render_modes and len(displayed_axes) == 3:
            old_node = self.node_3d
            if self._volume_geometry is None:
                self._lazy_init_3d(displayed_axes)
            else:
                self._sync_geometry_3d(displayed_axes, level_shapes)
            new_node = self.node_3d

        if "2d" in self.render_modes and len(displayed_axes) == 2:
            old_node = self.node_2d
            if self._image_geometry_2d is None:
                self._lazy_init_2d(displayed_axes)
            else:
                self._sync_geometry_2d(displayed_axes, level_shapes)
            new_node = self.node_2d

        return old_node, new_node

    def _sync_geometry_3d(
        self,
        displayed_axes: tuple[int, ...],
        level_shapes: list[tuple[int, ...]],
    ) -> None:
        """Bring the built 3D geometry in line with *displayed_axes*.

        A change of the fetch axes replaces the geometry, because the scale
        and translation vectors are projected onto those axes when it is
        constructed.  A change of the shapes alone (a mutated store) keeps
        the geometry and updates its grids.  Either way the dataset size,
        the proxy box and the params buffer (with its pick layout) follow
        the new level-0 shape.
        """
        fetch_3d = _geometry_fetch_axes(
            self._transform, displayed_axes, len(self._full_level_shapes[0])
        )
        shapes_3d = [tuple(s[ax] for ax in fetch_3d) for s in level_shapes]
        geo = self._volume_geometry
        if fetch_3d != geo.fetch_axes:
            self._volume_geometry = MultiscaleBrickLayout3D(
                level_shapes=shapes_3d,
                level_transforms=self._level_transforms,
                block_size=geo.block_size,
                fetch_axes=fetch_3d,
            )
        elif shapes_3d != geo.level_shapes:
            geo.update(shapes_3d)
        else:
            return
        self._set_volume_params(displayed_axes)
        self._rebuild_3d_resources()

    def _sync_geometry_2d(
        self,
        displayed_axes: tuple[int, ...],
        level_shapes: list[tuple[int, ...]],
    ) -> None:
        """Bring the built 2D geometry in line with *displayed_axes*.

        See `_sync_geometry_3d`.
        """
        fetch_2d = _geometry_fetch_axes(
            self._transform, displayed_axes, len(self._full_level_shapes[0])
        )
        shapes_2d_full = [tuple(s[ax] for ax in fetch_2d) for s in level_shapes]
        shapes_2d = [(s[0], s[1]) for s in shapes_2d_full]
        geo = self._image_geometry_2d
        if fetch_2d != geo.fetch_axes:
            self._image_geometry_2d = MultiscaleTileLayout2D(
                level_shapes=shapes_2d,
                block_size=geo.block_size,
                n_levels=len(level_shapes),
                level_transforms=self._level_transforms,
                fetch_axes=fetch_2d,
            )
            self._rebuild_2d_resources()
        elif shapes_2d != geo.level_shapes:
            geo.update(shapes_2d)
            self._rebuild_2d_resources()

    def _set_volume_params(self, displayed_axes: tuple[int, ...]) -> None:
        """Size the 3D proxy box and its params buffer from the 3D geometry."""
        ds = self._volume_geometry.level_shapes[0]
        self._dataset_size = np.asarray(
            swap_axes(tuple(float(s) for s in ds), (2, 1, 0)),
            dtype=np.float64,
        )
        self._norm_size = _norm_size_from_transform(
            self._transform, displayed_axes, self._dataset_size
        )
        self._norm_size_axes = displayed_axes
        self._vol_params_buffer = build_vol_params_buffer(
            norm_size=self._norm_size,
            dataset_size=self._dataset_size,
            base_layout=self._volume_geometry.base_layout,
            cache_info=self._block_cache_3d.info,
        )
        self._check_pick_budget()

    def _check_pick_budget(self) -> None:
        """Warn once per visual and 3D shape if a pick cannot name a voxel.

        Called wherever the uniform's pick layout is written, which follows
        ``_dataset_size`` (`cellier.render._pick_layout.warn_if_pick_over_budget`).
        """
        if self._warns_pick_budget:
            warn_if_pick_over_budget(
                self._dataset_size, self.visual_model_id, self._visual_name
            )

    # ── GFXVisual protocol ──────────────────────────────────────────────

    def has_node(self, mode: str) -> bool:
        """Return True if the node for *mode* has already been built."""
        if mode == "3d":
            return self.node_3d is not None
        return self.node_2d is not None

    def get_node(self, mode: str) -> gfx.WorldObject | None:
        """Return the already-built node for *mode*, or None if not built."""
        if mode == "3d":
            return self.node_3d
        return self.node_2d

    def build_node(
        self,
        mode: str,
        visual_model,
        displayed_axes: tuple[int, ...],
        level_shapes: list[tuple[int, ...]],
        level_transforms: list,
    ) -> gfx.WorldObject | None:
        """Build the 2D or 3D node for the first time.

        Reads appearance and render_config from *visual_model* at call time.
        Does NOT store *visual_model*.
        """
        self._full_level_shapes = list(level_shapes)
        if mode == "3d":
            if self._volume_geometry is None:
                self._lazy_init_3d(displayed_axes, visual_model)
            return self.node_3d
        else:
            if self._image_geometry_2d is None:
                self._lazy_init_2d(displayed_axes, visual_model)
            return self.node_2d

    def rebuild_node_geometry(
        self,
        mode: str,
        displayed_axes: tuple[int, ...],
        level_shapes: list[tuple[int, ...]],
        level_transforms: list,
    ) -> gfx.WorldObject | None:
        """Rebuild geometry on an already-built node after a dims change."""
        self._full_level_shapes = list(level_shapes)
        self._last_displayed_axes = displayed_axes
        if mode == "3d" and self._volume_geometry is not None:
            self._sync_geometry_3d(displayed_axes, level_shapes)
            return self.node_3d
        if mode == "2d" and self._image_geometry_2d is not None:
            self._sync_geometry_2d(displayed_axes, level_shapes)
            return self.node_2d
        return None

    def _lazy_init_3d(self, displayed_axes: tuple[int, ...], visual_model=None) -> None:
        """Build 3D GPU resources on first entry into 3D mode.

        Built with neutral appearance defaults; the wrapper applies the
        model's appearance afterwards.  *visual_model* is accepted for the
        protocol and ignored.

        Sets ``node_3d.local.matrix`` directly — does NOT call
        ``_update_node_matrix`` so ``node_2d`` (if already built) is left
        unchanged.
        """
        threshold = 0.5
        attenuation = 1.0
        render_mode = "mip"
        pick_write = self._pick_write

        fetch_axes = _geometry_fetch_axes(
            self._transform, displayed_axes, len(self._full_level_shapes[0])
        )
        shapes_3d = [select_axes(s, fetch_axes) for s in self._full_level_shapes]
        self._volume_geometry = MultiscaleBrickLayout3D(
            level_shapes=shapes_3d,
            level_transforms=self._level_transforms,
            block_size=self._block_size,
            fetch_axes=fetch_axes,
        )
        cache_parameters_3d = compute_block_cache_parameters_3d(
            block_size=self._volume_geometry.block_size,
            gpu_budget_bytes=self._gpu_budget_bytes,
            overlap=3,
        )
        self._block_cache_3d = BlockCache3D(cache_parameters=cache_parameters_3d)
        self._lut_manager_3d = LutIndirectionManager3D(
            base_layout=self._volume_geometry.base_layout,
            n_levels=self._volume_geometry.n_levels,
            level_scale_vecs_data=self._volume_geometry._scale_vecs_data,
            level_translation_vecs_data=self._volume_geometry._translation_vecs_data,
            sampling_margin=_IMAGE_SAMPLING_MARGIN_3D,
            level_shapes=self._volume_geometry.level_shapes,
            border=cache_parameters_3d.overlap,
        )
        self._set_volume_params(displayed_axes)
        self._brick_scales_buffer = build_brick_scales_buffer(
            self._volume_geometry._scale_vecs_data,
            level_shapes=self._volume_geometry.level_shapes,
            block_size=self._volume_geometry.block_size,
            level_translation_vecs_data=self._volume_geometry._translation_vecs_data,
        )
        if self.material_2d is not None:
            colormap = self.material_2d.map
            clim = self.material_2d.clim
        else:
            colormap = gfx.cm.viridis
            clim = (0.0, 1.0)
        inner, self.material_3d, self._proxy_tex_3d = self._build_3d_node(
            colormap=colormap,
            clim=clim,
            threshold=threshold,
            attenuation=attenuation,
            pick_write=pick_write,
        )
        self.material_3d.render_mode = render_mode
        self._inner_node_3d = inner
        self._aabb_line_3d = self._build_aabb_line_3d()
        self.node_3d = gfx.Group()
        self.node_3d.add(inner)
        self.node_3d.add(self._aabb_line_3d)
        self._last_displayed_axes = displayed_axes
        if self._spaces is not None and self._transform is not None:
            set_node_matrix(self.node_3d, self._node_matrices()[0])
        self.node_3d.visible = self._visible

    def _lazy_init_2d(self, displayed_axes: tuple[int, ...], visual_model=None) -> None:
        """Build 2D GPU resources on first entry into 2D mode.

        Built with neutral appearance defaults; the wrapper applies the
        model's appearance afterwards.  *visual_model* is accepted for the
        protocol and ignored.

        Sets ``node_2d.local.matrix`` directly — does NOT call
        ``_update_node_matrix`` so ``node_3d`` (if already built) is left
        unchanged.
        """
        interpolation = "linear"
        pick_write = self._pick_write

        fetch_axes = _geometry_fetch_axes(
            self._transform, displayed_axes, len(self._full_level_shapes[0])
        )
        shapes_2d_full = [select_axes(s, fetch_axes) for s in self._full_level_shapes]
        shapes_2d = [(s[0], s[1]) for s in shapes_2d_full]
        self._image_geometry_2d = MultiscaleTileLayout2D(
            level_shapes=shapes_2d,
            block_size=self._block_size,
            n_levels=len(self._full_level_shapes),
            level_transforms=self._level_transforms,
            fetch_axes=fetch_axes,
        )
        cache_parameters_2d = compute_block_cache_parameters_2d(
            gpu_budget_bytes=self._gpu_budget_bytes_2d,
            block_size=self._image_geometry_2d.block_size,
            overlap=TILE_BORDER_2D,
        )
        self._block_cache_2d = BlockCache2D(cache_parameters=cache_parameters_2d)
        self._lut_manager_2d = LutIndirectionManager2D(
            base_layout=self._image_geometry_2d.base_layout,
            n_levels=self._image_geometry_2d.n_levels,
            scale_vecs_data=self._image_geometry_2d._scale_vecs_data,
            translation_vecs_data=self._image_geometry_2d._translation_vecs_data,
            sampling_margin=_IMAGE_SAMPLING_MARGIN_2D,
            level_shapes=self._image_geometry_2d.level_shapes,
            border=cache_parameters_2d.overlap,
        )
        self._lut_params_buffer_2d = build_lut_params_buffer_2d(
            self._image_geometry_2d.base_layout, cache_parameters_2d
        )
        self._block_scales_buffer_2d = build_block_scales_buffer_2d(
            level_scale_vecs_data=self._image_geometry_2d._scale_vecs_data,
            level_shapes=self._image_geometry_2d.level_shapes,
            block_size=self._image_geometry_2d.block_size,
            level_translation_vecs_data=self._image_geometry_2d._translation_vecs_data,
        )
        if self.material_3d is not None:
            colormap = self.material_3d.map
            clim = self.material_3d.clim
        else:
            colormap = gfx.cm.viridis
            clim = (0.0, 1.0)
        inner, self.material_2d, self._proxy_tex_2d = self._build_2d_node(
            colormap=colormap,
            clim=clim,
            interpolation=interpolation,
            pick_write=pick_write,
        )
        self._inner_node_2d = inner
        self._aabb_line_2d = self._build_aabb_line_2d()
        self.node_2d = gfx.Group()
        self.node_2d.add(inner)
        self.node_2d.add(self._aabb_line_2d)
        self._last_displayed_axes = displayed_axes
        if self._spaces is not None and self._transform is not None:
            set_node_matrix(self.node_2d, self._node_matrices()[1])
        self.node_2d.visible = self._visible

    def _rebuild_3d_resources(self) -> None:
        """Rebuild 3D GPU resources after geometry update."""
        geo = self._volume_geometry
        # The bricks were keyed on the old geometry: a new LUT manager makes
        # residency_3d() start a new atlas registry (a new cache id).
        self._block_cache_3d.clear()
        self._lut_manager_3d = LutIndirectionManager3D(
            base_layout=geo.base_layout,
            n_levels=geo.n_levels,
            level_scale_vecs_data=geo._scale_vecs_data,
            level_translation_vecs_data=geo._translation_vecs_data,
            sampling_margin=_IMAGE_SAMPLING_MARGIN_3D,
            level_shapes=geo.level_shapes,
            border=self._block_cache_3d.info.overlap,
        )
        # The brick counts in the scales buffer follow the level shapes.
        self._brick_scales_buffer = build_brick_scales_buffer(
            geo._scale_vecs_data,
            level_shapes=geo.level_shapes,
            block_size=geo.block_size,
            level_translation_vecs_data=geo._translation_vecs_data,
        )
        # Rebuild node preserving current appearance
        if self.node_3d is not None:
            colormap = self.material_3d.map
            clim = self.material_3d.clim
            threshold = self.material_3d.threshold
            attenuation = self.material_3d.attenuation
            old_material, old_node = self.material_3d, self.node_3d
            inner, self.material_3d, self._proxy_tex_3d = self._build_3d_node(
                colormap=colormap,
                clim=clim,
                threshold=threshold,
                attenuation=attenuation,
                pick_write=old_material.pick_write,
            )
            self._inner_node_3d = inner
            self._aabb_line_3d = self._build_aabb_line_3d()
            self.node_3d = gfx.Group()
            self.node_3d.add(inner)
            self.node_3d.add(self._aabb_line_3d)
            _carry_over_node_state(
                old_node, old_material, self.node_3d, self.material_3d
            )
            if self._last_displayed_axes is not None:
                self._update_node_matrix(self._last_displayed_axes)

    def _rebuild_2d_resources(self) -> None:
        """Rebuild 2D GPU resources after geometry update."""
        geo2d = self._image_geometry_2d
        # A new LUT means a new residency (and cache id) on the next plan.
        self._block_cache_2d.clear()
        # Rebuild LUT manager
        self._lut_manager_2d = LutIndirectionManager2D(
            base_layout=geo2d.base_layout,
            n_levels=geo2d.n_levels,
            scale_vecs_data=geo2d._scale_vecs_data,
            translation_vecs_data=geo2d._translation_vecs_data,
            sampling_margin=_IMAGE_SAMPLING_MARGIN_2D,
            level_shapes=geo2d.level_shapes,
            border=self._block_cache_2d.info.overlap,
        )
        # Rebuild param buffers
        self._lut_params_buffer_2d = build_lut_params_buffer_2d(
            geo2d.base_layout, self._block_cache_2d.info
        )
        self._block_scales_buffer_2d = build_block_scales_buffer_2d(
            level_scale_vecs_data=geo2d._scale_vecs_data,
            level_shapes=geo2d.level_shapes,
            block_size=geo2d.block_size,
            level_translation_vecs_data=geo2d._translation_vecs_data,
        )
        # Rebuild node preserving current appearance
        if self.node_2d is not None:
            colormap = self.material_2d.map
            clim = self.material_2d.clim
            interpolation = self.material_2d.interpolation
            old_material, old_node = self.material_2d, self.node_2d
            inner, self.material_2d, self._proxy_tex_2d = self._build_2d_node(
                colormap=colormap,
                clim=clim,
                interpolation=interpolation,
                pick_write=old_material.pick_write,
            )
            self._inner_node_2d = inner
            self._aabb_line_2d = self._build_aabb_line_2d()
            self.node_2d = gfx.Group()
            self.node_2d.add(inner)
            self.node_2d.add(self._aabb_line_2d)
            _carry_over_node_state(
                old_node, old_material, self.node_2d, self.material_2d
            )
            if self._last_displayed_axes is not None:
                self._update_node_matrix(self._last_displayed_axes)

    def set_render_spaces(self, spaces: RenderSpaces | None) -> None:
        """Receive the coordinate systems this visual is placed with."""
        self._spaces = spaces
        if spaces is not None and self._last_displayed_axes is not None:
            self._update_node_matrix(self._last_displayed_axes)

    def _collapsed_origin(self) -> dict[int, float]:
        """Where the dropped data axes sit, for the node matrix."""
        return self._node_constants()

    def _node_matrices(self) -> tuple[object, object]:
        """``(matrix for the 3D node, matrix for the 2D node)``.

        Two matrices because the two nodes are indexed in different spaces:
        the 3D node in the normalized proxy box, the 2D node in level-0
        pixels.  Either entry is ``None`` when the systems cannot express it.
        """
        plain = node_matrix(self._spaces, self._transform, self._collapsed_origin())
        if len(self._spaces.retained_axes) != 3 or self._norm_size is None:
            return plain, plain
        scale, translation = _norm_to_data_params_for(
            self._spaces, self._dataset_size, self._norm_size
        )
        composed = node_matrix(
            self._spaces,
            self._transform,
            self._collapsed_origin(),
            scale,
            translation,
        )
        return composed, plain

    def _update_node_matrix(self, displayed_axes: tuple[int, ...]) -> None:
        """Recompute and apply the pygfx node matrices for *displayed_axes*.

        The composition ``visual -> data -> world -> rendered``,
        reversed into pygfx order once, at the end. A no-op until the
        controller supplies the systems.
        """
        self._last_displayed_axes = displayed_axes
        if self._spaces is None or self._transform is None:
            return
        composed, plain = self._node_matrices()
        if self.node_3d is not None:
            set_node_matrix(self.node_3d, composed)
        if self.node_2d is not None:
            set_node_matrix(self.node_2d, plain)

    # ── 3D planning helpers ───────────────────────────────────────────

    def _plan_bricks(
        self,
        camera_pos_world: np.ndarray,
        frustum_corners_world: np.ndarray | None,
        fov_y_rad: float,
        screen_height_px: float,
        lod_bias: float,
        force_level: int | None,
        view_height_world: float = 0.0,
        render_planes: PlanePlanning | None = None,
        max_bricks: int | None = None,
    ) -> np.ndarray:
        """Run LOD selection, distance sort, frustum cull, and budget truncation.

        Pure with respect to the GPU: it reads the camera and the level
        grids and returns an array.  ``desired_set_3d`` turns the array into
        the atlas's desired set for the chunk scheduler.

        Parameters
        ----------
        camera_pos_world : np.ndarray
            Camera position in world space.
        frustum_corners_world : np.ndarray or None
            Frustum corner points for culling, or ``None`` to skip culling.
        fov_y_rad : float
            Vertical field of view in radians.
        screen_height_px : float
            Viewport height in pixels.
        lod_bias : float
            Bias applied to LOD distance thresholds. Values > 1 prefer coarser
            levels; values < 1 prefer finer. Clamped to a minimum of 1e-6.
        force_level : int or None
            Override level; ``None`` lets LOD selection choose.
        view_height_world : float
            Visible height in world units of an orthographic view
            (``fov_y_rad`` of 0), which selects one level for the whole
            visual.  Unused with a perspective camera.
        render_planes : PlanePlanning or None
            The visual's render planes, in the ``"plane"`` render mode: only
            the bricks they cross are planned, at levels picked by the
            plane's own rule.  ``None`` plans the volume.
        max_bricks : int or None
            The room the atlas has for the target.  Read only for an
            orthographic plane plan, which steps to a coarser level rather
            than overrun it.

        Returns
        -------
        np.ndarray
            The planned brick array after all filtering (may be empty).
        """
        geo = self._volume_geometry
        if geo is None or self._block_cache_3d is None:
            return np.empty((0, 4), dtype=np.int64)

        if self._last_displayed_axes is None:
            raise RuntimeError("_plan_bricks requires displayed_axes to be set.")
        if len(self._last_displayed_axes) != 3:
            raise ValueError(
                f"_plan_bricks expects 3D display, got "
                f"displayed_axes={self._last_displayed_axes}"
            )

        camera_pos_data = self._to_level0_displayed(
            np.asarray(camera_pos_world).reshape(1, -1)
        ).flatten()

        if force_level is None and fov_y_rad > 0:
            safe_bias = max(lod_bias, 1e-6)
            focal_half_height_world = (screen_height_px / 2.0) / np.tan(fov_y_rad / 2.0)
            thresholds: list[float] | None = [
                geo._level_scale_factors[k - 1] * focal_half_height_world / safe_bias
                for k in range(1, geo.n_levels)
            ]
        else:
            thresholds = None

        if frustum_corners_world is not None:
            corners_data = self._to_level0_displayed(frustum_corners_world)
            frustum_planes = frustum_planes_from_corners(corners_data)
        else:
            frustum_planes = None

        if render_planes is not None:
            # Plane mode: its own cull, level rule and orthographic level.
            brick_arr, self._last_plane_plan = plan_plane_bricks(
                geo,
                render_planes,
                clip_rows=self._clip_rows(),
                camera_pos_data=camera_pos_data,
                frustum_planes=frustum_planes,
                fov_y_rad=fov_y_rad,
                screen_height_px=screen_height_px,
                bias=lod_bias,
                force_level=force_level,
                view_height_world=view_height_world,
                max_bricks=max_bricks,
            )
            return brick_arr

        # 1. LOD selection
        if force_level is None and fov_y_rad <= 0:
            # Orthographic: a pixel covers the same world size everywhere, so
            # the whole visual takes one level, by the 2D transition rule.
            voxels_per_pixel = orthographic_voxels_per_pixel(
                self._to_level0_displayed,
                camera_pos_world,
                view_height_world,
                screen_height_px,
            )
            if voxels_per_pixel > 0:
                force_level = select_level_orthographic(
                    geo._level_scale_factors, voxels_per_pixel, lod_bias
                )

        # Cull first: a clipped visual ranks and sorts only the bricks its
        # clipping planes keep.  The exact test still runs in the frustum
        # cull, so the plan is the same rows in the same order.
        clip_rows = self._clip_rows()
        keep = cull_masks(geo._level_grids, clip_rows)

        if force_level is not None:
            brick_arr = select_forced_level(
                geo.base_layout, force_level, geo._level_grids, keep=keep
            )
        else:
            brick_arr = select_levels_from_cache(
                geo._level_grids,
                geo.n_levels,
                camera_pos_data,
                thresholds=thresholds,
                base_layout=geo.base_layout,
                keep=keep,
            )

        # 2. Distance sort
        brick_arr = sort_bricks_by_distance(
            brick_arr,
            camera_pos_data,
            geo.block_size,
            scale_vecs_shader=geo._scale_arr_shader,
            translation_vecs_shader=geo._translation_arr_shader,
        )

        # 3. Frustum cull, with the clipping planes as further half-spaces.
        # They apply with no frustum too: a clipped brick is never drawn.
        if clip_rows is not None:
            frustum_planes = (
                clip_rows
                if frustum_planes is None
                else np.concatenate([frustum_planes, clip_rows])
            )
        if frustum_planes is not None:
            brick_arr, _ = bricks_in_frustum(
                brick_arr,
                geo.block_size,
                frustum_planes,
                level_scale_arr_shader=geo._scale_arr_shader,
                level_translation_arr_shader=geo._translation_arr_shader,
            )

        # Truncation to the atlas's budget happens in desired_set_3d, after
        # the backstop has taken its share.
        return brick_arr

    def _make_cell_ranges(self) -> Any:
        """A new atlas's per-cell range table; an image keeps none."""
        return None

    def _make_surface_map(self) -> Any:
        """A new atlas's coarse-level copy; an image keeps none."""
        return None

    def residency_3d(self) -> ImageResidency3D | None:
        """The chunk scheduler's adapter for this slot's 3D atlas.

        ``None`` until the 3D resources exist.  A new adapter (with a new
        cache id) replaces the old one when the atlas, its LUT or the
        displayed axes change: keys from the old layout mean nothing in the
        new one, so the scheduler drops the old registry.
        """
        if (
            self._block_cache_3d is None
            or self._lut_manager_3d is None
            or self._volume_geometry is None
        ):
            return None
        residency = self._residency_3d
        if (
            residency is None
            or residency.block_cache is not self._block_cache_3d
            or residency.lut_manager is not self._lut_manager_3d
            or (
                # Only a 3D layout change re-keys the atlas; 2D leaves it be.
                len(self._last_displayed_axes or ()) == 3
                and self._residency_axes != self._last_displayed_axes
            )
        ):
            self._block_cache_3d.clear()
            residency = make_residency_3d(
                self._block_cache_3d,
                self._lut_manager_3d,
                self._volume_geometry.block_size,
                self._level_transforms,
                self._ndim,
                brick_max=_brick_max_image,
                on_write=self._on_brick_written_3d,
                current_slice_only=self._current_slice_only,
                cell_ranges=self._make_cell_ranges(),
                surface_map=self._make_surface_map(),
            )
            self._residency_3d = residency
            if len(self._last_displayed_axes or ()) == 3:
                self._residency_axes = self._last_displayed_axes
        return residency

    def _on_brick_written_3d(self) -> None:
        """Reveal the bounding box once the first brick is on the GPU."""
        if self._data_ready_3d:
            return
        self._data_ready_3d = True
        if self._aabb_line_3d is not None:
            self._aabb_line_3d.visible = self._aabb_enabled and not self._slice_mode
        if self._data_ready_listener is not None:
            self._data_ready_listener()

    def desired_set_3d(
        self,
        brick_arr: np.ndarray | None,
        fill: dict[int, int] | None = None,
        backstop_arr: np.ndarray | None = None,
        loading: ProgressiveLoadingConfig | None = None,
    ) -> DesiredSet | None:
        """The desired set of this slot's atlas for a planned brick array.

        Parameters
        ----------
        brick_arr : np.ndarray or None
            Output of ``_plan_bricks`` (the target), from this slot or the
            wrapper's planning slot.  ``None`` plans no target.
        fill : dict[int, int] or None
            Selection overrides, e.g. ``{channel_axis: channel}``.
        backstop_arr : np.ndarray or None
            Output of ``_plan_backstop_3d``.
        loading : ProgressiveLoadingConfig or None
            For the backstop cap and the intermediate stages.

        Returns
        -------
        DesiredSet or None
            ``None`` without 3D resources.
        """
        residency = self.residency_3d()
        if residency is None:
            return None
        return desired_bricks(
            self,
            residency,
            brick_arr,
            backstop_arr=backstop_arr,
            backstop_cap=backstop_cap_for(loading, residency),
            fill=fill,
            loading=loading,
        )

    # ── 2D planning helpers ───────────────────────────────────────────

    def _plan_tiles_2d(
        self,
        camera_pos_world: np.ndarray,
        viewport_width_px: float,
        world_width: float,
        view_min_world: np.ndarray | None,
        view_max_world: np.ndarray | None,
        lod_bias: float,
        force_level: int | None,
        use_culling: bool,
    ) -> np.ndarray:
        """Run 2D LOD selection, sort and viewport cull.

        Pure with respect to the GPU.  Sets ``_current_viewport_cells`` (the
        background clip); ``desired_set_2d`` truncates to the atlas and
        turns the array into its desired set.

        Returns
        -------
        np.ndarray
            ``(N, 3)`` rows ``[level, g0, g1]`` in load order (nearest the
            camera first).
        """
        geo2d = self._image_geometry_2d
        if geo2d is None or self._block_cache_2d is None:
            return np.empty((0, 3), dtype=np.int64)

        block_size = geo2d.block_size
        n_levels = geo2d.n_levels
        camera_pos, view_min, view_max, voxel_width = self._view_2d(
            camera_pos_world, world_width, view_min_world, view_max_world
        )
        if not use_culling:
            view_min = view_max = None

        self._current_viewport_cells = self._viewport_cells_from_view_bounds(
            view_min, view_max, block_size
        )

        # 1. LOD selection
        tile_arr = select_lod_2d(
            geo2d._level_grids,
            n_levels,
            viewport_width_px=viewport_width_px,
            voxel_width=voxel_width,
            lod_bias=lod_bias,
            force_level=force_level,
            level_scale_factors=geo2d._level_scale_factors,
        )

        # 2. Distance sort
        tile_arr = sort_tiles_by_distance_2d(
            tile_arr,
            camera_pos,
            block_size,
            level_scale_arr_shader=geo2d._scale_arr_shader,
            level_translation_arr_shader=geo2d._translation_arr_shader,
        )

        n_total = len(tile_arr)

        # 3. Viewport culling
        if view_min is not None:
            tile_arr, _ = viewport_cull_2d(
                tile_arr,
                block_size,
                view_min,
                view_max,
                level_scale_arr_shader=geo2d._scale_arr_shader,
                level_translation_arr_shader=geo2d._translation_arr_shader,
            )
        # Tiles wholly on the clipped side of a clip line are not fetched.
        clip_rows = self._clip_rows()
        if clip_rows is not None:
            tile_arr, _ = half_plane_cull_2d(
                tile_arr,
                block_size,
                clip_rows,
                level_scale_arr_shader=geo2d._scale_arr_shader,
                level_translation_arr_shader=geo2d._translation_arr_shader,
            )
        self._last_plan_stats = {"total_required": n_total, "n_needed": len(tile_arr)}
        return tile_arr

    def _view_2d(
        self,
        camera_pos_world: np.ndarray,
        world_width: float,
        view_min_world: np.ndarray | None,
        view_max_world: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, float]:
        """The 2D view in level-0 data space.

        Returns
        -------
        camera_pos : np.ndarray
            ``(x, y, 0)``, the canvas centre.
        view_min, view_max : np.ndarray or None
            The viewport's bounds ``(x, y)``; ``None`` without a viewport.
        voxel_width : float
            Visible width in level-0 voxels, for LOD selection.
        """
        displayed = self._last_displayed_axes
        sub_2d = _displayed_submatrix(self._transform, displayed)
        world_to_voxel_scale_2d = _world_to_voxel_scale_2d(
            sub_2d, _is_axis_aligned_view(self._transform, displayed)
        )
        voxel_width = world_width * world_to_voxel_scale_2d

        camera_pos_2d = self._to_level0_displayed(
            np.asarray(camera_pos_world)[:2].reshape(1, -1)
        ).flatten()
        camera_pos = np.array(
            [camera_pos_2d[0], camera_pos_2d[1], 0.0], dtype=np.float32
        )
        if view_min_world is None or view_max_world is None:
            return camera_pos, None, None, voxel_width
        cx = float(camera_pos_world[0])
        cy = float(camera_pos_world[1])
        half_w = world_width / 2.0
        half_h = (float(view_max_world[1]) - float(view_min_world[1])) / 2.0
        corners_pygfx = np.array(
            [
                [cx - half_w, cy - half_h],
                [cx + half_w, cy - half_h],
                [cx + half_w, cy + half_h],
                [cx - half_w, cy + half_h],
            ],
            dtype=np.float64,
        )
        corners_data_2d = self._to_level0_displayed(corners_pygfx)
        return (
            camera_pos,
            corners_data_2d.min(axis=0),
            corners_data_2d.max(axis=0),
            voxel_width,
        )

    def residency_2d(self) -> ImageResidency2D | None:
        """The chunk scheduler's adapter for this slot's 2D atlas.

        ``None`` until the 2D resources exist.  A new adapter (with a new
        cache id) replaces the old one when the atlas or its LUT changes.
        Displayed axes need no re-key: a tile's slice id records which axes
        were collapsed.
        """
        if self._block_cache_2d is None or self._lut_manager_2d is None:
            return None
        residency = self._residency_2d
        if (
            residency is None
            or residency.block_cache is not self._block_cache_2d
            or residency.lut_manager is not self._lut_manager_2d
        ):
            self._block_cache_2d.clear()
            residency = make_residency_2d(
                self._block_cache_2d,
                self._lut_manager_2d,
                self._image_geometry_2d.block_size,
                self._level_transforms,
                self._ndim,
                on_write=self._on_tile_written_2d,
            )
            self._residency_2d = residency
        return residency

    def _on_tile_written_2d(self) -> None:
        """Reveal the bounding box once the first tile is on the GPU."""
        if self._data_ready_2d:
            return
        self._data_ready_2d = True
        if self._aabb_line_2d is not None:
            self._aabb_line_2d.visible = self._aabb_enabled
        if self._data_ready_listener_2d is not None:
            self._data_ready_listener_2d()

    def desired_set_2d(
        self,
        tile_arr: np.ndarray | None,
        fill: dict[int, int] | None = None,
        backstop_arr: np.ndarray | None = None,
        loading: ProgressiveLoadingConfig | None = None,
    ) -> DesiredSet | None:
        """The desired set of this slot's 2D atlas for a planned tile array.

        Parameters
        ----------
        tile_arr : np.ndarray or None
            Output of ``_plan_tiles_2d`` (the target), from this slot or the
            wrapper's planning slot.  ``None`` plans no target.
        fill : dict[int, int] or None
            Selection overrides, e.g. ``{channel_axis: channel}``.
        backstop_arr : np.ndarray or None
            Output of ``_plan_backstop_2d``.
        loading : ProgressiveLoadingConfig or None
            For the backstop cap and the intermediate stages.

        Returns
        -------
        DesiredSet or None
            ``None`` without 2D resources.
        """
        residency = self.residency_2d()
        if residency is None:
            return None
        residency.viewport_cells = self._current_viewport_cells
        return desired_bricks(
            self,
            residency,
            tile_arr,
            backstop_arr=backstop_arr,
            backstop_cap=backstop_cap_for(loading, residency),
            fill=fill,
            loading=loading,
        )

    # ── EventBus handler methods ─────────────────────────────────────────

    def on_transform_changed(self, event: TransformChangedEvent) -> None:
        """Update stored transform, norm_size uniform, and pygfx node matrix."""
        self._transform = effective_transform(event.transform)

        # Recompute norm_size and push the updated uniform buffer so the
        # proxy cube shape stays consistent with the new transform.
        if self._dataset_size is not None:
            self._norm_size = _norm_size_from_transform(
                self._transform, self._norm_size_axes, self._dataset_size
            )
            if self._vol_params_buffer is not None:
                buf_data = self._vol_params_buffer.data
                buf_data["norm_size_x"] = float(self._norm_size[0])
                buf_data["norm_size_y"] = float(self._norm_size[1])
                buf_data["norm_size_z"] = float(self._norm_size[2])
                self._vol_params_buffer.update_full()
            if self._inner_node_3d is not None:
                self._inner_node_3d.update_norm_size(self._norm_size)
            # The wireframe lives in normalized space, which rescales with
            # norm_size, so its geometry must be rebuilt (not just the matrix).
            if self._aabb_line_3d is not None and self._dataset_size is not None:
                box = norm_full_extent_box(self._dataset_size, self._norm_size)
                self._aabb_line_3d.geometry = gfx.Geometry(
                    positions=_box_wireframe_positions(box[0], box[1])
                )

        if self._last_displayed_axes is not None:
            self._update_node_matrix(self._last_displayed_axes)

    def on_appearance_changed(self, event: AppearanceChangedEvent) -> None:
        """Apply GPU-only appearance changes."""
        if event.field_name == "color_map":
            from cmap import Colormap

            colormap = (
                Colormap(event.new_value)
                if isinstance(event.new_value, str)
                else event.new_value
            )
            new_map = colormap.to_pygfx(N=256)
            if self.material_3d is not None:
                self.material_3d.map = new_map
            if self.material_2d is not None:
                self.material_2d.map = new_map
        elif event.field_name == "clim":
            if self.material_3d is not None:
                self.material_3d.clim = event.new_value
            if self.material_2d is not None:
                self.material_2d.clim = event.new_value
        elif event.field_name == "iso_threshold":
            if self.material_3d is not None:
                self.material_3d.threshold = float(event.new_value)
        elif event.field_name == "attenuation":
            if self.material_3d is not None:
                self.material_3d.attenuation = float(event.new_value)
        elif event.field_name == "ray_steps_per_voxel":
            if self.material_3d is not None:
                self.material_3d.ray_steps_per_voxel = float(event.new_value)
        elif event.field_name == "render_mode":
            if self.material_3d is not None:
                self.material_3d.render_mode = event.new_value
        elif event.field_name == "render_order":
            if self.node_3d is not None:
                self.node_3d.render_order = event.new_value
            if self.node_2d is not None:
                self.node_2d.render_order = event.new_value
        elif event.field_name == "opacity":
            for mat in (self.material_3d, self.material_2d):
                if mat is not None:
                    mat.opacity = event.new_value
        elif event.field_name in ("depth_test", "depth_write", "depth_compare"):
            for mat in (self.material_3d, self.material_2d):
                if mat is not None:
                    setattr(mat, event.field_name, event.new_value)
        elif event.field_name == "interpolation":
            for mat in (self.material_3d, self.material_2d):
                if mat is not None:
                    mat.interpolation = event.new_value
        elif event.field_name == "transparency_mode":
            for mat in (self.material_3d, self.material_2d):
                if mat is not None:
                    mat.alpha_mode = event.new_value

    def on_visibility_changed(self, event: VisualVisibilityChangedEvent) -> None:
        """Apply visibility change to all render nodes."""
        self._visible = event.visible
        if self.node_3d is not None:
            self.node_3d.visible = event.visible
        if self.node_2d is not None:
            self.node_2d.visible = event.visible

    def _begin_region_planning(self, selection) -> None:
        """Start a planning call, applying the image slicing rule first."""
        self._begin_plane_planning(selection, self._unsliced_data_axes)

    def pick_data_coordinate(
        self, hit_object, pick_info: dict
    ) -> tuple[float, ...] | None:
        """Level-0 data coordinate of a pick on this visual (displayed axes).

        3-D bricks read the level-0 voxel position the hit node decoded with
        its own pick layout (``voxel_pos``), so a pick of a frame drawn before
        the dataset size changed keeps its coordinate; the 2-D node is a
        tile-grid proxy whose ``index`` is rescaled to level-0 pixels.  See
        `cellier.render.visuals._pick`.
        """
        if isinstance(hit_object, NormSizedVolume):
            return multiscale_volume_data_coordinate(pick_info)
        if isinstance(hit_object, gfx.Image):
            if self._image_geometry_2d is None:
                return None
            return multiscale_image_data_coordinate(
                pick_info,
                self._image_geometry_2d.level_shapes[0],
                self._image_geometry_2d.base_layout.grid_dims,
            )
        return None

    def note_drawn(self, canvas_id) -> None:
        """Record the tables a frame of *canvas_id* is about to draw with."""
        self._drawn_levels.note(canvas_id, self._lut_manager_3d, self._lut_manager_2d)

    def pick_drawn_level(self, hit_object, coordinate, canvas_id=None) -> int | None:
        """The pyramid level drawn at a pick, 1-based (1 is the finest).

        The level of the brick (3D) or tile (2D) that holds the hit, read from
        the table the shader reads; ``None`` when none covers it, or, given a
        *canvas_id*, when the table changed since that canvas drew (the pick
        buffer is the frame it drew, and the table no longer describes it).
        See `cellier.render.visuals._drawn_level`.
        """
        return self._drawn_levels.level(
            hit_object,
            coordinate,
            canvas_id,
            self._lut_manager_3d,
            self._lut_manager_2d,
        )

    def on_pick_write_changed(self, event: PickWriteChangedEvent) -> None:
        """Update pick_write on all active materials."""
        for mat in (self.material_3d, self.material_2d):
            if mat is not None:
                mat.pick_write = event.pick_write

    def on_aabb_changed(self, event: AABBChangedEvent) -> None:
        """Apply an AABB parameter change.

        ``enabled`` toggles AABB line visibility (guarded by data-ready
        flags so the line cannot appear before the first brick/tile batch).
        ``color`` updates the line material.

        Parameters
        ----------
        event : AABBChangedEvent
            Carries ``field_name`` and ``new_value``.
        """
        if event.field_name == "enabled":
            self._aabb_enabled = event.new_value
            if self._aabb_line_3d is not None:
                self._aabb_line_3d.visible = (
                    event.new_value and self._data_ready_3d and not self._slice_mode
                )
            if self._aabb_line_2d is not None:
                self._aabb_line_2d.visible = event.new_value and self._data_ready_2d
        elif event.field_name == "color":
            self._aabb_color = event.new_value
            for line in (self._aabb_line_3d, self._aabb_line_2d):
                if line is not None:
                    line.material.color = event.new_value
        elif event.field_name == "line_width":
            self._aabb_line_width = event.new_value
            for line in (self._aabb_line_3d, self._aabb_line_2d):
                if line is not None:
                    line.material.thickness = event.new_value

    def on_data_store_contents_changed(
        self, event: DataStoreContentsChangedEvent
    ) -> None:
        """Do nothing: the controller invalidates the bricks a change touches.

        It calls ``RenderManager.invalidate_store`` right after this event, so
        the chunk scheduler reads those bricks again.
        """
        pass

    def on_data_store_metadata_changed(
        self, event: DataStoreMetadataChangedEvent
    ) -> None:
        """Do nothing: a change of the level shapes does not rebuild the geometry.

        The controller has already invalidated the bricks the store fed and
        refreshed the visual's extents.
        """
        pass

    def tick(self) -> None:
        """Advance jitter seed for the brick shader."""
        if self.material_3d is not None:
            self.material_3d.tick()

    def reset_tick(self) -> None:
        """Rewind the per-frame jitter seed to its construction value.

        The counterpart to `tick`, called before a reproducible capture.
        This is the only visual with per-frame state; every other ``tick`` is
        a no-op and needs no reset.
        """
        if self.material_3d is not None:
            self.material_3d.reset_frame_index()

    def close(self) -> None:
        """Free this slot's GPU textures and drop its caches.  Unusable afterwards.

        The textures are destroyed rather than dropped: pygfx's bind-group
        cache would otherwise keep their GPU memory after the slot is gone.
        """
        textures = [self._proxy_tex_3d, self._proxy_tex_2d]
        for cache in (self._block_cache_3d, self._block_cache_2d):
            if cache is not None:
                textures.append(cache.cache_tex)
        if self._lut_manager_3d is not None:
            textures += [
                self._lut_manager_3d.lut_tex,
                self._lut_manager_3d.brick_max_tex,
            ]
        if self._lut_manager_2d is not None:
            textures.append(self._lut_manager_2d.lut_tex)
        destroy_textures(*textures)
        self._residency_3d = self._residency_2d = None
        self._data_ready_listener = self._data_ready_listener_2d = None
        self._block_cache_3d = self._lut_manager_3d = None
        self._block_cache_2d = self._lut_manager_2d = None
        self._proxy_tex_3d = self._proxy_tex_2d = None

    # ── Private helpers ─────────────────────────────────────────────────

    def _build_aabb_line_3d(self) -> gfx.Line:
        """Build the 3D AABB wireframe line in normalized space.

        The wireframe lives in the node's normalized local space, so it uses
        the same ``norm_full_extent_box`` as ``NormSizedVolume.get_bounding_box``
        — both wrap the full voxel extent (data ``[-0.5, N-0.5]``).
        """
        if self._norm_size is not None and self._dataset_size is not None:
            box = norm_full_extent_box(self._dataset_size, self._norm_size)
            positions = _box_wireframe_positions(box[0], box[1])
        else:
            positions = _box_wireframe_positions(np.zeros(3), np.ones(3))
        return _make_aabb_line(positions, self._aabb_color, self._aabb_line_width)

    def _build_aabb_line_2d(self) -> gfx.Line:
        """Build the 2D AABB wireframe rect for the current geometry."""
        if self._image_geometry_2d is not None:
            h, w = self._image_geometry_2d.level_shapes[0]
            # pixel i center at i, edges at i±0.5: rect spans [-0.5, N-0.5],
            # matching the center-at-integer node placement in _build_2d_node.
            positions = _rect_wireframe_positions(
                np.array([-0.5, -0.5]),
                np.array([float(w) - 0.5, float(h) - 0.5]),
            )
        else:
            positions = _rect_wireframe_positions(np.zeros(2), np.ones(2))
        return _make_aabb_line(positions, self._aabb_color, self._aabb_line_width)

    def _build_3d_node(
        self,
        colormap: gfx.TextureMap,
        clim: tuple[float, float],
        threshold: float,
        attenuation: float = 1.0,
        pick_write: bool = True,
    ) -> tuple[NormSizedVolume, MultiscaleVolumeBrickMaterial, gfx.Texture]:
        """Construct the proxy texture, brick material, and Volume node.

        The brick shader generates its own box geometry from
        ``u_vol_params.norm_size_*``, so the proxy texture is a small
        dummy (2x2x2) and the inner Volume node has identity local
        transform.  The Group node's matrix (set by
        ``_update_node_matrix``) maps normalized -> world.

        NormSizedVolume is used so that pygfx's bounding box machinery sees
        the correct [-norm_size/2, norm_size/2] bounds rather than the
        asymmetric box derived from the 2x2x2 proxy texture dimensions.
        """
        proxy_data = np.zeros((2, 2, 2), dtype=np.float32)
        proxy_tex = gfx.Texture(proxy_data, dim=3)

        material = self._material_3d_class(
            cache_texture=self._block_cache_3d.cache_tex,
            lut_texture=self._lut_manager_3d.lut_tex,
            brick_max_texture=self._lut_manager_3d.brick_max_tex,
            vol_params_buffer=self._vol_params_buffer,
            block_scales_buffer=self._brick_scales_buffer,
            clim=clim,
            map=colormap,
            threshold=threshold,
            attenuation=attenuation,
            pick_write=pick_write,
            render_planes_buffer=self._render_planes_buffer,
        )

        geometry = gfx.Geometry(grid=proxy_tex)
        vol = NormSizedVolume(
            geometry,
            material,
            norm_size=self._norm_size,
            dataset_size=self._dataset_size,
        )
        # No inner transform — vertex shader uses normalized space.

        return vol, material, proxy_tex

    def _build_2d_node(
        self,
        colormap: gfx.TextureMap,
        clim: tuple[float, float],
        interpolation: str,
        pick_write: bool = True,
    ) -> tuple[gfx.Image, ImageBlockMaterial, gfx.Texture]:
        gh, gw = self._image_geometry_2d.base_layout.grid_dims

        proxy_data = np.zeros((gh, gw), dtype=np.float32)
        proxy_tex = gfx.Texture(proxy_data, dim=2)

        material = ImageBlockMaterial(
            cache_texture=self._block_cache_2d.cache_tex,
            lut_texture=self._lut_manager_2d.lut_tex,
            lut_params_buffer=self._lut_params_buffer_2d,
            block_scales_buffer=self._block_scales_buffer_2d,
            clim=clim,
            map=colormap,
            pick_write=pick_write,
        )

        geometry = gfx.Geometry(grid=proxy_tex)
        image = gfx.Image(geometry, material)

        bs = self._image_geometry_2d.block_size
        h, w = self._image_geometry_2d.level_shapes[0]
        # Proxy grid rounds up to whole tiles. Apply a per-axis correction so
        # the displayed quad footprint matches the true finest-level (W, H).
        sx = float(w) / float(gw * bs)
        sy = float(h) / float(gh * bs)
        scale_x = float(bs) * sx
        scale_y = float(bs) * sy
        image.local.scale = (scale_x, scale_y, 1.0)
        # pygfx places proxy texel 0's center at the local origin, so the scaled
        # quad spans [-0.5*scale, W-0.5*scale]. Shift by (scale - 1)/2 so the
        # footprint is [-0.5, W-0.5]: data pixel i centered on world i, matching
        # the memory gfx.Image and the multiscale volume (center-at-integer).
        image.local.position = ((scale_x - 1.0) * 0.5, (scale_y - 1.0) * 0.5, 0.0)

        return image, material, proxy_tex


# ---------------------------------------------------------------------------
# GFXMultiscaleImageVisual
# ---------------------------------------------------------------------------


def _slot_geometries(
    transform,
    level_shapes: list[tuple[int, ...]],
    level_transforms: list,
    render_modes: set[str],
    displayed_axes: tuple[int, ...],
    block_size: int,
) -> tuple[MultiscaleBrickLayout3D | None, MultiscaleTileLayout2D | None]:
    """Build a slot's geometry for the mode *displayed_axes* selects.

    The other mode's geometry is built lazily on first entry into it.
    ``select_axes`` projects each level shape onto the data axes the
    displayed world axes map to; the level transforms are handed over whole.
    """
    volume_geometry = None
    image_geometry_2d = None
    fetch = _geometry_fetch_axes(transform, displayed_axes, len(level_shapes[0]))
    if len(displayed_axes) == 3 and "3d" in render_modes:
        volume_geometry = MultiscaleBrickLayout3D(
            level_shapes=[select_axes(s, fetch) for s in level_shapes],
            level_transforms=list(level_transforms),
            block_size=block_size,
            fetch_axes=fetch,
        )
    elif len(displayed_axes) == 2 and "2d" in render_modes:
        image_geometry_2d = MultiscaleTileLayout2D(
            level_shapes=[select_axes(s, fetch) for s in level_shapes],
            block_size=block_size,
            n_levels=len(level_shapes),
            level_transforms=list(level_transforms),
            fetch_axes=fetch,
        )
    return volume_geometry, image_geometry_2d


def _footprint_points(polygon: np.ndarray) -> np.ndarray | None:
    """A slice footprint's vertices in the slice node's pygfx order.

    *polygon* is ``(M, 2)`` in displayed world coordinates, in the view's
    displayed-axes order (``slice_footprint``).  The slice node's rendered
    system puts the displayed axes at their world positions and the slice
    at depth 0, so pygfx ``(x, y)`` is the reverse and ``z`` is 0.  ``None``
    when the slice misses the data (fewer than three vertices).
    """
    polygon = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(polygon) < 3:
        return None
    points = np.zeros((len(polygon), 3), dtype=np.float64)
    points[:, 0] = polygon[:, 1]
    points[:, 1] = polygon[:, 0]
    return points


class _SliceBoundsGroup(gfx.Group):
    """A visual's 3D group, bounded by the slice footprint on the brick route.

    In a 2D view on the brick route the 3D node draws one slice of the
    volume: its bounds are that slice's footprint, not the volume's box,
    so the node reports the bounds of what it draws.  A hidden
    child still counts toward a group's bounding box, which is why the
    box is replaced here rather than its children hidden.
    """

    slice_mode: bool = False
    #: ``(2, 3)`` pygfx-order bounds of the footprint, or ``None`` when the
    #: slice misses the data.
    slice_bounds: np.ndarray | None = None

    def get_bounding_box(self) -> np.ndarray | None:
        if self.slice_mode:
            return None if self.slice_bounds is None else self.slice_bounds.copy()
        return super().get_bounding_box()


class GFXMultiscaleImageVisual(RenderPlanesMixin, ClippingPlanesMixin):
    """Render-layer visual for one ``MultiscaleImageVisual``.

    Draws the image single-channel or composited from a pool of
    `_MultiscaleImageSlot`.  The pool holds one slot when the visual
    has no ``channel_axis``, so a plain image keeps the whole GPU budget, and
    ``max_channels`` slots when it does, each with ``budget / pool size``.
    Slots are keyed by channel index; single mode on index ``k`` reuses
    ``k``'s slot, and a full pool reassigns the least recently drawn slot the
    current mode does not need.

    Each plan runs LOD selection once, on the first drawn slot, and
    materializes the result per drawn channel.  Every channel's cache keys
    carry its own index on the channel axis, so a switch between the modes
    finds the bricks either mode already loaded.

    Parameters
    ----------
    visual_model : MultiscaleImageVisual
        The model, held for the life of the visual.
    level_shapes : list[tuple[int, ...]]
        Full nD shape per level, finest first.
    render_modes : set[str]
        Which nodes to build: ``{"2d"}``, ``{"3d"}``, or ``{"2d", "3d"}``.
    displayed_axes : tuple[int, ...]
        The world axes displayed at construction.
    """

    #: Clipped bricks and tiles are not fetched, so a change of planes
    #: changes the plan.
    clipping_planes_affect_request: bool = True

    #: 3D loads go through the chunk scheduler (``plan`` / ``residencies``).
    chunked: bool = True
    #: Applies the image slicing rule itself, so the scene manager's
    #: data-coverage pre-check does not skip it.
    decides_empty_slices: bool = True
    #: The slot class the pool is built from; a MaskedImage's mask side
    #: builds its own.
    _slot_class: type = _MultiscaleImageSlot

    def __init__(
        self,
        visual_model: MultiscaleImageVisual,
        level_shapes: list[tuple[int, ...]],
        render_modes: set[str],
        displayed_axes: tuple[int, ...],
    ) -> None:
        invalid = render_modes - {"2d", "3d"}
        if invalid or not render_modes:
            raise ValueError(
                f"render_modes must be a non-empty subset of {{'2d', '3d'}}, "
                f"got {render_modes!r}"
            )
        self.visual_model_id: UUID = visual_model.id
        self.render_modes = render_modes
        self._visual_model = visual_model
        self._channel_axis: int | None = visual_model.channel_axis
        self._full_level_shapes = [tuple(shape) for shape in level_shapes]
        self._level_transforms = list(visual_model.level_transforms)
        self._transform = effective_transform(visual_model.transform)
        self._spaces: RenderSpaces | None = None
        self._last_displayed_axes: tuple[int, ...] = tuple(displayed_axes)
        self._pick_write: bool = visual_model.pick_write
        self._visible: bool = visual_model.appearance.visible
        self._slice_empty: bool = False

        config = visual_model.render_config
        n_slots = 1 if self._channel_axis is None else visual_model.max_channels
        # The budget is split between the channels the visual can *draw*, not
        # between the pool's slots: the pool is sized by ``max_channels`` so a
        # channel can be added later, but an unused slot's cache would only
        # take budget away from the ones drawing.  A visual with no channel
        # axis, or none configured, keeps the whole budget.
        n_budget = max(1, len(visual_model.channels))
        budget_3d = max(1, config.gpu_budget_bytes // n_budget)
        budget_2d = max(1, config.gpu_budget_bytes_2d // n_budget)
        self._slots: list[_MultiscaleImageSlot] = []
        for index in range(n_slots):
            volume_geometry, image_geometry_2d = _slot_geometries(
                self._transform,
                self._full_level_shapes,
                self._level_transforms,
                render_modes,
                self._last_displayed_axes,
                config.block_size,
            )
            slot = self._slot_class(
                visual_model_id=visual_model.id,
                visual_name=visual_model.name,
                volume_geometry=volume_geometry,
                image_geometry_2d=image_geometry_2d,
                render_modes=render_modes,
                displayed_axes=self._last_displayed_axes,
                interpolation=visual_model.appearance.interpolation,
                gpu_budget_bytes_3d=budget_3d,
                gpu_budget_bytes_2d=budget_2d,
                transform=self._transform,
                full_level_transforms=self._level_transforms,
                full_level_shapes=self._full_level_shapes,
                # One wireframe per visual: the first slot draws it.
                aabb_enabled=visual_model.aabb.enabled if index == 0 else False,
                aabb_color=visual_model.aabb.color,
                aabb_line_width=visual_model.aabb.line_width,
                render_order=visual_model.appearance.render_order,
                pick_write=self._pick_write,
                render_planes_buffer=self.render_planes_buffer,
            )
            slot._block_size = config.block_size
            # Weakly: the slots are this visual's, so a strong bound method
            # would be a cycle keeping every slot's caches alive.
            slot._data_ready_listener = weak_callback(self._reveal_aabb_3d)
            slot._data_ready_listener_2d = weak_callback(self._reveal_aabb_2d)
            slot.key = None
            slot.last_drawn = 0
            slot.color_map_source = None
            slot.colormap = None
            self._slots.append(slot)

        self._slot_for_key: dict[int, int] = {}
        self._drawn: dict[int, int] = {}
        self._clock = 0
        # The brick route: the three world axes a 2D view's slice node
        # draws, the slice normal first, or ``None`` on the planar path.
        # Set by the controller (``set_slice_route``).
        self._slice_axes: tuple[int, int, int] | None = None
        # The slab projection the slice node draws, or ``None`` for the
        # plane.  Set by the controller (``set_slab``).
        self._slab: SlabSettings | None = None

        self.node_3d: gfx.Group | None = (
            _SliceBoundsGroup() if "3d" in render_modes else None
        )
        self.node_2d: gfx.Group | None = gfx.Group() if "2d" in render_modes else None
        # The slice footprint's outline, drawn in place of the box wireframe
        # on the brick route; built on first use.
        self._footprint_line: gfx.Line | None = None
        for slot in self._slots:
            if self.node_3d is not None and slot.node_3d is not None:
                self.node_3d.add(slot.node_3d)
            if self.node_2d is not None and slot.node_2d is not None:
                self.node_2d.add(slot.node_2d)
        for group in (self.node_3d, self.node_2d):
            if group is not None:
                group.render_order = visual_model.appearance.render_order
                group.visible = self._visible

        keys = self._initial_keys()
        self._drawn = dict(zip(keys, self._assign_slots(keys), strict=True))
        self._apply_materials()
        self._apply_slot_visibility()

    @classmethod
    def from_cellier_model(
        cls,
        model: MultiscaleImageVisual,
        level_shapes: list[tuple[int, ...]],
        render_modes: set[str],
        displayed_axes: tuple[int, ...],
    ) -> GFXMultiscaleImageVisual:
        """Build the render visual for *model*.

        Parameters
        ----------
        model : MultiscaleImageVisual
            Source visual model.
        level_shapes : list[tuple[int, ...]]
            Full nD shape per level, finest first.
        render_modes : set[str]
            Which nodes to build.
        displayed_axes : tuple[int, ...]
            The axes currently displayed.

        Returns
        -------
        GFXMultiscaleImageVisual
        """
        return cls(model, level_shapes, render_modes, displayed_axes)

    # ── Properties ─────────────────────────────────────────────────────

    @property
    def slots(self) -> tuple[_MultiscaleImageSlot, ...]:
        """The slot pool."""
        return tuple(self._slots)

    @property
    def n_levels(self) -> int:
        """Number of LOD levels."""
        return len(self._full_level_shapes)

    # The first slot is the one a plain image draws with; these name its
    # resources for callers that inspect a single-channel visual.

    @property
    def material_3d(self) -> MultiscaleVolumeBrickMaterial | None:
        """The first slot's 3D material."""
        return self._slots[0].material_3d

    @property
    def material_2d(self) -> ImageBlockMaterial | None:
        """The first slot's 2D material."""
        return self._slots[0].material_2d

    @property
    def _inner_node_3d(self):
        return self._slots[0]._inner_node_3d

    @property
    def _inner_node_2d(self):
        return self._slots[0]._inner_node_2d

    @property
    def _block_cache_3d(self):
        return self._slots[0]._block_cache_3d

    @property
    def _block_cache_2d(self):
        return self._slots[0]._block_cache_2d

    @property
    def _volume_geometry(self):
        return self._slots[0]._volume_geometry

    @property
    def _image_geometry_2d(self):
        return self._slots[0]._image_geometry_2d

    @property
    def _last_plan_stats(self) -> dict:
        return self._slots[0]._last_plan_stats

    # ── Slots ───────────────────────────────────────────────────────────

    def _channel_size(self) -> int | None:
        if self._channel_axis is None:
            return None
        return int(self._full_level_shapes[0][self._channel_axis])

    def _composite(self) -> bool:
        return bool(self._visual_model.composite) and self._channel_axis is not None

    def _initial_keys(self) -> list[int]:
        if self._composite():
            return list(self._visual_model.drawn_channels(self._channel_size()))
        return [0]

    def _assign_slots(self, keys: list[int]) -> list[int]:
        """Give every key a slot, reusing a key's own slot first."""
        self._clock += 1
        wanted = set(keys)
        taken: set[int] = set()
        assigned: list[int] = []
        for key in keys:
            index = self._slot_for_key.get(key)
            if index is None or index in taken:
                free = [
                    i
                    for i, slot in enumerate(self._slots)
                    if slot.key is None and i not in taken
                ]
                if free:
                    index = free[0]
                else:
                    index = min(
                        (
                            i
                            for i, slot in enumerate(self._slots)
                            if i not in taken and slot.key not in wanted
                        ),
                        key=lambda i: self._slots[i].last_drawn,
                    )
                    self._slot_for_key.pop(self._slots[index].key, None)
                self._slots[index].key = key
                self._slot_for_key[key] = index
            taken.add(index)
            self._slots[index].last_drawn = self._clock
            assigned.append(index)
        return assigned

    def _mode_appearance(self, key: int):
        if self._composite():
            return self._visual_model.channels.get(key)
        return self._visual_model.single

    def _colormap_for(self, slot: _MultiscaleImageSlot, color_map) -> gfx.TextureMap:
        if color_map is not slot.color_map_source or slot.colormap is None:
            slot.colormap = _make_colormap(color_map)
            slot.color_map_source = color_map
        return slot.colormap

    def _apply_materials(self) -> None:
        """Re-apply every drawn slot's appearance from the model."""
        model = self._visual_model
        if model is None:
            return
        shared = model.appearance
        alpha_mode = effective_transparency_mode(model)
        overlap = len(self._drawn) > 1
        for key, index in self._drawn.items():
            mode_appearance = self._mode_appearance(key)
            if mode_appearance is None:
                continue
            slot = self._slots[index]
            colormap = self._colormap_for(slot, mode_appearance.color_map)
            for node in (slot.node_3d, slot.node_2d):
                if node is not None:
                    node.render_order = shared.render_order
            material = slot.material_3d
            if material is not None:
                material.map = colormap
                material.clim = mode_appearance.clim
                material.threshold = float(mode_appearance.iso_threshold)
                material.attenuation = float(shared.attenuation)
                material.ray_steps_per_voxel = float(shared.ray_steps_per_voxel)
                # A 2D view's slice node draws its plane whatever the
                # appearance's 3D render mode.
                material.render_mode = (
                    PLANE_RENDER_MODE
                    if self._slice_axes is not None
                    else mode_appearance.render_mode
                )
                material.slice_2d = self._slice_axes is not None
                slab = self._slab if self._slice_axes is not None else None
                material.slab_op = "none" if slab is None else slab.op
                if slab is not None:
                    material.set_slab(
                        slab.half_extent,
                        steps_per_voxel=slab.steps_per_voxel,
                        along_axis=slab.along_axis,
                        nearest=shared.interpolation == "nearest",
                    )
                material.opacity = mode_appearance.opacity
                material.interpolation = shared.interpolation
                material.alpha_mode = alpha_mode
                material.pick_write = self._pick_write
                material.depth_test = shared.depth_test
                # Overlapping channel volumes: the first to draw would write
                # its hit depth and clip the rest into speckle.
                material.depth_write = shared.depth_write and not overlap
                material.depth_compare = shared.depth_compare
            material = slot.material_2d
            if material is not None:
                material.map = colormap
                material.clim = mode_appearance.clim
                material.opacity = mode_appearance.opacity
                material.interpolation = shared.interpolation
                material.alpha_mode = alpha_mode
                material.pick_write = self._pick_write
                material.depth_compare = shared.depth_compare
                # Every channel plane sits at the same depth: with more than
                # one drawn, the first would hide the rest.
                material.depth_test = shared.depth_test and not overlap
                material.depth_write = shared.depth_write and not overlap

    def _apply_slot_visibility(self) -> None:
        drawn = set(self._drawn.values())
        for index, slot in enumerate(self._slots):
            visible = index in drawn and not self._slice_empty
            for inner in (slot._inner_node_3d, slot._inner_node_2d):
                if inner is not None:
                    inner.visible = visible
            for node in (slot.node_3d, slot.node_2d):
                if node is not None:
                    node.visible = True

    def _prune_undrawn(self) -> None:
        if not self._composite():
            return
        drawn = set(self._visual_model.drawn_channels(self._channel_size()))
        self._drawn = {k: i for k, i in self._drawn.items() if k in drawn}

    def _slice_coord_for(self, base: tuple, key: int) -> tuple:
        """*base* with this channel's own index on the channel axis."""
        if self._channel_axis is None:
            return base
        return tuple(
            (axis, key if axis == self._channel_axis else value) for axis, value in base
        )

    def _plan_keys(self, selection) -> list[int]:
        """Apply the slicing rule and name the channels to draw."""
        composite = self._composite()
        exempt = (self._channel_axis,) if composite else ()
        for slot in self._slots:
            slot._unsliced_data_axes = exempt
        probe = self._slots[0]
        probe._begin_region_planning(selection)
        self._slice_empty = probe._slice_empty
        if self._slice_empty:
            return []
        if composite:
            return list(self._visual_model.drawn_channels(self._channel_size()))
        if self._channel_axis is None:
            return [0]
        selections = probe._level0_axis_selections()
        value = 0 if selections is None else selections[self._channel_axis]
        return [int(value) if not isinstance(value, tuple) else int(value[0])]

    def _begin_plan(self, selection) -> tuple[list[int], list[_MultiscaleImageSlot]]:
        keys = self._plan_keys(selection)
        indices = self._assign_slots(keys)
        self._drawn = dict(zip(keys, indices, strict=True))
        self._apply_materials()
        self._apply_slot_visibility()
        slots = [self._slots[i] for i in indices]
        for slot in slots:
            slot._begin_region_planning(selection)
        # _begin_region_planning shows or hides a slot's data node from its
        # own slicing verdict; the pool's visibility is the wrapper's call.
        self._apply_slot_visibility()
        # The clip follows the slice and the slots' channels.
        self._apply_clipping_planes()
        return keys, slots

    def _outline_shape(self):
        """The store's level-0 shape: the box a plane's outline is cut by."""
        if not self._full_level_shapes:
            return None
        return tuple(self._full_level_shapes[0])

    def _clip_targets(self):
        """One group per channel slot.

        The collapsed positions are the level-0 planes the slot last
        planned.  In composite mode the channel axis is not sliced, so it is
        pinned at the channel the slot carries.
        """
        collapsed = () if self._spaces is None else self._spaces.collapsed_axes
        channel_of = {index: key for key, index in self._drawn.items()}
        for index, slot in enumerate(self._slots):
            # Without collapsed axes (a 3D node, or a slice node) the planned
            # positions are not read, and the level-0 box they come from
            # costs linear programs when the view is tilted.
            planned = (slot.pick_collapsed_indices() or {}) if collapsed else {}
            constants = {axis: float(planned.get(axis, 0.0)) for axis in collapsed}
            # The slot plans with the same planes, so it culls its fetches too.
            slot._clipping_planes = self._clipping_planes
            slot._clip_channel = None
            if self._channel_axis in constants and index in channel_of:
                constants[self._channel_axis] = float(channel_of[index])
                slot._clip_channel = (self._channel_axis, float(channel_of[index]))
            yield drawn_materials(slot.node_3d, slot.node_2d), constants

    # ── Node selection ─────────────────────────────────────────────────

    def _rebuild_slot_geometries(self, displayed_axes: tuple[int, ...]) -> None:
        self._last_displayed_axes = tuple(displayed_axes)
        group = self.node_3d if len(displayed_axes) == 3 else self.node_2d
        for slot in self._slots:
            old_node, new_node = slot.rebuild_geometry(
                self._full_level_shapes, displayed_axes
            )
            if group is None or old_node is new_node:
                continue
            if old_node is not None and old_node.parent is group:
                group.remove(old_node)
            if new_node is not None:
                group.add(new_node)
        self._apply_materials()
        self._apply_slot_visibility()
        # A node built here has a new material.
        self._apply_clipping_planes()

    def _node_axes(self, displayed_axes: tuple[int, ...]) -> tuple[int, ...]:
        """The world axes the node for *displayed_axes* draws.

        A 2D view on the brick route draws the slice node: the 3D node over
        the slice's three world axes.
        """
        if self._slice_axes is not None and len(displayed_axes) == 2:
            return self._slice_axes
        return tuple(displayed_axes)

    def set_slice_route(self, axes: tuple[int, int, int] | None) -> bool:
        """Put the 2D views of this visual on the brick route, or take them off.

        Called by the controller before it pushes the render spaces.  The
        3D node is the slice node (one atlas per slot), so a scene built
        for 2D only gains the 3D mode here.

        Parameters
        ----------
        axes : tuple[int, int, int] or None
            The slice normal's world axis, then the two displayed world
            axes; ``None`` for the planar path.

        Returns
        -------
        bool
            Whether the route changed (the active node is then a different
            one, and the caller swaps it in).
        """
        axes = None if axes is None else tuple(int(axis) for axis in axes)
        if axes == self._slice_axes:
            return False
        self._slice_axes = axes
        if axes is not None:
            self._ensure_3d_mode()
        self._draws_slice_plane = axes is not None
        if self.node_3d is not None:
            self.node_3d.slice_mode = axes is not None
        for slot in self._slots:
            slot._slice_mode = axes is not None
        self._place_footprint_line()
        self._apply_outline_visibility()
        self._apply_materials()
        self._apply_render_planes()
        return True

    def _ensure_3d_mode(self) -> None:
        """Give a scene built for 2D only the 3D mode the slice node needs."""
        if "3d" in self.render_modes:
            return
        self.render_modes = self.render_modes | {"3d"}
        for slot in self._slots:
            slot.render_modes = slot.render_modes | {"3d"}
        self.node_3d = _SliceBoundsGroup()
        self.node_3d.render_order = self._visual_model.appearance.render_order
        self.node_3d.visible = self._visible

    def prepare_slice_route(self, axes: tuple[int, int, int]) -> None:
        """Build the slice node's resources and put its atlas on the GPU now.

        Called when a transform drag opens on the visual, and at every
        switch onto the brick route, so the first frame on the route does
        not wait for the atlas.  Building leaves the 2D node and its
        placement alone; a later switch whose layout axes differ from
        *axes* rebuilds the layout but keeps the atlas texture.

        Parameters
        ----------
        axes : tuple[int, int, int]
            The slice node's expected world axes: the normal, then the two
            displayed axes.
        """
        axes = tuple(int(axis) for axis in axes)
        self._ensure_3d_mode()
        built = False
        for slot in self._slots:
            if slot._volume_geometry is None:
                last = slot._last_displayed_axes
                slot._lazy_init_3d(axes)
                slot._last_displayed_axes = last
                built = True
                if slot.node_3d is not None and slot.node_3d.parent is None:
                    self.node_3d.add(slot.node_3d)
            if slot._block_cache_3d is not None:
                slot._block_cache_3d.allocate_on_gpu()
        if built:
            self._apply_materials()
            self._apply_slot_visibility()
            self._apply_clipping_planes()

    def set_slice_footprint(self, polygon: np.ndarray) -> None:
        """Adopt the slice's footprint: the node's bounds and its outline.

        Parameters
        ----------
        polygon : np.ndarray
            ``(M, 2)`` vertices in displayed world coordinates, in the
            view's displayed-axes order (``slice_footprint``); ``(0, 2)``
            when the slice misses the data.  The slice node's rendered
            system puts the displayed axes at their world positions and the
            slice at depth 0, so pygfx ``(x, y)`` is the reverse.
        """
        if self.node_3d is None:
            return
        points = _footprint_points(polygon)
        if points is None:
            self.node_3d.slice_bounds = None
            if self._footprint_line is not None:
                self._footprint_line.geometry = gfx.Geometry(
                    positions=np.zeros((2, 3), dtype=np.float32)
                )
            return
        self.node_3d.slice_bounds = np.stack([points.min(axis=0), points.max(axis=0)])
        segments = np.empty((2 * len(points), 3), dtype=np.float32)
        segments[0::2] = points
        segments[1::2] = np.roll(points, -1, axis=0)
        if self._footprint_line is None:
            aabb = self._visual_model.aabb
            self._footprint_line = _make_aabb_line(
                segments, aabb.color, aabb.line_width
            )
        else:
            self._footprint_line.geometry = gfx.Geometry(positions=segments)
        self._place_footprint_line()
        self._apply_outline_visibility()

    def _place_footprint_line(self) -> None:
        """Keep the footprint outline in the 3D group only while on the route.

        Off the route the group is bounded by its children, and pygfx counts
        hidden children too: a footprint left there (at rendered depth 0)
        would stretch a 3D view's box, and so its fit, to depth 0.
        """
        line = self._footprint_line
        if line is None or self.node_3d is None:
            return
        if self._slice_axes is None:
            if line.parent is not None:
                line.parent.remove(line)
        elif line.parent is not self.node_3d:
            if line.parent is not None:
                line.parent.remove(line)
            self.node_3d.add(line)

    def _apply_outline_visibility(self) -> None:
        """Show the footprint outline where the box wireframe would show."""
        if self._footprint_line is None:
            return
        owner = self._slots[0] if self._slots else None
        self._footprint_line.visible = bool(
            self._slice_axes is not None
            and owner is not None
            and owner._aabb_enabled
            and owner._data_ready_3d
        )

    @property
    def slice_axes(self) -> tuple[int, int, int] | None:
        """The slice node's world axes on the brick route, else ``None``."""
        return self._slice_axes

    @property
    def slice_node(self) -> gfx.Group | None:
        """The node the scene draws on the brick route: the 3D group."""
        return self.node_3d

    def set_slab(self, slab: SlabSettings | None) -> None:
        """Project a slab on the slice node instead of drawing its plane.

        Set by the controller with the route; ``None`` draws the plane.  A
        change of operator rebuilds the shader; a change of thickness writes
        uniforms only.
        """
        if slab == self._slab:
            return
        self._slab = slab
        self._apply_materials()

    @property
    def slab(self) -> SlabSettings | None:
        """The slab the slice node projects, or ``None``."""
        return self._slab

    def get_node_for_dims(self, displayed_axes: tuple[int, ...]) -> gfx.Group | None:
        """Rebuild the slots' geometry if needed and return the group."""
        displayed_axes = self._node_axes(displayed_axes)
        mode_attr = "node_3d" if len(displayed_axes) == 3 else "node_2d"
        if tuple(displayed_axes) != self._last_displayed_axes or any(
            getattr(slot, mode_attr) is None for slot in self._slots
        ):
            self._rebuild_slot_geometries(displayed_axes)
        return self.node_3d if len(displayed_axes) == 3 else self.node_2d

    def has_node(self, mode: str) -> bool:
        """Return True if the group for *mode* exists."""
        return (self.node_3d if mode == "3d" else self.node_2d) is not None

    def get_node(self, mode: str) -> gfx.WorldObject | None:
        """Return the group for *mode*."""
        return self.node_3d if mode == "3d" else self.node_2d

    def build_node(
        self,
        mode: str,
        visual_model,
        displayed_axes: tuple[int, ...],
        level_shapes: list[tuple[int, ...]],
        level_transforms: list,
    ) -> gfx.WorldObject | None:
        """Build the slots' nodes for *mode* and return the group."""
        self._full_level_shapes = [tuple(s) for s in level_shapes]
        return self.get_node_for_dims(displayed_axes)

    def rebuild_node_geometry(
        self,
        mode: str,
        displayed_axes: tuple[int, ...],
        level_shapes: list[tuple[int, ...]],
        level_transforms: list,
    ) -> gfx.WorldObject | None:
        """Rebuild the slots' geometry after a dims change."""
        self._full_level_shapes = [tuple(s) for s in level_shapes]
        return self.get_node_for_dims(displayed_axes)

    # ── Planning ───────────────────────────────────────────────────────

    def plan(
        self,
        request: ReslicingRequest,
        config: VisualRenderConfig,
        mode: PlanMode = PlanMode.FULL,
    ) -> list[DesiredSet]:
        """Plan once, and return a desired set per drawn channel.

        The chunk scheduler's planner contract: LOD selection, distance sort,
        frustum or viewport cull and truncation run once, on the first drawn
        slot; each drawn channel's atlas gets the same bricks (3D) or tiles
        (2D) on its own slice.  Nothing on the GPU is touched.

        Parameters
        ----------
        request : ReslicingRequest
            A 3D request (camera, frustum) or a 2D one (camera, world
            extent), with dims and region.
        config : VisualRenderConfig
            LOD bias, forced level and frustum (viewport) culling.
        mode : PlanMode
            Accepted for the contract; this phase plans the target only.

        Returns
        -------
        list[DesiredSet]
            One per drawn channel (``store`` unset).  Empty when the slice
            misses the data, so the caller retires the atlases.
        """
        dims_state = request.dims_state
        displayed = self._node_axes(tuple(dims_state.selection.displayed_axes))
        if len(displayed) != len(dims_state.selection.displayed_axes):
            # A 2D request for the slice node: planned by the 3D brick
            # planner, culled by the viewport as a prism unbounded in
            # depth.
            request = request._replace(frustum_corners=viewport_prism(request))
        slice_node = self._slice_axes is not None and displayed == self._slice_axes
        if displayed != self._last_displayed_axes:
            self._rebuild_slot_geometries(displayed)
        keys, slots = self._begin_plan(request.selection)
        if not keys:
            return []
        planner = slots[0]
        is_2d = len(displayed) == 2
        if is_2d:
            if planner._image_geometry_2d is None or planner._block_cache_2d is None:
                return []
        elif planner._volume_geometry is None or planner._block_cache_3d is None:
            return []
        for slot in slots:
            if self._last_displayed_axes != slot._last_displayed_axes:
                slot._update_node_matrix(self._last_displayed_axes)
        loading = config.loading
        plan_target = mode == PlanMode.FULL
        arr = None
        if is_2d:
            view_min, view_max = viewport_2d(request)
            if plan_target:
                arr = planner._plan_tiles_2d(
                    camera_pos_world=request.camera_pos,
                    viewport_width_px=request.screen_size_px[0],
                    world_width=request.world_extent[0],
                    view_min_world=view_min if config.frustum_cull else None,
                    view_max_world=view_max if config.frustum_cull else None,
                    lod_bias=config.settled_lod_bias,
                    force_level=config.force_level,
                    use_culling=config.frustum_cull,
                )
            else:
                planner._adopt_viewport_2d(
                    request.camera_pos,
                    request.world_extent[0],
                    view_min if config.frustum_cull else None,
                    view_max if config.frustum_cull else None,
                )
            backstop = planner._plan_backstop_2d(
                request.camera_pos,
                request.world_extent[0],
                view_min,
                view_max,
                loading,
            )
        else:
            planes = self._plane_planning(planner, keys[0])
            backstop = planner._plan_backstop_3d(
                request.camera_pos,
                request.frustum_corners,
                loading,
                render_planes=planes if slice_node else None,
            )
            if plan_target:
                arr = planner._plan_bricks(
                    request.camera_pos,
                    request.frustum_corners if config.frustum_cull else None,
                    request.fov_y_rad,
                    request.screen_size_px[1],
                    config.settled_lod_bias,
                    config.force_level,
                    view_height_world=request.world_extent[1],
                    render_planes=planes,
                    max_bricks=(
                        None
                        if planes is None
                        else max_target_bricks(
                            planner.residency_3d(), backstop, loading
                        )
                    ),
                )
                if not slice_node:
                    fill = {self._channel_axis: keys[0]} if self._composite() else None
                    arr = self._filter_target_3d(planner, arr, config, fill)
        base_coord = planner._block_key_slice_coord()
        composite = self._composite()
        n_target = 0 if arr is None else len(arr)
        desired: list[DesiredSet] = []
        for key, slot in zip(keys, slots, strict=True):
            fill = {self._channel_axis: key} if composite else None
            if is_2d:
                slot._current_viewport_cells = planner._current_viewport_cells
                wanted = slot.desired_set_2d(
                    arr, fill=fill, backstop_arr=backstop, loading=loading
                )
            else:
                slot._current_slice_coord_3d = self._slice_coord_for(base_coord, key)
                wanted = slot.desired_set_3d(
                    arr, fill=fill, backstop_arr=backstop, loading=loading
                )
            if wanted is not None:
                slot._last_plan_stats = _plan_stats(n_target, wanted)
                desired.append(wanted)
        log_backstop_cap_once(self, desired)
        log_intermediate_cap_once(self, desired)
        return desired

    def _filter_target_3d(
        self,
        planner: _MultiscaleImageSlot,
        arr: np.ndarray,
        config: VisualRenderConfig,
        fill: dict[int, int] | None,
    ) -> np.ndarray | None:
        """Filter a 3D target plan; an image keeps every brick.

        The hook a MaskedImage's ``target_bricks="surface"`` overrides.
        Called on a full plan of a 3D view only (not the 2D slice node),
        before truncation.

        Parameters
        ----------
        planner : _MultiscaleImageSlot
            The planning slot.
        arr : np.ndarray
            ``_plan_bricks``'s ``(N, 4)`` rows, in fetch order.
        config : VisualRenderConfig
            The plan's render config.
        fill : dict[int, int] or None
            The first drawn slot's selection overrides.

        Returns
        -------
        np.ndarray or None
            The rows to keep, in order; ``None`` plans no target.
        """
        return arr

    def _plane_planning(
        self, planner: _MultiscaleImageSlot, key: int
    ) -> PlanePlanning | None:
        """The render planes as the brick planner takes them, in plane mode.

        Every channel of an image has the same render mode, so one drawn
        channel answers for the visual and the planes are planned once.
        ``None`` in a volume mode.  A 2D view's slice node always plans its
        slice plane, whatever the render mode.
        """
        mode_appearance = self._mode_appearance(key)
        if self._slice_axes is None and (
            mode_appearance is None or mode_appearance.render_mode != PLANE_RENDER_MODE
        ):
            return None
        slab = self._slab if self._slice_axes is not None else None
        return build_plane_planning(
            self.drawn_render_planes,
            planner._to_level0_displayed,
            planner._volume_geometry._scale_arr_shader,
            # A slab reaches its half-thickness either side.
            reach_world=0.0 if slab is None else slab.half_extent,
        )

    def residencies(self) -> dict[int, ImageResidency3D | ImageResidency2D]:
        """``cache_id -> adapter`` for every slot's 3D and 2D atlas."""
        out: dict[int, ImageResidency3D | ImageResidency2D] = {}
        for slot in self._slots:
            for residency in (slot.residency_3d(), slot.residency_2d()):
                if residency is not None:
                    out[residency.cache_id] = residency
        return out

    def _reveal_aabb_3d(self) -> None:
        """A slot's first brick landed: show the visual's one wireframe."""
        owner = self._slots[0] if self._slots else None
        if owner is not None and owner._aabb_line_3d is not None:
            owner._data_ready_3d = True
            owner._aabb_line_3d.visible = owner._aabb_enabled and not owner._slice_mode
        self._apply_outline_visibility()

    def _reveal_aabb_2d(self) -> None:
        """A slot's first tile landed: show the visual's one wireframe."""
        owner = self._slots[0] if self._slots else None
        if owner is not None and owner._aabb_line_2d is not None:
            owner._data_ready_2d = True
            owner._aabb_line_2d.visible = owner._aabb_enabled

    def close(self) -> None:
        """Release the slots, their caches and nodes.  Unusable afterwards.

        The chunk scheduler forgets the 3D atlases first (the render manager
        removes them), so nothing lands on a closed slot.
        """
        for slot in self._slots:
            slot.close()
        for group in (self.node_3d, self.node_2d):
            if group is not None:
                group.clear()
        self._slots = []
        self._slot_for_key = {}
        self._drawn = {}
        self._visual_model = None

    # ── Event handlers ─────────────────────────────────────────────────

    def on_transform_changed(self, event: TransformChangedEvent) -> None:
        """Hand the new transform to every slot."""
        self._transform = effective_transform(event.transform)
        for slot in self._slots:
            slot.on_transform_changed(event)
        self._apply_clipping_planes()

    def set_render_spaces(self, spaces: RenderSpaces | None) -> None:
        """Hand the coordinate systems to every slot."""
        self._spaces = spaces
        for slot in self._slots:
            slot.set_render_spaces(spaces)
        self._apply_clipping_planes()
        # Which planes are drawn follows the displayed axes.
        self._apply_render_planes()

    def on_appearance_changed(self, event: AppearanceChangedEvent) -> None:
        """A shared field changed: restyle every drawn slot."""
        if event.field_name == "render_order":
            for group in (self.node_3d, self.node_2d):
                if group is not None:
                    group.render_order = event.new_value
        self._apply_materials()

    def on_single_appearance_changed(self, event: SingleAppearanceChangedEvent) -> None:
        """A single-mode field changed: restyle when single mode is drawn."""
        if not self._composite():
            self._apply_materials()

    def on_channel_appearance_changed(
        self, event: ChannelAppearanceChangedEvent
    ) -> None:
        """A channel field changed: restyle, and hide a channel switched off."""
        if not self._composite():
            return
        if event.field_name == "visible" and not event.new_value:
            self._prune_undrawn()
            self._apply_slot_visibility()
        self._apply_materials()

    def on_image_composite_changed(self, event: ImageCompositeChangedEvent) -> None:
        """The mode switched: restyle now; the controller's reslice follows."""
        self._prune_undrawn()
        self._apply_materials()
        self._apply_slot_visibility()

    def on_visibility_changed(self, event: VisualVisibilityChangedEvent) -> None:
        """Toggle the whole visual."""
        self._visible = event.visible
        for group in (self.node_3d, self.node_2d):
            if group is not None:
                group.visible = event.visible

    def _slot_owning(self, hit_object) -> _MultiscaleImageSlot | None:
        for slot in self._slots:
            if hit_object in (slot._inner_node_3d, slot._inner_node_2d):
                return slot
        return None

    def pick_channel_index(self, hit_object) -> int | None:
        """The channel index of the slot whose node *hit_object* is, if any."""
        slot = self._slot_owning(hit_object)
        return None if slot is None else slot.key

    def drawn_channel_indices(self) -> tuple[int, ...]:
        """The channel indices the last plan draws, ascending."""
        return tuple(sorted(self._drawn))

    def pick_collapsed_indices(self) -> dict[int, int] | None:
        """The level-0 planes the drawn slots last planned.

        In composite mode the channel axis is left out: each drawn channel
        sits at its own index.

        Returns
        -------
        dict[int, int] or None
            Data axis to level-0 voxel index.
        """
        if not self._drawn:
            return None
        slot = self._slots[next(iter(self._drawn.values()))]
        collapsed = slot.pick_collapsed_indices()
        if collapsed is None:
            return None
        skip = self._channel_axis if self._composite() else None
        return {axis: value for axis, value in collapsed.items() if axis != skip}

    def pick_data_coordinate(
        self, hit_object, pick_info: dict
    ) -> tuple[float, ...] | None:
        """Level-0 data coordinate of a pick on one of the slots' nodes."""
        slot = self._slot_owning(hit_object) or (
            self._slots[0] if self._slots else None
        )
        if slot is None:
            return None
        return slot.pick_data_coordinate(hit_object, pick_info)

    def note_drawn(self, canvas_id) -> None:
        """Record the tables a frame of *canvas_id* is about to draw with."""
        for slot in self._slots:
            slot.note_drawn(canvas_id)

    def pick_drawn_levels(
        self, hit_object, coordinate, canvas_id=None
    ) -> tuple[tuple[int, int | None], ...]:
        """The level each drawn channel shows at a pick: ``(key, level)`` pairs.

        A key is a channel in composite mode and 0 otherwise.  A level is
        1-based (1 is the finest) or ``None``: nothing covers the hit, or the
        channel's table changed since *canvas_id* drew (see
        `GFXMultiscaleImageVisual.pick_drawn_level` on a slot).
        """
        return tuple(
            (
                key,
                self._slots[index].pick_drawn_level(hit_object, coordinate, canvas_id),
            )
            for key, index in sorted(self._drawn.items())
        )

    def on_pick_write_changed(self, event: PickWriteChangedEvent) -> None:
        """Update pick_write on every slot."""
        self._pick_write = event.pick_write
        for slot in self._slots:
            slot._pick_write = event.pick_write
            slot.on_pick_write_changed(event)

    def on_aabb_changed(self, event: AABBChangedEvent) -> None:
        """Apply an AABB change to the visual's one wireframe (the first slot's)."""
        if self._slots:
            self._slots[0].on_aabb_changed(event)
        line = self._footprint_line
        if line is not None:
            if event.field_name == "color":
                line.material.color = event.new_value
            elif event.field_name == "line_width":
                line.material.thickness = event.new_value
        self._apply_outline_visibility()

    def on_data_store_contents_changed(
        self, event: DataStoreContentsChangedEvent
    ) -> None:
        """Do nothing: the controller invalidates the bricks a change touches.

        It calls ``RenderManager.invalidate_store`` right after this event, so
        the chunk scheduler reads those bricks again.
        """

    def on_data_store_metadata_changed(
        self, event: DataStoreMetadataChangedEvent
    ) -> None:
        """Do nothing: a change of the level shapes does not rebuild the geometry.

        The controller has already invalidated the bricks the store fed and
        refreshed the visual's extents.
        """

    def tick(self) -> None:
        """Advance every slot's jitter seed."""
        for slot in self._slots:
            slot.tick()

    def reset_tick(self) -> None:
        """Rewind every slot's jitter seed."""
        for slot in self._slots:
            slot.reset_tick()
