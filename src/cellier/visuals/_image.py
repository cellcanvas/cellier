"""Multiscale image visual models."""

from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from cellier._model import CellierModel
from cellier.transform import AffineTransform
from cellier.visuals._image_memory import (
    BaseImageAppearance,
    BaseImageSingleAppearance,
    BaseImageVisual,
)
from cellier.visuals._loading import ProgressiveLoadingConfig
from cellier.visuals._removed import (
    REMOVED_APPEARANCE_FIELDS,
    refuse_removed_fields,
)


class MultiscaleImageAppearance(BaseImageAppearance):
    """Shared appearance of a multiscale image visual.

    Adds the fields both modes share on a brick-streamed visual.

    Parameters
    ----------
    attenuation : float
        Depth attenuation coefficient for ``"attenuated_mip"``.  Default 1.0.
    settled_lod_bias : float
        Level-of-detail bias of a settled view, 2D and 3D.  Divisor on the
        screen-space LOD threshold: higher is coarser.  Default 1.0.
    coarsest_while_moving_3d : bool
        In a 3D view, plan no target while the visual moves.  A visual moves
        while its scene's dims are scrubbed, while its clipping planes are
        dragged (``CellierController.plane_interaction``), or while its
        transform is dragged (``CellierController.transform_interaction``).
        A dims tick then loads the new slice's coarse backstop only; a plane
        or transform drag plans nothing and keeps the last plan, whose
        bricks move with the transform.  The target is planned once every
        motion has ended.  ``False`` plans in full on every tick and nothing
        more at the end.  Default ``True``.  This is the resolution of the
        data; the pixels of the canvas are
        ``RenderManagerConfig.reduce_canvas_resolution_while_moving``.
    coarsest_while_moving_2d : bool
        The same, for a 2D view: each tick of a dims scrub, of a transform
        drag (inside ``transform_interaction``) or of a thickness drag
        (inside ``dims_interaction``, or sent with ``update_thickness(...,
        interactive=True)``) loads only the new slice's coarse backstop.
        This includes a tilted 2D view drawn from 3D bricks (the brick
        route).  ``True`` saves most of a drag's reads, is the setting for a
        slow store, and is what keeps a tilted view at 30 fps at native
        zoom.  Default ``False``.
    force_level : int or None
        1-based pyramid level to draw (1 is the finest), overriding the
        automatic choice; clamped to the pyramid.  Default None.
    frustum_cull : bool
        Skip bricks outside the camera frustum.  Default True.
    ray_steps_per_voxel : float
        3D ray-march samples per voxel of the drawn level, measured along
        the ray.  Lower is faster but can skip features a voxel or two
        thick and dims MIP peaks (a one-voxel spot can lose up to
        ``1 / (2 * ray_steps_per_voxel)`` of its value).  Must be in
        [0.5, 8]: below 0.5 a bisection probe can overshoot the brick's
        ghost border.  Default 1.0.
    """

    @model_validator(mode="before")
    @classmethod
    def _refuse_removed_fields(cls, data: Any) -> Any:
        return refuse_removed_fields(data, REMOVED_APPEARANCE_FIELDS, cls.__name__)

    attenuation: float = 1.0
    settled_lod_bias: float = 1.0
    coarsest_while_moving_3d: bool = True
    coarsest_while_moving_2d: bool = False
    force_level: int | None = None
    frustum_cull: bool = True
    ray_steps_per_voxel: float = Field(default=1.0, ge=0.5, le=8.0)


class MultiscaleImageSingleAppearance(BaseImageSingleAppearance):
    """Single-mode appearance of a multiscale image visual.

    Parameters
    ----------
    render_mode : str
        ``"iso"`` (default), ``"mip"``, ``"smooth_iso"``,
        ``"attenuated_mip"``, or ``"plane"``, which draws the data on the
        visual's ``render_planes`` instead of as a volume.
    iso_threshold : float
        Isosurface threshold.  Default 0.2.
    """

    render_mode: Literal["iso", "mip", "smooth_iso", "attenuated_mip", "plane"] = "iso"
    iso_threshold: float = 0.2


class MultiscaleImageChannelAppearance(MultiscaleImageSingleAppearance):
    """One channel's appearance on a multiscale image, in composite mode.

    Parameters
    ----------
    visible : bool
        Whether composite mode draws this channel.  Default ``True``.
    """

    visible: bool = True


class MultiscaleImageRenderConfig(CellierModel):
    """Render-layer configuration for a multiscale image visual.

    These parameters control GPU resource allocation.  They are stored in the
    model so they round-trip through serialization.

    Parameters
    ----------
    block_size : int
        Brick / tile side length in voxels. Default 32.
    gpu_budget_bytes : int
        Maximum GPU memory for the 3-D brick caches, split evenly between the
        channels the visual can draw -- its ``channels``, not the slot pool's
        ``max_channels``, so an unused slot takes no budget from a drawing
        one.  A visual with no channel axis, or none configured, gets all of
        it. Default 1 GiB.
    gpu_budget_bytes_2d : int
        Maximum GPU memory for the 2-D tile caches, split likewise.
        Default 64 MiB.
    loading : ProgressiveLoadingConfig
        The coarse backstop loaded ahead of the target level.  Changing
        only this reslices; the other fields reallocate GPU resources.
    """

    model_config = ConfigDict(frozen=True)

    block_size: int = 32
    gpu_budget_bytes: int = 1 * 1024**3
    gpu_budget_bytes_2d: int = 64 * 1024**2
    loading: ProgressiveLoadingConfig = Field(default_factory=ProgressiveLoadingConfig)


class MultiscaleImageVisual(BaseImageVisual):
    """Model for a multiscale image visual.

    Parameters
    ----------
    visual_type : Literal["multiscale_image"]
        Discriminator field. Always ``"multiscale_image"``.
    level_transforms : list[AffineTransform]
        Per-level transforms mapping level-k voxel coords to level-0 voxel
        coords.  Copied from the data store by the controller.
    appearance : MultiscaleImageAppearance
        Shared by both modes.
    single : MultiscaleImageSingleAppearance
        Single mode's appearance.
    channels : dict[int, MultiscaleImageChannelAppearance]
        Composite mode's per-channel appearances.
    render_config : MultiscaleImageRenderConfig
        GPU cache configuration.
    """

    visual_type: Literal["multiscale_image"] = "multiscale_image"
    level_transforms: list[AffineTransform]
    appearance: MultiscaleImageAppearance = Field(
        default_factory=MultiscaleImageAppearance
    )
    single: MultiscaleImageSingleAppearance = Field(
        default_factory=MultiscaleImageSingleAppearance
    )
    channels: dict[int, MultiscaleImageChannelAppearance] = Field(default_factory=dict)
    render_config: MultiscaleImageRenderConfig = Field(
        default_factory=MultiscaleImageRenderConfig
    )
    requires_camera_reslice: bool = Field(default=True, frozen=True)

    def plans_coarse_while_moving(self, n_displayed_dims: int) -> bool:
        """The moving setting of the view being planned.

        ``appearance.coarsest_while_moving_3d`` for a 3D view,
        ``appearance.coarsest_while_moving_2d`` for a 2D one.
        """
        if n_displayed_dims == 3:
            return self.appearance.coarsest_while_moving_3d
        return self.appearance.coarsest_while_moving_2d
