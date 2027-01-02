"""The Gaussian splat visual: single molecules drawn as Gaussian light."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator
from typing_extensions import Self

from cellier._model import CellierEventedModel, CellierModel
from cellier.visuals._base_visual import BaseVisual, VisualOutline
from cellier.visuals._loading import ProgressiveLoadingConfig

__all__ = [
    "GaussianSplatBox",
    "GaussianSplatChannelAppearance",
    "GaussianSplatHighlight",
    "GaussianSplatSphere",
    "MultiscaleGaussianSplatAppearance",
    "MultiscaleGaussianSplatRenderConfig",
    "MultiscaleGaussianSplatVisual",
]


def _check_limits(limits: tuple[float, float]) -> tuple[float, float]:
    low, high = limits
    if not low < high:
        raise ValueError(
            f"contrast_limits must be (low, high) with low < high; got {limits}."
        )
    return limits


def _check_color(color: str) -> str:
    """Refuse a string that names no colour."""
    import pygfx as gfx

    try:
        gfx.Color(color)
    except Exception as error:
        raise ValueError(f"not a colour: {color!r}") from error
    return color


class MultiscaleGaussianSplatAppearance(CellierEventedModel):
    """How every channel of a Gaussian splat visual is drawn.

    Splats are drawn at their place in the scene's order and write no depth, so
    there is no ``depth_write`` or ``depth_compare``: objects drawn later are
    not hidden by them.

    Parameters
    ----------
    visible : bool
        If ``True`` (default), the visual is drawn.
    render_order : int
        Place among the translucent objects.  Objects with a higher value are
        drawn later and cover the splats.  The default, 1, puts the splats
        over a volume drawn at 0.
    depth_test : bool
        In a 3D view, drop splats at or behind the depth of what was drawn
        before them.  A volume that writes depth hides the splats behind it:
        set ``depth_write=False`` on it for an overlay.  Default ``True``.
        A 2D view never tests depth.
    color_mode : {"uniform", "vertex"}
        Where colour comes from.  ``"uniform"`` (default) is each channel's
        ``color``.  ``"vertex"`` is each splat's own, from
        a store built with ``color=ColorColumns(...)``.  A pixel then shows
        the mean colour of its splats, weighted by what each adds there.  A
        splat's alpha scales what it adds, and a splat of alpha 0 is not
        drawn.  The channels' ``contrast_limits``, ``opacity`` and
        ``visible`` still apply; their ``color``, its alpha included, does
        not.  A highlight keeps its own colour, and of the alphas inside it
        only 0 counts.
    transparency_mode : {"add", "weighted_blend"}
        ``"add"`` (default) adds the splats' light to the picture: brightness
        is density.  With ``"weighted_blend"`` they cover what was drawn
        before them, and near splats cover far ones: nothing is sorted, but
        the nearer a splat, the more it weighs in the pixel's mean colour.
        A density at the upper contrast limit then covers 63% of what is
        behind.  It is softer than true occlusion, shows little with one
        uniform colour, and works within this visual alone: another splat
        visual is drawn wholly before or after it.  A highlight can be
        covered too.  A 2D view, which
        has no depth, always adds.  On other visuals ``"weighted_blend"``
        weighs by alpha, not by depth.
    depth_weight : float
        With ``"weighted_blend"``, how much more near splats weigh: *e* to
        this power, from the far end of the data to the near end.  0 to 8,
        default 4.  About 2 suits thin, see-through data and 8 dense surfaces.
    depth_projection : {"full", "slab"}
        What a 2D view of data with three downsampled axes adds up.
        ``"full"`` (default) is every depth: the slider and thickness of the
        collapsed axis are ignored.  ``"slab"`` is the scene's slab: each
        splat counts with the share of it inside.  At a thickness of 0
        nothing is drawn, with a warning.  A merged row stands for its whole
        cell, so a slab thinner than a cell also collects light from up to
        about a cell outside it; zoom in, or set ``force_level=1``, to make it
        exact.  Sliced axes always follow their slider.
    extra_sigma : tuple[float, ...] or None
        Added in quadrature to every splat's sigma, one number per
        downsampled axis, in data units.  ``None`` (default) adds nothing.
    floor_px : float
        The smallest standard deviation a splat is drawn with, in physical
        pixels.  Default 0.6.
    cutoff : float
        Where a splat ends, in standard deviations.  Default 3.
    depth_falloff : float
        Under perspective, dims splats by this power of (distance of the
        camera's target / distance of the splat).  0 (default) keeps a pixel
        a density at every depth; at most 2.
    camera_motion : {"half_resolution", "coarse", "full"}
        What a 3D view draws while its camera moves.  ``"coarse"`` (default)
        draws the coarser levels loaded ahead of the target: two levels
        coarser, unless ``render_config.loading.intermediate_offsets`` says
        otherwise.  ``"half_resolution"`` adds up at half the pixels on each
        axis; ``"full"`` changes nothing.  A 2D view never changes level:
        there ``"coarse"`` is ``"half_resolution"``.  With
        ``RenderManagerConfig.reduce_canvas_resolution_while_moving`` on, the
        half is of the canvas's fewer pixels.
    settled_lod_bias : float
        Over 1 draws coarser levels, under 1 finer ones.  Default 1.
    force_level : int or None
        1-based level to draw everywhere, whatever ``max_rows`` is; only the
        GPU budget can still make a part coarser.  ``None`` (default) chooses.
    frustum_cull : bool
        Load only what the view holds.  Default ``True``.
    coarsest_while_moving_3d, coarsest_while_moving_2d : bool
        Whether a scrub of a sliced axis loads only the coarse levels of each
        new step until it ends.  Default ``True`` in 3D, ``False`` in 2D.
    """

    model_config = ConfigDict(validate_assignment=True)

    visible: bool = True
    render_order: int = 1
    depth_test: bool = True
    color_mode: Literal["uniform", "vertex"] = "uniform"
    transparency_mode: Literal["add", "weighted_blend"] = "add"
    depth_weight: float = Field(default=4.0, ge=0, le=8)
    depth_projection: Literal["full", "slab"] = "full"
    extra_sigma: tuple[float, ...] | None = None
    floor_px: float = Field(default=0.6, gt=0)
    cutoff: float = Field(default=3.0, gt=0, le=6)
    depth_falloff: float = Field(default=0.0, ge=0, le=2)
    camera_motion: Literal["half_resolution", "coarse", "full"] = "coarse"
    settled_lod_bias: float = Field(default=1.0, gt=0)
    force_level: int | None = Field(default=None, ge=1)
    frustum_cull: bool = True
    coarsest_while_moving_3d: bool = True
    coarsest_while_moving_2d: bool = False

    @field_validator("extra_sigma")
    @classmethod
    def _not_negative(cls, value: tuple[float, ...] | None) -> tuple | None:
        if value is not None and any(v < 0 for v in value):
            raise ValueError(f"extra_sigma must not be negative; got {value}.")
        return value


class GaussianSplatChannelAppearance(CellierEventedModel):
    """How one channel of a Gaussian splat visual becomes light.

    Parameters
    ----------
    contrast_limits : tuple[float, float]
        Densities that give none and all of ``color``, in localizations per
        square data unit.  Required: nothing guesses them.
        ``estimate_contrast_limits`` gives a place to start.
    color : str
        The channel's colour, e.g. ``"magenta"`` or ``"#00ff66"``.  Required.
        An alpha, as in ``"#00ff6680"``, multiplies ``opacity``.  Not used
        with ``color_mode="vertex"``.
    visible : bool
        A hidden channel is not drawn or loaded.  Default ``True``.
    opacity : float
        Multiplies the light.  Default 1.
    """

    model_config = ConfigDict(validate_assignment=True)

    contrast_limits: tuple[float, float]
    color: str
    visible: bool = True
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)

    _limits = field_validator("contrast_limits")(_check_limits)
    _color = field_validator("color")(_check_color)


class GaussianSplatSphere(CellierModel):
    """A ball in data coordinates.

    Parameters
    ----------
    center : tuple[float, ...]
        One number per downsampled axis, data units.
    radius : float
        Data units, the same along every axis.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["sphere"] = "sphere"
    center: tuple[float, ...]
    radius: float = Field(gt=0)


class GaussianSplatBox(CellierModel):
    """A box in data coordinates, along the data axes.

    Parameters
    ----------
    low, high : tuple[float, ...]
        Its corners, one number per downsampled axis, data units.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["box"] = "box"
    low: tuple[float, ...]
    high: tuple[float, ...]

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if len(self.low) != len(self.high) or any(
            a >= b for a, b in zip(self.low, self.high, strict=True)
        ):
            raise ValueError(
                f"a box needs low < high on every axis; got {self.low} to {self.high}."
            )
        return self

    @property
    def center(self) -> tuple[float, ...]:
        """Its middle."""
        return tuple((a + b) / 2 for a, b in zip(self.low, self.high, strict=True))


class GaussianSplatHighlight(CellierModel):
    """Localizations set apart by where they are.

    A merged row is inside or outside by its mean, so the edge is as coarse
    as the cells of the level drawn.  The model is frozen: assign a new one to
    ``visual.highlight`` to change it.

    Parameters
    ----------
    shape : GaussianSplatSphere or GaussianSplatBox
        Where, in the store's data coordinates.
    mode : {"highlight", "keep"}
        ``"highlight"`` draws what is inside, from every channel, with the
        highlight's own colour and limits.  ``"keep"`` draws only what is
        inside.
    color : str or None
        Required in ``"highlight"``; not given in ``"keep"``.
    contrast_limits : tuple[float, float] or None
        Localizations per square data unit.  Required in ``"highlight"``; not
        given in ``"keep"``.
    """

    model_config = ConfigDict(frozen=True)

    shape: Annotated[
        GaussianSplatSphere | GaussianSplatBox, Field(discriminator="kind")
    ]
    mode: Literal["highlight", "keep"] = "highlight"
    color: str | None = None
    contrast_limits: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _has_what_it_draws_with(self) -> Self:
        own = (self.color, self.contrast_limits)
        if self.mode == "highlight":
            if None in own:
                raise ValueError(
                    'a highlight with mode="highlight" needs color and contrast_limits.'
                )
            _check_color(self.color)
            _check_limits(self.contrast_limits)
        elif own != (None, None):
            raise ValueError('color and contrast_limits have no use with mode="keep".')
        return self


class MultiscaleGaussianSplatRenderConfig(CellierModel):
    """GPU budget and loading of a Gaussian splat visual.

    Frozen.  Replacing it applies ``loading`` and ``max_rows`` at once; the
    other fields size GPU resources when the visual is added.

    Parameters
    ----------
    gpu_budget_bytes : int
        The most memory the rows may take.  The pool is this, or all of the
        store's rows where that is less.  Default 1 GiB.
    max_rows : int
        Rows to aim for in a view.  The target level is cut or coarsened to
        meet it, unless ``force_level`` is set.  It bounds the work per row,
        not the frame time: close up, the cost is the pixels covered.
        Default 3,000,000.
    max_channels : int
        The most channels visible at once.  Default 4.
    loading : ProgressiveLoadingConfig
        The coarse levels loaded first.  By default level 6, then the bricks
        two levels coarser than the target, which ``camera_motion="coarse"``
        also draws.
    """

    model_config = ConfigDict(frozen=True)

    gpu_budget_bytes: int = Field(default=1024**3, gt=0)
    max_rows: int = Field(default=3_000_000, gt=0)
    max_channels: int = Field(default=4, ge=1, le=15)
    loading: ProgressiveLoadingConfig = Field(
        default_factory=lambda: ProgressiveLoadingConfig(
            backstop_level=6,
            intermediate_offsets=(2,),
            intermediate_max_slot_fraction=0.2,
        )
    )


class MultiscaleGaussianSplatVisual(BaseVisual):
    """Localizations drawn as Gaussians of light.

    Reads from a ``MultiscaleGaussianSplatMemoryStore`` or a
    ``GaussianSplatParquetStore``.

    Splats write no pick ids and no depth: ``outline`` must stay off, and
    ``ambient_occlusion`` has no effect.

    Parameters
    ----------
    appearance : MultiscaleGaussianSplatAppearance
        Shared by the channels.
    channels : dict[int, GaussianSplatChannelAppearance]
        How each channel is drawn, by its number in the store.  Required.  A
        channel that is not here is not drawn or loaded.
    highlight : GaussianSplatHighlight or None
        Localizations set apart.  ``None`` (default) is none.
    render_config : MultiscaleGaussianSplatRenderConfig
        GPU budget and loading.
    """

    visual_type: Literal["multiscale_gaussian_splat"] = "multiscale_gaussian_splat"
    appearance: MultiscaleGaussianSplatAppearance = Field(
        default_factory=MultiscaleGaussianSplatAppearance
    )
    channels: dict[int, GaussianSplatChannelAppearance] = Field(min_length=1)
    highlight: GaussianSplatHighlight | None = None
    render_config: MultiscaleGaussianSplatRenderConfig = Field(
        default_factory=MultiscaleGaussianSplatRenderConfig
    )
    requires_camera_reslice: bool = Field(default=True, frozen=True)

    @field_validator("outline")
    @classmethod
    def _no_outline(cls, outline: VisualOutline) -> VisualOutline:
        if outline.slot != 0:
            raise ValueError(
                "a Gaussian splat visual cannot be outlined: splats write no pick "
                "ids for the outline pass to read."
            )
        return outline

    @model_validator(mode="after")
    def _channels_fit(self) -> Self:
        check_visible_channels(self.channels, self.render_config.max_channels)
        return self

    def plans_coarse_while_moving(self, n_displayed_dims: int) -> bool:
        """The moving setting of the view being planned."""
        if n_displayed_dims == 3:
            return self.appearance.coarsest_while_moving_3d
        return self.appearance.coarsest_while_moving_2d

    def draws_nothing(self) -> bool:
        """Whether it is hidden, or every channel is."""
        return not self.appearance.visible or not any(
            channel.visible for channel in self.channels.values()
        )


def check_visible_channels(
    channels: dict[int, GaussianSplatChannelAppearance], max_channels: int
) -> None:
    """Raise if more channels are visible than may be drawn at once."""
    visible = [i for i, channel in channels.items() if channel.visible]
    if len(visible) > max_channels:
        raise ValueError(
            f"{len(visible)} channels are visible ({visible}) and "
            f"max_channels is {max_channels}.  Hide some, or raise "
            f"render_config.max_channels when the visual is made."
        )
