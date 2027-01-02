"""The in-memory Gaussian splat visual: Gaussian splats rewritten every frame."""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field, field_validator, model_validator
from typing_extensions import Self

from cellier._model import CellierEventedModel
from cellier.visuals._base_visual import BaseVisual, VisualOutline

# Pydantic resolves the field types at runtime.
from cellier.visuals._gaussian_splat import (
    GaussianSplatChannelAppearance,  # noqa: TC001
)

__all__ = ["GaussianSplatVisual", "InMemoryGaussianSplatAppearance"]

#: Channel numbers the splat shader can draw.
MAX_GAUSSIAN_SPLAT_MEMORY_CHANNEL: int = 63


class InMemoryGaussianSplatAppearance(CellierEventedModel):
    """How every channel of an in-memory Gaussian splat visual is drawn.

    The fields mean what they mean on ``MultiscaleGaussianSplatAppearance``, which has
    level and loading settings on top.

    Parameters
    ----------
    visible : bool
        If ``True`` (default), the visual is drawn.
    render_order : int
        Place among the translucent objects; higher is drawn later.
        Default 1, over a volume drawn at 0.
    depth_test : bool
        In a 3D view, drop splats at or behind the depth of what was drawn
        before them.  Default ``True``.  A 2D view never tests depth.
    color_mode : {"uniform", "vertex"}
        Where colour comes from.  ``"uniform"`` (default) is each channel's
        ``color``.  ``"vertex"`` is each splat's own, from
        ``GaussianSplatMemoryStore.write(colors=...)``.  A pixel then
        shows the mean colour of its splats, weighted by what each adds
        there.  A splat's alpha scales what it adds, and a splat of alpha 0
        is not drawn.  The channels' ``contrast_limits``, ``opacity`` and
        ``visible`` still apply; their ``color``, its alpha included, does
        not.
    transparency_mode : {"add", "weighted_blend"}
        ``"add"`` (default) adds the splats' light to the picture: brightness
        is density.  With ``"weighted_blend"`` they cover what was drawn
        before them, and near splats cover far ones: nothing is sorted, but
        the nearer a splat, the more it weighs in the pixel's mean colour.
        A density at the upper contrast limit then covers 63% of what is
        behind.  It is softer than true occlusion, shows little with one
        uniform colour, and works within this visual alone: another splat
        visual is drawn wholly before or after it.  A 2D view, which
        has no depth, always adds.  On other visuals ``"weighted_blend"``
        weighs by alpha, not by depth.
    depth_weight : float
        With ``"weighted_blend"``, how much more near splats weigh: *e* to
        this power, from the far end of the data to the near end.  0 to 8,
        default 4.  About 2 suits thin, see-through data and 8 dense surfaces.
    extra_sigma : tuple[float, ...] or None
        Added in quadrature to every splat's sigma, one number per data
        axis, in data units.  ``None`` (default) adds nothing.
    floor_px : float
        The smallest standard deviation a splat is drawn with, in physical
        pixels.  Default 0.6.
    cutoff : float
        Where a splat ends, in standard deviations.  Default 3.  Drawing
        cost is the pixels covered, so 2.5 draws about 1.4 times faster and
        looks the same for soft splats.
    depth_falloff : float
        Under perspective, dims splats by this power of (distance of the
        camera's target / distance of the splat).  0 (default) to 2.
    camera_motion : {"half_resolution", "full"}
        What a 3D view draws while its camera moves: ``"half_resolution"``
        (default) adds up at half the pixels on each axis.  With
        ``RenderManagerConfig.reduce_canvas_resolution_while_moving`` on, the
        half is of the canvas's fewer pixels.
    """

    model_config = ConfigDict(validate_assignment=True)

    visible: bool = True
    render_order: int = 1
    depth_test: bool = True
    color_mode: Literal["uniform", "vertex"] = "uniform"
    transparency_mode: Literal["add", "weighted_blend"] = "add"
    depth_weight: float = Field(default=4.0, ge=0, le=8)
    extra_sigma: tuple[float, ...] | None = None
    floor_px: float = Field(default=0.6, gt=0)
    cutoff: float = Field(default=3.0, gt=0, le=6)
    depth_falloff: float = Field(default=0.0, ge=0, le=2)
    camera_motion: Literal["half_resolution", "full"] = "half_resolution"

    @field_validator("extra_sigma")
    @classmethod
    def _not_negative(cls, value: tuple[float, ...] | None) -> tuple | None:
        if value is not None and any(v < 0 for v in value):
            raise ValueError(f"extra_sigma must not be negative; got {value}.")
        return value


class GaussianSplatVisual(BaseVisual):
    """Gaussian splats from a ``GaussianSplatMemoryStore``, drawn as light.

    One GPU buffer holds the store's latest frame; each write to the store
    goes straight into it.  Splats write no pick ids or depth: ``outline``
    must stay off, picking finds what is under them, and clipping planes are
    not applied yet.

    Parameters
    ----------
    appearance : InMemoryGaussianSplatAppearance
        Shared by the channels.
    channels : dict[int, GaussianSplatChannelAppearance]
        How each channel is drawn, by the number splats carry in their
        ``channel`` column (0 to 63).  Required.  Splats of a channel that is
        not here are not drawn and cost no fill.
    """

    visual_type: Literal["gaussian_splat_memory"] = "gaussian_splat_memory"
    appearance: InMemoryGaussianSplatAppearance = Field(
        default_factory=InMemoryGaussianSplatAppearance
    )
    channels: dict[int, GaussianSplatChannelAppearance] = Field(min_length=1)

    @field_validator("outline")
    @classmethod
    def _no_outline(cls, outline: VisualOutline) -> VisualOutline:
        if outline.slot != 0:
            raise ValueError(
                "an in-memory Gaussian splat visual cannot be outlined: splats "
                "write no pick ids for the outline pass to read."
            )
        return outline

    @model_validator(mode="after")
    def _channel_numbers(self) -> Self:
        check_gaussian_splat_memory_channels(self.channels)
        return self

    def draws_nothing(self) -> bool:
        """Whether it is hidden, or every channel is."""
        return not self.appearance.visible or not any(
            channel.visible for channel in self.channels.values()
        )


def check_gaussian_splat_memory_channels(
    channels: dict[int, GaussianSplatChannelAppearance],
) -> None:
    """Raise if a channel number is outside 0 to 63."""
    bad = [n for n in channels if not 0 <= n <= MAX_GAUSSIAN_SPLAT_MEMORY_CHANNEL]
    if bad:
        raise ValueError(
            "channel numbers must be 0 to "
            f"{MAX_GAUSSIAN_SPLAT_MEMORY_CHANNEL}; got {bad}."
        )
