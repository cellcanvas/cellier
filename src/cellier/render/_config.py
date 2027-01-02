"""Rendering performance configuration models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from cellier._model import CellierModel

DEFAULT_CAMERA_SETTLE_THRESHOLD_S: float = 0.3

#: When a canvas draws: see ``RenderManagerConfig.update_mode``.
UpdateMode = Literal["ondemand", "continuous"]


class SchedulerConfig(CellierModel):
    """Configuration for the chunk scheduler that loads every visual.

    The scheduler keeps this object and reads each value when it uses it,
    so assigning a field on ``render_manager.config.scheduler`` takes
    effect from the next decision that reads it.  Replacing the whole
    ``scheduler`` object after the ``RenderManager`` is created has no
    effect.  The scheduler never tunes these values itself.

    Parameters
    ----------
    max_in_flight : int
        Reads outstanding at once, shared by every chunked visual and
        channel.  Reads are never aborted, so this is the only bound on work
        a superseded view keeps doing.
    backstop_reserved : int
        Extra reads only backstop chunks may use, so a backstop never waits
        behind target reads.
    compute_budget : int
        Reads outstanding at once over every cache whose reads are compute
        work in an executor (``CachePolicy(resource="compute")``: a mesh
        being sliced).  Separate from ``max_in_flight``: a compute read
        takes neither a shared slot nor a backstop slot, and I/O reads never
        take one of these.
    commit_fallback_s : float
        Commits normally run just before a frame is drawn.  If an arrival has
        waited this long with no frame, a timer commits it (a canvas that is
        not drawing, or a slow client).
    dims_settle_s : float
        The dims tracker's stillness time: seconds without a slice-position
        change after which a dims scrub ends, and visuals planned coarse
        while moving (``coarsest_while_moving_3d`` or ``_2d``) load their
        target.  A scrub also ends,
        sooner, when its slider is released.
    store_change_max_hz : float
        Most reslices per second a changing store triggers.  A store that
        announces changes faster (a live acquisition, a stream of edits)
        has its GPU data invalidated at once, and its readers resliced at
        this rate: the first change at once, a burst as one trailing
        reslice.
    retry_max_attempts : int
        Reads of a chunk before it is given up (until a later pass asks for
        it again).
    retry_backoff_s : float
        Delay before the first retry; it doubles with each attempt.
    """

    max_in_flight: int = Field(default=32, gt=0)
    backstop_reserved: int = Field(default=8, ge=0)
    compute_budget: int = Field(default=4, gt=0)
    commit_fallback_s: float = Field(default=0.05, gt=0.0)
    dims_settle_s: float = Field(default=0.15, gt=0.0)
    store_change_max_hz: float = Field(default=30.0, gt=0.0)
    retry_max_attempts: int = Field(default=3, gt=0)
    retry_backoff_s: float = Field(default=0.25, ge=0.0)


class TemporalAccumulationConfig(CellierModel):
    """Configuration for the temporal accumulation post-processing pass.

    Parameters
    ----------
    enabled : bool
        When ``False`` the pass is bypassed entirely and each frame is
        shown raw. Useful for debugging or when jitter is disabled.
    blend_weight : float
        Minimum EMA weight given to the current frame. During warm-up
        the weight is ``1 / (frame_count + 1)``; once that falls below
        ``blend_weight`` the weight clamps to ``blend_weight``. Lower values give
        smoother steady-state but slower convergence after a camera
        move. Must be in ``(0, 1]``.
    """

    model_config = ConfigDict(validate_assignment=True)

    enabled: bool = True
    blend_weight: float = Field(default=0.1, gt=0.0, le=1.0)


RGBA = tuple[float, float, float, float]

#: Highest selection slot the LUT's 4-bit field can carry.
MAX_OUTLINE_SLOT: int = 15

DEFAULT_OUTLINE_PALETTE: list[RGBA] = [
    (1.0, 0.0, 1.0, 1.0),
    (0.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 0.0, 1.0),
    (0.0, 1.0, 0.0, 1.0),
]


class OutlineLayerConfig(CellierModel):
    """Configuration for one screen-space outline layer.

    Two layers run in the same fragment invocation and can both be active:
    ``boundaries`` draws every outlined region, ``selection`` draws only
    regions with a nonzero palette slot (a visual's ``outline.slot``, or
    a label's entry in ``outline_selected_labels``).  Precedence is
    selection > contrast
    band > boundaries > fill.

    Parameters
    ----------
    enabled : bool
        Whether this layer contributes.  A uniform; toggling it does not
        recompile the shader.
    inward_thickness : int
        Band width for inward-placed visuals, in **internal pixels**.
        Effect passes run before the output pass's SSAA downsample, so at
        ``pixel_ratio > 1`` the on-screen band is thinner than this number
        by that factor.  0 disables the inward branch for this layer.
        A shader template var: changing it recompiles.
    outward_thickness : int
        Band width for outward-placed visuals, same units and the same
        recompile behaviour.
    color : tuple[float, float, float, float]
        RGBA used by the **boundaries** layer.  The selection layer takes
        its colour from ``OutlineConfig.palette`` by slot, so this field
        is unused there.  Alpha below 1 blends over the fill instead of
        replacing it.  Values are in the renderer's linear working space,
        the same convention as pygfx material colours.

    Notes
    -----
    Thickness is a property of the layer and the placement group, not of
    the individual visual.  Outward placement makes per-visual thickness
    impossible: finding an outward-outlined neighbour means sampling at
    *its* thickness, which is not known until after the tap.
    """

    model_config = ConfigDict(validate_assignment=True)

    enabled: bool = True
    inward_thickness: int = Field(default=1, ge=0)
    outward_thickness: int = Field(default=1, ge=0)
    color: RGBA = (1.0, 1.0, 1.0, 0.4)


class OutlineConfig(CellierModel):
    """Configuration for the screen-space outline pass.

    Parameters
    ----------
    enabled : bool
        Master switch.  Defaults to ``False``; when off the pass is skipped
        entirely and the frame is pixel-identical to one
        rendered without the feature.
    boundaries : OutlineLayerConfig
        The every-region layer.  Thin and translucent by default.
    selection : OutlineLayerConfig
        The selected-region layer.  Thick and opaque by default, coloured
        from ``palette``.
    inner_thickness : int
        Width of the contrast band drawn immediately inside the selection
        outline, in internal pixels.  0 disables it.  A template var:
        changing it recompiles.
    inner_color : tuple[float, float, float, float]
        Contrast band colour.  Exists so a coloured outline stays legible
        against an arbitrary colormapped fill.
    palette : list[tuple[float, float, float, float]]
        Selection palette.  Slot ``v`` uses ``palette[v - 1]``; slot 0
        means "not selected".  At most ``MAX_OUTLINE_SLOT`` (15) entries,
        because a slot is stored in 4 bits.

    Examples
    --------
    >>> config = OutlineConfig(
    ...     enabled=True,
    ...     boundaries=OutlineLayerConfig(enabled=True, inward_thickness=1),
    ...     selection=OutlineLayerConfig(inward_thickness=2, outward_thickness=2),
    ... )
    >>> restored = OutlineConfig.model_validate_json(config.model_dump_json())
    >>> restored == config
    True
    """

    model_config = ConfigDict(validate_assignment=True)

    enabled: bool = False
    boundaries: OutlineLayerConfig = Field(
        default_factory=lambda: OutlineLayerConfig(
            enabled=True,
            inward_thickness=1,
            outward_thickness=1,
            color=(1.0, 1.0, 1.0, 0.4),
        )
    )
    selection: OutlineLayerConfig = Field(
        default_factory=lambda: OutlineLayerConfig(
            enabled=True, inward_thickness=2, outward_thickness=2
        )
    )
    inner_thickness: int = Field(default=2, ge=0)
    inner_color: RGBA = (0.0, 0.0, 0.0, 1.0)
    palette: list[RGBA] = Field(default_factory=lambda: list(DEFAULT_OUTLINE_PALETTE))

    @field_validator("palette")
    @classmethod
    def _check_palette_length(cls, value: list[RGBA]) -> list[RGBA]:
        if len(value) > MAX_OUTLINE_SLOT:
            raise ValueError(
                f"palette holds at most {MAX_OUTLINE_SLOT} entries, got {len(value)}"
            )
        return value


class AmbientOcclusionConfig(CellierModel):
    """Configuration for the screen-space ambient occlusion pass.

    The pass reads the depth buffer (and, where a shader wrote one, the
    ``normal`` render target), samples a rotated hemisphere around every
    visible fragment, and multiplies the resulting occlusion into the
    composited colour.  It is **3D only**: a 2D cellier scene is a plane at
    near-constant depth, where the occlusion comes out uniform.

    Parameters
    ----------
    enabled : bool
        Master switch.  Defaults to ``False``; when off the pass is skipped
        entirely and the frame is pixel-identical to one
        rendered without the feature.
    n_samples : int
        Hemisphere samples per pixel.  A shader template var: changing it
        recompiles.  16 rather than learnopengl's 64 because the pass runs
        *before* ``TemporalAccumulationPass``, whose EMA averages the
        per-frame kernel rotation away once the camera settles.
    blur_radius : int
        Half-width of the box blur applied to the occlusion field, in
        internal pixels, so the filter is ``(2 * blur_radius + 1)`` square.
        0 disables the blur.  Also a template var.
    radius : float or None
        Hemisphere radius in **scene units**.  ``None`` (the default) derives
        it from the scene bounding box; see ``auto_radius_fraction``.  A fixed
        default is meaningless across cellier's coordinate systems, where a
        bounding box may be 96 units or 0.0003.
    auto_radius_fraction : float
        Fraction of the scene bounding box diagonal used when ``radius`` is
        ``None``.
    bias : float
        Depth-comparison bias that stops a flat surface occluding itself from
        depth quantisation -- shadow acne under another name.  Expressed as a
        **fraction of the effective radius**, so it is dimensionless and
        survives cellier's coordinate systems for the same reason ``radius``
        is auto-derived: an absolute bias tuned for learnopengl's few-unit
        scene lets a flat plane self-occlude by 7 percent at a radius of 6,
        and does nothing at all at a radius of 0.0003.  The default is
        learnopengl's own ratio, ``0.025 / 0.5``.
    strength : float
        Lerps between no effect (0) and the full multiply (1).
    power : float
        Contrast exponent applied to the occlusion before the multiply.
        Values above 1 darken only the deepest crevices.

    Examples
    --------
    >>> config = AmbientOcclusionConfig(enabled=True, n_samples=24, strength=0.8)
    >>> restored = AmbientOcclusionConfig.model_validate_json(config.model_dump_json())
    >>> restored == config
    True
    """

    model_config = ConfigDict(validate_assignment=True)

    enabled: bool = False

    # Structure -- template vars; changing these recompiles the shader.
    n_samples: int = Field(default=16, ge=4, le=64)
    blur_radius: int = Field(default=2, ge=0, le=8)

    # Values -- uniforms; changing these does not recompile.
    radius: float | None = Field(default=None, gt=0.0)
    auto_radius_fraction: float = Field(default=0.02, gt=0.0)
    bias: float = Field(default=0.05, ge=0.0)
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
    power: float = Field(default=1.0, gt=0.0)


class CameraConfig(CellierModel):
    """Configuration for camera-driven automatic reslicing.

    Parameters
    ----------
    reslice_enabled : bool
        When ``False`` camera movement never triggers a reslice.
        Manual calls to ``CellierController.reslice_scene`` still work.
    settle_threshold_s : float
        The camera tracker's stillness time: seconds without a camera
        change after which a camera motion ends and camera-sensitive visuals
        reslice.  A motion driven by the camera controller normally ends
        sooner, in the frame after the controller stops moving the camera
        (a drag released and its damped tail finished); this is what ends a
        motion while a drag is held still.  Lower values give more
        responsive LOD updates; higher values reduce redundant I/O.
    """

    reslice_enabled: bool = True
    settle_threshold_s: float = Field(default=DEFAULT_CAMERA_SETTLE_THRESHOLD_S, gt=0.0)


class ReduceCanvasResolutionConfig(CellierModel):
    """Draw the canvas with fewer pixels while something moves.

    Fewer pixels draw and travel faster, and the picture is enlarged to the
    same place on the screen.  It is drawn in full again when the motion ends.
    Text, outlines and overlays are softer while moving too.

    This is about the pixels of the **canvas**.  The resolution of the **data**
    that is loaded while moving is another setting, a visual's
    ``coarsest_while_moving_2d`` and ``coarsest_while_moving_3d``.  The two are
    independent: fewer canvas pixels change no request.

    Off by default.  Set it live with
    ``CellierController.update_render_config_field(
    "reduce_canvas_resolution_while_moving", ...)``.

    Parameters
    ----------
    pixel_ratio : float
        The most pixels per logical point while moving, along each side.  A
        canvas that already has fewer keeps what it has.  At rest a canvas
        sends its display's own number, 2 on most high resolution displays,
        and draws with at least 2.  Gaussian splats with
        ``half_resolution_while_moving`` halve it once more.
    camera_3d : bool
        Whether orbiting, panning and zooming in 3D lowers the resolution.
    camera_2d : bool
        Whether panning and zooming in 2D lowers it.
    dims : bool
        Whether dragging a dims slider lowers it, in every canvas of the scene.
    """

    model_config = ConfigDict(validate_assignment=True)

    pixel_ratio: float = Field(default=1.0, gt=0.0)
    camera_3d: bool = False
    camera_2d: bool = False
    dims: bool = False


class RenderManagerConfig(CellierModel):
    """Top-level rendering performance configuration.

    Pass an instance to ``CellierController(render_config=...)`` at
    construction time. The live state is always accessible and
    serializable via ``render_manager.config``.

    Parameters
    ----------
    scheduler : SchedulerConfig
        Chunk scheduler settings (every visual loads through it).
    temporal : TemporalAccumulationConfig
        Temporal accumulation pass settings.
    camera : CameraConfig
        Camera-driven reslicing settings.
    outline : OutlineConfig
        Screen-space outline pass settings.  Disabled by default.
    ambient_occlusion : AmbientOcclusionConfig
        Screen-space ambient occlusion settings.  Disabled by default.
        The pass that implements it is still called SSAO -- that is the
        algorithm's name -- but the setting is named for what it does.
    reduce_canvas_resolution_while_moving : ReduceCanvasResolutionConfig
        Fewer canvas pixels while the camera or a slider moves.  Disabled by
        default.
    draw_hold_ms : float
        After a dims change, how long a canvas may skip frames, keeping its
        last picture, while a visual that hides until its data loads (a
        mesh) waits for its read.  A read that lands within this time is
        drawn with no blank frame before it; after it the canvas draws as
        usual, the visual hidden until it loads.  The picture kept is of
        the position just left, and this is the most the hold delays a
        frame.  A canvas draws about every 33 ms, so a value under that
        skips one frame at most.  0 turns the hold off.  Camera input ends
        a hold at once.
    update_mode : {"ondemand", "continuous"}
        When canvases draw.  ``"ondemand"`` (the default) draws when
        something changed, and goes on until temporal accumulation has
        settled (44 frames at the default ``temporal.blend_weight``), then
        rests until the next change.  Cellier asks for a frame for every
        change made through it; after a change it cannot see, such as one
        made to a pygfx object, call ``CellierController.request_draw``.
        ``"continuous"`` draws at ``max_fps`` all the time.  Set it live
        with ``CellierController.set_update_mode``.
    max_fps : float
        The most frames a second a canvas draws, in either ``update_mode``:
        the frame rate of a canvas whose content keeps changing.  Default
        30, rendercanvas's own.  A source of new frames at 60 Hz needs 60.
        Set it live with ``CellierController.set_max_fps``.

    Examples
    --------
    Construct with custom settings and serialize:

    >>> config = RenderManagerConfig(
    ...     scheduler=SchedulerConfig(max_in_flight=16),
    ...     temporal=TemporalAccumulationConfig(blend_weight=0.05),
    ...     camera=CameraConfig(settle_threshold_s=0.5),
    ... )
    >>> json_str = config.model_dump_json()
    >>> config2 = RenderManagerConfig.model_validate_json(json_str)
    """

    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    temporal: TemporalAccumulationConfig = Field(
        default_factory=TemporalAccumulationConfig
    )
    camera: CameraConfig = Field(default_factory=CameraConfig)
    outline: OutlineConfig = Field(default_factory=OutlineConfig)
    ambient_occlusion: AmbientOcclusionConfig = Field(
        default_factory=AmbientOcclusionConfig
    )
    reduce_canvas_resolution_while_moving: ReduceCanvasResolutionConfig = Field(
        default_factory=ReduceCanvasResolutionConfig
    )
    draw_hold_ms: float = Field(default=50.0, ge=0.0)
    update_mode: UpdateMode = "ondemand"
    max_fps: float = Field(default=30.0, gt=0.0)

    @model_validator(mode="before")
    @classmethod
    def _drop_slicing(cls, data: Any) -> Any:
        """Drop ``slicing``, the settings of the retired async slicer.

        Viewer files saved by cellier 0.0.29 and earlier carry it.  It
        configures nothing now, and dropping it here lets those files load
        under ``extra="forbid"``.
        """
        if isinstance(data, dict) and "slicing" in data:
            data = {key: value for key, value in data.items() if key != "slicing"}
        return data
