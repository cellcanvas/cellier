"""Draw Gaussian splats as light added to the scene, at their place in it.

A localization is an instanced quad: the footprint on the screen of its
covariance.  The fragments add each splat's mass to a fixed-point buffer, two
u32 per pixel and slot, and a full-screen pass maps the sums through contrast
limits and colours and adds the light to the scene.

Splats drawn in their own colours (``color_mode="vertex"``) also need the mean
colour of a pixel: the sums of mass times red, green and blue.  Where the GPU
can, these are blended into a float texture in the same draw (see
`cellier.render._float_blend`); elsewhere they are three more fixed-point sums.

With ``transparency_mode="weighted_blend"`` the picture is covered, not lit: the
mass becomes a thickness, and near splats weigh more in the mean colour, so that
they seem to be in front.  Nothing is sorted.  One more sum, of mass times
weight, tells the share of each slot.

This does not fit in a pygfx render pass.  It needs two passes of its own,
and the first reads the scene's depth as a texture, which cannot be attached
at the same time (the hardware depth test does not stop a fragment's storage
writes).  So a `SplatNode` is sorted into the scene by pygfx but draws
nothing there; `cellier.render._renderer.CellierRenderer` ends pygfx's pass at
the node and runs `SplatStep.encode`.

Ambient occlusion runs on the finished picture, so it darkens the light of
splats in front of a surface by that surface's factor, however far in front
they are.  Excluding the surface from ambient occlusion keeps their light.

Verified against pygfx 0.18.0 / wgpu 0.33.0.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pygfx as gfx
import wgpu
from pygfx.renderers.wgpu import register_wgpu_render_function
from pygfx.renderers.wgpu.engine.shared import get_shared

from cellier.render import _float_blend
from cellier.render._cellier_blender import get_depth_view
from cellier.scene.cameras import orbit_distance

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

    from pygfx.renderers.wgpu.engine.blender import Blender

__all__ = [
    "FIXED_SCALE",
    "INSTANCE_DTYPE",
    "MAX_SPLAT_CHANNELS",
    "MAX_SPLAT_CLIPS",
    "MAX_SPLAT_SLOTS",
    "SplatChannel",
    "SplatMaterial",
    "SplatNode",
    "SplatRegion",
    "SplatSlab",
    "SplatStep",
    "canvas_refusal",
    "kernel_norm",
    "splat_uniforms",
    "target_depth",
]

_WGSL_DIR = Path(__file__).parent / "shaders" / "wgsl"


def _wgsl(*names: str) -> str:
    return "\n".join((_WGSL_DIR / name).read_text(encoding="utf-8") for name in names)


SPLAT_ACCUMULATE_WGSL: str = _wgsl("splat_vertex.wgsl", "splat_accumulate.wgsl")
SPLAT_BLEND_WGSL: str = _wgsl("splat_accumulate_blend.wgsl")
SPLAT_PICK_WGSL: str = _wgsl("splat_vertex.wgsl", "splat_pick.wgsl")
SPLAT_RESOLVE_WGSL: str = _wgsl("splat_resolve.wgsl", "splat_resolve_atomic.wgsl")
SPLAT_RESOLVE_BLEND_WGSL: str = _wgsl("splat_resolve.wgsl", "splat_resolve_blend.wgsl")

#: Units of the accumulation buffer per localization.
FIXED_SCALE: float = 2.0**24

#: Bytes of accumulation per pixel and sum (two u32).
BYTES_PER_PIXEL_SUM: int = 8

#: Whether colours and depth weights may be blended where the GPU can; off for
#: the atomic sums.
FLOAT_BLENDING: bool = True

#: Slots (visible channels) the resolve shader has room for.
MAX_SPLAT_SLOTS: int = 16

#: Channel indices the splat shader can map to a slot.
MAX_SPLAT_CHANNELS: int = 64

#: Clipping planes the splat shader can apply.
MAX_SPLAT_CLIPS: int = 16

_HIDDEN = 0xFFFFFFFF

#: One splat.  Positions and covariances are in the node's data frame, whose
#: axes `SplatNode.data_matrix` maps to ``(x, y, z)``.
INSTANCE_DTYPE = np.dtype(
    [
        ("position", "<f4", 3),
        ("weight", "<f4"),
        ("cov_a", "<f4", 4),  # 00, 01, 02, 11
        ("cov_b", "<f4", 2),  # 12, 22
        ("color", "u1", 4),
        ("channel", "<u4"),
    ]
)

_INSTANCE_LAYOUT = {
    "array_stride": INSTANCE_DTYPE.itemsize,
    "step_mode": "instance",
    "attributes": [
        {"format": "float32x3", "offset": 0, "shader_location": 0},
        {"format": "float32", "offset": 12, "shader_location": 1},
        {"format": "float32x4", "offset": 16, "shader_location": 2},
        {"format": "float32x2", "offset": 32, "shader_location": 3},
        {"format": "unorm8x4", "offset": 40, "shader_location": 4},
        {"format": "uint32", "offset": 44, "shader_location": 5},
    ],
}

_PLACEHOLDER_FORMAT = wgpu.TextureFormat.r8unorm

#: Floats in each uniform buffer (the structs in the two shaders, padded).
_SPLAT_UNIFORM_WORDS = 184
_RESOLVE_UNIFORM_WORDS = 136


def kernel_norm(cutoff: float) -> float:
    """One over the mass of a unit 2D Gaussian cut at *cutoff* sigmas.

    The kernel is also shifted to reach zero at the cut, so this is larger
    than the cut's own correction.
    """
    t2 = cutoff * cutoff
    return 1.0 / (1.0 - math.exp(-0.5 * t2) * (1.0 + 0.5 * t2))


def target_depth(camera: gfx.Camera) -> float:
    """The depth splat density is measured at; 0 for a parallel projection.

    Under perspective this is the distance ahead of the camera of the point
    its orbit controller turns about.
    """
    if not isinstance(camera, gfx.PerspectiveCamera):
        return 0.0
    distance = orbit_distance(camera.fov, camera.width, camera.height)
    return 0.0 if distance is None else float(distance)


def blends_sums(n_slots: int, color_mode: str, transparency_mode: str = "add") -> bool:
    """Whether a node's sums besides the mass are blended, not added with atomics."""
    return (
        _sums_with_atomics(color_mode, transparency_mode) > 1
        and FLOAT_BLENDING
        and 0 < n_slots <= _float_blend.blend_layers()
    )


def _sums_with_atomics(color_mode: str, transparency_mode: str) -> int:
    """The mass; the weighted mass; that times red, green and blue."""
    return 1 + (transparency_mode == "weighted_blend") + 3 * (color_mode == "vertex")


def sums_per_slot(n_slots: int, color_mode: str, transparency_mode: str = "add") -> int:
    """Sums each slot of a node takes in the accumulation buffer."""
    if blends_sums(n_slots, color_mode, transparency_mode):
        return 1
    return _sums_with_atomics(color_mode, transparency_mode)


def canvas_refusal(
    size: tuple[int, int],
    n_slots: int,
    color_mode: str = "uniform",
    transparency_mode: str = "add",
) -> str | None:
    """Why a canvas of *size* pixels cannot draw *n_slots* slots, or ``None``."""
    limits = get_shared().device.limits
    n_sums = n_slots * sums_per_slot(n_slots, color_mode, transparency_mode)
    nbytes = size[0] * size[1] * n_sums * BYTES_PER_PIXEL_SUM
    most = min(limits["max-storage-buffer-binding-size"], limits["max-buffer-size"])
    if nbytes <= most:
        return None
    own = " with colors per splat" if color_mode == "vertex" else ""
    return (
        f"{n_slots} splat channels{own} on a canvas of {size[0]} x {size[1]} pixels "
        f"take {nbytes:,} bytes, and this GPU binds at most {most:,}."
    )


class SplatChannel(NamedTuple):
    """How one channel of splats becomes light.

    Parameters
    ----------
    color : tuple[float, float, float]
        Linear rgb.  With colours per splat it multiplies theirs, so white
        shows them as they are.
    limits : tuple[float, float]
        Densities, in localizations per square world unit, that give none
        and all of ``color``.
    opacity : float
        Multiplies ``color``.
    visible : bool
        A hidden channel draws nothing and takes no slot.
    """

    color: tuple[float, float, float]
    limits: tuple[float, float]
    opacity: float = 1.0
    visible: bool = True


class SplatSlab(NamedTuple):
    """Keep the light between two planes, ``low <= dot(normal, p) <= high``.

    In the data frame.  A splat counts with the share of it inside, drawn with
    the mean and covariance of that share.
    """

    normal: tuple[float, float, float]
    low: float
    high: float


class SplatRegion(NamedTuple):
    """Splats set apart by where their mean is, in the data frame.

    Parameters
    ----------
    kind : {"sphere", "box"}
        The shape: an ellipsoid or a box of half sizes ``half``.
    center, half : tuple[float, float, float]
        Its middle and half size on each axis.
    channel : SplatChannel or None
        What the splats inside are drawn with, whatever their channel.
        ``None`` draws only the splats inside, with their own channels.
    """

    kind: str
    center: tuple[float, float, float]
    half: tuple[float, float, float]
    channel: SplatChannel | None


class SplatMaterial(gfx.Material):
    """Puts a `SplatNode` among the translucent objects.

    Writes no depth, so objects drawn later are not hidden by splats, and no
    pick value.  ``depth_test`` is the one setting used.
    """

    def __init__(self, *, depth_test: bool = True) -> None:
        super().__init__(
            alpha_mode="blend",
            depth_test=depth_test,
            depth_write=False,
            pick_write=False,
        )


class SplatNode(gfx.WorldObject):
    """Splats in a pygfx scene, drawn by `CellierRenderer`.

    Parameters
    ----------
    channels : Sequence[SplatChannel]
        Indexed by an instance's ``channel``.
    depth_test : bool
        Drop splats at or behind the depth drawn before them.  Off for a 2D
        view, where every object lies at the same depth and ``render_order``
        decides.
    floor_px : float
        The least standard deviation of a footprint, in pixels.
    cutoff : float
        Where a footprint ends, in standard deviations.
    extra_variance : tuple[float, float, float]
        Added to the covariance of every splat, per axis, in the data frame.
    depth_falloff : float
        Under perspective, dims a splat by this power of
        ``target depth / depth``.  Above 0 the limits are no longer a density
        away from the target depth.
    half_resolution_while_moving : bool
        Accumulate at half the pixels on each axis while the renderer's
        ``camera_moving`` is set.
    color_mode : {"uniform", "vertex"}
        ``"vertex"`` draws each splat in its own colour, its mass multiplied by
        its alpha.  A region with a channel of its own keeps to that channel.
    transparency_mode : {"add", "weighted_blend"}
        ``"add"`` adds light.  ``"weighted_blend"`` covers what is behind the
        node, with a mean colour in which near splats count more.
    depth_weight : float
        How much more, with ``"weighted_blend"``: *e* to this power over the
        diagonal of ``bounds``.
    """

    def __init__(
        self,
        channels: Sequence[SplatChannel],
        *,
        depth_test: bool = True,
        floor_px: float = 0.6,
        cutoff: float = 3.0,
        extra_variance: tuple[float, float, float] = (0.0, 0.0, 0.0),
        depth_falloff: float = 0.0,
        half_resolution_while_moving: bool = False,
        color_mode: str = "uniform",
        transparency_mode: str = "add",
        depth_weight: float = 4.0,
    ) -> None:
        super().__init__(material=SplatMaterial(depth_test=depth_test))
        self.channels = tuple(channels)
        self.floor_px = floor_px
        self.cutoff = cutoff
        self.extra_variance = extra_variance
        self.depth_falloff = depth_falloff
        self.half_resolution_while_moving = half_resolution_while_moving
        self.color_mode = color_mode
        self.transparency_mode = transparency_mode
        self.depth_weight = depth_weight
        #: What to draw, as ``(first_instance, count)`` runs.
        self.runs: tuple[tuple[int, int], ...] = ()
        #: The box the scene's bounds count for this node, ``(2, 3)``.
        self.bounds: np.ndarray | None = None
        #: Data frame to the node's frame, ``(4, 4)`` float64.  It may flatten
        #: an axis (a 2D view).  Kept apart from the node's own matrix, which
        #: pygfx needs to be invertible.
        self.data_matrix: np.ndarray = np.eye(4)
        #: At most `MAX_SPLAT_CLIPS` rows ``(normal, offset)`` in the data
        #: frame; a splat counts with its share where ``normal . p >= offset``.
        self.clips: np.ndarray = np.zeros((0, 4))
        self.slab: SplatSlab | None = None
        self.region: SplatRegion | None = None
        #: Whether a pointer finds these splats.
        self.pickable: bool = True
        self._instances: wgpu.GPUBuffer | None = None
        self._uniforms: tuple[wgpu.GPUBuffer, wgpu.GPUBuffer] | None = None

    @property
    def visible_channels(self) -> tuple[int, ...]:
        """The channels that take a slot, in slot order."""
        return tuple(i for i, channel in enumerate(self.channels) if channel.visible)

    @property
    def n_slots(self) -> int:
        """Slots a pixel needs: the visible channels, and a highlight's own."""
        own = self.region is not None and self.region.channel is not None
        return len(self.visible_channels) + own

    @property
    def n_sums(self) -> int:
        """Sums a pixel needs in the accumulation buffer."""
        return self.n_slots * sums_per_slot(
            self.n_slots, self.color_mode, self.transparency_mode
        )

    @property
    def n_color_layers(self) -> int:
        """Float layers a pixel needs, for sums that are blended."""
        modes = self.color_mode, self.transparency_mode
        return self.n_slots if blends_sums(self.n_slots, *modes) else 0

    @property
    def draws_something(self) -> bool:
        """Whether there are runs and a visible channel to draw them in."""
        return bool(self.runs) and bool(self.visible_channels)

    def runs_in_view(
        self, clip_from_data: np.ndarray, *, camera_moving: bool
    ) -> Sequence[tuple[int, int]]:
        """The runs to draw in one view; here, all of them.

        Parameters
        ----------
        clip_from_data : np.ndarray
            ``(4, 4)``, data frame to clip coordinates.
        camera_moving : bool
            Whether the canvas's camera is in motion.
        """
        return self.runs

    def runs_at_pixel(
        self,
        clip_from_data: np.ndarray,
        pixel: tuple[int, int],
        size: tuple[int, int],
        *,
        camera_moving: bool,
    ) -> Sequence[tuple[int, int]]:
        """The runs that can light one pixel; here, all that are drawn.

        Parameters
        ----------
        clip_from_data : np.ndarray
            ``(4, 4)``, data frame to clip coordinates.
        pixel : tuple[int, int]
            Physical, from the top left.
        size : tuple[int, int]
            The canvas in physical pixels.
        camera_moving : bool
            Whether the canvas's camera was in motion.
        """
        return self.runs_in_view(clip_from_data, camera_moving=camera_moving)

    def clip_from_data(self, camera: gfx.Camera) -> np.ndarray:
        """``(4, 4)`` float64, data frame to clip coordinates."""
        return (
            np.asarray(camera.camera_matrix, float)
            @ np.asarray(self.world.matrix, float)
            @ self.data_matrix
        )

    def set_instances(self, instances: np.ndarray) -> None:
        """Replace the instances, and draw all of them.

        Parameters
        ----------
        instances : np.ndarray
            One-dimensional, of `INSTANCE_DTYPE`.
        """
        if instances.dtype != INSTANCE_DTYPE or instances.ndim != 1:
            raise TypeError(
                "instances must be a one-dimensional array of INSTANCE_DTYPE; "
                f"got dtype {instances.dtype} with shape {instances.shape}"
            )
        if self._instances is not None:
            self._instances.destroy()
            self._instances = None
        self.runs = ()
        self.bounds = None
        if len(instances):
            self._instances = get_shared().device.create_buffer_with_data(
                data=np.ascontiguousarray(instances),
                usage=wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_DST,
            )
            self.runs = ((0, len(instances)),)
            position = instances["position"]
            self.bounds = np.stack([position.min(axis=0), position.max(axis=0)])

    def write_instances(self, instances: np.ndarray, growth: float = 1.5) -> None:
        """Replace the instances, reusing the GPU buffer when they fit.

        For instances that change every frame: the buffer is written in
        place with ``queue.write_buffer``, and replaced only when it is too
        small, by one *growth* times as large so that a slowly growing count
        does not replace it every frame.  ``bounds`` is left alone: a caller
        that rewrites every frame states its bounds once.

        Parameters
        ----------
        instances : np.ndarray
            One-dimensional, of `INSTANCE_DTYPE`.
        growth : float
            How much larger a replacement buffer is than what it must hold.
        """
        if instances.dtype != INSTANCE_DTYPE or instances.ndim != 1:
            raise TypeError(
                "instances must be a one-dimensional array of INSTANCE_DTYPE; "
                f"got dtype {instances.dtype} with shape {instances.shape}"
            )
        n = len(instances)
        if n == 0:
            self.runs = ()
            return
        device = get_shared().device
        if self._instances is None or self._instances.size < instances.nbytes:
            if self._instances is not None:
                self._instances.destroy()
            capacity = max(1, math.ceil(n * max(growth, 1.0)))
            self._instances = device.create_buffer(
                size=capacity * INSTANCE_DTYPE.itemsize,
                usage=wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_DST,
            )
        device.queue.write_buffer(self._instances, 0, np.ascontiguousarray(instances))
        self.runs = ((0, n),)

    def get_bounding_box(self) -> np.ndarray | None:
        """The bounds of the instances in the node's frame."""
        return self.bounds

    def close(self) -> None:
        """Free the GPU buffers.  The node draws nothing after."""
        self.runs = ()
        for buffer in (self._instances, *(self._uniforms or ())):
            if buffer is not None:
                buffer.destroy()
        self._instances = None
        self._uniforms = None

    def _uniform_buffers(self) -> tuple[wgpu.GPUBuffer, wgpu.GPUBuffer]:
        if self._uniforms is None:
            device = get_shared().device
            usage = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
            self._uniforms = (
                device.create_buffer(size=4 * _SPLAT_UNIFORM_WORDS, usage=usage),
                device.create_buffer(size=4 * _RESOLVE_UNIFORM_WORDS, usage=usage),
            )
        return self._uniforms


@register_wgpu_render_function(SplatNode, SplatMaterial)
def _no_pipelines(node: SplatNode) -> list:
    """A splat node has no draw inside a pygfx pass."""
    return []


# ---------------------------------------------------------------------------
# The draw
# ---------------------------------------------------------------------------

_ADD = {"operation": "add", "src_factor": "one", "dst_factor": "one"}
_OVER = {"operation": "add", "src_factor": "one", "dst_factor": "one-minus-src-alpha"}


class SplatStep:
    """One canvas's splat targets and pipelines.

    The accumulation buffer is shared by the splat nodes of the canvas, each
    clearing it before its own draw.
    """

    def __init__(self) -> None:
        self._device = get_shared().device
        self._pipelines: dict[str, wgpu.GPURenderPipeline] = {}
        self._accumulation: wgpu.GPUBuffer | None = None
        self._placeholder: wgpu.GPUTexture | None = None
        self._colors: wgpu.GPUTexture | None = None

    @property
    def nbytes(self) -> int:
        """Bytes of GPU memory held by the accumulation buffer and colours."""
        n = 0 if self._accumulation is None else self._accumulation.size
        if self._colors is not None:
            width, height, layers = self._colors.size
            n += width * height * layers * _float_blend.BYTES_PER_LAYER
        return n

    def close(self) -> None:
        """Free the targets."""
        if self._accumulation is not None:
            self._accumulation.destroy()
            self._accumulation = None
        if self._placeholder is not None:
            self._placeholder.destroy()
            self._placeholder = None
        self._free_colors()

    def _free_colors(self) -> None:
        if self._colors is not None:
            self._colors.destroy()
            self._colors = None

    def ensure_targets(
        self, size: tuple[int, int], n_sums: int, n_color_layers: int | None = None
    ) -> None:
        """Make room on a canvas of *size* pixels.

        Called once per frame, before anything is encoded: a buffer replaced
        here must not be in a command buffer that is yet to be submitted.

        Parameters
        ----------
        size : tuple[int, int]
            The canvas in physical pixels.
        n_sums : int
            Sums per pixel in the accumulation buffer.
        n_color_layers : int or None
            Float layers for blended colours; 0 frees them.  ``None`` leaves
            them as they are.
        """
        width, height = size
        if self._placeholder is None or self._placeholder.size[:2] != (width, height):
            if self._placeholder is not None:
                self._placeholder.destroy()
            self._placeholder = self._device.create_texture(
                size=(width, height, 1),
                format=_PLACEHOLDER_FORMAT,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
            )
            # The canvas changed size: give back what a larger one took.
            if self._accumulation is not None:
                self._accumulation.destroy()
                self._accumulation = None
            self._free_colors()
        if n_color_layers == 0:
            self._free_colors()
        elif n_color_layers is not None and (
            self._colors is None or self._colors.size[2] < n_color_layers
        ):
            self._free_colors()
            self._colors = self._device.create_texture(
                size=(width, height, n_color_layers),
                format=_float_blend.FORMAT,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT
                | wgpu.TextureUsage.TEXTURE_BINDING
                | wgpu.TextureUsage.COPY_SRC,
            )
        nbytes = width * height * n_sums * BYTES_PER_PIXEL_SUM
        if self._accumulation is None or self._accumulation.size < nbytes:
            if self._accumulation is not None:
                self._accumulation.destroy()
            self._accumulation = self._device.create_buffer(
                size=nbytes,
                usage=wgpu.BufferUsage.STORAGE
                | wgpu.BufferUsage.COPY_DST
                | wgpu.BufferUsage.COPY_SRC,
            )

    def encode(
        self,
        node: SplatNode,
        camera: gfx.Camera,
        blender: Blender,
        *,
        camera_moving: bool,
    ) -> wgpu.GPUCommandBuffer:
        """Record the draw of *node* over what *blender* holds.

        The views are fetched here, not kept: a canvas may replace its
        blender between frames.
        """
        color = blender.get_texture_view("color", wgpu.TextureUsage.RENDER_ATTACHMENT)
        width, height = blender.size
        step = 2 if node.half_resolution_while_moving and camera_moving else 1
        acc_size = (math.ceil(width / step), math.ceil(height / step))
        reference = target_depth(camera)
        matrix = node.clip_from_data(camera)
        _, resolve_uniform = node._uniform_buffers()
        self._device.queue.write_buffer(
            resolve_uniform,
            0,
            _resolve_uniforms(node, camera, (width, height), acc_size, step, reference),
        )
        encoder = self._device.create_command_encoder()
        accumulation = self._encode_accumulation(
            encoder,
            node,
            matrix,
            blender,
            step=step,
            reference=reference,
            camera_moving=camera_moving,
        )
        resources = [{"buffer": resolve_uniform}, accumulation]
        if node.n_color_layers:
            resources.append(self._colors.create_view(dimension="2d-array"))
        pipeline = self._resolve_pipeline(color.texture.format, node)
        render_pass = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": color,
                    "resolve_target": None,
                    "load_op": "load",
                    "store_op": "store",
                }
            ]
        )
        render_pass.set_pipeline(pipeline)
        render_pass.set_bind_group(0, self._bind_group(pipeline, *resources))
        render_pass.draw(3)
        render_pass.end()
        return encoder.finish()

    def _encode_accumulation(
        self,
        encoder: wgpu.GPUCommandEncoder,
        node: SplatNode,
        matrix: np.ndarray,
        blender: Blender,
        *,
        step: int,
        reference: float,
        camera_moving: bool,
        mass_only: bool = False,
    ) -> dict:
        """Record the splats of *node* into the accumulation buffer.

        With *mass_only* the other sums are left out.  Returns the part of the
        buffer that holds them.
        """
        depth = get_depth_view(blender)
        width, height = blender.size
        n_slots = node.n_slots
        if n_slots > MAX_SPLAT_SLOTS:
            raise ValueError(
                f"{n_slots} channels are visible; at most {MAX_SPLAT_SLOTS} are drawn"
            )
        runs = node.runs_in_view(matrix, camera_moving=camera_moving)
        splat_uniform, _ = node._uniform_buffers()
        self._device.queue.write_buffer(
            splat_uniform,
            0,
            splat_uniforms(node, matrix, (width, height), step, reference),
        )
        n_sums = n_slots if mass_only else node.n_sums
        n_layers = 0 if mass_only else node.n_color_layers
        used = (
            math.ceil(width / step)
            * math.ceil(height / step)
            * n_sums
            * BYTES_PER_PIXEL_SUM
        )
        accumulation = {"buffer": self._accumulation, "offset": 0, "size": used}
        encoder.clear_buffer(self._accumulation, 0, used)
        pipeline = self._splat_pipeline(
            node, half_resolution=step == 2, mass_only=mass_only
        )
        views = [
            self._colors.create_view(
                dimension="2d", base_array_layer=layer, array_layer_count=1
            )
            for layer in range(n_layers)
        ]
        render_pass = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": view,
                    "resolve_target": None,
                    "clear_value": (0, 0, 0, 0),
                    "load_op": "clear",
                    "store_op": "store" if n_layers else "discard",
                }
                for view in views or [self._placeholder.create_view()]
            ]
        )
        # Not rounded to whole accumulation pixels: a canvas pixel and the
        # accumulation pixel over it then cover the same part of the view.
        render_pass.set_viewport(0, 0, width / step, height / step, 0, 1)
        render_pass.set_pipeline(pipeline)
        render_pass.set_bind_group(
            0,
            self._bind_group(pipeline, {"buffer": splat_uniform}, accumulation, depth),
        )
        if node._instances is not None:
            render_pass.set_vertex_buffer(0, node._instances)
        for first, count in runs:
            render_pass.draw(4, count, 0, first)
        render_pass.end()
        return accumulation

    def densities(
        self,
        node: SplatNode,
        clip_from_data: np.ndarray,
        blender: Blender,
        *,
        reference: float,
        pixel_area: float,
    ) -> np.ndarray:
        """What *node* adds up to at every pixel, per square world unit.

        The mass alone: with colours per splat, that is weighted by alpha, but
        never by depth.
        Drawn again at full resolution, against the depth *blender* holds
        now: that of the finished frame.

        Parameters
        ----------
        node : SplatNode
            What to add up.
        clip_from_data : np.ndarray
            Its matrix in the frame.
        blender : Blender
            Holds the depth.
        reference : float
            The depth densities are measured at.
        pixel_area : float
            Square world units a pixel spans there.

        Returns
        -------
        np.ndarray
            ``(height, width, n_slots)``.
        """
        width, height = blender.size
        self.ensure_targets((width, height), node.n_slots)
        encoder = self._device.create_command_encoder()
        part = self._encode_accumulation(
            encoder,
            node,
            clip_from_data,
            blender,
            step=1,
            reference=reference,
            camera_moving=False,
            mass_only=True,
        )
        self._device.queue.submit([encoder.finish()])
        raw = self._device.queue.read_buffer(part["buffer"], 0, part["size"])
        words = np.frombuffer(raw, np.uint32).reshape(height, width, node.n_slots, 2)
        mass = words[..., 0].astype(np.float64)
        mass += 2.0**32 * words[..., 1]
        return mass / (FIXED_SCALE * pixel_area)

    def _bind_group(
        self, pipeline: wgpu.GPURenderPipeline, *resources: object
    ) -> wgpu.GPUBindGroup:
        return self._device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": i, "resource": resource}
                for i, resource in enumerate(resources)
            ],
        )

    def _splat_pipeline(
        self, node: SplatNode, *, half_resolution: bool, mass_only: bool
    ) -> wgpu.GPURenderPipeline:
        # Blended sums are not chosen by constants: the targets hold them all.
        n_layers = 0 if mass_only else node.n_color_layers
        with_atomics = not mass_only and not n_layers
        constants = {
            "HALF_RESOLUTION": float(half_resolution),
            **_mode_constants(node, sums=with_atomics),
        }
        key = f"splat, {constants}, {n_layers} layers"
        if key not in self._pipelines:
            code = SPLAT_ACCUMULATE_WGSL
            targets = [{"format": _PLACEHOLDER_FORMAT, "write_mask": 0}]
            if n_layers:
                code += _blend_targets_wgsl(n_layers) + SPLAT_BLEND_WGSL
                blend = {"color": _ADD, "alpha": _ADD}
                targets = [{"format": _float_blend.FORMAT, "blend": blend}] * n_layers
            module = self._device.create_shader_module(code=code)
            self._pipelines[key] = self._device.create_render_pipeline(
                layout="auto",
                vertex={
                    "module": module,
                    "entry_point": "vs_main",
                    "buffers": [_INSTANCE_LAYOUT],
                },
                primitive={"topology": "triangle-strip", "cull_mode": "none"},
                fragment={
                    "module": module,
                    "entry_point": "fs_blend" if n_layers else "fs_main",
                    "constants": constants,
                    "targets": targets,
                },
            )
        return self._pipelines[key]

    def _resolve_pipeline(
        self, color_format: str, node: SplatNode
    ) -> wgpu.GPURenderPipeline:
        blended = node.n_color_layers > 0
        constants = {
            **_mode_constants(node, sums=True),
            "N_SUMS": float(node.n_sums // node.n_slots),
        }
        covers = node.transparency_mode == "weighted_blend"
        key = f"resolve to {color_format}, {constants}, blended {blended}"
        if key not in self._pipelines:
            module = self._device.create_shader_module(
                code=SPLAT_RESOLVE_BLEND_WGSL if blended else SPLAT_RESOLVE_WGSL
            )
            self._pipelines[key] = self._device.create_render_pipeline(
                layout="auto",
                vertex={"module": module, "entry_point": "vs_main"},
                primitive={"topology": "triangle-list"},
                fragment={
                    "module": module,
                    "entry_point": "fs_main",
                    "constants": constants,
                    "targets": [
                        {
                            "format": color_format,
                            "blend": {
                                "color": _OVER if covers else _ADD,
                                "alpha": _OVER,
                            },
                        }
                    ],
                },
            )
        return self._pipelines[key]


def _mode_constants(node: SplatNode, *, sums: bool) -> dict[str, float]:
    """The pipeline constants of a node's modes; *sums* False for the mass alone."""
    modes = (node.color_mode, node.transparency_mode) if sums else ("uniform", "add")
    return {
        "PER_SPLAT_COLOR": float(modes[0] == "vertex"),
        "WEIGHTED_BLEND": float(modes[1] == "weighted_blend"),
        "N_SUMS": float(_sums_with_atomics(*modes)),
    }


def _weighted_depths(
    node: SplatNode, clip_from_data: np.ndarray, *, perspective: bool
) -> tuple[float, float]:
    """``(start, 1 / range)`` of the depths that depth weights run over.

    From the nearest visible corner of the node's bounds, over their diagonal.
    The diagonal does not depend on the camera, so moving it leaves the ratio of
    two splats' weights alone.  From the matrix, since picks and contrast fits
    have no camera.

    Parameters
    ----------
    node : SplatNode
        Whose bounds.
    clip_from_data : np.ndarray
        ``(4, 4)``, data frame to clip coordinates.
    perspective : bool
        Whether depth is the clip coordinates' w, and not their z.
    """
    if node.bounds is None:
        return 0.0, 0.0
    # Bounds are in the node's frame.  A pseudo-inverse: flat data is allowed.
    clip_from_node = clip_from_data @ np.linalg.pinv(node.data_matrix)
    corners = np.array(np.meshgrid(*np.asarray(node.bounds, float).T, indexing="ij"))
    corners = np.vstack([corners.reshape(3, -1), np.ones(8)])
    depths = clip_from_node[3 if perspective else 2] @ corners
    # In rendered units, then in units of depth.
    world = np.asarray(node.world.matrix, float)
    placed = (world @ corners)[:3]
    diagonal = max(
        float(np.linalg.norm(placed[:, i] - placed[:, 7 - i])) for i in range(4)
    )
    row = (clip_from_node @ np.linalg.inv(world))[3 if perspective else 2, :3]
    span = diagonal * float(np.linalg.norm(row))
    if span <= 1e-6 * float(np.abs(depths).max()):
        return 0.0, 0.0  # all at one depth
    return max(float(depths.min()), 0.0), 1.0 / span


def _blend_targets_wgsl(n: int) -> str:
    """The outputs of the blend shader: one target per slot, *n* of them."""
    fields = "".join(f"    @location({i}) s{i}: vec4f,\n" for i in range(n))
    values = "".join(
        f"        select(vec4f(0.0), sums, slot == {i}u),\n" for i in range(n)
    )
    return (
        f"\nstruct BlendTargets {{\n{fields}}};\n\n"
        "fn blend_targets(slot: u32, sums: vec4f) -> BlendTargets {\n"
        f"    return BlendTargets(\n{values}    );\n}}\n\n"
    )


def splat_uniforms(
    node: SplatNode,
    clip_from_data: np.ndarray,
    size: tuple[int, int],
    step: int,
    reference: float,
) -> np.ndarray:
    """The ``Splat`` struct of the vertex shader.

    Parameters
    ----------
    node : SplatNode
        What is drawn.
    clip_from_data : np.ndarray
        ``(4, 4)``, data frame to clip coordinates.
    size : tuple[int, int]
        The canvas in physical pixels.
    step : int
        Canvas pixels per accumulation pixel, per axis.
    reference : float
        The depth densities are measured at; 0 for a parallel projection.
    """
    words = np.zeros(_SPLAT_UNIFORM_WORDS, np.float32)
    ints = words.view(np.uint32)
    words[0:16] = clip_from_data.T.ravel()  # column-major in WGSL
    words[16:19] = node.extra_variance
    words[20:22] = size[0] / step, size[1] / step
    words[22] = node.floor_px**2
    words[23] = node.cutoff
    words[24] = kernel_norm(node.cutoff)
    words[25] = FIXED_SCALE
    words[26] = reference
    words[27] = node.depth_falloff
    visible = node.visible_channels
    ints[28] = node.n_slots
    ints[29] = math.ceil(size[0] / step)
    ints[30] = int(node.material.depth_test)
    ints[31] = int(node.color_mode == "vertex")
    ints[32:96] = _HIDDEN
    for slot, channel in enumerate(visible):
        ints[32 + channel] = slot
    if node.slab is not None:
        words[96:100] = (*node.slab.normal, 1.0)
        words[100:102] = node.slab.low, node.slab.high
    if node.transparency_mode == "weighted_blend":
        words[19] = node.depth_weight
        words[102:104] = _weighted_depths(
            node, clip_from_data, perspective=reference > 0
        )
    n_clips = len(node.clips)
    if n_clips > MAX_SPLAT_CLIPS:
        raise ValueError(f"{n_clips} clipping planes; at most {MAX_SPLAT_CLIPS}")
    words[104 : 104 + 4 * n_clips] = np.ravel(node.clips)
    ints[176] = n_clips
    region = node.region
    if region is not None:
        words[168:171] = region.center
        words[172:175] = region.half
        ints[177] = 2 if region.channel is None else 1
        ints[178] = 0 if region.kind == "sphere" else 1
        ints[179] = len(visible)
    return words


def pixel_area(
    camera: gfx.Camera, size: tuple[int, int], step: int, reference: float
) -> float:
    """Square world units a pixel spans at the depth mass is scaled to.

    Parameters
    ----------
    camera : pygfx.Camera
        The view.
    size : tuple[int, int]
        The canvas in physical pixels.
    step : int
        Canvas pixels per accumulation pixel, per axis.
    reference : float
        The depth; 0 for a parallel projection.
    """
    projection = np.asarray(camera.projection_matrix, float)
    w = reference if reference > 0 else 1.0
    return (2.0 * step * w) ** 2 / abs(
        projection[0, 0] * size[0] * projection[1, 1] * size[1]
    )


def _resolve_uniforms(
    node: SplatNode,
    camera: gfx.Camera,
    size: tuple[int, int],
    acc_size: tuple[int, int],
    step: int,
    reference: float,
) -> np.ndarray:
    """The ``Resolve`` struct of the resolve shader."""
    words = np.zeros(_RESOLVE_UNIFORM_WORDS, np.float32)
    ints = words.view(np.uint32)
    area = pixel_area(camera, size, step, reference)
    drawn = [node.channels[index] for index in node.visible_channels]
    if node.region is not None and node.region.channel is not None:
        drawn.append(node.region.channel)
    for slot, channel in enumerate(drawn):
        low, high = channel.limits
        words[4 * slot : 4 * slot + 4] = (*channel.color, channel.opacity)
        words[64 + 4 * slot] = low * area
        words[65 + 4 * slot] = 1.0 / ((high - low) * area)
    ints[128] = len(drawn)
    ints[129], ints[130] = acc_size
    ints[131] = step
    words[132] = 1.0 / FIXED_SCALE
    return words
