"""Find the splat under a pixel of the last frame.

Splats write no pick ids: many of them light one pixel.  On demand, the splats
that can reach the pixel are drawn again with a 1 x 1 scissor, and the
fragment shader lists them.

Verified against pygfx 0.18.0 / wgpu 0.33.0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import wgpu
from pygfx.renderers.wgpu.engine.shared import get_shared

from cellier.render._cellier_blender import get_depth_view
from cellier.render._splats import (
    _INSTANCE_LAYOUT,
    SPLAT_PICK_WGSL,
    splat_uniforms,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pygfx.renderers.wgpu.engine.blender import Blender

    from cellier.render._splats import SplatNode

#: Rows a pick can list.
MAX_PICK_ROWS: int = 65_536

#: Rows that come back with the count in one read.
_FIRST_ROWS = 1_023

#: A row counts as the one under the pointer within this many standard
#: deviations of its mean.
_NEAR_SIGMAS = 2.0

_TARGET_FORMAT = wgpu.TextureFormat.r8unorm


class SplatDraw(NamedTuple):
    """One splat node as a frame drew it.

    Attributes
    ----------
    node : SplatNode
        The node.
    order : int
        Its place in the sorted scene.
    clip_from_data : np.ndarray
        Its matrix in that frame.
    reference : float
        The depth densities were measured at.
    pixel_area : float
        Square world units a pixel spanned there.
    camera_moving : bool
        Whether the camera moved.
    """

    node: SplatNode
    order: int
    clip_from_data: np.ndarray
    reference: float
    pixel_area: float
    camera_moving: bool


class SplatHit(NamedTuple):
    """The splat under a pixel.

    Attributes
    ----------
    node : SplatNode
        Whose.
    instance : int
        Its instance.
    mass_share : float
        Its share of the mass of every row at the pixel.
    n_rows : int
        Rows that light the pixel.
    """

    node: SplatNode
    instance: int
    mass_share: float
    n_rows: int


def rows_at(
    draw: SplatDraw, blender: Blender, pixel: tuple[int, int]
) -> tuple[np.ndarray, int]:
    """Every row that lights a pixel.

    Returns
    -------
    tuple[np.ndarray, int]
        ``(n, 4)`` float32 rows ``(instance as bits, mass, depth, distance
        from the mean in sigmas)``, and how many there were; more than ``n``
        when the list was full.
    """
    node, size = draw.node, blender.size
    runs = node.runs_at_pixel(
        draw.clip_from_data, pixel, size, camera_moving=draw.camera_moving
    )
    if not runs or node._instances is None:
        return np.zeros((0, 4), np.float32), 0
    device = get_shared().device
    pipeline = _pipeline(device)
    words = splat_uniforms(node, draw.clip_from_data, size, 1, draw.reference)
    uniforms = device.create_buffer_with_data(
        data=words, usage=wgpu.BufferUsage.UNIFORM
    )
    hits = device.create_buffer(
        size=16 * (1 + MAX_PICK_ROWS),
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
    )
    target = device.create_texture(
        size=(size[0], size[1], 1),
        format=_TARGET_FORMAT,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
    )
    try:
        depth = get_depth_view(blender)
        encoder = device.create_command_encoder()
        render_pass = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": target.create_view(),
                    "resolve_target": None,
                    "clear_value": (0, 0, 0, 0),
                    "load_op": "clear",
                    "store_op": "discard",
                }
            ]
        )
        render_pass.set_pipeline(pipeline)
        render_pass.set_scissor_rect(pixel[0], pixel[1], 1, 1)
        render_pass.set_bind_group(
            0,
            device.create_bind_group(
                layout=pipeline.get_bind_group_layout(0),
                entries=[
                    {"binding": 0, "resource": {"buffer": uniforms}},
                    {"binding": 1, "resource": {"buffer": hits}},
                    {"binding": 2, "resource": depth},
                ],
            ),
        )
        render_pass.set_vertex_buffer(0, node._instances)
        for first, count in runs:
            render_pass.draw(4, count, 0, first)
        render_pass.end()
        device.queue.submit([encoder.finish()])
        raw = np.frombuffer(
            device.queue.read_buffer(hits, 0, 16 * (1 + _FIRST_ROWS)), np.uint32
        )
        total = int(raw[0])
        rows = raw[4:].view(np.float32).reshape(-1, 4)[:total]
        if total > _FIRST_ROWS:
            # Rare enough that a second wait for the GPU does not matter.
            rest = device.queue.read_buffer(
                hits,
                16 * (1 + _FIRST_ROWS),
                16 * (min(total, MAX_PICK_ROWS) - _FIRST_ROWS),
            )
            rows = np.concatenate([rows, np.frombuffer(rest, "f4").reshape(-1, 4)])
        return rows.copy(), total
    finally:
        uniforms.destroy()
        hits.destroy()
        target.destroy()


def winner(rows: np.ndarray) -> tuple[int, float] | None:
    """``(instance, share of the mass)`` of the row under the pointer.

    The largest mass among the rows whose mean is near.
    """
    near = np.flatnonzero(rows[:, 3] <= _NEAR_SIGMAS)
    if not len(near):
        return None
    best = near[np.argmax(rows[near, 1])]
    instance = int(rows[best : best + 1, 0].copy().view(np.uint32)[0])
    total = float(rows[:, 1].sum(dtype=np.float64))
    return instance, float(rows[best, 1]) / total if total > 0 else 0.0


def pick_splats(
    draws: Sequence[SplatDraw],
    blender: Blender,
    pixel: tuple[int, int],
    over: int | None,
) -> SplatHit | None:
    """The splat a pointer at *pixel* is on.

    Parameters
    ----------
    draws : Sequence[SplatDraw]
        The last frame's splat nodes.
    blender : Blender
        Holds its depth.
    pixel : tuple[int, int]
        Physical, from the top left.
    over : int or None
        The place in the scene's order of the object pygfx found at the
        pixel: nodes drawn before it are under it.  ``None`` when it found
        none.
    """
    width, height = blender.size
    if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
        return None
    for draw in sorted(draws, key=lambda d: -d.order):
        if over is not None and draw.order < over:
            return None
        node = draw.node
        if not (node.pickable and node.draws_something and node.visible):
            continue
        rows, total = rows_at(draw, blender, pixel)
        found = winner(rows)
        if found is not None:
            return SplatHit(node, *found, total)
    return None


_PIPELINES: dict[int, wgpu.GPURenderPipeline] = {}


def _pipeline(device: wgpu.GPUDevice) -> wgpu.GPURenderPipeline:
    key = id(device)
    if key not in _PIPELINES:
        module = device.create_shader_module(code=SPLAT_PICK_WGSL)
        _PIPELINES[key] = device.create_render_pipeline(
            layout="auto",
            vertex={
                "module": module,
                "entry_point": "vs_main",
                "buffers": [_INSTANCE_LAYOUT],
            },
            primitive={"topology": "triangle-strip", "cull_mode": "none"},
            fragment={
                "module": module,
                "entry_point": "fs_main",
                "targets": [{"format": _TARGET_FORMAT, "write_mask": 0}],
            },
        )
    return _PIPELINES[key]
