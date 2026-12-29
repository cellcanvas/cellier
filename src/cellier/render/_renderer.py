"""The pygfx renderer of a canvas, with cellier's own steps in the draw order.

pygfx sorts a scene by render queue, group order, ``render_order`` and
distance, and records one render pass per run of objects with the same alpha
method.  Splats (`cellier.render._splats`) need passes of their own between
those, at their place in that order: `CellierRenderer` cuts the sorted list at
each splat node and records pygfx's passes and the splat steps in turn.

Coupling: ``_render_recording`` and the flat scene's private lists.
``tests/render/test_splats.py`` draws real frames and checks the order, so a
pygfx change is a CI failure.

Verified against pygfx 0.18.0.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import pygfx as gfx

from cellier.render._float_blend import request_feature
from cellier.render._splat_pick import SplatDraw, SplatHit, pick_splats
from cellier.render._splats import (
    SplatNode,
    SplatStep,
    canvas_refusal,
    pixel_area,
    target_depth,
)

if TYPE_CHECKING:
    import numpy as np

__all__ = ["CellierRenderer"]


class CellierRenderer(gfx.WgpuRenderer):
    """A ``WgpuRenderer`` that draws `SplatNode` objects in scene order.

    A scene without splat nodes is drawn as by the base class.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        request_feature()  # before the device, which the next line may make
        super().__init__(*args, **kwargs)
        #: Whether the canvas's camera is in motion, for draws that are
        #: cheaper while it is.  Set by the canvas before each frame.
        self.camera_moving: bool = False
        self._camera: gfx.Camera | None = None
        self._scene: gfx.WorldObject | None = None
        self._splat_step: SplatStep | None = None
        # The last frame with splats: its scene, the place of each object in
        # the order, and the splat nodes.
        self._splat_scene: gfx.WorldObject | None = None
        self._splat_order: dict[int, int] = {}
        self._splat_draws: list[SplatDraw] = []
        # Nodes this canvas is too large to draw.
        self._refused: set[int] = set()

    def render(self, scene: gfx.WorldObject, camera: gfx.Camera, **kwargs: Any) -> None:
        """Draw *scene* from *camera*; see ``WgpuRenderer.render``."""
        self._camera, self._scene = camera, scene
        try:
            super().render(scene, camera, **kwargs)
        finally:
            self._camera = self._scene = None

    def pick_splats(
        self, pixel: tuple[int, int], hit_object: gfx.WorldObject | None
    ) -> SplatHit | None:
        """The splat under a pixel of the last frame, if it is on top.

        Of a splat and what pygfx found there, the one drawn later wins.

        Parameters
        ----------
        pixel : tuple[int, int]
            Physical, from the top left.
        hit_object : pygfx.WorldObject or None
            What pygfx found at the pixel.
        """
        if not self._splat_draws:
            return None
        over = None
        if hit_object is not None:
            # An object of another scene (a gizmo) was drawn after this one.
            over = self._splat_order.get(id(hit_object), len(self._splat_order))
        return pick_splats(self._splat_draws, self._blender, pixel, over)

    def splat_densities(self, node: SplatNode) -> np.ndarray | None:
        """What *node* added up to in the last frame, per square world unit.

        Parameters
        ----------
        node : SplatNode
            A node of this canvas's scene.

        Returns
        -------
        np.ndarray or None
            ``(height, width, n_slots)``: the visible channels, then the
            highlight if there is one.  ``None`` when the last frame did not
            draw it.
        """
        for draw in self._splat_draws:
            if draw.node is node and node.draws_something and node.visible:
                return self._splat_step.densities(
                    node,
                    draw.clip_from_data,
                    self._blender,
                    reference=draw.reference,
                    pixel_area=draw.pixel_area,
                )
        return None

    def close(self) -> None:
        """Free the GPU memory of the splat steps."""
        if self._splat_step is not None:
            self._splat_step.close()
            self._splat_step = None
        self._forget_splats()

    def _forget_splats(self) -> None:
        self._splat_scene = None
        self._splat_order = {}
        self._splat_draws = []

    def _render_recording(
        self, renderstate: Any, flat: Any, physical_viewport: tuple
    ) -> list:
        wrappers = flat._wobject_wrappers
        cuts = [
            i
            for i, wrapper in enumerate(wrappers)
            if isinstance(wrapper.wobject, SplatNode)
            and wrapper.wobject.draws_something
        ]
        cuts = [i for i in cuts if self._fits(wrappers[i].wobject)]
        if not cuts:
            if self._scene is self._splat_scene:
                self._forget_splats()
            return super()._render_recording(renderstate, flat, physical_viewport)
        if tuple(physical_viewport[:4]) != (0, 0, *self._blender.size):
            raise NotImplementedError("splats are drawn over the whole canvas only")

        self._splat_scene = self._scene
        self._splat_order = {id(w.wobject): i for i, w in enumerate(wrappers)}
        reference = target_depth(self._camera)
        area = pixel_area(self._camera, self._blender.size, 1, reference)
        self._splat_draws = [
            SplatDraw(
                node=wrappers[i].wobject,
                order=i,
                clip_from_data=wrappers[i].wobject.clip_from_data(self._camera),
                reference=reference,
                pixel_area=area,
                camera_moving=self.camera_moving,
            )
            for i in cuts
        ]
        if self._splat_step is None:
            self._splat_step = SplatStep()
        self._splat_step.ensure_targets(
            self._blender.size,
            max(wrappers[i].wobject.n_sums for i in cuts),
            max(wrappers[i].wobject.n_color_layers for i in cuts),
        )

        command_buffers = []
        start = 0
        for cut in [*cuts, len(wrappers)]:
            flat._wobject_wrappers = wrappers[start:cut]
            if cut < len(wrappers):
                command_buffers += self._clear_if_empty(flat)
            command_buffers += super()._render_recording(
                renderstate, flat, physical_viewport
            )
            # Compute passes and shadow maps belong to the frame, not to a
            # part of it.
            flat._compute_pipeline_containers = []
            flat.shadow_objects = []
            if cut < len(wrappers):
                command_buffers.append(
                    self._splat_step.encode(
                        wrappers[cut].wobject,
                        self._camera,
                        self._blender,
                        camera_moving=self.camera_moving,
                    )
                )
            start = cut + 1
        flat._wobject_wrappers = wrappers
        return command_buffers

    def _fits(self, node: SplatNode) -> bool:
        """Whether this canvas can draw *node*; says so once when it cannot."""
        refusal = canvas_refusal(
            self._blender.size, node.n_slots, node.color_mode, node.transparency_mode
        )
        if refusal is None:
            self._refused.discard(id(node))
            return True
        if id(node) not in self._refused:
            self._refused.add(id(node))
            warnings.warn(
                f"{refusal}  Nothing of it is drawn until the canvas is smaller or "
                f"fewer channels are visible.",
                RuntimeWarning,
                stacklevel=2,
            )
        return False

    def _clear_if_empty(self, flat: Any) -> list:
        """Clear the targets when nothing is drawn before the first splats.

        pygfx clears a target with the first pass that attaches it.  With no
        pass to make, it drops the clear, and the splats would be drawn over
        the last frame.  The empty pass made here does the clear instead; on
        targets already cleared this frame it loads and stores, which leaves
        them as they are.
        """
        if any(True for _ in flat.iter_render_pipelines_per_pass_type()):
            return []
        blender = self._blender
        encoder = self._device.create_command_encoder()
        encoder.begin_render_pass(
            color_attachments=blender.get_color_attachments("normal"),
            depth_stencil_attachment=blender.get_depth_stencil_attachment(),
        ).end()
        return [encoder.finish()]
