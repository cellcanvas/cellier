"""Temporal accumulation effect pass for noise reduction in volume rendering.

Blends successive jittered frames via exponential moving average (EMA).
When the camera is still, noise decreases by ~sqrt(N) after N frames.
When the content or the camera changes, the history is stale: call
``reset()`` to discard it and restart.  ``CanvasView`` owns both triggers
(see ``CanvasView.invalidate_accumulation``).
"""

from __future__ import annotations

import math
from typing import ClassVar

import wgpu
from pygfx.renderers.wgpu.engine.effectpasses import EffectPass, FullQuadPass
from pygfx.renderers.wgpu.engine.shared import get_shared

#: How much of the accumulator's error may remain in a settled picture: 0.01
#: means "within 1%".  Where ``frames="converged"`` stops, and where an
#: on-demand canvas stops asking for frames.
DEFAULT_RESIDUAL: float = 0.01


def frames_to_settle(blend_weight: float, residual: float = DEFAULT_RESIDUAL) -> int:
    """Frames the temporal accumulator needs to come within *residual* of settled.

    The count comes from the accumulator's own dynamics instead of from
    watching the pixels, because **measurement showed that watching the
    pixels does not work**.  Three variants were built and discarded on an
    isosurface scene with ambient occlusion enabled:

    * *stop when consecutive frames match.*  With AO on, the kernel rotation
      varies every frame, so the EMA reaches a steady state rather than a fixed
      point: the frame-to-frame maximum difference plateaus at 3-17 code values
      **forever** and the test can never pass.
    * *stop when a high percentile of the difference is small.*  It passes
      immediately -- the dither touches under 0.1% of channel values (measured
      p99.9 = 1, mean = 0.003) -- so it hides exactly the noise the
      accumulation is there to average away.
    * *compare against the frame from half way back* instead of the previous
      one.  Same outcome, because the problem is the statistic and not the
      baseline: at blend weights 0.5, 0.2, 0.1 and 0.02 every variant stopped
      after 2-4 draws, including the 0.02 case that needs hundreds.

    The accumulator, though, converges geometrically: each frame leaves
    ``(1 - blend_weight)`` of the error, so reaching *residual* takes
    ``log(residual) / log(1 - blend_weight)`` frames.  That is exact, needs no
    tolerance, and -- being a count rather than a measurement -- is identical
    on every machine.

    Parameters
    ----------
    blend_weight : float
        The accumulator's steady-state weight, in ``(0, 1]``.
    residual : float
        Fraction of the initial error still allowed when stopping.

    Returns
    -------
    int
        Frames to draw, at least 1.
    """
    if blend_weight >= 1.0:
        # Every frame replaces the history outright; there is nothing to settle.
        return 1
    return max(1, math.ceil(math.log(residual) / math.log1p(-blend_weight)))


class _BlendPass(FullQuadPass):
    """Inner full-quad pass that blends the current frame with history."""

    uniform_type: ClassVar[dict] = {"weight": "f4"}

    wgsl = """
        @fragment
        fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
            let current = textureSample(colorTex, texSampler, varyings.texCoord);
            let history = textureSample(historyTex, texSampler, varyings.texCoord);
            return mix(history, current, u_effect.weight);
        }
    """


class TemporalAccumulationPass(EffectPass):
    """Post-processing pass that accumulates jittered frames over time.

    Insert as the first entry in ``renderer.effect_passes`` so it
    operates on the raw raymarched output before anti-aliasing.

    The history is kept in ``rgba16float`` rather than in the format of
    the incoming color texture.  pygfx renders effect passes into
    ``rgba8unorm_srgb`` (see its ``blender.py``, which carries a
    ``TODO: use half-floats`` of its own), and an EMA in 8 bits does not
    converge: one blend step moves a stored value by roughly
    ``alpha * (current - history)`` code values, so any difference under
    ``0.5 / alpha`` code values rounds away to nothing and the history
    freezes there permanently.  At the default ``alpha`` of 0.1 that
    floor is 4/255 -- a plainly visible ghost that no number of further
    frames can clear.  A float history removes the floor, so a stale
    image decays continuously to zero at every ``alpha``.  It also puts
    the average in linear space, which is where it belongs.

    Parameters
    ----------
    alpha : float
        Minimum blend weight for the current frame.  During warm-up the
        weight is ``1 / (frame_count + 1)``; once that falls below
        ``alpha`` the weight clamps to ``alpha``.  Lower values give
        smoother steady-state but slower convergence.  Default 0.1
        (steady state reached in ~10 still frames).
    """

    # Fallback shader (used by the EffectPass base machinery if it ever
    # needs to compile a pipeline for *this* object — in practice the
    # blend is done by _BlendPass and we only copy to the target).
    wgsl = """
        @fragment
        fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
            return textureSample(colorTex, texSampler, varyings.texCoord);
        }
    """

    def __init__(self, *, alpha: float = 0.1) -> None:
        super().__init__()
        self._alpha = float(alpha)
        self._frame_count: int = 0
        self._history_index: int = 0
        self._history_textures: list[wgpu.GPUTexture] = []
        self._history_views: list[wgpu.GPUTextureView] = []
        self._current_size: tuple[int, int] | None = None
        self._blend_pass = _BlendPass()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Discard accumulated history.

        The next frame's blend weight becomes 1.0, so history is
        immediately overwritten.  No GPU memory is freed or cleared.

        Call this whenever the rendered image should no longer be an
        average with what came before: a camera move, any content
        change, and re-enabling the pass after a spell switched off
        (while disabled the pass is skipped entirely, so both the
        textures and `frame_count` freeze -- without a reset the
        first frame back blends ``alpha`` of a picture of arbitrary
        age, with no warm-up).
        """
        self._frame_count = 0

    @property
    def frame_count(self) -> int:
        """Frames accumulated since the last reset.

        The blend weight is ``1 / (frame_count + 1)`` until that falls below
        ``alpha``, so this is how far through the warm-up the image is: a
        GUI can turn it into the difference between "settling" and
        "settled", which is otherwise the one thing about this pass a user
        cannot see.
        """
        return self._frame_count

    @property
    def settled(self) -> bool:
        """Whether more frames of the same content would not improve the image.

        Always ``True`` while the pass is disabled: the one frame shown is
        all there is.  See `frames_to_settle`.
        """
        return not self.enabled or self._frame_count >= frames_to_settle(self._alpha)

    @property
    def blend_weight(self) -> float:
        """Minimum blend weight for the current frame (EMA floor).

        Lower values give smoother steady-state at the cost of slower
        convergence after a reset.
        """
        return self._alpha

    @blend_weight.setter
    def blend_weight(self, value: float) -> None:
        self._alpha = float(value)

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def render(
        self,
        command_encoder: wgpu.GPUCommandEncoder,
        color_tex: wgpu.GPUTextureView,
        depth_tex: wgpu.GPUTextureView | None,
        target_tex: wgpu.GPUTextureView,
    ) -> None:
        # --- Lazy (re)allocation on size change ---
        w, h = color_tex.texture.size[:2]
        if (w, h) != self._current_size:
            self._reallocate_history(w, h)
            self._current_size = (w, h)
            self.reset()

        # --- Compute EMA weight ---
        # Warm-up: running average until weight would drop below alpha,
        # then clamp to alpha for a stable steady-state convergence rate.
        weight = max(1.0 / (self._frame_count + 1), self._alpha)

        # --- Blend current frame with history ---
        read_view = self._history_views[1 - self._history_index]
        write_view = self._history_views[self._history_index]

        self._blend_pass._uniform_data["weight"] = weight
        self._blend_pass.render(
            command_encoder,
            colorTex=color_tex,
            historyTex=read_view,
            targetTex=write_view,
        )

        # --- Copy blended result to downstream target via render pass ---
        # We use the base EffectPass (CopyPass-style) to avoid requiring
        # COPY_DST on the blender's target texture.
        super().render(command_encoder, write_view, depth_tex, target_tex)

        # --- Advance state ---
        self._history_index = 1 - self._history_index
        self._frame_count += 1

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _reallocate_history(self, width: int, height: int) -> None:
        """Create (or recreate) the two ping-pong history textures.

        Always ``rgba16float``, never the incoming color texture's own
        format -- see the class docstring for why 8 bits cannot hold an
        EMA.  The format is filterable, and the blend pass keys its
        pipeline on the target format, so the only cost is 8 bytes per
        pixel per texture instead of 4.
        """
        device = get_shared().device
        usage = wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.RENDER_ATTACHMENT

        self._history_textures = []
        self._history_views = []
        for _ in range(2):
            tex = device.create_texture(
                size=(width, height, 1),
                format=wgpu.TextureFormat.rgba16float,
                usage=usage,
                dimension="2d",
            )
            self._history_textures.append(tex)
            self._history_views.append(tex.create_view())
