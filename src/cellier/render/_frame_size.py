"""Draw a canvas with fewer pixels for a while.

A picture has two sizes.  The *drawn* size is that of pygfx's internal
textures and sets the GPU time.  The *sent* size is the canvas's physical size
and sets reading back, encoding and bytes.  `FrameSize` lowers both, and
whoever shows the picture enlarges it: Qt's painter, the browser or the
terminal.

The logical size stays what it was, so planning and pointer positions are not
touched.

Coupling: rendercanvas's private ``_size_info``, which every canvas class
draws from.  ``tests/render/test_frame_size.py`` draws on each canvas class, so
a change there is a test failure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pygfx as gfx


class FrameSize:
    """The full size of a canvas, and a smaller one while it is asked for.

    Parameters
    ----------
    canvas : rendercanvas.BaseRenderCanvas
        The canvas whose physical size is lowered.
    renderer : pygfx.WgpuRenderer
        The renderer that draws on it.  At full size it uses its own pixel
        ratio.
    """

    def __init__(self, canvas: object, renderer: gfx.WgpuRenderer) -> None:
        self._canvas = canvas
        self._renderer = renderer
        # The ratio asked for, and the physical size and ratio put on the
        # canvas for it.  ``None`` at full size.
        self._ratio: float | None = None
        self._lowered: tuple[tuple[int, int], float] | None = None
        # What the toolkit had set: physical size, ratio, logical size.
        self._full: tuple[tuple[int, int], float, tuple[float, float]] | None = None

    @property
    def full(self) -> tuple[int, int]:
        """The canvas's physical size when nothing lowers it."""
        if self._full is not None and self._current() == self._lowered:
            return self._full[0]
        return self._current()[0]

    def apply(self, pixel_ratio: float | None) -> bool:
        """Use at most *pixel_ratio* pixels per logical point; None is full size.

        Never raises the resolution.  Cheap when nothing changes, so it can be
        called before every frame.

        Parameters
        ----------
        pixel_ratio : float or None
            The most pixels per point, or ``None`` for the full size.

        Returns
        -------
        bool
            Whether the drawn or the sent size changed.
        """
        resized = self._lowered is not None and self._current() != self._lowered
        if pixel_ratio == self._ratio and not resized:
            return False

        was_lowered = self._ratio is not None
        if was_lowered:
            self._restore(resized=resized)
        if pixel_ratio is None:
            return was_lowered

        self._ratio = pixel_ratio
        info = self._canvas._size_info
        physical, native = self._current()
        logical = info["logical_size"]
        self._full = (physical, native, logical)

        drawn = self._renderer.pixel_ratio
        if pixel_ratio < native:
            self._set_size(
                (
                    max(1, round(logical[0] * pixel_ratio)),
                    max(1, round(logical[1] * pixel_ratio)),
                ),
                pixel_ratio,
                logical,
            )
        self._lowered = self._current()
        if pixel_ratio < drawn:
            # pygfx refuses less than 0.01.
            self._renderer.pixel_ratio = max(pixel_ratio, 0.01)
        return was_lowered or pixel_ratio < max(native, drawn)

    def _current(self) -> tuple[tuple[int, int], float]:
        info = self._canvas._size_info
        return info["physical_size"], info["native_pixel_ratio"]

    def _restore(self, *, resized: bool) -> None:
        # After a resize the toolkit has put the full size back itself.
        if not resized and self._full is not None:
            self._set_size(*self._full)
        # Not 1: the renderer chooses its own from the canvas's.
        self._renderer.pixel_ratio = None
        self._ratio = self._lowered = self._full = None

    def _set_size(
        self, physical: tuple[int, int], ratio: float, logical: tuple[float, float]
    ) -> None:
        info = self._canvas._size_info
        if (physical, ratio) == self._current():
            return
        changed = info["changed"]
        info.set_physical_size(*physical, ratio)
        # A rounded physical size gives another logical size; the canvas has
        # not been resized, so keep the one it had.
        info["logical_size"] = logical
        # Nor does it have a resize to report, which would draw once more.
        info["changed"] = changed
