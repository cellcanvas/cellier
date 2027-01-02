"""Qt panel for drawing with fewer canvas pixels while moving."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from cellier.gui._render_controls import RENDER_SECTION_TITLES
from cellier.gui.qt.render._base import QtRenderConfigPanel

if TYPE_CHECKING:
    from cellier.render._config import ReduceCanvasResolutionConfig


class QtReduceResolutionControls(QtRenderConfigPanel):
    """Which motions draw the canvas with fewer pixels, and with how many.

    The pixels of the canvas, not the resolution of the data.

    Parameters
    ----------
    config :
        The live ``ReduceCanvasResolutionConfig`` -- typically
        ``controller.render_config.reduce_canvas_resolution_while_moving``.
    parent :
        Optional Qt parent widget.
    """

    section: ClassVar[str] = "reduce_canvas_resolution_while_moving"
    title: ClassVar[str] = RENDER_SECTION_TITLES[section]

    def __init__(self, config: ReduceCanvasResolutionConfig, *, parent=None) -> None:
        super().__init__(parent)
        self._build_from_spec(config)
