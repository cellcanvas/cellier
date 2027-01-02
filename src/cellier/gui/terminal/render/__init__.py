"""The render-settings controls, in a terminal."""

from cellier.gui.terminal.render._outline import TerminalOutlineControls
from cellier.gui.terminal.render._panels import (
    TerminalAmbientOcclusionControls,
    TerminalReduceResolutionControls,
    TerminalRenderConfigPanel,
    TerminalTemporalControls,
)
from cellier.gui.terminal.render._per_visual import (
    TerminalLabelsOutlineControls,
    TerminalVisualOcclusionControls,
    TerminalVisualOutlineControls,
    TerminalVisualPickingControls,
)

__all__ = [
    "TerminalAmbientOcclusionControls",
    "TerminalLabelsOutlineControls",
    "TerminalOutlineControls",
    "TerminalReduceResolutionControls",
    "TerminalRenderConfigPanel",
    "TerminalTemporalControls",
    "TerminalVisualOcclusionControls",
    "TerminalVisualOutlineControls",
    "TerminalVisualPickingControls",
]
