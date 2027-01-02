"""The controls of visuals, in a terminal."""

from cellier.gui.terminal.visuals._aabb import TerminalAABBWidget
from cellier.gui.terminal.visuals._base import (
    TerminalAppearanceField,
    TerminalBoundedSlider,
    TerminalChoice,
    TerminalColorPicker,
    TerminalFloatSpin,
    TerminalIntSpin,
    TerminalToggle,
)
from cellier.gui.terminal.visuals._clipping import TerminalClippingPlanesControls
from cellier.gui.terminal.visuals._color import TerminalUniformColorPicker
from cellier.gui.terminal.visuals._gaussian_splat import TerminalGaussianSplatControls
from cellier.gui.terminal.visuals._graph import (
    TerminalEdgeColorPicker,
    TerminalEdgeThicknessSpaceCombo,
    TerminalEdgeThicknessSpin,
    TerminalEdgeVisibleToggle,
    TerminalNodeColorPicker,
    TerminalNodeSizeSpaceCombo,
    TerminalNodeSizeSpin,
    TerminalNodeVisibleToggle,
)
from cellier.gui.terminal.visuals._image_controls import (
    TerminalImageControls,
)
from cellier.gui.terminal.visuals._labels import (
    TerminalBackgroundLabelSpin,
    TerminalLabelsRenderModeCombo,
    TerminalSaltSpin,
    TerminalSmoothGeometryLevelSlider,
)
from cellier.gui.terminal.visuals._level_of_detail import (
    TerminalLevelOfDetailControls,
)
from cellier.gui.terminal.visuals._lines import (
    TerminalThicknessSpaceCombo,
    TerminalThicknessSpin,
)
from cellier.gui.terminal.visuals._loading import (
    TerminalLoadingIndicator,
)
from cellier.gui.terminal.visuals._loading_config import TerminalLoadingConfigControls
from cellier.gui.terminal.visuals._lod_config import TerminalLodConfigControls
from cellier.gui.terminal.visuals._mesh import (
    TerminalFlatShadingToggle,
    TerminalShininessSpin,
    TerminalSideCombo,
    TerminalWireframeThicknessSpin,
    TerminalWireframeToggle,
)
from cellier.gui.terminal.visuals._mesh_section import TerminalMeshSectionControls
from cellier.gui.terminal.visuals._opacity import (
    TerminalOpacitySlider,
)
from cellier.gui.terminal.visuals._points import (
    TerminalSizeSpaceCombo,
    TerminalSizeSpin,
)
from cellier.gui.terminal.visuals._render_planes import TerminalRenderPlanesControls
from cellier.gui.terminal.visuals._trail import TerminalTrailControls
from cellier.gui.terminal.visuals._visible import (
    TerminalVisibleToggle,
)

__all__ = [
    "TerminalAABBWidget",
    "TerminalAppearanceField",
    "TerminalBackgroundLabelSpin",
    "TerminalBoundedSlider",
    "TerminalChoice",
    "TerminalClippingPlanesControls",
    "TerminalColorPicker",
    "TerminalEdgeColorPicker",
    "TerminalEdgeThicknessSpaceCombo",
    "TerminalEdgeThicknessSpin",
    "TerminalEdgeVisibleToggle",
    "TerminalFlatShadingToggle",
    "TerminalFloatSpin",
    "TerminalGaussianSplatControls",
    "TerminalImageControls",
    "TerminalIntSpin",
    "TerminalLabelsRenderModeCombo",
    "TerminalLevelOfDetailControls",
    "TerminalLoadingConfigControls",
    "TerminalLoadingIndicator",
    "TerminalLodConfigControls",
    "TerminalMeshSectionControls",
    "TerminalNodeColorPicker",
    "TerminalNodeSizeSpaceCombo",
    "TerminalNodeSizeSpin",
    "TerminalNodeVisibleToggle",
    "TerminalOpacitySlider",
    "TerminalRenderPlanesControls",
    "TerminalSaltSpin",
    "TerminalShininessSpin",
    "TerminalSideCombo",
    "TerminalSizeSpaceCombo",
    "TerminalSizeSpin",
    "TerminalSmoothGeometryLevelSlider",
    "TerminalThicknessSpaceCombo",
    "TerminalThicknessSpin",
    "TerminalToggle",
    "TerminalTrailControls",
    "TerminalUniformColorPicker",
    "TerminalVisibleToggle",
    "TerminalWireframeThicknessSpin",
    "TerminalWireframeToggle",
]
