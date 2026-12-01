"""Convenience canvas/grid builders for the cellier Viewer (Qt + anywidget)."""

from cellier.convenience.gui._canvas import (
    AnywidgetCanvasView,
    build_canvas_widget,
)
from cellier.convenience.gui._controls_config import (
    AmbientOcclusionControl,
    BoundingBoxControl,
    ClippingPlanesControl,
    Control,
    DatasetInfoControl,
    FieldControls,
    GaussianSplatControl,
    ImageControl,
    LevelOfDetailControl,
    LoadingConfigControl,
    LoadingIndicator,
    MeshLodControl,
    MeshSectionControl,
    OutlineControl,
    PickingControl,
    RenderPlanesControl,
    TrailControl,
)
from cellier.convenience.gui._ortho import (
    OrthoCanvasGrid,
    build_ortho_grid_widget,
)

__all__ = [
    "AmbientOcclusionControl",
    "AnywidgetCanvasView",
    "BoundingBoxControl",
    "ClippingPlanesControl",
    "Control",
    "DatasetInfoControl",
    "FieldControls",
    "GaussianSplatControl",
    "ImageControl",
    "LevelOfDetailControl",
    "LoadingConfigControl",
    "LoadingIndicator",
    "MeshLodControl",
    "MeshSectionControl",
    "OrthoCanvasGrid",
    "OutlineControl",
    "PickingControl",
    "RenderPlanesControl",
    "TrailControl",
    "build_canvas_widget",
    "build_ortho_grid_widget",
]
