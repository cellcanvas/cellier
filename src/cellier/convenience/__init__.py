"""Utilities to make it easier to construct Cellier viewers."""

from cellier.convenience._geometry import (
    axis_values_from_ortho,
    axis_values_from_viewer,
)
from cellier.convenience._launch import (
    TerminalViewerHandle,
    ViewerHandle,
    run_qt,
    run_terminal,
    show_notebook,
    show_qt,
    show_terminal,
)
from cellier.convenience._ortho_viewer import OrthoViewer
from cellier.convenience._run import guess_gui, run
from cellier.convenience._sidecar import SidecarOptions
from cellier.convenience._startup import StartupState
from cellier.convenience._viewer import Viewer
from cellier.convenience._window_capture import screenshot_window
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
from cellier.convenience.layout import (
    AppearanceControls,
    Grid,
    HStack,
    Layout,
    OrthoClippingControls,
    OverlayControls,
    RenderControls,
    VStack,
)

__all__ = [
    "AmbientOcclusionControl",
    "AppearanceControls",
    "BoundingBoxControl",
    "ClippingPlanesControl",
    "Control",
    "DatasetInfoControl",
    "FieldControls",
    "GaussianSplatControl",
    "Grid",
    "HStack",
    "ImageControl",
    "Layout",
    "LevelOfDetailControl",
    "LoadingConfigControl",
    "LoadingIndicator",
    "MeshLodControl",
    "MeshSectionControl",
    "OrthoClippingControls",
    "OrthoViewer",
    "OutlineControl",
    "OverlayControls",
    "PickingControl",
    "RenderControls",
    "RenderPlanesControl",
    "SidecarOptions",
    "StartupState",
    "TerminalViewerHandle",
    "TrailControl",
    "VStack",
    "Viewer",
    "ViewerHandle",
    "axis_values_from_ortho",
    "axis_values_from_viewer",
    "guess_gui",
    "run",
    "run_qt",
    "run_terminal",
    "screenshot_window",
    "show_notebook",
    "show_qt",
    "show_terminal",
]
