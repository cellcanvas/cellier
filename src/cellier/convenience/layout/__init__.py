"""Declarative layout specification for cellier viewers.

The model layer of the layout system: host-agnostic dataclasses that describe
viewer layout without any rendering logic.  Pass a `Layout` instance to
`run_qt`, `show_qt` or `show_notebook` to show it.

Quick start:

    from cellier.convenience import show_notebook
    from cellier.convenience.layout import AppearanceControls, Layout

    layout = Layout(
        center=canvas_view,
        left_dock=AppearanceControls(),
    )
    show_notebook(viewer, layout)
"""

from cellier.convenience.layout._spec import (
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
    "AppearanceControls",
    "Grid",
    "HStack",
    "Layout",
    "OrthoClippingControls",
    "OverlayControls",
    "RenderControls",
    "VStack",
]
