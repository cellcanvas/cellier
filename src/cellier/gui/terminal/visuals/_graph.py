"""The controls of a graph visual, in a terminal."""

from __future__ import annotations

from typing import ClassVar

from cellier.gui.terminal.visuals._base import (
    TerminalChoice,
    TerminalColorPicker,
    TerminalFloatSpin,
    TerminalToggle,
)


class TerminalNodeVisibleToggle(TerminalToggle):
    """Show the node sub-visual.  Nests under ``visible``.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.node_visible``.
    """

    _field: ClassVar[str] = "node_visible"
    _label: ClassVar[str] = "Nodes visible"
    _default_value: ClassVar[bool] = True


class TerminalNodeColorPicker(TerminalColorPicker):
    """Uniform RGBA node colour.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.node_color``.
    """

    _field: ClassVar[str] = "node_color"
    _label: ClassVar[str] = "Node color"
    _default_value: ClassVar[tuple[float, float, float, float]] = (1.0, 1.0, 1.0, 1.0)


class TerminalNodeSizeSpin(TerminalFloatSpin):
    """Uniform node size, in ``node_size_space`` units.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.node_size``.
    """

    _field: ClassVar[str] = "node_size"
    _label: ClassVar[str] = "Node size"
    _default_value: ClassVar[float] = 5.0
    _default_range: ClassVar[tuple[float, float]] = (0.1, 100.0)
    _default_step: ClassVar[float] = 0.5


class TerminalNodeSizeSpaceCombo(TerminalChoice):
    """Coordinate space node size is interpreted in.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.node_size_space``.
    """

    _field: ClassVar[str] = "node_size_space"
    _label: ClassVar[str] = "Node size space"
    _default_value: ClassVar[str] = "screen"
    _default_choices: ClassVar[tuple[str, ...]] = ("screen", "world")


class TerminalEdgeVisibleToggle(TerminalToggle):
    """Show the edge sub-visual.  Nests under ``visible``.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.edge_visible``.
    """

    _field: ClassVar[str] = "edge_visible"
    _label: ClassVar[str] = "Edges visible"
    _default_value: ClassVar[bool] = True


class TerminalEdgeColorPicker(TerminalColorPicker):
    """Uniform RGBA edge colour.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.edge_color``.
    """

    _field: ClassVar[str] = "edge_color"
    _label: ClassVar[str] = "Edge color"
    _default_value: ClassVar[tuple[float, float, float, float]] = (0.7, 0.7, 0.7, 1.0)


class TerminalEdgeThicknessSpin(TerminalFloatSpin):
    """Edge thickness, in ``edge_thickness_space`` units.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.edge_thickness``.
    """

    _field: ClassVar[str] = "edge_thickness"
    _label: ClassVar[str] = "Edge thickness"
    _default_value: ClassVar[float] = 2.0
    _default_range: ClassVar[tuple[float, float]] = (0.1, 50.0)
    _default_step: ClassVar[float] = 0.5


class TerminalEdgeThicknessSpaceCombo(TerminalChoice):
    """Coordinate space edge thickness is interpreted in.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.edge_thickness_space``.
    """

    _field: ClassVar[str] = "edge_thickness_space"
    _label: ClassVar[str] = "Edge thickness space"
    _default_value: ClassVar[str] = "screen"
    _default_choices: ClassVar[tuple[str, ...]] = ("screen", "world")
