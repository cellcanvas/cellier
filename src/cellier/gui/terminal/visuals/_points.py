"""The controls of a points visual, in a terminal."""

from __future__ import annotations

from typing import ClassVar

from cellier.gui.terminal.visuals._base import (
    TerminalChoice,
    TerminalFloatSpin,
)


class TerminalSizeSpin(TerminalFloatSpin):
    """Uniform point size, in ``size_space`` units.

    The default range is in screen pixels.  With ``size_space="world"``
    the useful range depends on the data extent, and ``value_range=`` is
    the escape hatch.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.size``.
    """

    _field: ClassVar[str] = "size"
    _label: ClassVar[str] = "Size"
    _default_value: ClassVar[float] = 5.0
    _default_range: ClassVar[tuple[float, float]] = (0.1, 100.0)
    _default_step: ClassVar[float] = 0.5


class TerminalSizeSpaceCombo(TerminalChoice):
    """Coordinate space point size is interpreted in.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.size_space``.
    """

    _field: ClassVar[str] = "size_space"
    _label: ClassVar[str] = "Size space"
    _default_value: ClassVar[str] = "screen"
    _default_choices: ClassVar[tuple[str, ...]] = ("screen", "world")
