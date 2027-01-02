"""The controls of a lines visual, in a terminal."""

from __future__ import annotations

from typing import ClassVar

from cellier.gui.terminal.visuals._base import (
    TerminalChoice,
    TerminalFloatSpin,
)


class TerminalThicknessSpin(TerminalFloatSpin):
    """Line thickness, in ``thickness_space`` units.

    Screen pixels by default; see ``*SizeSpin`` for the ``world``
    case.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.thickness``.
    """

    _field: ClassVar[str] = "thickness"
    _label: ClassVar[str] = "Thickness"
    _default_value: ClassVar[float] = 2.0
    _default_range: ClassVar[tuple[float, float]] = (0.1, 50.0)
    _default_step: ClassVar[float] = 0.5


class TerminalThicknessSpaceCombo(TerminalChoice):
    """Coordinate space line thickness is interpreted in.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.thickness_space``.
    """

    _field: ClassVar[str] = "thickness_space"
    _label: ClassVar[str] = "Thickness space"
    _default_value: ClassVar[str] = "screen"
    _default_choices: ClassVar[tuple[str, ...]] = ("screen", "world")
