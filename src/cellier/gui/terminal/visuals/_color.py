"""The uniform color of a mesh, points or lines, in a terminal."""

from __future__ import annotations

from typing import ClassVar

from cellier.gui.terminal.visuals._base import TerminalColorPicker


class TerminalUniformColorPicker(TerminalColorPicker):
    """Uniform RGBA colour.

    One class for mesh, points and lines: they spell the field
    ``color`` alike, so the control is shared rather than
    triplicated.  Only used when the visual's ``color_mode`` is
    ``"uniform"``; per-vertex colours come from the data store.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.color``.
    """

    _field: ClassVar[str] = "color"
    _label: ClassVar[str] = "Color"
    _default_value: ClassVar[tuple[float, float, float, float]] = (1.0, 1.0, 1.0, 1.0)
