"""The opacity slider of any visual, in a terminal."""

from __future__ import annotations

from typing import ClassVar

from cellier.gui._appearance_fields import field_bounds
from cellier.gui.terminal.visuals._base import (
    TerminalBoundedSlider,
)
from cellier.visuals._base_visual import BaseAppearance

_OPACITY_RANGE = field_bounds(BaseAppearance, "opacity") or (0.0, 1.0)


class TerminalOpacitySlider(TerminalBoundedSlider):
    """Master opacity multiplier.

    Applies to every visual type -- ``opacity`` is on
    ``BaseAppearance``.  It is also the **only** appearance field
    carrying ``ge``/``le``, which is why it is the only bounded
    slider: the range is read off the model rather than picked.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one
        group.
    initial_value :
        Starting value -- typically ``visual.appearance.opacity``.
    """

    _field: ClassVar[str] = "opacity"
    _label: ClassVar[str] = "Opacity"
    _default_value: ClassVar[float] = 1.0
    _default_range: ClassVar[tuple[float, float]] = _OPACITY_RANGE
