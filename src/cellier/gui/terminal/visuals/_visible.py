"""The show/hide toggle of any visual, in a terminal."""

from __future__ import annotations

from typing import Any, ClassVar

from cellier.gui.terminal.visuals._base import (
    TerminalToggle,
)


class TerminalVisibleToggle(TerminalToggle):
    """Show or hide the visual.

    ``visible`` exists on every appearance model, so this control applies to
    every visual type.

    Parameters
    ----------
    visual_id :
        UUID of the visual, or a sequence of UUIDs to drive as one group.
    initial_value :
        Starting value -- typically ``visual_model.appearance.visible``.
        Defaults to ``True``, matching the model default.
    """

    _field: ClassVar[str] = "visible"
    _label: ClassVar[str] = "Visible"
    _default_value: ClassVar[Any] = True
