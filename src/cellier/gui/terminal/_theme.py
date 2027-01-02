"""Textual's colors, from the terminal's own."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.theme import Theme

if TYPE_CHECKING:
    from collections.abc import Mapping

THEME_NAME = "cellier-terminal"


def terminal_theme(colors: Mapping[str, str]) -> Theme:
    """A theme with the terminal's background, text and accent color.

    Parameters
    ----------
    colors : Mapping[str, str]
        ``Answers.colors``; missing ones get a default.
    """
    background = colors.get("background", "#101018")
    red, green, blue = (int(background[i : i + 2], 16) for i in (1, 3, 5))
    dark = red + green + blue < 384
    return Theme(
        name=THEME_NAME,
        background=background,
        surface=background,
        panel=background,
        foreground=colors.get("foreground", "#e0e0e0" if dark else "#202020"),
        primary=colors.get("6", "#4fb3d9"),
        warning=colors.get("3", "#d9a84f"),
        error=colors.get("1", "#d9534f"),
        dark=dark,
    )
