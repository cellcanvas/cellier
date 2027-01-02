"""The terminal as a case of the tests that compare the toolkits."""

import sys

import pytest

#: For ``pytest.mark.parametrize`` and ``params``.
TERMINAL = pytest.param(
    "terminal",
    marks=pytest.mark.skipif(
        sys.platform == "win32", reason="the terminal front end needs POSIX"
    ),
)


def held_by(widget) -> list:
    """Every Textual widget inside *widget*, which is in no app yet."""
    found = []
    for child in (*widget._pending_children, *getattr(widget, "waiting", ())):
        found += [child, *held_by(child)]
    return found


def shown_by(widget) -> list:
    """Like `held_by`, without what is hidden."""
    found = []
    for child in (*widget._pending_children, *getattr(widget, "waiting", ())):
        if child.display:
            found += [child, *shown_by(child)]
    return found


def edit_row(row, value) -> None:
    """Change a row as a user would: a switch, a choice or a number."""
    from cellier.gui.terminal._choices import ChoiceRow, ToggleRow
    from cellier.gui.terminal._row import NumberRow

    if isinstance(row, ToggleRow):
        if row.value != value:
            row.action_flip()
    elif isinstance(row, ChoiceRow):
        row.choose(row.choices.index(value))
    elif isinstance(row, NumberRow):
        row._set(value, False)
    else:
        row._set(value)


def press(row, name: str) -> None:
    """Press one of a line of buttons."""
    assert name not in row.blocked
    row.active = list(row.buttons).index(name)
    row.action_press()


def act_on_plane(widget, action: str, index=None, value=None) -> None:
    """Do one thing with the rows of a plane, as a user would."""
    if action == "add":
        widget.add_row.action_press()
        return
    rows = widget._row(index)
    if action in ("remove", "flip"):
        press(rows.buttons, action.capitalize())
    elif action == "gizmo":
        assert rows.buttons.pressed["Gizmo"] != value
        press(rows.buttons, "Gizmo")
    elif action == "facing":
        axis, sign = value
        rows.facing.choose(2 * axis + (sign < 0))
    elif action == "component":
        rows.normal.active, number = value
        rows.normal._set(number)
    elif action == "side":
        axis, side, number = value
        rows.sides[axis, side]._set(number, False)
    elif action == "bounded":
        axis, side, bounded = value
        assert (rows.sides[axis, side].value is not None) != bounded
        rows.sides[axis, side].action_switch()
    elif action == "outline_color":
        rows.outline_color.choose(value)
    else:
        named = {"enabled": rows.enabled, "depth": rows.position}
        edit_row(named.get(action, rows.outline), value)


def gizmo_states(widget) -> list[tuple[bool, str]]:
    """``(on, why blocked)`` of each plane's gizmo button."""
    buttons = [plane.buttons for plane in widget._list.planes]
    return [(b.pressed["Gizmo"], b.blocked.get("Gizmo", "")) for b in buttons]
