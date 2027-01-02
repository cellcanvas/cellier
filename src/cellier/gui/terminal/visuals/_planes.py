"""The rows of planes, for the clipping planes and the render planes.

Each plane is a section whose title says the most important: whether the
plane is on, which way it faces and where it is.  The editors of the two
controls (``ClippingPlanesEditor``, ``RenderPlanesEditor``) take the same
edits, so the rows are the same; a render plane has extents as well.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from rich.segment import Segment

from cellier.gui._clipping_planes import (
    GIZMO_TOOLTIP,
    OUTLINE_COLOR_TOOLTIP,
    OUTLINE_TOOLTIP,
    OUTSIDE_TOOLTIP,
    position_tooltip,
)
from cellier.gui._gaussian_splat_controls import decimals_for
from cellier.gui._render_planes import RENDER_PLANE_GIZMO_TOOLTIP
from cellier.gui.terminal._choices import ChoiceRow, ToggleRow
from cellier.gui.terminal._collapsible_section import TerminalCollapsibleSection
from cellier.gui.terminal._color import ColorRow
from cellier.gui.terminal._row import (
    ButtonRow,
    ErrorLine,
    GrowingColumn,
    NoteLine,
    NumberRow,
    format_number,
    label_width,
    titled,
)
from cellier.gui.terminal._several import ButtonsRow, NumbersRow
from cellier.gui.terminal._slider import SliderRow

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from textual import events
    from textual.widget import Widget

    from cellier.gui._clipping_planes import ClippingPlanesEditor
    from cellier.gui._render_planes import RenderPlanesEditor
    from cellier.gui.terminal._row import RowStyles

#: What a plane that faces along no axis is called.
TILTED = "tilted"
#: What an extent without a number ends at.
_UNBOUNDED = "data"
#: Columns before the cross of an extent.
_CROSS_COLUMN = 14
_SIDES = ("min", "max")


class ExtentRow(NumberRow):
    """How far a plane reaches on one side: a number, or to the data.

    Enter and a click switch between the two; Delete and a click on the cross
    remove the number.  A typed number is taken in either case.

    Parameters
    ----------
    label : str
        Shown on the left.
    on_change : Callable[[float], None]
        Gets each new number.
    on_bounded : Callable[[bool], None]
        Told to give this side a number, or to remove it.
    text : Callable[[float], str]
        Formats a number.
    width : int
        Columns for the label.
    """

    BINDINGS: ClassVar[list] = [
        ("enter,space", "switch"),
        ("delete", "remove_number"),
    ]

    def __init__(
        self,
        label: str,
        on_change: Callable[[float], None],
        on_bounded: Callable[[bool], None],
        *,
        text: Callable[[float], str],
        width: int,
    ) -> None:
        super().__init__(
            label,
            None,
            lambda value, _stepped: on_change(value),
            text=lambda value: _UNBOUNDED if value is None else text(value),
            width=width,
        )
        self._on_bounded = on_bounded

    def control(self, width: int, styles: RowStyles) -> list[Segment]:
        out = super().control(width, styles)
        if self.value is None or self.entry.text is not None:
            return out
        free = _CROSS_COLUMN - sum(len(segment.text) for segment in out)
        return [*out, Segment(" " * max(1, free) + "\u2715", styles.dim)]

    def action_step(self, steps: int) -> None:
        """Add *steps* steps, or give it a number first."""
        if self.value is None:
            self.action_switch()
        else:
            super().action_step(steps)

    def action_switch(self) -> None:
        """Give it a number, or remove the one it has."""
        if not self.is_disabled:
            self.send(self._on_bounded, self.value is None)

    def action_remove_number(self) -> None:
        """Let it end at the data."""
        if self.value is not None:
            self.action_switch()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        event.stop()
        at = int(event.x - self.label_width)
        if self.value is None:
            if 0 <= at < _CROSS_COLUMN:
                self.action_switch()
        elif abs(at - _CROSS_COLUMN) <= 1:
            self.action_switch()


class PlaneRows:
    """The rows of one plane, in a section.

    Parameters
    ----------
    editor : ClippingPlanesEditor or RenderPlanesEditor
        What the rows edit.
    index : int
        Which of its planes.
    axis_names : Sequence[str]
        The axes of the plane's normal.
    drawn : bool
        Whether this is a render plane, which has extents.
    expanded : bool
        Whether the section starts open.
    """

    def __init__(
        self,
        editor: ClippingPlanesEditor | RenderPlanesEditor,
        index: int,
        axis_names: Sequence[str],
        *,
        drawn: bool,
        expanded: bool,
    ) -> None:
        self.index = index
        self._names: tuple[str, ...] = ()
        self._decimals = 2
        labels = [" ".join(("Normal", *axis_names))]
        labels += ["Extent 0 max"] if drawn else []
        width = label_width(*labels)

        self.enabled = ToggleRow(
            "Draws" if drawn else "Clips",
            True,
            lambda on: editor.set_enabled(index, on),
            width=width,
        )
        self.enabled.tooltip = "A plane that is off stays in the list."
        self.facing = ChoiceRow(
            "Faces",
            TILTED,
            (),
            lambda _name: editor.set_facing(
                index, self.facing.index // 2, -1 if self.facing.index % 2 else 1
            ),
            width=width,
        )
        self.facing.tooltip = (
            "Turn the plane to face along an axis."
            if drawn
            else "Turn the plane to face along an axis, and keep the data on that side."
        )
        self.normal = NumbersRow(
            labels[0],
            [0.0] * len(axis_names),
            lambda values: editor.set_normal(index, values),
            step=0.1,
            decimals=3,
            width=width,
        )
        self.normal.tooltip = (
            "The plane's normal, one number per axis. Only its direction matters. "
            "Enter takes the next number."
        )
        self.position = SliderRow(
            "Position",
            0.0,
            0.0,
            1.0,
            lambda value: editor.set_depth(index, value),
            text=self._text,
            width=width,
        )
        self._position_tooltip = position_tooltip("World" if drawn else "Data")
        #: ``(in-plane axis, side)`` -> its row; only a render plane has some.
        self.sides = {
            (axis, side): self._side(editor, axis, side, width)
            for axis in (0, 1)
            for side in (0, 1)
            if drawn
        }
        self.outline = ToggleRow(
            "Outline",
            False,
            lambda on: editor.set_outline_enabled(index, on),
            width=width,
        )
        self.outline.tooltip = OUTLINE_TOOLTIP
        self.outline_color = ColorRow(
            "  color",
            "#ffffff",
            lambda color: editor.set_outline_color(index, color),
            width=width,
        )
        self.outline_color.tooltip = OUTLINE_COLOR_TOOLTIP

        buttons: dict[str, Callable[[], None]] = {
            "Flip": lambda: editor.flip(index),
            "Remove": lambda: editor.remove(index),
        }
        if editor.has_gizmo:
            # Drawn from what the controller says, not from the press: one
            # canvas has one gizmo, so switching one on switches another off.
            buttons = {
                "Gizmo": lambda: editor.set_gizmo(
                    index, not self.buttons.pressed.get("Gizmo", False)
                ),
                **buttons,
            }
        self.buttons = ButtonsRow(buttons)
        self.buttons.tooltip = (
            f"{RENDER_PLANE_GIZMO_TOOLTIP if drawn else GIZMO_TOOLTIP} "
            if editor.has_gizmo
            else ""
        ) + (
            "Flip reverses the normal; the picture does not change."
            if drawn
            else "Flip keeps the other side of the plane."
        )
        self.section = TerminalCollapsibleSection(
            "",
            [
                self.enabled,
                self.facing,
                self.normal,
                self.position,
                *self.sides.values(),
                self.outline,
                self.outline_color,
                self.buttons,
            ],
            expanded=expanded,
        )

    def _side(
        self, editor: RenderPlanesEditor, axis: int, side: int, width: int
    ) -> ExtentRow:
        index = self.index
        row = ExtentRow(
            f"Extent {axis} {_SIDES[side]}",
            lambda value: editor.set_side(index, axis, side, value),
            lambda bounded: editor.set_side_bounded(index, axis, side, bounded),
            text=self._text,
            width=width,
        )
        row.tooltip = (
            f"How far the plane reaches from its origin along its axis {axis}, in "
            "world units. Without a number it ends at the data."
        )
        return row

    def _text(self, value: float) -> str:
        return format_number(value, self._decimals)

    def show(self, row: Mapping[str, Any], axis_names: Sequence[str]) -> None:
        """Show *row*, as the editor describes it; nothing is sent."""
        names = tuple(str(name) for name in axis_names)
        if names != self._names:
            self._names = names
            self.normal.label = " ".join(("Normal", *names))
            self.facing.choices = tuple(f"{s}{name}" for name in names for s in "+-")
        depth, span = float(row["depth"]), float(row["span"])
        # Two, or more where the whole box is less than a few units.
        self._decimals = max(2, decimals_for(span))

        self.enabled.show(row["enabled"])
        if row["facing"] is None:
            self.facing.show(TILTED)
        else:
            axis, sign = row["facing"]
            self.facing.show_index(2 * axis + (sign < 0))
        self.normal.show(row["normal"])
        self.position.set_range(0.0, span)
        self.position.step = span / 100
        self.position.show(depth)
        outside = f"{OUTSIDE_TOOLTIP} " if row["outside"] else ""
        self.position.tooltip = outside + self._position_tooltip
        for (axis, side), control in self.sides.items():
            control.step = span / 100
            control.show(row[f"extent_{axis}"][side])
        self.outline.show(row["outline"]["enabled"])
        self.outline_color.show(row["outline_hex"])
        if "gizmo" in row:
            self.buttons.show({"Gizmo": row["gizmo"]}, {"Gizmo": row["gizmo_blocked"]})
        title = [
            f"Plane {self.index + 1}",
            "\u25cf" if row["enabled"] else "\u25cb",
            self.facing.value,
            self._text(depth),
        ]
        self.section.set_title("  ".join(title + ["outside"] * bool(row["outside"])))


class PlaneList:
    """Every plane of a visual, a button to add one, and why an edit failed.

    Parameters
    ----------
    title : str
        The name above the planes.
    editor : ClippingPlanesEditor or RenderPlanesEditor
        What the rows edit.
    drawn : bool
        Whether these are render planes.
    """

    def __init__(
        self,
        title: str,
        editor: ClippingPlanesEditor | RenderPlanesEditor,
        *,
        drawn: bool,
    ) -> None:
        self._editor, self._drawn = editor, drawn
        self.planes: list[PlaneRows] = []
        self._described: list[dict[str, Any]] = []
        self._adding = False
        #: Why the whole control does nothing now.
        self.reason = NoteLine()
        self._column = GrowingColumn(self._make)
        self.add_row = ButtonRow("Add plane", self._add)
        self.error = ErrorLine()
        self.widget = titled(title, self.reason, self._column, self.add_row, self.error)

    def _axis_names(self, row: Mapping[str, Any]) -> Sequence[str]:
        # A render plane is on three axes of its own.
        return row["axes"] if self._drawn else self._editor.axis_names

    def _make(self, at: int) -> Widget:
        plane = PlaneRows(
            self._editor,
            at,
            self._axis_names(self._described[at]),
            drawn=self._drawn,
            # The first, and one that the user just asked for.
            expanded=at == 0 or self._adding,
        )
        self.planes.append(plane)
        return plane.section.widget

    def _add(self) -> None:
        self._adding = True
        try:
            self._editor.add()
        finally:
            self._adding = False

    def show(self, error: str, *, blocked: str = "", can_add: bool = True) -> None:
        """Show the editor's planes, and why the last edit failed."""
        self._described = self._editor.describe()
        del self.planes[len(self._described) :]
        self._column.set_count(len(self._described))
        for plane, row in zip(self.planes, self._described, strict=True):
            plane.show(row, self._axis_names(row))
        self.reason.show(blocked)
        self._column.disabled = bool(blocked)
        self.add_row.disabled = not can_add
        self.error.show(error)
