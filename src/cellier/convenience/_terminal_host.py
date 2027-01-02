"""The `LayoutHost` of the terminal: layouts made of Textual containers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.widgets import Static

from cellier.convenience.layout._spec import DOCK_MIN_WIDTH
from cellier.gui.terminal._app import SIDE_DOCK_CLASS
from cellier.gui.terminal._canvas_widget import CanvasWidget
from cellier.gui.terminal._row import heading

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.widget import Widget

#: Columns for a dock of `DOCK_MIN_WIDTH` pixels; others in proportion.  Not
#: from the measured cell size, so that a layout is the same at any font size.
DOCK_COLUMNS = 38


def dock_columns(pixels: int | None) -> int:
    """Columns for a dock that should be *pixels* wide."""
    return round(DOCK_COLUMNS * (pixels or DOCK_MIN_WIDTH) / DOCK_MIN_WIDTH)


def _holds_canvas(widget: Widget) -> bool:
    """Whether *widget*, not in an app yet, is or holds a canvas."""
    if isinstance(widget, CanvasWidget):
        return True
    return any(_holds_canvas(child) for child in widget._pending_children)


class TextualHost:
    """Composes Textual widgets, for one app.

    What holds a canvas takes the height there is.  Everything else is as high
    as its rows.
    """

    def __init__(self, backend=None) -> None:
        from cellier.convenience._backend import TERMINAL_BACKEND

        self.backend = TERMINAL_BACKEND if backend is None else backend

    def leaf(self, widget: object) -> Widget:
        """Unwrap a control to its Textual widget."""
        return getattr(widget, "widget", widget)

    def _size(self, container: Container, items: Sequence[Widget]) -> Container:
        fills = any(_holds_canvas(item) for item in items)
        container.styles.height = "1fr" if fills else "auto"
        return container

    def stack(
        self,
        items: Sequence[Widget],
        *,
        direction: str = "v",
        align: str | None = None,
        min_width: int | None = None,
        gap: int | None = None,
        title: str | None = None,
    ) -> Widget:
        """Stack *items*.

        *align*, *min_width* and *gap* are in pixels of a window and ignored.
        """
        items = list(items)
        box = Horizontal if direction == "h" else Vertical
        stacked = self._size(box(*items), items)
        if not title:
            return stacked
        line = heading(title)
        line.styles.text_align = "center"
        return self._size(Vertical(line, stacked), items)

    def dock_panel(
        self, widgets: Sequence[Widget], *, title: str | None = None
    ) -> Widget:
        """Stack the contents of a dock."""
        above = [heading(title)] if title else []
        column = Vertical(*above, *widgets)
        column.styles.height = "auto"
        return column

    def live_slot(self) -> TextualSlot:
        """A column whose contents can be replaced."""
        return TextualSlot(self)

    def grid(self, rows: Sequence[Sequence[Widget | None]]) -> Widget:
        """Arrange *rows*; an empty cell keeps its place."""
        lines = []
        for row in rows:
            cells = [Static("") if item is None else item for item in row]
            for cell in cells:
                cell.styles.width = "1fr"
            lines.append(self.stack(cells, direction="h"))
        return self.stack(lines)

    def assemble(
        self,
        center: Widget,
        docks: dict,
        closeables: list,
        *,
        dock_min_widths: dict | None = None,
    ) -> Widget:
        """Put the docks round *center*.  The side ones scroll."""
        middle = [center]
        for side in ("left", "right"):
            if docks.get(side) is None:
                continue
            dock = VerticalScroll(
                docks[side], classes=f"{SIDE_DOCK_CLASS} {side}", can_focus=False
            )
            dock.styles.width = dock_columns((dock_min_widths or {}).get(side))
            middle.insert(0 if side == "left" else len(middle), dock)
        row = Horizontal(*middle)
        row.styles.height = "1fr"
        column = []
        for name, item in (("top", None), ("", row), ("bottom", None)):
            item = item or docks.get(name)
            if item is None:
                continue
            if item is not row:
                item = VerticalScroll(item, can_focus=False)
                item.styles.height = "auto"
                item.styles.max_height = "40%"
            column.append(item)
        root = Vertical(*column)
        root.styles.height = "1fr"
        return root

    def present(self, root: Widget) -> Widget:
        """Return *root*, for the app to compose."""
        return root


class _SlotColumn(Vertical):
    """A column that starts with the widgets given before it was mounted."""

    def __init__(self) -> None:
        super().__init__()
        self.styles.height = "auto"
        self.waiting: list[Widget] = []
        self.is_composed = False

    def compose(self):
        self.is_composed = True
        yield from self.waiting
        self.waiting = []


class TextualSlot:
    """``LiveSlot`` in Textual: keeps every widget, and shows some.

    Textual takes a widget's children away with it, so a control that was
    removed could not be put back.
    """

    def __init__(self, host: TextualHost) -> None:
        self._host = host
        self.root = _SlotColumn()
        self._placeholder = Static("", markup=False)
        self._placeholder.styles.height = "auto"
        self._held: list[Widget] = []
        self.set([])

    def set(self, widgets: Sequence[object], *, placeholder: str | None = None) -> None:
        wanted = [self._host.leaf(widget) for widget in widgets]
        if self.root.is_composed:
            with self.root.app._context():
                self._show(wanted, placeholder)
        else:
            self._show(wanted, placeholder)

    def _show(self, wanted: list[Widget], placeholder: str | None) -> None:
        # A closed control took its own widget out.
        held = [w for w in self._held if w in wanted or not self._is_gone(w)]
        for widget in held:
            widget.display = widget in wanted
        new = [widget for widget in wanted if widget not in held]
        for widget in new:
            widget.display = True
        self._placeholder.update(placeholder or "")
        self._placeholder.display = bool(placeholder)
        rest = [w for w in held if w not in wanted and w is not self._placeholder]
        self._held = [*wanted, self._placeholder, *rest]
        if not self.root.is_composed:
            self.root.waiting = list(self._held)
            return
        missing = [w for w in self._held if w.parent is not self.root]
        if missing:
            self.root.mount(*missing)
        for before, widget in zip(self._held, self._held[1:], strict=False):
            self.root.move_child(widget, after=before)

    def _is_gone(self, widget: Widget) -> bool:
        return self.root.is_composed and not widget.is_attached

    def close(self) -> None:
        """Nothing to do: the app drops it."""
