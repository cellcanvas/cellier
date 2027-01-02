"""The app in Textual's own test harness, on a `FakeTerminal`."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest
from textual.containers import Vertical
from textual.widgets import Static

from cellier.convenience._terminal_host import TextualHost, dock_columns
from cellier.gui._axis_values import ContinuousAxisValues, DiscreteAxisValues
from cellier.gui.terminal._app import ViewerApp
from cellier.gui.terminal._canvas import Place, TextualTerminalRenderCanvas
from cellier.gui.terminal._canvas_widget import CanvasWidget, skip_holes
from cellier.gui.terminal._dims_panel import TerminalDimsControl
from cellier.gui.terminal._row import ButtonRow, NumberRow
from cellier.gui.terminal._slider import SliderRow
from tests.gui.terminal._fake_terminal import GHOSTTY, VSCODE, FakeLink, FakeTerminal


@asynccontextmanager
async def running(build, answers=GHOSTTY, size=(80, 24)):
    """An app that shows what *build* returns."""
    link = FakeLink(FakeTerminal(), answers, asyncio.get_running_loop())
    link.size = lambda: (size[1], size[0], *link.cell)
    app = ViewerApp(link, build, close=lambda: app.close_app(), fit=lambda: None)
    async with app.run_test(size=size, notifications=True) as pilot:
        await pilot.pause()
        yield app, pilot
    if app.error is not None:
        raise app.error


def _toasts(app) -> list[str]:
    return [toast.message for toast in app._notifications]


# -- rows --------------------------------------------------------------------------


async def test_a_slider_moves_by_keys_and_by_typing():
    got = []
    row = SliderRow("Opacity", 0.5, 0.0, 1.0, got.append, step=0.1)
    async with running(lambda: Vertical(row)) as (_app, pilot):
        row.focus()
        await pilot.press("right", "left", "end", "home")
        assert got == [0.6, 0.5, 1.0, 0.0]
        got.clear()
        await pilot.press("0", ".", "2", "5", "4", "backspace", "enter")
        assert got == [0.25]
        got.clear()
        await pilot.press("9", "enter")
        assert got == [1.0]  # its bound
        got.clear()
        await pilot.press("0", "escape")
        await pilot.press("-", "enter")
        assert got == []


async def test_a_slider_is_dragged_from_end_to_end():
    got, phases = [], []
    row = SliderRow(
        "z",
        0.0,
        0.0,
        10.0,
        got.append,
        on_begin=lambda: phases.append("begin"),
        on_end=lambda: phases.append("end"),
    )
    async with running(lambda: Vertical(row)) as (_app, pilot):
        track = row._parts(row.size.width - row.label_width)[0]
        end = row.label_width + track - 1
        await pilot.mouse_down(row, offset=(row.label_width, 0))
        await pilot.hover(row, offset=(end, 0))
        await pilot.mouse_up(row, offset=(end, 0))
        assert got[-1] == 10.0
        assert phases == ["begin", "end"]
        await pilot.hover(row, offset=(row.label_width, 0))
        assert got[-1] == 10.0


async def test_an_edit_that_fails_is_undone_and_reported():
    def refuse(*_args):
        raise ValueError("not this one [x]")

    rows = [
        SliderRow("a", 0.5, 0.0, 1.0, refuse),
        NumberRow("b", 2.0, refuse),
        ButtonRow("c", lambda: refuse()),
    ]
    async with running(lambda: Vertical(*rows)) as (app, pilot):
        for row, keys in zip(rows, ("right", "right", "enter"), strict=True):
            row.focus()
            await pilot.press(keys)
        assert [row.value for row in rows[:2]] == [0.5, 2.0]
        assert _toasts(app) == ["ValueError: not this one [x]"] * 3
        assert app.is_running


async def test_a_number_says_whether_it_was_stepped():
    got = []
    row = NumberRow("+/-", 0.0, lambda *args: got.append(args), low=0.0, step=0.1)
    async with running(lambda: Vertical(row)) as (_app, pilot):
        row.focus()
        await pilot.press("right", "right", "right", "left", "7", "enter")
        assert got == [(0.1, True), (0.2, True), (0.3, True), (0.2, True), (7.0, False)]


async def test_a_disabled_row_does_nothing():
    got = []
    rows = [
        SliderRow("a", 0.5, 0.0, 1.0, got.append),
        ButtonRow("c", lambda: got.append("pressed")),
    ]
    async with running(lambda: Vertical(*rows)) as (_app, pilot):
        for row in rows:
            row.disabled = True
            await pilot.click(row, offset=(20, 0))
        assert got == []


# -- dims --------------------------------------------------------------------------


async def test_dims_rows_follow_what_is_displayed():
    values = {
        0: DiscreteAxisValues(values=(0.0, 1.0, 4.0), labels=("red", "green", "blue")),
        1: ContinuousAxisValues(min=0, max=9, step_size=0.5),
        2: ContinuousAxisValues(min=0, max=9),
        3: ContinuousAxisValues(min=0, max=9),
    }
    dims = TerminalDimsControl(
        uuid4(),
        values,
        dict(enumerate("czyx")),
        initial_displayed_axes=(2, 3),
        thickness_axes=(1, 2, 3),
        axes_2d=(2, 3),
        axes_3d=(1, 2, 3),
    )
    sent = []
    dims.changed.connect(sent.append)
    async with running(lambda: dims.widget) as (_app, pilot):

        def shown() -> list[int]:
            return [axis for axis, row in dims._rows.items() if row.display]

        assert shown() == [0, 1]
        dims._sliders[0].focus()
        await pilot.press("right")
        assert sent[-1].slice_indices == {0: 1.0}
        await pilot.pause(0.1)
        await pilot.press("4", "enter")  # the world value, not the position
        await pilot.pause(0.1)
        assert sent[-1].slice_indices == {0: 4.0}
        await pilot.press("d")
        assert sent[-1].displayed_axes == (1, 2, 3)
        assert shown() == [0]
        # Faster than it may send: the last position still arrives.
        await pilot.press("d")
        sent.clear()
        for _ in range(6):
            dims._sliders[1].action_step(1)
        await pilot.pause(0.15)
        assert [event.slice_indices for event in sent] == [{1: 0.5}, {1: 3.0}]


# -- layout ------------------------------------------------------------------------


def test_docks_are_as_wide_as_the_layout_says_in_proportion():
    assert [dock_columns(w) for w in (None, 260, 520)] == [38, 38, 76]


@pytest.mark.parametrize(("columns", "shown"), [(120, True), (60, False)])
async def test_side_docks_start_hidden_in_a_narrow_terminal(columns, shown):
    canvas = TextualTerminalRenderCanvas()

    def build():
        host = TextualHost(backend=object())
        docks = {"left": Static("left"), "right": None, "bottom": Static("bottom")}
        return host.assemble(CanvasWidget(canvas), docks, [])

    async with running(build, size=(columns, 24)) as (app, pilot):
        dock = app.query_one(".side-dock")
        assert dock.display is shown
        if shown:
            assert dock.size.width <= 38
        await pilot.press("p")
        assert dock.display is not shown
        await pilot.pause()
        # The canvas has all the rest: the bar and the bottom dock are a line each.
        cells = app.query_one(CanvasWidget)
        assert cells.size.height == 22
        assert cells.size.width == (columns if shown else columns - 38)
    canvas.close()


async def test_a_slot_swaps_what_it_shows_and_keeps_the_rest():
    host = TextualHost(backend=object())
    slot = host.live_slot()
    rows = [Vertical(Static(str(i))) for i in range(4)]
    slot.set(rows[:2], placeholder="before")
    async with running(lambda: host.stack([slot.root])) as (app, pilot):

        def shown() -> list:
            return [child for child in slot.root.children if child.display]

        placeholder = slot._placeholder
        assert shown() == [*rows[:2], placeholder]
        slot.set([rows[2], rows[0]])
        await pilot.pause()
        assert shown() == [rows[2], rows[0]]
        slot.set([rows[1], rows[3]])
        await pilot.pause()
        assert shown() == [rows[1], rows[3]]
        assert len(rows[1].children) == 1, "Textual took its contents"
        # A control that was closed took its widget with it.
        rows[0].remove()
        await pilot.pause()
        slot.set([], placeholder="nothing")
        await pilot.pause()
        assert shown() == [placeholder]
        assert rows[0] not in slot._held
        assert app.is_running


# -- the canvas --------------------------------------------------------------------


def test_holes_become_cursor_movements():
    assert skip_holes("ab\ue0ff\ue0ff\ue0ffcd\ue0ff") == "ab\x1b[3Ccd\x1b[1C"


async def test_the_mouse_reaches_the_canvas_in_its_own_pixels():
    canvas = TextualTerminalRenderCanvas()
    got = []
    canvas.add_event_handler(got.append, "pointer_down", "pointer_move", "wheel")
    async with running(lambda: Vertical(Static("a line"), CanvasWidget(canvas))) as (
        app,
        pilot,
    ):
        cells = app.query_one(CanvasWidget)
        app.query_one(Static).styles.height = 1
        await pilot.pause()
        assert cells.place() == Place(2, 1, 80, 22)
        await pilot.mouse_down(cells, offset=(4, 3))
        await pilot.pause(0.05)
        canvas._process_events()
        event = next(e for e in got if e["event_type"] == "pointer_down")
        # Whole cells of 10 by 20 pixels here, at 2 pixels per logical pixel.
        assert (event["x"], event["y"]) == (4.5 * 10 / 2, 3.5 * 20 / 2)
        assert event["button"] == 1
        assert event["buttons"] == (1,)
    canvas.close()


async def test_a_message_above_the_picture_is_left_out_of_it():
    """In VS Code, where pictures lie over the text."""
    canvas = TextualTerminalRenderCanvas()
    async with running(lambda: CanvasWidget(canvas), VSCODE) as (app, pilot):
        cells = app.query_one(CanvasWidget)
        assert cells.covered() == []
        app.notify("something", timeout=30)
        await pilot.pause(0.2)
        left, top, right, bottom = cells.covered()[0]
        assert 0 < left < right <= 1
        assert 0 < top < bottom <= 1
    canvas.close()


async def test_a_look_while_the_app_closes_does_nothing():
    """A timer may fire once the widgets are gone."""
    async with running(Vertical) as (app, _pilot):
        await app.query_one("#bar").remove()
        app._look()
        assert app.error is None


def _dims(labels: list[str], at: float) -> TerminalDimsControl:
    axes = range(len(labels))
    return TerminalDimsControl(
        uuid4(),
        {axis: ContinuousAxisValues(min=-0.5, max=39.5) for axis in axes},
        dict(enumerate(labels)),
        initial_slice_indices=dict.fromkeys(axes, at),
    )


def _line(row) -> str:
    return "".join(part.text for part in row.render_line(0))


@pytest.mark.parametrize(
    ("labels", "columns", "start", "track"),
    [
        (["z"], 40, 3, 11),  # a picture beside an open dock
        (["t", "z"], 40, 3, 11),
        (["channel", "z"], 40, 9, 5),
        (["z"], 80, 3, 51),
    ],
)
async def test_dims_sliders_start_after_the_longest_label(
    labels, columns, start, track
):
    dims = _dims(labels, at=-0.5)
    async with running(lambda: dims.widget, size=(columns, 12)):
        for label, row in zip(labels, dims._sliders.values(), strict=True):
            line = _line(row)
            assert line[1 : 1 + len(label)] == label
            assert line.index("\u25cf") == start
            assert row._track() == track


@pytest.mark.parametrize("columns", range(24, 60))
async def test_a_number_of_a_slider_is_never_cut(columns):
    """-0.50 read as -0 in a narrow pane."""
    dims = _dims(["z"], at=-0.5)
    async with running(lambda: dims.widget, size=(columns, 12)):
        (row,) = dims._sliders.values()
        told = _line(row)[row.label_width + row._track() :].strip()
        if row.size.width - row.label_width > len("-0.5"):
            assert told in ("-0.50", "-0.5")


async def test_a_slider_without_a_track_takes_keys_and_no_mouse():
    got = []
    row = SliderRow("z", 5.0, 0.0, 10.0, got.append, step=1.0, width=3)
    row.styles.width = 8
    async with running(lambda: Vertical(row)) as (_app, pilot):
        assert row._track() == 0
        await pilot.click(row, offset=(4, 0))
        assert got == []
        row.focus()
        await pilot.press("right")
        assert got == [6.0]


async def test_a_canvas_goes_to_another_viewer_while_the_first_one_closes():
    """Shown again right after closing, in code that runs on the loop."""
    first, second = (CanvasWidget(TextualTerminalRenderCanvas()) for _ in range(2))
    second.canvas = first.canvas
    async with running(lambda: first) as (old, pilot):
        await pilot.pause()
        assert first.canvas.surface is first
        old._leaving_since = 0.0  # it waits for the last answers
        first.leave()
        assert first.canvas.surface is first
        async with running(lambda: second) as (_app, other):
            await other.pause()
            assert first.canvas.surface is second
    first.canvas.close()
