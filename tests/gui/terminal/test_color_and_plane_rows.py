"""Colors and planes as rows, and the controls made of them."""

from __future__ import annotations

from uuid import uuid4

import pytest
from textual.containers import Vertical, VerticalScroll

from cellier.controller import CellierController
from cellier.events import AABBChangedEvent
from cellier.gui._clipping_planes import new_row
from cellier.gui._render_controls import next_palette_color
from cellier.gui.terminal._color import (
    GRID,
    ROUND,
    ColorGrid,
    ColorRow,
    RgbaRows,
    parse_color,
)
from cellier.gui.terminal._row import format_number, shorten
from cellier.gui.terminal._several import ButtonsRow, NumbersRow
from cellier.gui.terminal._slider import RangeRow
from cellier.gui.terminal.render import TerminalOutlineControls
from cellier.gui.terminal.visuals import (
    TerminalAABBWidget,
    TerminalClippingPlanesControls,
    TerminalRenderPlanesControls,
)
from cellier.render._config import MAX_OUTLINE_SLOT, OutlineConfig
from cellier.visuals import RenderPlane
from tests._terminal_case import act_on_plane, edit_row, press
from tests.gui.terminal.test_app import _toasts, running

AXES = ["z", "y", "x"]
BOX = [[0.0, 10.0], [0.0, 20.0], [0.0, 40.0]]
DOCK = (40, 30)


def _text(row) -> str:
    return row.render_line(0).text.rstrip()


def _refuse(_value) -> None:
    raise ValueError("refused")


# -- a color -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("typed", "color"),
    [
        ("red", "#ff0000"),
        ("#00ff80", "#00ff80"),
        ("00ff80", "#00ff80"),
        ("#0f8", "#00ff88"),
        ("#00ff8080", "#00ff80"),
    ],
)
def test_a_typed_color(typed, color):
    assert parse_color(typed) == color


def test_what_is_no_color_is_said():
    with pytest.raises(ValueError, match="'#zz' is not a color"):
        parse_color("#zz")


async def test_a_color_goes_round_the_hues():
    got = []
    row = ColorRow("Color", ROUND[0], got.append)
    async with running(lambda: Vertical(row)) as (_app, pilot):
        row.focus()
        await pilot.press("right", "left", "left", "right")
        assert got == [ROUND[1], ROUND[0], ROUND[-1], ROUND[0]]
        # From a color between them to the first, or the last.
        row.show("#123456")
        await pilot.press("right")
        row.show("#123456")
        await pilot.press("left")
        assert got[-2:] == [ROUND[0], ROUND[-1]]
        assert (
            _text(row) == f"\u25b8Color         \u2039 \u2588\u2588 {ROUND[-1]} \u203a"
        )


async def test_a_color_is_typed():
    got = []
    row = ColorRow("Color", "#ffffff", got.append)
    async with running(lambda: Vertical(row)) as (app, pilot):
        row.focus()
        await pilot.press("r", "e", "d", "enter", "escape")  # no "#": the grid's key
        assert got == []
        row.focus()
        await pilot.press("number_sign", *"00ff8", "1", "backspace", "0", "enter")
        assert got == ["#00ff80"]
        await pilot.press("number_sign", "z", "z", "enter")
        assert _toasts(app) == ["'#zz' is not a color"]
        await pilot.press("number_sign", "1", "escape")
        assert row.typed is None
        assert got == ["#00ff80"]
        assert row.value == "#00ff80"


async def test_a_color_is_chosen_in_the_grid():
    got = []
    row = ColorRow("Color", GRID[1][3], got.append)
    async with running(lambda: Vertical(row)) as (app, pilot):
        row.focus()
        await pilot.press("enter")
        await pilot.pause()
        grid = app.query_one(ColorGrid)
        assert grid.has_focus
        assert grid.at == (1, 3)
        await pilot.press("down", "right", "enter")
        await pilot.pause()
        assert got == [GRID[2][4]]
        assert row.has_focus
        assert not app.query(ColorGrid)

        await pilot.press("enter")
        await pilot.pause()
        await pilot.press(*"navy", "enter")
        await pilot.pause()
        assert got[-1] == "#000080"

        # A click opens it, and another takes a color.
        await pilot.click(row, offset=(row.label_width + 3, 0))
        await pilot.pause()
        await pilot.click(ColorGrid, offset=(1 + 3 * 5 + 1, 1))
        await pilot.pause()
        assert got[-1] == GRID[0][5]

        before = list(got)
        await pilot.press("enter", "escape")
        await pilot.pause()
        assert not app.query(ColorGrid)
        assert got == before


async def test_the_arrows_of_a_color_are_clicked():
    got = []
    row = ColorRow("Color", ROUND[4], got.append)
    async with running(lambda: Vertical(row)) as (_app, pilot):
        await pilot.click(row, offset=(row.label_width, 0))
        await pilot.click(row, offset=(row.label_width + 13, 0))
        await pilot.click(row, offset=(2, 0))  # its label does nothing
        assert got == [ROUND[3], ROUND[4]]


async def test_the_grid_opens_above_at_the_end_of_the_screen():
    row = ColorRow("Color", "#ffffff", lambda _color: None)
    above = Vertical()
    above.styles.height = 22
    async with running(lambda: Vertical(above, row)) as (app, pilot):
        row.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert app.query_one(ColorGrid).region.bottom == row.region.y


async def test_a_refused_color_goes_back():
    row = ColorRow("Color", ROUND[0], _refuse)
    async with running(lambda: Vertical(row)) as (app, pilot):
        row.focus()
        await pilot.press("right")
        assert row.value == ROUND[0]
        assert _toasts(app) == ["ValueError: refused"]


def test_a_color_and_its_alpha_are_one_value():
    got = []
    rows = RgbaRows("Color", (1.0, 0.0, 0.0, 0.25), got.append)
    rows.color.choose("#00ff00")
    edit_row(rows.alpha, 0.5)
    assert got == [(0.0, 1.0, 0.0, 0.25), (0.0, 1.0, 0.0, 0.5)]
    rows.show((0.1, 0.2, 0.3))
    assert rows.value == (0.1, 0.2, 0.3, 1.0)
    assert (rows.color.value, rows.alpha.value) == ("#1a334c", 1.0)
    # An edit of the alpha leaves the color exactly as it was.
    edit_row(rows.alpha, 0.75)
    assert got[-1] == (0.1, 0.2, 0.3, 0.75)


# -- several numbers, several buttons ----------------------------------------------


async def test_numbers_are_edited_one_at_a_time():
    got = []
    row = NumbersRow(
        "Normal", [1.0, 0.0, 0.0], got.append, low=-2.0, step=0.1, decimals=3
    )
    async with running(lambda: Vertical(row)) as (_app, pilot):
        row.focus()
        await pilot.press("enter", "right", "shift+left")
        assert got == [[1.0, 0.1, 0.0], [1.0, -0.9, 0.0]]
        await pilot.press("enter", "0", ".", "5", "enter")
        assert got[-1] == [1.0, -0.9, 0.5]
        await pilot.press("minus", "9", "enter")
        assert got[-1] == [1.0, -0.9, -2.0]
        # A click takes one.
        await pilot.click(row, offset=(row.label_width + 9, 0))
        assert row.active == 1


async def test_numbers_lose_decimals_where_they_do_not_fit():
    row = NumbersRow("Center", [1234.5678, 2.0, -3.0], lambda _v: None, decimals=4)
    async with running(lambda: Vertical(row)) as (_app, _pilot):
        assert row._texts(40) == [" 1234.5678", "    2.0000", "   -3.0000"]
        assert row._texts(23) == [" 1234.6", "    2.0", "   -3.0"]
        # Never a cut number: it would be another one.
        row.show([-0.04, 5179.3, -123456.7])
        assert row._texts(20) == ["0", "5179", "-123457"]
        assert row._texts(12) == ["-0.04", "5.2e+03", "-1.2e+05"]


async def test_a_click_finds_numbers_of_unequal_width():
    row = NumbersRow("Center", [0.0, 5179.3, -123456.7], lambda _v: None, width=18)
    column = Vertical(row)
    column.styles.width = 38
    async with running(lambda: column) as (_app, pilot):
        assert _text(row).endswith("0 5179 -123457")
        for x, at in ((18, 0), (20, 1), (25, 2)):
            await pilot.click(row, offset=(x, 0))
            assert row.active == at


@pytest.mark.parametrize(
    ("value", "high", "shown"),
    [
        # A store of 16 bits, and what "Fit to current view" gives.
        ((0.0, 65535.0), 65535.0, "0 65535"),
        ((0.0, 0.001413), 0.002826, "0 0.00141"),
        ((-1234567890.0, 1234567890.0), 2e9, "-1.2e+09 1.2e+09"),
    ],
)
async def test_the_numbers_of_a_range_are_never_cut(value, high, shown):
    decimals = 6 if high < 1 else 2
    row = RangeRow(
        "Contrast",
        value,
        -2e9 if value[0] else 0.0,
        high,
        lambda _v: None,
        text=lambda number: format_number(number, decimals),
        width=18,
    )
    column = Vertical(row)
    column.styles.width = 38
    async with running(lambda: column) as (_app, _pilot):
        assert _text(row).endswith(f" {shown}")


@pytest.mark.parametrize(
    ("text", "digits", "short"),
    [
        ("65535.00", 5, "65535"),
        ("1234567.00", 3, "1234567"),
        ("0.001413", 3, "0.00141"),
        ("0.500", 3, "0.5"),
        ("10.00", 3, "10"),
        ("-123456.70", 0, "-1.2e+05"),
        ("0.000000", 4, "0"),
        ("3 / 64", 3, "3 / 64"),
    ],
)
def test_a_shorter_number(text, digits, short):
    assert shorten(text, digits) == short


async def test_refused_numbers_go_back():
    row = NumbersRow("Normal", [1.0, 0.0], _refuse)
    async with running(lambda: Vertical(row)) as (app, pilot):
        row.focus()
        await pilot.press("right")
        assert row.value == [1.0, 0.0]
        assert _toasts(app) == ["ValueError: refused"]


async def test_a_line_of_buttons():
    got = []
    row = ButtonsRow({n: lambda n=n: got.append(n) for n in ("Gizmo", "Flip")})
    async with running(lambda: Vertical(row)) as (app, pilot):
        row.show({"Gizmo": False})
        assert _text(row) == " [ \u25cb Gizmo ] [ Flip ]"
        row.focus()
        await pilot.press("enter", "right", "enter", "right", "space")
        assert got == ["Gizmo", "Flip", "Gizmo"]
        # Pressing one says nothing about whether it is on now.
        assert row.pressed == {"Gizmo": False}
        await pilot.click(row, offset=(14, 0))
        assert got[-1] == "Flip"
        row.show({"Gizmo": False}, {"Gizmo": "Not in 2D."})
        await pilot.click(row, offset=(3, 0))
        assert got[-1] == "Flip"
        assert _toasts(app) == ["Not in 2D."]


# -- the bounding box --------------------------------------------------------------


def test_the_bounding_box_sends_and_follows():
    got = []
    visual_ids = [uuid4(), uuid4()]
    box = TerminalAABBWidget(visual_ids, initial_color="magenta")
    box.changed.connect(got.append)
    assert box.rows["color"].value == "#ff00ff"
    edit_row(box.rows["enabled"], True)
    edit_row(box.rows["line_width"], 99.0)
    box.rows["color"].choose("#00ff00")
    assert [(e.visual_id, e.field, e.value) for e in got] == [
        (visual_id, field, value)
        for field, value in (
            ("enabled", True),
            ("line_width", 20.0),
            ("color", "#00ff00"),
        )
        for visual_id in visual_ids
    ]
    got.clear()
    for field, value in (("enabled", False), ("line_width", 3.0), ("color", "red")):
        box._on_aabb_changed(
            AABBChangedEvent(
                source_id=uuid4(),
                visual_id=visual_ids[0],
                field_name=field,
                new_value=value,
            )
        )
    assert [row.value for row in box.rows.values()] == [False, 3.0, "#ff0000"]
    assert got == []


# -- the palette -------------------------------------------------------------------


def _outline(**kwargs):
    controller = CellierController(gui="offscreen")
    config = controller.render_config.outline
    panel = TerminalOutlineControls(config, **kwargs)
    controller.connect_widget(panel, subscription_specs=panel.subscription_specs())
    return controller, panel


def _palette(controller) -> list[tuple[float, ...]]:
    return [tuple(c) for c in controller.render_config.outline.palette]


def test_the_palette_grows_shrinks_and_changes():
    controller, panel = _outline()
    before, palette = _palette(controller), panel.palette
    press(palette.buttons, "Add")
    assert _palette(controller) == [*before, next_palette_color(before)]
    assert len(palette.items) == len(before) + 1
    press(palette.buttons, "Remove last")
    assert _palette(controller) == before

    palette.items[1].choose("#00ff00")
    after = _palette(controller)
    assert after[1] == (0.0, 1.0, 0.0, before[1][3])
    assert [after[0], *after[2:]] == [before[0], *before[2:]]

    # From elsewhere.
    controller.update_render_config_field("outline", "palette", [(1.0, 0.0, 0.0, 1.0)])
    assert [row.value for row in palette.items] == ["#ff0000"]
    assert set(palette.buttons.blocked) == {"Remove last"}
    controller.close()


def test_the_palette_has_a_largest_size():
    config = OutlineConfig(palette=[(1.0, 0.0, 0.0, 1.0)] * MAX_OUTLINE_SLOT)
    panel = TerminalOutlineControls(config)
    assert set(panel.palette.buttons.blocked) == {"Add"}


def test_the_palette_says_who_uses_a_color():
    usage = {2: 3}
    controller, panel = _outline(slot_usage=lambda: usage)
    labels = [row.label for row in panel.palette.items]
    assert labels[:3] == ["Color 1", "Color 2 (3)", "Color 3"]
    usage[2] = 1
    panel.palette.read()
    assert panel.palette.items[1].label == "Color 2 (1)"
    controller.close()


def test_the_colors_of_the_outline_reach_the_model():
    controller, panel = _outline()
    rows = panel.colors["boundaries.color"]
    rows.color.choose("#00ff00")
    edit_row(rows.alpha, 0.5)
    assert tuple(controller.render_config.outline.boundaries.color) == (0, 1, 0, 0.5)
    controller.update_render_config_field(
        "outline", "inner_color", (1.0, 0.0, 0.0, 0.25)
    )
    shown = panel.colors["inner_color"]
    assert (shown.color.value, shown.alpha.value) == ("#ff0000", 0.25)
    controller.close()


# -- planes ------------------------------------------------------------------------


def _clipping(n: int = 1, **kwargs) -> TerminalClippingPlanesControls:
    return TerminalClippingPlanesControls(
        uuid4(),
        coordinate_system=uuid4(),
        axis_names=AXES,
        bounds=BOX,
        planes=[new_row(AXES, BOX) for _ in range(n)],
        **kwargs,
    )


def _render(**kwargs) -> TerminalRenderPlanesControls:
    world, axes = uuid4(), [uuid4() for _ in AXES]
    plane = RenderPlane(
        coordinate_system=world,
        axes=tuple(axes),
        origin=(3.0, 4.0, 5.0),
        in_plane_axis_0=(0.0, 1.0, 0.0),
        in_plane_axis_1=(0.0, 0.0, 1.0),
    )
    return TerminalRenderPlanesControls(
        uuid4(),
        coordinate_system=world,
        axis_ids=[str(axis) for axis in axes],
        axis_names=AXES,
        bounds=BOX,
        planes=[plane],
        **kwargs,
    )


def test_the_title_of_a_plane_says_the_most_important():
    control = _clipping()
    section = control._row(0).section
    assert section.title == "Plane 1  \u25cf  +x  20.00"
    act_on_plane(control, "enabled", 0, False)
    act_on_plane(control, "facing", 0, (1, -1))
    assert section.title == "Plane 1  \u25cb  -y  10.00"
    act_on_plane(control, "component", 0, (2, 1.0))
    assert section.title.split("  ")[2] == "tilted"
    assert control._row(0).facing.value == "tilted"


def test_a_plane_outside_the_data_says_so():
    control = _clipping()
    control.editor.set_depth(0, 46.0)
    rows = control._row(0)
    assert rows.section.title == "Plane 1  \u25cf  +x  46.00  outside"
    assert rows.position.tooltip.startswith("The plane is outside")
    # The slider brings it back.
    act_on_plane(control, "depth", 0, 39.0)
    assert rows.section.title == "Plane 1  \u25cf  +x  39.00"


def test_small_data_gets_more_decimals():
    control = _clipping()
    control.editor.bounds = [[0.0, 0.002]] * 3
    control.editor.set_depth(0, 0.0005)
    assert control._row(0).section.title.endswith("0.000500")


def test_the_first_plane_and_an_added_one_are_open():
    control = _clipping(3)
    rows = control._list.planes
    assert [plane.section.expanded for plane in rows] == [True, False, False]
    act_on_plane(control, "add")
    assert control._row(3).section.expanded


async def test_planes_come_and_go_on_a_screen():
    control = _clipping()
    dock = lambda: VerticalScroll(control.widget)  # noqa: E731
    async with running(dock, size=DOCK) as (app, pilot):
        control.add_row.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert len(control._list.planes) == 2
        assert control._row(1).position.region.height == 1
        buttons = control._row(0).buttons
        buttons.focus()
        await pilot.press("right", "enter")  # Flip, Remove
        await pilot.pause()
        assert len(control.planes) == 1
        assert len(app.query(ButtonsRow)) == 1


async def test_the_rows_of_a_plane_fit_a_dock():
    control = _render()
    for sides in ((0, 0), (1, 1)):
        act_on_plane(control, "bounded", 0, (*sides, True))
    dock = lambda: VerticalScroll(control.widget)  # noqa: E731
    async with running(dock, size=DOCK) as (_app, _pilot):
        rows = control._row(0)
        assert rows.normal.size.width <= 38
        assert "+z" in _text(rows.facing)
        assert _text(rows.normal) == " Normal z y x   1.000  0.000  0.000"
        assert _text(rows.sides[0, 0]) == " Extent 0 min    -4.00       \u2715"
        assert _text(rows.sides[0, 1]) == " Extent 0 max    data"


async def test_an_extent_by_key_and_mouse():
    control = _render()
    dock = lambda: VerticalScroll(control.widget)  # noqa: E731
    async with running(dock, size=DOCK) as (_app, pilot):
        row = control._row(0).sides[0, 1]

        def shown():
            return control.planes[0]["extent_0"][1]

        row.focus()
        await pilot.press("enter")
        assert shown() == row.value == 16.0  # where the data ends
        await pilot.press("1", "2", "enter")
        assert shown() == 12.0
        await pilot.press("delete")
        assert shown() is None
        await pilot.press("right")
        assert shown() == 16.0
        await pilot.press("right")
        assert shown() == pytest.approx(16.1)
        await pilot.click(row, offset=(row.label_width + 14, 0))
        assert shown() is None
        await pilot.press("7", "enter")
        assert shown() == 7.0


async def test_a_control_that_is_blocked_does_nothing():
    state = {"blocked": "The view is 2D.", "displayed_axes": AXES, "bounds": BOX}
    control = _render(state_source=lambda: state)
    dock = lambda: VerticalScroll(control.widget)  # noqa: E731
    async with running(dock, size=DOCK) as (app, pilot):
        shown = "\n".join(
            "".join(s.text for s in strip)
            for strip in app.screen._compositor.render_strips()
        )
        assert "The view is 2D." in shown
        row = control._row(0).enabled
        await pilot.click(row, offset=(row.label_width, 0))
        assert control.planes[0]["enabled"] is True
        state["blocked"] = ""
        control.refresh()
        await pilot.pause()
        await pilot.click(row, offset=(row.label_width, 0))
        assert control.planes[0]["enabled"] is False
