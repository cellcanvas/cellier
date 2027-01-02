"""The controls of the terminal: which there are, and the rows they use."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest
from textual.containers import Vertical

from cellier.convenience import AppearanceControls, Viewer
from cellier.convenience._backend import TERMINAL_BACKEND
from cellier.convenience._terminal_host import TextualHost
from cellier.convenience.gui._appearance_widgets_qt import QT_BUILDERS
from cellier.convenience.gui._appearance_widgets_terminal import (
    TERMINAL_BUILDERS,
)
from cellier.convenience.layout._walk import render_dock
from cellier.data._dataset_info import DatasetInfo, MatrixSection, RowSection
from cellier.data.image import ImageMemoryStore
from cellier.gui import image_control_values
from cellier.gui._appearance_fields import APPEARANCE_FIELD_WIDGETS, field_widget_class
from cellier.gui._overlay_fields import (
    OVERLAY_FIELD_WIDGETS,
    overlay_field_widget_class,
)
from cellier.gui._render_controls import RENDER_CONTROLS
from cellier.gui.terminal._choices import (
    ChoiceList,
    ChoiceRow,
    ColormapRow,
    ToggleRow,
)
from cellier.gui.terminal._collapsible_section import TerminalCollapsibleSection
from cellier.gui.terminal._dataset_info import TerminalDatasetInfo, elide
from cellier.gui.terminal._slider import RangeRow, SliderRow
from cellier.gui.terminal.visuals import TerminalImageControls, TerminalOpacitySlider
from cellier.render._config import RenderManagerConfig
from cellier.scene.dims import spatial_axes
from cellier.visuals import ImageVisual, InMemoryImageChannelAppearance
from tests.convenience._controls_lists import panel
from tests.gui.terminal.test_app import _toasts, running


def _text(app, row) -> str:
    """What *row* shows."""
    return row.render_line(0).text.rstrip()


# -- which there are ---------------------------------------------------------------


def test_every_control_of_the_other_toolkits_is_built():
    for kind in APPEARANCE_FIELD_WIDGETS:
        assert field_widget_class(kind, "terminal")
    for kind in OVERLAY_FIELD_WIDGETS:
        assert overlay_field_widget_class(kind, "terminal")
    kinds = set(QT_BUILDERS) - set(APPEARANCE_FIELD_WIDGETS)
    assert set(TERMINAL_BUILDERS) == kinds
    for section in RENDER_CONTROLS:
        config = getattr(RenderManagerConfig(), section)
        assert TERMINAL_BACKEND.render_panel(section, config)


def _image_viewer():
    viewer = Viewer(
        spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="terminal"
    )
    store = ImageMemoryStore(data=np.zeros((4, 8, 8), dtype=np.float32))
    viewer.add_image(store, controls=panel("image"))
    return viewer


# -- rows --------------------------------------------------------------------------


async def test_a_toggle_by_key_and_mouse():
    got = []
    row = ToggleRow("Visible", True, got.append)
    async with running(lambda: Vertical(row)) as (app, pilot):
        assert _text(app, row) == "\u25b8Visible       \u25cf on"
        row.focus()
        await pilot.press("space", "enter")
        await pilot.click(ToggleRow)
        assert got == [False, True, False]
        row.show(True)
        assert got == [False, True, False]


async def test_a_toggle_goes_back_when_it_is_refused():
    def refuse(_value):
        raise ValueError("refused")

    row = ToggleRow("Visible", True, refuse)
    async with running(lambda: Vertical(row)) as (app, pilot):
        row.focus()
        await pilot.press("space")
        assert row.value is True
        assert any("refused" in text for text in _toasts(app))


async def test_a_choice_steps_and_opens_a_list():
    got = []
    row = ChoiceRow("Side", "both", ("both", "front", "back"), got.append)
    async with running(lambda: Vertical(row)) as (app, pilot):
        row.focus()
        await pilot.press("right", "left", "left")
        assert got == ["front", "both", "back"]
        got.clear()

        await pilot.press("enter")
        assert app.screen.query(ChoiceList)
        await pilot.press("up", "enter")
        await pilot.pause()
        assert got == ["front"]
        assert app.focused is row
        assert not app.screen.query(ChoiceList)

        await pilot.press("enter", "up", "escape")
        await pilot.pause()
        assert got == ["front"]
        assert app.focused is row
        assert not app.screen.query(ChoiceList)

        # The arrow right of the longest name.
        await pilot.click(ChoiceRow, offset=(15 + 5 + 3, 0))
        assert got == ["front", "back"]
        await pilot.click(ChoiceRow, offset=(15 + 3, 0))
        await pilot.pause()
        assert app.screen.query(ChoiceList)


async def test_a_list_near_the_bottom_opens_upwards():
    row = ChoiceRow("Side", "a", tuple("abcdefgh"), lambda _value: None)
    filler = Vertical()
    async with running(lambda: Vertical(filler, row)) as (app, pilot):
        row.focus()
        await pilot.press("enter")
        await pilot.pause()
        (opened,) = app.screen.query(ChoiceList)
        # A border round the choices, and no empty lines.
        assert opened.size.height == opened.option_count
        assert opened.region.height == 10
        assert 0 <= opened.region.y
        assert opened.region.bottom <= app.size.height


async def test_a_colormap_shows_its_colors():
    row = ColormapRow("Colormap", "bids:viridis", ("gray", "viridis"), print)
    async with running(lambda: Vertical(row)) as (_app, _pilot):
        assert row.value == "viridis"
        segments = [s for s in row.render_line(0) if "\u2584" in s.text]
        colors = [segment.style.color.name for segment in segments]
        assert len(colors) > 10
        assert colors[0] == "#440154"
        assert colors[-1] == "#fde725"
        row.show("not a colormap")
        assert "not a colormap" in _text(_app, row)


async def test_a_range_moves_the_nearer_handle_and_stops_at_the_other():
    got = []
    row = RangeRow("Contrast", (2.0, 8.0), 0.0, 10.0, got.append, step=1.0)
    async with running(lambda: Vertical(row)) as (_app, pilot):
        row.focus()
        await pilot.press("right")
        await pilot.press("enter", "left")
        assert got == [(3.0, 8.0), (3.0, 7.0)]
        got.clear()
        await pilot.press("1", "enter")
        assert got == [(3.0, 3.0)]  # the upper one, not below the lower one
        got.clear()
        row.show((2.0, 8.0))
        await pilot.click(RangeRow, offset=(16, 0))
        assert len(got) == 1
        assert got[0][0] < 1
        assert got[0][1] == 8.0


async def test_a_slider_that_loads_sends_when_the_mouse_lets_go():
    got = []
    row = SliderRow("Detail", 1.0, 0.0, 5.0, got.append, live=False)
    async with running(lambda: Vertical(row)) as (_app, pilot):
        await pilot.mouse_down(SliderRow, offset=(20, 0))
        await pilot.hover(SliderRow, offset=(30, 0))
        moved = row.value
        assert moved != 1.0
        assert got == []
        await pilot.mouse_up(SliderRow, offset=(30, 0))
        assert got == [row.value]


async def test_a_section_opens_and_closes():
    row = ToggleRow("Visible", True, print)
    section = TerminalCollapsibleSection("nuclei", [row])
    async with running(lambda: Vertical(section.widget)) as (app, pilot):
        title = section.widget.children[0]
        assert "[+] nuclei" in _text(app, title)
        assert row.size.height == 0
        await pilot.click(type(title))
        await pilot.pause()
        assert section.expanded
        assert "[-] nuclei" in _text(app, title)
        assert row.size.height == 1


# -- controls ----------------------------------------------------------------------


async def test_a_closed_control_leaves_the_app():
    control = TerminalOpacitySlider(uuid4())
    async with running(lambda: Vertical(control.widget)) as (app, pilot):
        assert app.screen.query(SliderRow)
        control.close()
        await pilot.pause()
        assert not app.screen.query(SliderRow)


def _channel_values(fields):
    visual = ImageVisual(
        name="image",
        data_store_id="store",
        channel_axis=0,
        channels={0: InMemoryImageChannelAppearance(), 2: _second_channel()},
    )
    return image_control_values(visual, fields=fields, clim_range=(0.0, 1.0))


def _second_channel():
    return InMemoryImageChannelAppearance(clim=(0.2, 0.6))


async def test_the_image_control_shows_the_page_that_is_on():
    control = TerminalImageControls(
        uuid4(), _channel_values(["color_map", "clim", "opacity", "attenuation"])
    )
    emitted = []
    control.changed.connect(emitted.append)
    async with running(lambda: Vertical(control.widget), size=(80, 40)) as (
        _app,
        pilot,
    ):
        single = control.rows[("single", None, "clim")]
        second = control.rows[("channel", 2, "clim")]
        assert second.value == (0.2, 0.6)
        assert not control.composite
        assert (single.size.height, second.size.height) == (1, 0)

        control._composite_row.action_flip()
        await pilot.pause()
        assert control.composite
        assert (single.size.height, second.size.height) == (0, 1)
        assert [event.composite for event in emitted] == [True]


def test_the_dataset_info_elides_the_middle_of_a_path():
    assert elide("/data/a/very/long/path.zarr", 11) == "/data\u2026.zarr"
    assert elide("short", 11) == "short"


async def test_the_dataset_info_shows_rows_and_a_matrix():
    matrix = np.diag([0.25, 1.0])
    info = DatasetInfo(
        sections=[
            RowSection(None, [("Store", "zarr")]),
            MatrixSection("World to data", matrix, ["z", "1"], ["z", "1"]),
        ]
    )
    control = TerminalDatasetInfo.from_info(info)
    control._section.set_expanded(True)
    async with running(lambda: Vertical(control.widget)) as (app, _pilot):
        lines = [
            "".join(segment.text for segment in strip).rstrip()
            for strip in app.screen._compositor.render_strips()
        ]
        shown = [line.strip() for line in lines if line.strip()]
        assert shown[1] == "Store zarr"
        assert shown[2] == "World to data"
        assert shown[3:6] == ["z 1", "z 0.25 0", "1    0 1"]


@pytest.mark.parametrize("field", ["visible", "opacity"])
def test_a_dock_row_edits_the_model(field):
    viewer = _image_viewer()
    closeables = []
    render_dock(AppearanceControls(), viewer, TextualHost(), closeables)
    image = closeables[0].widgets[0]
    (visual,) = viewer.scene.visuals
    if field == "visible":
        image.rows[("shared", None, "visible")].action_flip()
        assert visual.appearance.visible is False
    else:
        image.rows[("single", None, "opacity")]._set(0.25)
        assert visual.single.opacity == 0.25
    viewer.controller.close()
