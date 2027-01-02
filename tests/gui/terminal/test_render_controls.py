"""The render-settings controls of the terminal: one visual's, and the panels."""

from __future__ import annotations

from uuid import uuid4

import pytest
from textual.app import App
from textual.containers import Vertical

from cellier.events import (
    PickWriteChangedEvent,
    RenderConfigChangedEvent,
    VisualRenderChangedEvent,
)
from cellier.gui._render_controls import VISUAL_RENDER_CONTROLS, VISUAL_RENDER_TITLES
from cellier.gui.terminal._row import GrowingColumn, NumberRow
from cellier.gui.terminal.render import (
    TerminalAmbientOcclusionControls,
    TerminalLabelsOutlineControls,
    TerminalReduceResolutionControls,
    TerminalTemporalControls,
    TerminalVisualOcclusionControls,
    TerminalVisualOutlineControls,
    TerminalVisualPickingControls,
)
from cellier.render._config import (
    AmbientOcclusionConfig,
    OutlineConfig,
    ReduceCanvasResolutionConfig,
    TemporalAccumulationConfig,
)
from tests._terminal_case import edit_row

PALETTE = OutlineConfig().palette
OUTLINE = {
    "outline.slot": 2,
    "outline.placement": None,
    "default_placement": "inward",
}
LABELS = {
    **OUTLINE,
    "outline_mode": "per_label",
    "outline_selected_labels": {1: 1, 3: 2},
}


def _outline(ids=None, **values):
    ids = ids or [uuid4()]
    return TerminalVisualOutlineControls(ids, {**OUTLINE, **values}, palette=PALETTE)


def _labels(**values):
    return TerminalLabelsOutlineControls(
        [uuid4()], {**LABELS, **values}, palette=PALETTE
    )


_KINDS = {
    "visual_outline": _outline,
    "labels_outline": _labels,
    "visual_occlusion": lambda: TerminalVisualOcclusionControls(
        [uuid4()], {"ambient_occlusion": None}
    ),
    "visual_picking": lambda: TerminalVisualPickingControls(
        [uuid4()], {"pick_write": True}
    ),
}


def _sent(control) -> list:
    sent: list = []
    control.changed.connect(lambda event: sent.append((event.field, event.value)))
    return sent


def _tell(control, field, value, source=None) -> None:
    control._on_visual_render_changed(
        VisualRenderChangedEvent(
            source_id=source or uuid4(),
            visual_id=control._visual_ids[0],
            field_name=field,
            new_value=value,
        )
    )


# -- one visual ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", VISUAL_RENDER_CONTROLS)
def test_it_has_every_field_and_the_title(kind):
    control = _KINDS[kind]()
    fields = {spec.field for spec in VISUAL_RENDER_CONTROLS[kind]}
    assert set(control._appliers) == fields
    assert control.DEFAULT_TITLE == VISUAL_RENDER_TITLES[kind]


def test_an_edit_goes_to_every_visual():
    ids = [uuid4(), uuid4()]
    control = _outline(ids)
    sent: list = []
    control.changed.connect(sent.append)
    edit_row(control.slot_row, "3")
    assert [(event.visual_id, event.value) for event in sent] == [
        (visual_id, 3) for visual_id in ids
    ]
    edit_row(control.slot_row, "off")
    assert sent[-1].value == 0


def test_a_slot_follows_the_model_and_the_palette():
    control = _outline()
    assert control.slot_row.slot == 2
    _tell(control, "outline.slot", 1)
    assert control.slot_row.slot == 1
    _tell(control, "outline.slot", 3, source=control.widget_id)
    assert control.slot_row.slot == 1, "its own echo"

    def palette(section, entries):
        config = OutlineConfig(palette=entries)
        control._on_render_config_changed(
            RenderConfigChangedEvent(
                source_id=uuid4(),
                section=section,
                field_name="palette",
                new_value=entries,
                config=config,
            )
        )

    palette("temporal", [(1, 0, 0, 1)])
    assert len(control.slot_row.choices) == 1 + len(PALETTE)
    palette("outline", [(1, 0, 0, 1), (0, 1, 0, 1)])
    assert control.slot_row.choices == ("off", "1", "2")
    assert control.slot_row._colors == ["#ff0000", "#00ff00"]


def test_auto_says_what_it_comes_to():
    control = _outline()
    sent = _sent(control)
    row = control._widget._pending_children[2]
    assert row.value == "Auto (inward)"
    edit_row(row, "Outward")
    edit_row(row, "Auto (inward)")
    assert sent == [("outline.placement", "outward"), ("outline.placement", None)]


def test_picking_follows_its_own_event():
    control = _KINDS["visual_picking"]()
    sent = _sent(control)
    row = control._widget._pending_children[1]
    event = PickWriteChangedEvent(uuid4(), control._visual_ids[0], False)
    control._on_pick_write_changed(event)
    assert not row.value
    row.action_flip()
    assert sent == [("pick_write", True)]


# -- labels ---------------------------------------------------------------------------


def _modes(control) -> tuple[bool, ...]:
    return (
        control.slot_row.display,
        control.participates_row.display,
        control._labels_part.display,
        control.depth_rows[0].display,
    )


def test_the_labels_rows_follow_the_mode():
    control = _labels()
    assert _modes(control) == (False, True, True, False)
    edit_row(control._widget._pending_children[1], "Whole volume")
    assert _modes(control) == (True, False, False, False)
    _tell(control, "outline_mode", "depth_threshold")
    assert _modes(control) == (True, False, False, True)
    _tell(control, "outline_mode", "per_label")
    assert _modes(control) == (False, True, True, False)


def test_participation_is_slot_one():
    control = _labels(**{"outline.slot": 0})
    sent = _sent(control)
    control.participates_row.action_flip()
    assert sent == [("outline.slot", 1)]


def test_the_depth_range_goes_as_one_value():
    control = _labels(outline_mode="depth_threshold", outline_depth_range=(0.01, 0.06))
    sent = _sent(control)
    start, solid = control.depth_rows
    edit_row(start, 0.1)
    assert sent == [("outline_depth_range", (0.1, 0.1))]
    assert (start.value, solid.value) == (0.1, 0.1)


def _shown_labels(control) -> list:
    return [(row.label_value, row.slot) for row in control.label_rows.items]


def test_the_selected_labels():
    control = _labels()
    sent = _sent(control)
    assert _shown_labels(control) == [(1, 1), (3, 2)]
    control.add_label()
    assert sent[-1] == ("outline_selected_labels", {1: 1, 3: 2, 4: 1})
    edit_row(control.label_rows.items[0], "4")
    control.rename_label(3, 2)
    control.rename_label(4, 1)  # there already
    assert sent[-1][1] == {1: 4, 2: 2, 4: 1}
    control.remove_label(1)
    assert _shown_labels(control) == [(2, 2), (4, 1)]
    _tell(control, "outline_selected_labels", {7: 3})
    assert _shown_labels(control) == [(7, 3)]


class _Alone(App):
    """An app with one widget, and what a row asks of `ViewerApp`."""

    mouse_in_pixels = False

    def __init__(self, widget) -> None:
        super().__init__()
        self._only = widget

    def compose(self):
        yield self._only


async def test_labels_are_edited_with_keys_and_the_mouse():
    control = _labels()
    async with _Alone(control.widget).run_test(size=(40, 20)) as pilot:
        first, _second = control.label_rows.items
        assert first.render_line(0).text.startswith("   Label 1")
        first.focus()
        await pilot.press("1", "2", "enter")
        assert _shown_labels(control) == [(3, 2), (12, 1)]
        row = control.label_rows.items[0]
        cross = row.render_line(0).text.index("\u2715")
        await pilot.click(row, offset=(cross, 0))
        assert _shown_labels(control) == [(12, 1)]
        await pilot.click(control.add_row, offset=(4, 0))
        await pilot.pause()
        assert _shown_labels(control) == [(12, 1), (13, 1)]
        control.label_rows.items[1].focus()
        await pilot.press("right")
        assert _shown_labels(control) == [(12, 1), (13, 2)]
        await pilot.press("delete")
        await pilot.pause()
        assert _shown_labels(control) == [(12, 1)]
        assert len(control.label_rows.children) == 1


async def test_a_growing_column_before_and_after_it_is_mounted():
    column = GrowingColumn(lambda at: NumberRow(str(at), at, print))
    column.set_count(3)
    column.set_count(2)
    async with _Alone(Vertical(column)).run_test() as pilot:
        assert [row.label for row in column.children] == ["0", "1"]
        column.set_count(4)
        await pilot.pause()
        assert [row.label for row in column.children] == ["0", "1", "2", "3"]
        column.set_count(1)
        await pilot.pause()
        assert [row.label for row in column.children] == ["0"]


# -- the panels ------------------------------------------------------------------


def _config_event(panel, config, field=None, value=None):
    return RenderConfigChangedEvent(
        source_id=uuid4(),
        section=panel.section,
        field_name=field,
        new_value=value,
        config=config,
    )


def test_a_panel_sends_and_follows():
    panel = TerminalReduceResolutionControls(ReduceCanvasResolutionConfig())
    sent = _sent(panel)
    edit_row(panel.rows["camera_3d"], True)
    edit_row(panel.rows["pixel_ratio"], 0.5)
    assert sent == [("camera_3d", True), ("pixel_ratio", 0.5)]
    config = ReduceCanvasResolutionConfig(dims=True)
    panel._on_render_config_changed(_config_event(panel, config))
    assert panel.rows["dims"].value
    assert not panel.rows["camera_3d"].value


def test_no_radius_is_the_automatic_one():
    panel = TerminalAmbientOcclusionControls(
        AmbientOcclusionConfig(), effective_radius=lambda: 12.0
    )
    sent = _sent(panel)
    radius, fraction = panel.rows["radius"], panel.rows["auto_radius_fraction"]
    assert panel.auto_row.value
    assert (radius.disabled, fraction.disabled) == (True, False)
    assert radius.high == 48.0
    panel.auto_row.action_flip()
    assert sent == [("radius", 12.0)]
    assert (radius.disabled, fraction.disabled) == (False, True)
    event = _config_event(panel, AmbientOcclusionConfig(), "radius", None)
    panel._on_render_config_changed(event)
    assert panel.auto_row.value
    assert radius.disabled
    assert panel._readouts[0].value == "12 scene units"


async def test_the_state_of_the_average_is_read_by_itself():
    count, resets = [0], []
    panel = TerminalTemporalControls(
        TemporalAccumulationConfig(),
        frame_count=lambda: count[0],
        on_reset=lambda: resets.append(1),
    )
    async with _Alone(panel.widget).run_test() as pilot:
        (readout,) = panel._readouts
        assert readout.value == "restarting"
        count[0] = 12
        await pilot.pause(0.7)
        assert readout.value == "settled (12 frames)"
        await pilot.click(panel.widget.children[-1], offset=(5, 0))
        assert resets == [1]
