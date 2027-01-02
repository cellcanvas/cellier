"""The editors with no toolkit: what they send, show and ignore.

The widgets' own tests cover each editor through both toolkits.  These cover
what a third front end relies on.
"""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from cellier.events import (
    AppearanceChangedEvent,
    AppearanceUpdateEvent,
    ChannelAppearanceUpdateEvent,
    DimsChangedEvent,
    ImageCompositeChangedEvent,
    ImageCompositeUpdateEvent,
)
from cellier.gui._appearance_fields import (
    FieldEditor,
    appearance_field_spec,
    field_widget_class,
)
from cellier.gui._image_controls import ImageControlsEditor, image_control_values
from cellier.gui._overlay_fields import overlay_field_widget_class
from cellier.visuals import ImageVisual, InMemoryImageChannelAppearance


class _Widget:
    """Stands in for a toolkit's widget: records what its editor asks for."""

    def __init__(self, n_visuals: int = 2, refuse: bool = False) -> None:
        self.widget_id = uuid4()
        self.visual_ids = tuple(uuid4() for _ in range(n_visuals))
        self.sent: list = []
        self.calls: list = []
        self.refuse = refuse

    def emit(self, event) -> None:
        if self.refuse:
            raise ValueError("refused")
        self.sent.append(event)

    def show(self, *args) -> None:
        self.calls.append(("show", *args))

    def show_composite(self, composite) -> None:
        self.calls.append(("composite", composite))

    def show_rows(self) -> None:
        self.calls.append(("rows",))


def _field_editor(widget):
    return FieldEditor(
        appearance_field_spec("opacity", "Opacity"),
        widget.visual_ids,
        widget.widget_id,
        widget.emit,
        widget.show,
    )


def _image_editor(widget, *, n_displayed_dimensions=3, scene_ids=()):
    visual = ImageVisual(
        name="image",
        data_store_id="store",
        channel_axis=0,
        channels={i: InMemoryImageChannelAppearance() for i in range(2)},
    )
    values = image_control_values(
        visual,
        fields=["visible", "opacity", "render_mode", "iso_threshold"],
        clim_range=(0.0, 1.0),
    )
    return ImageControlsEditor(
        widget.visual_ids,
        values,
        n_displayed_dimensions,
        scene_ids,
        widget.widget_id,
        widget.emit,
        widget.show,
        widget.show_composite,
        widget.show_rows,
    )


def _opacity_changed(source_id, visual_id, value=0.25):
    return AppearanceChangedEvent(
        source_id=source_id,
        visual_id=visual_id,
        field_name="opacity",
        new_value=value,
        requires_reslice=False,
    )


def test_a_field_edit_goes_to_every_visual():
    widget = _Widget()
    _field_editor(widget).edit(0.5)
    assert [(type(e), e.visual_id, e.value) for e in widget.sent] == [
        (AppearanceUpdateEvent, visual_id, 0.5) for visual_id in widget.visual_ids
    ]


def test_a_field_shows_other_changes_and_not_its_own():
    widget = _Widget()
    editor = _field_editor(widget)
    editor.on_changed(_opacity_changed(widget.widget_id, widget.visual_ids[0]))
    assert widget.calls == []
    editor.on_changed(_opacity_changed(uuid4(), widget.visual_ids[1]))
    assert widget.calls == [("show", 0.25)]


def test_an_editor_does_not_keep_its_widget():
    """A late event for a widget that is gone is dropped."""
    widget = _Widget()
    visual_id = widget.visual_ids[0]
    calls = widget.calls
    editor = FieldEditor(
        appearance_field_spec("opacity", "Opacity"),
        widget.visual_ids,
        widget.widget_id,
        lambda event: None,
        widget.show,
    )
    del widget
    editor.on_changed(_opacity_changed(uuid4(), visual_id))
    assert calls == []


def test_an_image_channel_edit_names_its_channel():
    widget = _Widget()
    _image_editor(widget).edit("channel", "opacity", 0.5, 1)
    assert [(type(e), e.channel_index, e.value) for e in widget.sent] == [
        (ChannelAppearanceUpdateEvent, 1, 0.5)
    ] * 2


def test_a_render_mode_changes_the_rows_of_its_page_only():
    widget = _Widget()
    editor = _image_editor(widget)
    assert not editor.row_shown("single", None, "iso_threshold")
    editor.edit("single", "render_mode", "iso")
    assert widget.calls == [("rows",)]
    assert editor.row_shown("single", None, "iso_threshold")
    assert not editor.row_shown("channel", 0, "iso_threshold")


def test_a_refused_composite_edit_is_shown_as_it_was():
    widget = _Widget(refuse=True)
    with pytest.raises(ValueError, match="refused"):
        _image_editor(widget).set_composite(True)
    assert widget.calls == [("composite", False)]


def test_a_composite_edit_goes_out_and_a_change_is_shown():
    widget = _Widget()
    editor = _image_editor(widget)
    editor.set_composite(True)
    assert [type(e) for e in widget.sent] == [ImageCompositeUpdateEvent] * 2
    assert widget.calls == []
    editor.on_changed(
        ImageCompositeChangedEvent(
            source_id=uuid4(), visual_id=widget.visual_ids[0], composite=False
        )
    )
    assert widget.calls == [("composite", False)]


def test_an_image_follows_its_scenes_between_2d_and_3d():
    widget, scene_id = _Widget(), uuid4()
    editor = _image_editor(widget, scene_ids=[scene_id])
    handler = object()
    specs = editor.subscription_specs(object(), handler)
    assert [s.entity_id for s in specs if s.event_type is DimsChangedEvent] == [
        scene_id
    ]
    state = SimpleNamespace(selection=SimpleNamespace(displayed_axes=(1, 2)))
    event = SimpleNamespace(displayed_axes_changed=True, dims_state=state)
    editor.on_dims_changed(event)
    assert editor.n_displayed_dimensions == 2
    assert widget.calls == [("rows",)]
    editor.on_dims_changed(event)
    assert widget.calls == [("rows",)]


@pytest.mark.parametrize(
    ("lookup", "kind"),
    [(field_widget_class, "opacity"), (overlay_field_widget_class, "visible")],
)
def test_an_unknown_toolkit_is_refused(lookup, kind):
    with pytest.raises(ValueError, match="offscreen"):
        lookup(kind, "offscreen")
