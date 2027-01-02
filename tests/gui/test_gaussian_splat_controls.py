"""The Gaussian splat control, on every toolkit.

The rows, what they show and what an edit does are decided once, in
``cellier.gui._gaussian_splat_controls``; each toolkit draws them.
``gaussian_splat.js`` is run in Qt's JS engine against a fake DOM.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from uuid import uuid4

import numpy as np
import pytest

from cellier.convenience import OrthoViewer, Viewer
from cellier.convenience.gui._controls_config import (
    BoundingBoxControl,
    ClippingPlanesControl,
    DatasetInfoControl,
    GaussianSplatControl,
    LevelOfDetailControl,
    LoadingConfigControl,
    LoadingIndicator,
    PickingControl,
)
from cellier.convenience.layout._shared import appearance_targets
from cellier.convenience.layout._walk import build_appearance_widgets
from cellier.data import build_levels
from cellier.events import GaussianSplatContrastFitUpdateEvent
from cellier.gui._gaussian_splat_controls import (
    CAMERA_MOTIONS,
    CHANNEL_FIELDS,
    COLOR_MODES,
    DEPTH_PROJECTIONS,
    GAUSSIAN_SPLAT_FIELDS,
    HIGHLIGHT_MODES,
    HIGHLIGHT_SHAPES,
    SHARED_FIELDS,
    TRANSPARENCY_MODES,
    GaussianSplatControlsModel,
    decimals_for,
    limits_bounds,
)
from cellier.visuals import (
    GaussianSplatBox,
    GaussianSplatChannelAppearance,
    GaussianSplatHighlight,
    GaussianSplatSphere,
    MultiscaleGaussianSplatAppearance,
    MultiscaleGaussianSplatVisual,
)
from tests._terminal_case import TERMINAL, edit_row
from tests.data._gaussian_splat import COLOR, colored, declaration, table

WORLD = [("round", "time"), ("z", "space"), ("y", "space"), ("x", "space")]
EVERY = list(GAUSSIAN_SPLAT_FIELDS)


def _store(colors: bool = True):
    if not colors:
        return build_levels(table(400), None, **declaration())
    return build_levels(colored(400), None, **declaration(color=COLOR))


def _channels() -> dict[int, GaussianSplatChannelAppearance]:
    return {
        0: GaussianSplatChannelAppearance(contrast_limits=(0.0, 0.5), color="magenta"),
        1: GaussianSplatChannelAppearance(contrast_limits=(0.0, 2.0), color="#00ff66"),
    }


@pytest.fixture(params=["qt", "anywidget", TERMINAL])
def gui(request):
    if request.param == "qt":
        request.getfixturevalue("qtbot")
    elif request.param == "anywidget":
        pytest.importorskip("anywidget")
    return request.param


@pytest.fixture
def made():
    """Viewers to close."""
    viewers = []
    yield viewers
    for viewer in viewers:
        viewer.controller.close()


def _build(viewer):
    """The widgets of a viewer's first visual."""
    from cellier.convenience._backend import backend_for

    (target,) = appearance_targets(viewer)
    return build_appearance_widgets(
        target.visual,
        target.config,
        viewer.controller,
        target.visual_ids,
        backend=backend_for(viewer.gui),
    )


def _control(gui, made, *, displayed=("y", "x"), fields=EVERY, **kwargs):
    """``(viewer, visual, control)`` of a viewer with only that control."""
    options = kwargs.pop("options", {})
    data = kwargs.pop("store", None) or _store()
    viewer = Viewer(WORLD, displayed_axes=displayed, gui=gui)
    made.append(viewer)
    visual = viewer.add_gaussian_splat_multiscale(
        data,
        kwargs.pop("channels", None) or _channels(),
        controls=[GaussianSplatControl(fields=fields, **options)],
        **kwargs,
    )
    (control,) = _build(viewer)
    return viewer, visual, control


def _shown(gui, control) -> dict:
    """What the widget itself shows, by row."""
    if gui == "anywidget":
        return dict(control.state["values"])
    if gui == "terminal":
        return _shown_in_terminal(control)
    out = {}
    for row in control.editor.rows:
        widget = control.input(row.id)
        if row.kind == "bool":
            out[row.id] = widget.isChecked()
        elif row.kind == "choice":
            out[row.id] = widget.currentText()
        elif row.kind == "slider":
            out[row.id] = widget.value()
        elif row.kind == "range":
            out[row.id] = list(widget.value())
        elif row.kind == "numbers":
            out[row.id] = [spin.value() for spin in widget.spins]
        elif row.kind == "color":
            out[row.id] = widget.text()
    return out


def _shown_in_terminal(control) -> dict:
    out = {}
    for row in control.editor.rows:
        if row.kind == "button":
            continue
        value = control.input(row.id).value
        if row.kind in ("range", "numbers"):
            value = [value] if len(row.labels) == 1 else list(value)
        out[row.id] = value
    return out


def _hidden(gui, control) -> set[str]:
    if gui == "anywidget":
        return set(control.state["hidden"])
    return {row.id for row in control.editor.rows if not control.row_shown(row.id)}


_serial = iter(range(1, 10_000))


def _edit_in_terminal(kind: str, row, value) -> None:
    from cellier.gui.terminal._row import NumberRow

    if kind == "button":
        row.action_press()
    elif kind == "color":
        row.choose(value)
    elif kind == "range":
        row.show(value)
        row.send(row._on_change, value)
    elif kind == "numbers" and not isinstance(row, NumberRow):
        for at in range(len(value)):
            row.active = at
            row._set(value[at])
    else:
        edit_row(row, value[0] if kind == "numbers" else value)


def _edit(gui, control, row: str, value=None) -> None:
    """An edit made in the widget."""
    if gui == "anywidget":
        control.edit = {"row": row, "value": value, "serial": next(_serial)}
        return
    kind = next(r.kind for r in control.editor.rows if r.id == row)
    widget = control.input(row)
    if gui == "terminal":
        _edit_in_terminal(kind, widget, value)
        return
    if kind == "bool":
        widget.setChecked(value)
    elif kind == "choice":
        widget.setCurrentText(value)
    elif kind in ("slider", "range"):
        widget.setValue(value)
    elif kind == "numbers":
        for spin, v in zip(widget.spins, value, strict=True):
            spin.setValue(v)
    elif kind == "button":
        widget.click()
    else:
        # A native dialog asks for the colour.
        control.editor.edit(row, value)


# ---------------------------------------------------------------------------
# The vocabulary
# ---------------------------------------------------------------------------


def _choices(model, field):
    return get_args(model.model_fields[field].annotation)


def test_the_choices_are_the_models():
    assert COLOR_MODES == _choices(MultiscaleGaussianSplatAppearance, "color_mode")
    assert TRANSPARENCY_MODES == _choices(
        MultiscaleGaussianSplatAppearance, "transparency_mode"
    )
    assert DEPTH_PROJECTIONS == _choices(
        MultiscaleGaussianSplatAppearance, "depth_projection"
    )
    assert CAMERA_MOTIONS == _choices(
        MultiscaleGaussianSplatAppearance, "camera_motion"
    )
    assert HIGHLIGHT_MODES == _choices(GaussianSplatHighlight, "mode")
    kinds = [_choices(m, "kind")[0] for m in (GaussianSplatSphere, GaussianSplatBox)]
    assert HIGHLIGHT_SHAPES == ("none", *kinds)


def test_the_fields_are_the_models():
    assert set(SHARED_FIELDS) <= set(MultiscaleGaussianSplatAppearance.model_fields)
    names = {name.removeprefix("channel_") for name in CHANNEL_FIELDS}
    assert names == set(GaussianSplatChannelAppearance.model_fields)
    assert len(set(GAUSSIAN_SPLAT_FIELDS)) == len(GAUSSIAN_SPLAT_FIELDS)
    assert "highlight" in MultiscaleGaussianSplatVisual.model_fields


@pytest.mark.parametrize(
    ("scale", "decimals"), [(1.0, 3), (0.02, 5), (5000.0, 0), (0.0, 2), (1e-30, 12)]
)
def test_decimals_show_a_thousandth(scale, decimals):
    assert decimals_for(scale) == decimals


@pytest.mark.parametrize(
    ("limits", "bounds"),
    [((0.0, 2.0), (0.0, 4.0)), ((1.0, 2.0), (0.0, 4.0)), ((-3.0, -1.0), (-3.0, 0.0))],
)
def test_the_bounds_hold_the_limits(limits, bounds):
    assert limits_bounds(limits) == bounds


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


def _model(fields=EVERY, highlight=None, **kwargs):
    store = _store()
    visual = MultiscaleGaussianSplatVisual(
        name="v",
        data_store_id=str(store.id),
        channels=_channels(),
        highlight=highlight,
    )
    return GaussianSplatControlsModel(visual, store, fields=fields, **kwargs)


def test_an_unknown_field_is_refused():
    with pytest.raises(ValueError, match="nonsense"):
        _model(["visible", "nonsense"])


def test_the_rows_are_those_named_in_a_fixed_order():
    model = _model(["opacity", "visible", "color"])
    assert [row.id for row in model.rows()] == [
        "visible",
        "channel.0.color",
        "channel.0.opacity",
        "channel.1.color",
        "channel.1.opacity",
    ]
    # Every row with a value, and no value without a row.
    model = _model()
    ids = {row.id for row in model.rows() if row.kind != "button"}
    assert ids == set(model.values)


def test_channel_names_come_from_the_store_unless_given():
    sections = [row.section for row in _model(["color"]).rows()]
    assert sections == ["a", "b"]
    model = _model(["color"], channel_labels={1: "lamin"})
    assert [row.section for row in model.rows()] == ["a", "lamin"]


def test_contrast_bounds_and_decimals():
    rows = {r.id: r for r in _model(["contrast_limits"]).rows()}
    row = rows["channel.0.contrast_limits"]
    assert (row.low, row.high, row.decimals) == (0.0, 1.0, 3)
    model = _model(["contrast_limits"], limits_range=(0.0, 1.5), decimals=1)
    rows = {r.id: r for r in model.rows()}
    assert rows["channel.0.contrast_limits"].high == 1.5
    assert rows["channel.0.contrast_limits"].decimals == 1
    # Limits outside the given range are still shown.
    assert rows["channel.1.contrast_limits"].high == 2.0


SPHERE = GaussianSplatHighlight(
    shape=GaussianSplatSphere(center=(1.0, 2.0, 3.0), radius=50.0),
    color="#ffffff",
    contrast_limits=(0.0, 1.0),
)
BOX = GaussianSplatHighlight(
    shape=GaussianSplatBox(low=(0.0, 1.0, 2.0), high=(10.0, 21.0, 32.0)),
    mode="keep",
)


@pytest.mark.parametrize("highlight", [None, SPHERE, BOX], ids=["none", "sphere", "b"])
def test_the_highlight_rows_describe_the_highlight(highlight):
    assert _model(highlight=highlight).highlight() == highlight


@pytest.mark.parametrize(
    ("highlight", "shown"),
    [
        (None, {"shape"}),
        (SPHERE, {"shape", "mode", "color", "contrast_limits", "center", "radius"}),
        (BOX, {"shape", "mode", "center", "half_size"}),
    ],
    ids=["none", "sphere", "box"],
)
def test_only_the_highlight_rows_that_mean_something_are_shown(highlight, shown):
    model = _model(["highlight"], highlight)
    hidden = set(model.hidden([]))
    ids = {row.id for row in model.rows()} - hidden
    assert ids == {f"highlight.{name}" for name in shown}


def test_a_2d_store_has_no_depth_row():
    from cellier.data import ChannelColumn
    from tests.data._gaussian_splat import space

    columns = ("x", "y", "sigma_x", "sigma_y", "channel")
    source = {name: values for name, values in table(50).items() if name in columns}
    store = build_levels(
        source,
        None,
        axes=(space("y"), space("x")),
        channel=ChannelColumn("channel", names=("a", "b")),
    )
    visual = MultiscaleGaussianSplatVisual(
        name="v", data_store_id=str(store.id), channels=_channels()
    )
    model = GaussianSplatControlsModel(visual, store, fields=EVERY)
    ids = [row.id for row in model.rows()]
    assert "depth_projection" not in ids
    assert len(model.values["extra_sigma"]) == 2


# ---------------------------------------------------------------------------
# In a viewer, on every toolkit
# ---------------------------------------------------------------------------


def test_the_control_starts_with_the_visuals_values(gui, made):
    _, _, control = _control(gui, made, highlight=SPHERE)
    shown = _shown(gui, control)
    assert shown["visible"] is True
    assert shown["depth_projection"] == "full"
    assert shown["extra_sigma"] == [0.0, 0.0, 0.0]
    assert shown["channel.0.color"] == "#ff00ff"
    assert shown["channel.1.contrast_limits"] == pytest.approx([0.0, 2.0])
    assert shown["highlight.shape"] == "sphere"
    assert shown["highlight.center"] == [1.0, 2.0, 3.0]
    assert shown["highlight.radius"] == [50.0]


ONLY_3D = {
    "transparency_mode",
    "depth_weight",
    "depth_test",
    "depth_falloff",
    "camera_motion",
}


@pytest.mark.parametrize(
    ("displayed", "hidden"),
    [
        (("y", "x"), ONLY_3D),
        # The weight is hidden while the localizations add light.
        (("z", "y", "x"), {"depth_projection", "depth_weight"}),
    ],
)
def test_rows_for_the_other_dimension_are_hidden(gui, made, displayed, hidden):
    _, _, control = _control(
        gui, made, displayed=displayed, fields=["visible", *SHARED_FIELDS[1:]]
    )
    assert _hidden(gui, control) == hidden


def test_the_rows_follow_the_viewer_between_2d_and_3d(gui, made):
    viewer, _, control = _control(gui, made, fields=list(SHARED_FIELDS))
    viewer.set_displayed_dimensions(("z", "y", "x"))
    assert _hidden(gui, control) == {"depth_projection", "depth_weight"}
    viewer.set_displayed_dimensions(("y", "x"))
    assert "depth_test" in _hidden(gui, control)


@pytest.mark.parametrize(
    ("row", "value", "field", "expected"),
    [
        ("visible", False, "visible", False),
        ("color_mode", "vertex", "color_mode", "vertex"),
        ("transparency_mode", "weighted_blend", "transparency_mode", "weighted_blend"),
        ("depth_weight", 7.5, "depth_weight", 7.5),
        ("depth_projection", "slab", "depth_projection", "slab"),
        ("extra_sigma", [1.0, 2.0, 3.0], "extra_sigma", (1.0, 2.0, 3.0)),
        ("depth_test", False, "depth_test", False),
        ("depth_falloff", 1.5, "depth_falloff", 1.5),
        ("camera_motion", "coarse", "camera_motion", "coarse"),
    ],
)
def test_a_shared_edit_reaches_the_visual(gui, made, row, value, field, expected):
    _, visual, control = _control(gui, made, fields=list(SHARED_FIELDS))
    _edit(gui, control, row, value)
    assert getattr(visual.appearance, field) == expected
    assert control.error == ""
    assert _shown(gui, control)[row] == value


COLOR_ROWS = {"channel.0.color", "channel.1.color"}


def test_the_channel_colours_are_hidden_while_splats_have_their_own(gui, made):
    _, visual, control = _control(gui, made, fields=["color_mode", *CHANNEL_FIELDS])
    assert _hidden(gui, control) == set()
    _edit(gui, control, "color_mode", "vertex")
    assert _hidden(gui, control) == COLOR_ROWS
    # And after a change from outside.
    visual.appearance.color_mode = "uniform"
    assert _hidden(gui, control) == set()
    assert _shown(gui, control)["color_mode"] == "uniform"


def test_the_channel_colours_are_hidden_without_a_row_for_the_mode(gui, made):
    _, visual, control = _control(
        gui,
        made,
        fields=["color", "opacity"],
        appearance=MultiscaleGaussianSplatAppearance(color_mode="vertex"),
    )
    assert _hidden(gui, control) == COLOR_ROWS
    visual.appearance.color_mode = "uniform"
    assert _hidden(gui, control) == set()


def test_the_depth_weight_is_shown_where_it_means_something(gui, made):
    fields = ["transparency_mode", "depth_weight"]
    viewer, visual, control = _control(
        gui, made, displayed=("z", "y", "x"), fields=fields
    )
    assert _hidden(gui, control) == {"depth_weight"}
    _edit(gui, control, "transparency_mode", "weighted_blend")
    assert _hidden(gui, control) == set()
    viewer.set_displayed_dimensions(("y", "x"))
    assert _hidden(gui, control) == set(fields)
    viewer.set_displayed_dimensions(("z", "y", "x"))
    assert _hidden(gui, control) == set()
    # And after a change from outside.
    visual.appearance.transparency_mode = "add"
    assert _hidden(gui, control) == {"depth_weight"}
    visual.appearance.depth_weight = 2.0
    assert _shown(gui, control) == {"transparency_mode": "add", "depth_weight": 2.0}


def test_the_depth_weight_follows_the_mode_without_a_row_for_it(gui, made):
    appearance = MultiscaleGaussianSplatAppearance(transparency_mode="weighted_blend")
    _, visual, control = _control(
        gui,
        made,
        displayed=("z", "y", "x"),
        fields=["depth_weight"],
        appearance=appearance,
    )
    assert _hidden(gui, control) == set()
    visual.appearance.transparency_mode = "add"
    assert _hidden(gui, control) == {"depth_weight"}


def test_the_slider_ends_where_the_depth_weight_does():
    row = next(r for r in _model().rows() if r.id == "depth_weight")
    MultiscaleGaussianSplatAppearance(depth_weight=row.low)
    MultiscaleGaussianSplatAppearance(depth_weight=row.high)
    with pytest.raises(ValueError):
        MultiscaleGaussianSplatAppearance(depth_weight=row.high + 0.1)


def test_a_store_without_colours_has_no_row_for_the_mode(gui, made):
    _, _, control = _control(gui, made, store=_store(colors=False))
    assert "color_mode" not in _shown(gui, control)
    assert "color_mode" not in {row.id for row in control.editor.rows}


def test_a_colour_edit_keeps_the_alpha(gui, made):
    channels = _channels()
    channels[0].color = "#ff00ff80"
    _, visual, control = _control(
        gui,
        made,
        fields=["color", "highlight"],
        channels=channels,
        highlight=SPHERE.model_copy(update={"color": "#ffffff40"}),
    )
    assert _shown(gui, control)["channel.0.color"] == "#ff00ff"
    _edit(gui, control, "channel.0.color", "#123456")
    assert visual.channels[0].color == "#12345680"
    _edit(gui, control, "channel.1.color", "#123456")
    assert visual.channels[1].color == "#123456"
    _edit(gui, control, "highlight.radius", [40.0])
    assert visual.highlight.color == "#ffffff40"
    _edit(gui, control, "highlight.color", "#ffff00")
    assert visual.highlight.color == "#ffff0040"
    # An alpha set from outside is the one that is kept.
    visual.channels[0].color = "red"
    _edit(gui, control, "channel.0.color", "#abcdef")
    assert visual.channels[0].color == "#abcdef"


def test_an_extra_sigma_of_zeros_is_none(gui, made):
    _, visual, control = _control(
        gui,
        made,
        fields=["extra_sigma"],
        appearance=MultiscaleGaussianSplatAppearance(extra_sigma=(1.0, 0.0, 0.0)),
    )
    _edit(gui, control, "extra_sigma", [0.0, 0.0, 0.0])
    assert visual.appearance.extra_sigma is None


@pytest.mark.parametrize(
    ("row", "value", "field", "expected"),
    [
        ("channel.0.visible", False, "visible", False),
        ("channel.0.color", "#123456", "color", "#123456"),
        ("channel.0.contrast_limits", [0.1, 0.4], "contrast_limits", (0.1, 0.4)),
        ("channel.0.opacity", 0.25, "opacity", 0.25),
    ],
)
def test_a_channel_edit_reaches_that_channel(gui, made, row, value, field, expected):
    _, visual, control = _control(gui, made, fields=list(CHANNEL_FIELDS))
    other = getattr(visual.channels[1], field)
    _edit(gui, control, row, value)
    got = getattr(visual.channels[0], field)
    assert got == (pytest.approx(expected) if field == "contrast_limits" else expected)
    assert getattr(visual.channels[1], field) == other


def test_highlight_edits_make_the_highlight(gui, made):
    _, visual, control = _control(gui, made, fields=["highlight"])
    _edit(gui, control, "highlight.shape", "sphere")
    assert visual.highlight.shape.kind == "sphere"
    _edit(gui, control, "highlight.center", [1.0, 2.0, 3.0])
    _edit(gui, control, "highlight.radius", [40.0])
    _edit(gui, control, "highlight.color", "#ffff00")
    assert visual.highlight == GaussianSplatHighlight(
        shape=GaussianSplatSphere(center=(1.0, 2.0, 3.0), radius=40.0),
        color="#ffff00",
        contrast_limits=visual.highlight.contrast_limits,
    )
    _edit(gui, control, "highlight.shape", "box")
    _edit(gui, control, "highlight.half_size", [1.0, 2.0, 3.0])
    _edit(gui, control, "highlight.mode", "keep")
    assert visual.highlight == GaussianSplatHighlight(
        shape=GaussianSplatBox(low=(0.0, 0.0, 0.0), high=(2.0, 4.0, 6.0)), mode="keep"
    )
    assert "highlight.color" in _hidden(gui, control)
    _edit(gui, control, "highlight.shape", "none")
    assert visual.highlight is None


def test_changes_from_outside_are_shown(gui, made):
    viewer, visual, control = _control(gui, made)
    visual.appearance.extra_sigma = (0.0, 4.0, 5.0)
    visual.appearance.visible = False
    visual.channels[0].color = "cyan"
    visual.channels[1].contrast_limits = (1.0, 10.0)
    viewer.controller.set_gaussian_splat_highlight(visual.id, SPHERE)
    shown = _shown(gui, control)
    assert shown["extra_sigma"] == [0.0, 4.0, 5.0]
    assert shown["visible"] is False
    assert shown["channel.0.color"] == "#00ffff"
    # The slider's bounds have followed the limits.
    assert shown["channel.1.contrast_limits"] == pytest.approx([1.0, 10.0])
    assert shown["highlight.radius"] == [50.0]


def test_replaced_channels_replace_the_rows(gui, made):
    _, visual, control = _control(gui, made, fields=["color"])
    visual.channels = {1: _channels()[1]}
    assert list(_shown(gui, control)) == ["channel.1.color"]
    _edit(gui, control, "channel.1.color", "#abcdef")
    assert visual.channels[1].color == "#abcdef"


def test_a_refused_edit_is_undone_and_explained(gui, made):
    """Showing a second channel is one too many here."""
    from cellier.visuals import MultiscaleGaussianSplatRenderConfig

    channels = _channels()
    channels[1].visible = False
    viewer = Viewer(WORLD, displayed_axes=("y", "x"), gui=gui)
    made.append(viewer)
    visual = viewer.add_gaussian_splat_multiscale(
        _store(),
        channels,
        controls=[GaussianSplatControl(fields=["channel_visible"])],
        render_config=MultiscaleGaussianSplatRenderConfig(max_channels=1),
    )
    (control,) = _build(viewer)
    _edit(gui, control, "channel.1.visible", True)
    assert "max_channels" in control.error
    assert visual.channels[1].visible is False
    assert _shown(gui, control)["channel.1.visible"] is False
    _edit(gui, control, "channel.0.visible", False)
    _edit(gui, control, "channel.1.visible", True)
    assert control.error == ""
    assert visual.channels[1].visible is True


def test_contrast_handles_that_meet_are_not_sent(gui, made):
    _, visual, control = _control(gui, made, fields=["contrast_limits"])
    _edit(gui, control, "channel.0.contrast_limits", [0.4, 0.4])
    assert visual.channels[0].contrast_limits == (0.0, 0.5)
    assert control.error == ""


def test_the_fit_button_asks_for_a_fit(gui, made):
    _, visual, control = _control(
        gui, made, fields=["fit_to_view"], options={"fit_percentile": 90.0}
    )
    sent = []
    control.changed.connect(sent.append)
    _edit(gui, control, "fit_to_view")
    assert sent == [
        GaussianSplatContrastFitUpdateEvent(control.widget_id, (visual.id,), 90.0)
    ]


def test_a_fit_from_the_button_changes_nothing_before_a_frame(gui, made):
    """No canvas has drawn: the limits stay, and nothing is raised."""
    _, visual, control = _control(gui, made, fields=["fit_to_view", "contrast_limits"])
    _edit(gui, control, "fit_to_view")
    assert visual.channels[0].contrast_limits == (0.0, 0.5)


def test_every_control_of_the_kind_can_be_built(gui, made):
    viewer = Viewer(WORLD, displayed_axes=("z", "y", "x"), gui=gui)
    made.append(viewer)
    viewer.add_gaussian_splat_multiscale(
        _store(),
        _channels(),
        controls=[
            GaussianSplatControl(fields=EVERY),
            LevelOfDetailControl(),
            LoadingIndicator(),
            LoadingConfigControl(),
            BoundingBoxControl(),
            ClippingPlanesControl(),
            PickingControl(),
            DatasetInfoControl(),
        ],
    )
    assert len(_build(viewer)) == 8


def test_the_level_of_detail_control_edits_the_visual(gui, made):
    viewer = Viewer(WORLD, displayed_axes=("z", "y", "x"), gui=gui)
    made.append(viewer)
    visual = viewer.add_gaussian_splat_multiscale(
        _store(), _channels(), controls=[LevelOfDetailControl()]
    )
    (control,) = _build(viewer)
    if gui == "qt":
        control._slider.setValue(2.0)
        control._on_slider_released()
    elif gui == "terminal":
        edit_row(control.bias_row, 2.0)
    else:
        control.settled_lod_bias = 2.0
    assert visual.appearance.settled_lod_bias == 2.0


@pytest.mark.parametrize("gui", ["qt"])
def test_the_panels_of_an_ortho_viewer_are_edited_together(gui, made, qtbot):
    viewer = OrthoViewer(WORLD, spatial_axes=("z", "y", "x"), gui=gui)
    made.append(viewer)
    visuals = viewer.add_gaussian_splat_multiscale(
        _store(), _channels(), controls=[GaussianSplatControl(fields=EVERY)]
    )
    visuals = list(visuals.values())
    targets = appearance_targets(viewer)
    assert sorted(i for t in targets for i in t.visual_ids) == sorted(
        v.id for v in visuals
    )
    # The models are copies: one panel's is not another's.
    assert len({id(v.appearance) for v in visuals}) == len(visuals)
    assert len({id(v.channels[0]) for v in visuals}) == len(visuals)
    target = targets[0]
    from cellier.convenience._backend import backend_for

    (control,) = build_appearance_widgets(
        target.visual,
        target.config,
        viewer.controller,
        target.visual_ids,
        backend=backend_for(gui),
    )
    _edit(gui, control, "channel.0.opacity", 0.5)
    group = [v for v in visuals if v.id in target.visual_ids]
    assert group
    assert all(v.channels[0].opacity == 0.5 for v in group)


# ---------------------------------------------------------------------------
# anywidget
# ---------------------------------------------------------------------------


def _bare_anywidget(**kwargs):
    from cellier.gui.anywidget.visuals import AnywidgetGaussianSplatControls

    return AnywidgetGaussianSplatControls(uuid4(), _model(), **kwargs)


def test_the_synced_state_is_plain_json():
    pytest.importorskip("anywidget")
    control = _bare_anywidget()
    assert json.loads(json.dumps(control.state)) == control.state


def test_a_host_that_echoes_the_old_state_does_not_undo_an_edit():
    pytest.importorskip("anywidget")
    control = _bare_anywidget()
    before = json.loads(json.dumps(control.state))
    control.edit = {"row": "visible", "value": False, "serial": 1}
    assert control.state["values"]["visible"] is False
    control.state = before
    assert control.state["values"]["visible"] is False


# ---------------------------------------------------------------------------
# The front end
# ---------------------------------------------------------------------------

_DOM = r"""
Element.prototype.replaceChildren = function () { this.children = []; };
function setTimeout(f) { timers.push(f); return timers.length; }
var timers = [];
function rowOf(id) {
  var out = null;
  (function walk(e) {
    if (e.dataset && e.dataset.row === id) out = e;
    (e.children || []).forEach(walk);
  })(el);
  return out;
}
function clone(v) { return JSON.parse(JSON.stringify(v)); }
function inputs(e, tag) {
  var out = [];
  (function walk(x) {
    if (x.tag === tag) out.push(x);
    (x.children || []).forEach(walk);
  })(e);
  return out;
}
var el = new Element("div");
state = { title: "Gaussian splats", state: clone(STATE), edit: {} };
"""

_SCENARIO = r"""
render({ model: model, el: el });
var out = {};
function edit() { return clone(state.edit); }
function show(change) { var s = clone(STATE); change(s); push("state", s); }

var rows = STATE.rows.map(function (r) { return rowOf(r.id) !== null; });
out.all_built = rows.every(Boolean);
out.hidden = STATE.rows.filter(function (r) {
  return rowOf(r.id).style.display === "none";
}).map(function (r) { return r.id; });

var box = inputs(rowOf("visible"), "input")[0];
box.checked = false; box.fire("change"); out.bool = edit();

var select = inputs(rowOf("depth_projection"), "select")[0];
out.options = select.children.map(function (o) { return o.value; });
select.value = "slab"; select.fire("change"); out.choice = edit();

var color = inputs(rowOf("channel.0.color"), "input")[0];
out.color_shown = color.value;
color.value = "#010203"; color.fire("change"); out.color = edit();

var limits = inputs(rowOf("channel.0.contrast_limits"), "input");
out.limits_shown = [limits[0].value, limits[1].value, limits[1].max].map(Number);
limits[1].value = 0.25; limits[1].fire("input"); out.limits = edit();
// Held: an echo of an older value does not move the thumb.
show(function (s) { s.values["channel.0.contrast_limits"] = [0, 0.3]; });
out.held = Number(limits[1].value);
limits[1].fire("change");
// New bounds are set in place, on the same inputs.
show(function (s) {
  s.values["channel.0.contrast_limits"] = [0, 7];
  s.rows.forEach(function (r) {
    if (r.id === "channel.0.contrast_limits") r.high = 14;
  });
});
out.same_inputs = inputs(rowOf("channel.0.contrast_limits"), "input")[1] === limits[1];
out.new_bounds = [Number(limits[1].value), Number(limits[1].max)];

var center = inputs(rowOf("highlight.center"), "input");
center[1].value = "12.5"; center[1].fire("change"); out.numbers = edit();
center[0].value = ""; center[0].fire("change");
out.unreadable = [edit().serial === out.numbers.serial, center[0].value];

rowOf("fit_to_view").fire("click"); out.button = edit();

show(function (s) { s.error = "no"; s.hidden = []; });
out.error = el.children[2].textContent;
out.none_hidden = STATE.rows.every(function (r) {
  return rowOf(r.id).style.display === "";
});
// A channel gone: the rows are built again.
show(function (s) {
  s.rows = s.rows.filter(function (r) { return r.id.indexOf("channel.1.") !== 0; });
});
out.gone = rowOf("channel.1.color") === null && rowOf("channel.0.color") !== null;
JSON.stringify(out);
"""


def test_the_front_end(qapp):
    QtQml = pytest.importorskip("PySide6.QtQml")
    import cellier.gui.anywidget.visuals as anywidget_visuals
    from tests.gui.test_plane_position_js import FAKE_DOM

    state = dict(_bare_anywidget(displayed_dimensions={uuid4(): 2}).state)
    static = Path(anywidget_visuals.__file__).parent / "static"
    source = (static / "gaussian_splat.js").read_text()
    assert "export default { render };" in source
    source = source.replace("export default { render };", "")
    setup = f"var STATE = {json.dumps(state)};\n"
    # Kept in a name: a value outlives its engine as ``undefined``.
    engine = QtQml.QJSEngine()
    result = engine.evaluate(FAKE_DOM + setup + _DOM + source + _SCENARIO)
    assert not result.isError(), (
        f"line {result.property('lineNumber').toInt()}: {result.toString()}"
    )
    out = json.loads(result.toString())

    assert out["all_built"]
    assert set(out["hidden"]) == set(state["hidden"])
    assert "depth_test" in out["hidden"]

    def sent(name):
        return out[name]["row"], out[name]["value"]

    assert sent("bool") == ("visible", False)
    assert out["options"] == list(DEPTH_PROJECTIONS)
    assert sent("choice") == ("depth_projection", "slab")
    assert out["color_shown"] == "#ff00ff"
    assert sent("color") == ("channel.0.color", "#010203")
    assert out["limits_shown"] == [0.0, 0.5, 1.0]
    assert sent("limits") == ("channel.0.contrast_limits", [0, 0.25])
    assert out["held"] == 0.25
    assert out["same_inputs"]
    assert out["new_bounds"] == [7, 14]
    center = state["values"]["highlight.center"]
    row, value = sent("numbers")
    assert row == "highlight.center"
    assert value[1] == 12.5
    np.testing.assert_allclose(value[0], center[0], atol=1)
    assert out["unreadable"][0]
    assert out["unreadable"][1] != ""
    assert sent("button") == ("fit_to_view", None)
    assert out["error"] == "no"
    assert out["none_hidden"]
    assert out["gone"]


def test_a_panel_without_a_store_shows_no_control():
    from cellier.convenience.layout._shared import _gaussian_splat_specs

    visual = SimpleNamespace()
    item = GaussianSplatControl(fields=["visible"])
    assert _gaussian_splat_specs(item, visual, None, None, []) == []
