"""The "Clipping planes" control on both toolkits.

The control sends ``ClippingPlanesUpdateEvent`` and follows
``ClippingPlanesChangedEvent``.
"""

from __future__ import annotations

import itertools
from uuid import uuid4

import numpy as np
import pytest

from cellier.controller import CellierController
from cellier.data import PointsMemoryStore
from cellier.gui._clipping_planes import (
    CLIPPING_PLANES_TITLE,
    ClippingPlaneGizmoTarget,
    depth_of,
    facing_of,
    get_clipping_plane_gizmo_data,
    get_clipping_planes_data_from_visual,
    is_outside,
    planes_from_rows,
    position_at,
    position_range,
    rows_from_planes,
)
from cellier.transform import Axis, DataCoordinateSystem
from cellier.visuals import ClippingPlane
from tests._terminal_case import TERMINAL, act_on_plane, gizmo_states

_SERIALS = itertools.count(1)
_QTBOT: list = []


@pytest.fixture(autouse=True)
def _own_qt_controls(qtbot):
    """Give every Qt control a test builds to ``qtbot``, which closes it."""
    _QTBOT.append(qtbot)
    yield
    _QTBOT.clear()


@pytest.fixture
def controller(qtbot):
    controller = CellierController(gui="offscreen")
    yield controller
    controller.close()


def _add_points(controller, names="zyx", name="points"):
    system = DataCoordinateSystem(
        name="data",
        datastore_id=uuid4(),
        axes=tuple(Axis(name=n, axis_type="space") for n in names),
    )
    highs = {"t": 9.0, "c": 1.0, "z": 10.0, "y": 20.0, "x": 40.0}
    positions = np.array(
        [[0.0] * len(names), [highs[n] for n in names]], dtype=np.float32
    )
    store = PointsMemoryStore(positions=positions, data_coordinate_systems=[system])
    scene = controller.add_scene(displayed_axes=("z", "y", "x"), name=f"scene-{name}")
    visual = controller.add_points(data=store, scene_id=scene.id, name=name)
    return visual, store


def _make(toolkit, visual_ids, visual, store):
    data = get_clipping_planes_data_from_visual(visual, store)
    if toolkit == "qt":
        from cellier.gui.qt.visuals import QtClippingPlanesControls

        control = QtClippingPlanesControls(visual_ids, **data)
        _QTBOT[-1].addWidget(control.widget)
        return control
    if toolkit == "terminal":
        from cellier.gui.terminal.visuals import TerminalClippingPlanesControls

        return TerminalClippingPlanesControls(visual_ids, **data)
    from cellier.gui.anywidget.visuals import AnywidgetClippingPlanesControls

    return AnywidgetClippingPlanesControls(visual_ids, **data)


def _act(widget, action, index=None, value=None) -> None:
    """Do one thing as a user would.

    ``"position"`` puts the plane at position *value*.  A control shows and
    sends the depth into the box, which differs from the position by a
    constant, so it is done as the depth of that position.
    """
    if action == "position":
        described = widget.editor.describe()[index]
        action = "depth"
        value = value - described["position"] + described["depth"]
    if hasattr(widget, "comm"):  # anywidget: what the front end sends
        widget.edit = {
            "action": action,
            "index": index,
            "value": value,
            "serial": next(_SERIALS),
        }
        return
    if hasattr(widget, "_list"):
        act_on_plane(widget, action, index, value)
        return
    if action == "add":
        widget._add.click()
        return
    row = widget._row(index)
    if action == "remove":
        row.remove.click()
    elif action == "flip":
        row.flip.click()
    elif action == "gizmo":
        assert row.gizmo.isChecked() != value
        row.gizmo.click()
    elif action == "enabled":
        row.enabled.setChecked(value)
    elif action == "facing":
        row.facing[tuple(value)].click()
    elif action == "depth":
        row.position.setValue(value)
    elif action == "component":
        row.components[value[0]].setValue(value[1])
    elif action == "outline":
        row.outline.enabled.setChecked(value)
    elif action == "outline_color":
        _pick_colour(row, value)


def _pick_colour(row, colour) -> None:
    """Choose *colour* in a Qt row's colour dialog; ``None`` cancels it."""
    from qtpy.QtGui import QColor
    from qtpy.QtWidgets import QColorDialog

    original = QColorDialog.getColor
    QColorDialog.getColor = staticmethod(
        lambda *args, **kwargs: QColor() if colour is None else QColor(colour)
    )
    try:
        row.outline.color.click()
    finally:
        QColorDialog.getColor = original


def _outline_shown(widget, index) -> tuple[bool, str]:
    """``(ticked, #rrggbb)`` as the row shows them."""
    if hasattr(widget, "comm"):
        row = widget.rows[index]
        return bool(row["outline"]["enabled"]), row["outline_hex"]
    row = widget._row(index)
    if hasattr(widget, "_list"):
        return row.outline.value, row.outline_color.value
    return row.outline.enabled.isChecked(), row.outline.hex


def _set_normal(widget, index, normal) -> None:
    """Enter *normal* one entry at a time, as a user would."""
    for axis, entry in enumerate(normal):
        _act(widget, "component", index, [axis, entry])


def _n_rows(widget) -> int:
    if hasattr(widget, "_list"):
        return len(widget._list.planes)
    return len(widget.rows) if hasattr(widget, "comm") else len(widget._rows)


# -- the toolkit-free half ------------------------------------------------------


def test_rows_and_planes_convert_both_ways():
    system = uuid4()
    first, second = str(uuid4()), str(uuid4())
    rows = [
        {"id": first, "enabled": True, "normal": [0.0, 0.0, 2.0], "position": 12.0},
        {"id": second, "enabled": False, "normal": [1.0, 1.0, 0.0], "position": -3.0},
    ]
    planes = planes_from_rows(rows, system)
    assert planes[0].plane.offset == 24.0  # position times the normal's length
    assert planes[1].enabled is False
    assert [str(plane.id) for plane in planes] == [first, second]
    back = rows_from_planes(planes)
    for row, expected in zip(back, rows):
        assert row["id"] == expected["id"]
        assert row["enabled"] == expected["enabled"]
        assert row["normal"] == expected["normal"]
        assert row["position"] == pytest.approx(expected["position"])


def test_a_row_without_an_id_makes_a_plane_with_a_new_one():
    rows = [{"enabled": True, "normal": [0.0, 0.0, 1.0], "position": 1.0}]
    first = planes_from_rows(rows, uuid4())
    second = planes_from_rows(rows, first[0].plane.coordinate_system)
    assert first[0].id != second[0].id


def test_the_position_range_is_the_box_projected_on_the_normal():
    bounds = [[0, 10], [0, 20], [0, 40]]
    assert position_range([0, 0, 1], bounds) == (0.0, 40.0)
    assert position_range([0, 0, -2], bounds) == (-40.0, 0.0)
    low, high = position_range([0, 1, 1], bounds)
    assert (low, high) == pytest.approx((0.0, 60 / np.sqrt(2)))


#: A box that does not start at the coordinate origin.
_OFFSET_BOX = [[2, 10], [0, 20], [5, 40]]


@pytest.mark.parametrize(
    ("normal", "near", "far", "span"),
    [
        ([0, 0, 1], 5.0, 40.0, 35.0),
        # Flipped: the same two faces, the other one first.
        ([0, 0, -1], -40.0, -5.0, 35.0),
        # Not a unit normal: the depth is along the unit one.
        ([0, 0, -3], -40.0, -5.0, 35.0),
        ([0, 1, 1], 5 / np.sqrt(2), 60 / np.sqrt(2), 55 / np.sqrt(2)),
    ],
)
def test_the_depth_is_0_on_the_near_face_and_the_span_on_the_far_one(
    normal, near, far, span
):
    assert depth_of(near, normal, _OFFSET_BOX) == pytest.approx((0.0, span))
    assert depth_of(far, normal, _OFFSET_BOX) == pytest.approx((span, span))
    assert position_at(0.0, normal, _OFFSET_BOX) == pytest.approx(near)
    assert position_at(span, normal, _OFFSET_BOX) == pytest.approx(far)


def test_a_depth_and_its_position_convert_both_ways():
    normal = [1, -2, 0.5]
    for depth in (-4.0, 0.0, 3.25, 100.0):
        position = position_at(depth, normal, _OFFSET_BOX)
        assert depth_of(position, normal, _OFFSET_BOX)[0] == pytest.approx(depth)


def test_a_flip_mirrors_the_depth_in_the_box():
    # The plane x == 12, seen from each side.
    depth, span = depth_of(12.0, [0, 0, 1], _OFFSET_BOX)
    flipped_depth, flipped_span = depth_of(-12.0, [0, 0, -1], _OFFSET_BOX)
    assert (depth, span) == (7.0, 35.0)
    assert (flipped_depth, flipped_span) == (span - depth, span)


def test_the_depth_of_a_zero_normal_has_a_span():
    assert depth_of(0.25, [0, 0, 0], _OFFSET_BOX) == (0.25, 1.0)


def test_a_plane_on_a_face_is_not_outside():
    assert not is_outside(0.0, 35.0)
    assert not is_outside(35.0, 35.0)
    assert not is_outside(17.0, 35.0)
    # The rounding of the sums that put a plane on a face.
    assert not is_outside(-1e-12, 35.0)
    assert not is_outside(35.0 + 1e-12, 35.0)
    assert is_outside(-0.01, 35.0)
    assert is_outside(35.01, 35.0)


def test_the_facing_of_a_normal():
    assert facing_of([0, -3, 0]) == [1, -1]
    assert facing_of([0, 0, 2]) == [2, 1]
    assert facing_of([1, 1, 0]) is None
    assert facing_of([0, 0, 0]) is None


def test_the_control_data_is_read_off_the_store(controller):
    visual, store = _add_points(controller)
    data = get_clipping_planes_data_from_visual(visual, store)
    assert data["axis_names"] == ["z", "y", "x"]
    assert data["bounds"] == [[0.0, 10.0], [0.0, 20.0], [0.0, 40.0]]
    assert data["coordinate_system"] == str(store.data_coordinate_system.id)
    assert data["data_store_id"] == str(store.id)
    assert data["planes"] == []


# -- the control ----------------------------------------------------------------


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_it_adds_moves_toggles_and_removes_planes(controller, toolkit):
    visual, store = _add_points(controller)
    widget = _make(toolkit, [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    system = store.data_coordinate_system

    _act(widget, "add")
    # Across the last axis, through the middle of the data.
    (added,) = visual.clipping_planes
    expected = ClippingPlane.from_point_normal(system, (0, 0, 20), (0, 0, 1))
    assert added.plane == expected.plane
    assert added.enabled is True
    plane_id = added.id
    _act(widget, "position", 0, 5.0)
    assert visual.clipping_planes[0].plane.offset == 5.0
    assert visual.clipping_planes[0].id == plane_id  # an edit keeps the id
    _act(widget, "flip", 0)
    np.testing.assert_array_equal(visual.clipping_planes[0].plane.normal, [0, 0, -1])
    assert visual.clipping_planes[0].plane.offset == -5.0  # the same plane
    _act(widget, "enabled", 0, False)
    assert visual.clipping_planes[0].enabled is False
    assert visual.clipping_planes[0].id == plane_id
    assert _n_rows(widget) == 1  # a disabled plane stays in the list

    _act(widget, "add")
    assert len(visual.clipping_planes) == 2
    _act(widget, "facing", 1, [1, 1])
    np.testing.assert_array_equal(visual.clipping_planes[1].plane.normal, [0, 1, 0])
    _act(widget, "facing", 1, [0, -1])
    np.testing.assert_array_equal(visual.clipping_planes[1].plane.normal, [-1, 0, 0])
    # An oblique normal, an entry at a time; z last, so it is never all zero.
    for axis, entry in ((1, 1.0), (2, 1.0), (0, 0.0)):
        _act(widget, "component", 1, [axis, entry])
    np.testing.assert_array_equal(visual.clipping_planes[1].plane.normal, [0, 1, 1])

    second_id = visual.clipping_planes[1].id
    assert second_id != plane_id
    _act(widget, "remove", 0)
    assert len(visual.clipping_planes) == 1
    assert visual.clipping_planes[0].id == second_id
    assert _n_rows(widget) == 1
    assert widget.error == ""
    widget.close()


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_the_editor_describes_and_sets_the_depth(controller, toolkit):
    visual, store = _add_points(controller)  # x runs from 0 to 40
    widget = _make(toolkit, [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    editor = widget.editor

    _act(widget, "add")  # across x, through the middle
    described = editor.describe()[0]
    assert (described["depth"], described["span"]) == (20.0, 40.0)
    assert described["outside"] is False

    editor.set_depth(0, 10.0)
    assert visual.clipping_planes[0].plane.offset == 10.0
    assert editor.describe()[0]["depth"] == 10.0

    # A flip keeps the plane and mirrors its depth.
    _act(widget, "flip", 0)
    assert visual.clipping_planes[0].plane.offset == -10.0
    described = editor.describe()[0]
    assert (described["position"], described["depth"]) == (-10.0, 30.0)
    assert described["span"] == 40.0
    # Depth 0 is now the face x == 40, the one the normal points away from.
    editor.set_depth(0, 0.0)
    assert visual.clipping_planes[0].plane.offset == -40.0


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_a_plane_outside_the_box_has_a_depth_past_the_span(controller, toolkit):
    visual, store = _add_points(controller)
    widget = _make(toolkit, [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    editor = widget.editor
    _act(widget, "add")

    editor.set_depth(0, 46.0)
    assert visual.clipping_planes[0].plane.offset == 46.0
    described = editor.describe()[0]
    # The span is the box's, not widened to hold the plane.
    assert (described["depth"], described["span"]) == (46.0, 40.0)
    assert described["outside"] is True

    editor.set_depth(0, -3.0)
    described = editor.describe()[0]
    assert (described["depth"], described["span"]) == (-3.0, 40.0)
    assert described["outside"] is True

    editor.set_depth(0, 40.0)
    assert editor.describe()[0]["outside"] is False


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_turning_the_normal_keeps_the_plane_through_the_middle(controller, toolkit):
    visual, store = _add_points(controller)
    widget = _make(toolkit, [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    _act(widget, "facing", 0, [0, 1])
    plane = visual.clipping_planes[0].plane
    # The data's centre is (5, 10, 20); the plane still passes through it.
    assert plane.signed_distance([5.0, 10.0, 20.0]) == pytest.approx(0.0)
    widget.close()


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_a_change_from_elsewhere_is_shown_and_sends_nothing(controller, toolkit):
    visual, store = _add_points(controller)
    widget = _make(toolkit, [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    sent: list = []
    widget.changed.connect(sent.append)
    system = store.data_coordinate_system
    visual.clipping_planes = (
        ClippingPlane.from_point_normal(system, (0, 7, 0), (0, 1, 0)),
        ClippingPlane.from_point_normal(system, (0, 0, 9), (0, 0, 1), enabled=False),
    )
    assert _n_rows(widget) == 2
    assert widget.editor.rows[0]["position"] == 7.0
    assert widget.editor.rows[1]["enabled"] is False
    assert sent == []
    widget.close()


def _qt(controller):
    """A Qt control on points whose x runs from 0 to 40, with one plane."""
    visual, store = _add_points(controller)
    widget = _make("qt", [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")  # across x, through the middle
    return visual, store, widget, widget._row(0)


def test_the_qt_slider_runs_from_one_face_of_the_box_to_the_other(controller):
    visual, _store, _widget, row = _qt(controller)
    assert (row.slider.value(), row.position.value()) == (500, 20.0)
    row.slider.setValue(0)
    assert visual.clipping_planes[0].plane.offset == 0.0
    row.slider.setValue(row.slider.maximum())
    assert visual.clipping_planes[0].plane.offset == 40.0
    assert row.position.value() == 40.0
    assert not row.outside

    # Flipped, the slider runs the other way: along the new normal.
    row.flip.click()
    assert (row.slider.value(), row.position.value()) == (0, 0.0)
    row.slider.setValue(250)
    np.testing.assert_array_equal(visual.clipping_planes[0].plane.normal, [0, 0, -1])
    assert visual.clipping_planes[0].plane.offset == -30.0  # the plane x == 30
    assert row.position.value() == 10.0


def test_the_qt_number_is_the_depth_and_typing_it_moves_the_plane(controller):
    visual, _store, _widget, row = _qt(controller)
    row.flip.click()
    # The plane x == 20, seen along -x: its position is -20, its depth 20.
    assert visual.clipping_planes[0].plane.offset == -20.0
    assert row.position.value() == 20.0
    row.position.setValue(5.0)
    assert visual.clipping_planes[0].plane.offset == -35.0
    assert row.slider.value() == 125


def test_the_qt_row_marks_a_plane_outside_the_box(controller):
    visual, store, widget, row = _qt(controller)
    usual = row.position.toolTip()
    assert row.slider.toolTip() == usual != ""

    # Moved from elsewhere (a gizmo, code) to 6 past the far face.
    visual.clipping_planes = (
        ClippingPlane.from_point_normal(
            store.data_coordinate_system, (0, 0, 46), (0, 0, 1)
        ),
    )
    assert row.outside
    assert row.slider.value() == row.slider.maximum()  # pinned
    assert row.position.value() == 46.0  # the true depth
    assert row.position.font().italic()
    assert row.position.toolTip().startswith("The plane is outside")
    assert widget.editor.describe()[0]["span"] == 40.0

    # Before the near face: pinned at the other end, the number negative.
    row.position.setValue(-3.0)
    assert visual.clipping_planes[0].plane.offset == -3.0
    assert (row.slider.value(), row.position.value()) == (0, -3.0)
    assert row.outside

    # Touching the slider brings the plane back inside.
    row.slider.setValue(100)
    assert visual.clipping_planes[0].plane.offset == 4.0
    assert not row.outside
    assert not row.position.font().italic()
    assert row.position.toolTip() == usual


def test_the_qt_row_labels_the_normal_with_the_stores_axis_names(controller):
    visual, store = _add_points(controller, names="tzyx")
    widget = _make("qt", [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    row = widget._row(0)
    assert [button.text() for button in row.facing.values()] == [
        "+t",
        "-t",
        "+z",
        "-z",
        "+y",
        "-y",
        "+x",
        "-x",
    ]
    assert len(row.components) == 4
    assert [c.value() for c in row.components] == [0.0, 0.0, 0.0, 1.0]


def test_the_qt_facing_buttons_set_the_axis_and_the_kept_side(controller):
    visual, store = _add_points(controller)
    widget = _make("qt", [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    row = widget._row(0)

    def checked():
        return [key for key, button in row.facing.items() if button.isChecked()]

    assert checked() == [(2, 1)]
    row.facing[(1, -1)].click()
    np.testing.assert_array_equal(visual.clipping_planes[0].plane.normal, [0, -1, 0])
    assert checked() == [(1, -1)]
    # The plane turned in place: it still passes through the data's centre.
    centre = [5.0, 10.0, 20.0]
    assert visual.clipping_planes[0].plane.signed_distance(centre) == pytest.approx(0)
    # A second click on the shown button changes nothing and stays checked.
    row.facing[(1, -1)].click()
    assert checked() == [(1, -1)]
    # An oblique normal lies along no axis.
    row.components[2].setValue(0.5)
    np.testing.assert_array_equal(visual.clipping_planes[0].plane.normal, [0, -1, 0.5])
    assert checked() == []
    assert facing_of([0, -1, 0.5]) is None


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_a_zeroed_normal_is_refused_with_a_reason(controller, toolkit):
    visual, store = _add_points(controller)
    widget = _make(toolkit, [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    before = visual.clipping_planes
    _act(widget, "component", 0, [2, 0.0])
    assert visual.clipping_planes == before
    assert "zero" in widget.error
    if toolkit == "qt":  # the entry is put back
        assert widget._row(0).components[2].value() == 1.0
    elif toolkit == "terminal":
        assert widget._row(0).normal.value == [0.0, 0.0, 1.0]
    else:
        assert widget.rows[0]["normal"] == [0.0, 0.0, 1.0]
    _act(widget, "component", 0, [1, 2.0])
    assert widget.error == ""
    widget.close()


def test_the_anywidget_front_end_sends_the_depth(controller):
    visual, store = _add_points(controller)  # x runs from 0 to 40
    widget = _make("anywidget", [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    _act(widget, "flip", 0)
    # Along -x, depth 5 is the plane x == 35.
    _act(widget, "depth", 0, 5.0)
    assert visual.clipping_planes[0].plane.offset == -35.0
    assert (widget.rows[0]["depth"], widget.rows[0]["span"]) == (5.0, 40.0)
    # Past the far face: the row says so, and its span is still the box's.
    _act(widget, "depth", 0, 46.0)
    assert visual.clipping_planes[0].plane.offset == 6.0
    assert widget.rows[0]["outside"] is True
    assert (widget.rows[0]["depth"], widget.rows[0]["span"]) == (46.0, 40.0)
    widget.close()


def test_the_anywidget_no_longer_takes_a_position(controller):
    """The action a front end from before the depth would send."""
    visual, store = _add_points(controller)
    widget = _make("anywidget", [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    before = visual.clipping_planes
    widget.edit = {"action": "position", "index": 0, "value": 5.0, "serial": 9999}
    assert visual.clipping_planes == before
    widget.close()


def test_the_anywidget_ignores_a_malformed_edit(controller):
    visual, store = _add_points(controller)
    widget = _make("anywidget", [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    before = visual.clipping_planes
    for value in (None, [7, 1], ["x", 1], [1]):
        _act(widget, "facing", 0, value)
        _act(widget, "component", 0, value)
    assert visual.clipping_planes == before
    widget.close()


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
async def test_the_position_range_follows_the_stores_extent(controller, toolkit):
    from cellier.convenience import ClippingPlanesControl
    from cellier.convenience.layout._shared import appearance_specs
    from tests.convenience._controls_lists import panel

    visual, store = _add_points(controller)
    controller.add_canvas(scene_id=controller.get_visual_scene_id(visual.id))
    config = panel("points", None, ClippingPlanesControl())
    spec = next(
        spec
        for spec in appearance_specs(visual, config, store).specs
        if spec.kind == "clipping_planes"
    )
    if toolkit == "qt":
        from cellier.convenience.gui._appearance_widgets_qt import QT_BUILDERS

        widget = QT_BUILDERS["clipping_planes"](spec, [visual.id], controller)
        _QTBOT[-1].addWidget(widget.widget)
    elif toolkit == "terminal":
        from cellier.convenience.gui._appearance_widgets_terminal import (
            TERMINAL_BUILDERS,
        )

        widget = TERMINAL_BUILDERS["clipping_planes"](spec, [visual.id], controller)
    else:
        from cellier.convenience.gui._appearance_widgets import ANYWIDGET_BUILDERS

        widget = ANYWIDGET_BUILDERS["clipping_planes"](spec, [visual.id], controller)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    described = widget.editor.describe()[0]
    assert (described["depth"], described["span"]) == (20.0, 40.0)

    sent: list = []
    widget.changed.connect(sent.append)
    store.positions = np.array([[0, 0, 0], [10, 20, 80]], dtype=np.float32)
    described = widget.editor.describe()[0]
    # The plane stayed at x == 20, in a box now twice as deep.
    assert (described["depth"], described["span"]) == (20.0, 80.0)
    assert sent == []  # the plane did not move
    widget.close()


def test_a_moved_plane_keeps_its_row_widgets(controller):
    """A slider must not be destroyed while it is dragged."""
    visual, store = _add_points(controller)
    widget = _make("qt", [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    slider = widget._row(0).slider
    for step in (100, 400, 900):
        slider.setValue(step)
        assert widget._row(0).slider is slider
        assert visual.clipping_planes[0].plane.offset == pytest.approx(40 * step / 1000)


def test_the_anywidget_sends_one_update_for_an_edit_delivered_twice(controller):
    """marimo delivers a front-end edit twice."""
    visual, store = _add_points(controller)
    widget = _make("anywidget", [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    sent: list = []
    widget.changed.connect(sent.append)
    _act(widget, "position", 0, 5.0)
    _act(widget, "position", 0, 5.0)
    assert len(sent) == 1
    # What the front end draws a row from.
    assert widget.rows[0]["facing"] == [2, 1]
    assert (widget.rows[0]["depth"], widget.rows[0]["span"]) == (5.0, 40.0)
    assert widget.rows[0]["outside"] is False
    assert "low" not in widget.rows[0] and "high" not in widget.rows[0]
    assert widget.axis_names == ["z", "y", "x"]
    widget.close()


def test_the_anywidget_puts_back_rows_a_host_overwrites(controller):
    """marimo sends the whole state with an edit, stale ``rows`` included.

    Found in a browser: a flipped plane kept its old normal and range on
    screen because the front end's copy of ``rows`` came back with the edit.
    """
    visual, store = _add_points(controller)
    widget = _make("anywidget", [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    stale = [dict(row) for row in widget.rows]
    _act(widget, "flip", 0)
    flipped = [dict(row) for row in widget.rows]
    assert flipped[0]["normal"] == [0.0, 0.0, -1.0]

    widget.rows = stale  # what the host writes after the edit
    assert widget.rows == flipped
    widget.error = "left over"
    assert widget.error == ""
    np.testing.assert_array_equal(visual.clipping_planes[0].plane.normal, [0, 0, -1])
    widget.close()


def test_a_group_control_edits_every_visual(controller):
    first, store = _add_points(controller, name="a")
    scene = controller.add_scene(displayed_axes=("y", "x"), name="second view")
    second = controller.add_points(data=store, scene_id=scene.id, name="b")
    widget = _make("qt", [first.id, second.id], first, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    assert first.clipping_planes == second.clipping_planes
    assert len(first.clipping_planes) == 1


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_a_control_for_five_axes(controller, toolkit):
    visual, store = _add_points(controller, names="tczyx")
    widget = _make(toolkit, [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    np.testing.assert_array_equal(
        visual.clipping_planes[0].plane.normal, [0, 0, 0, 0, 1]
    )
    # An oblique normal over z, y and x: t and c are not constrained.
    _set_normal(widget, 0, [0, 0, 1, 1, 1])
    assert widget.error == ""
    described = widget.editor.describe()[0]
    assert described["normal"] == [0.0, 0.0, 1.0, 1.0, 1.0]
    assert described["facing"] is None
    assert described["span"] == pytest.approx((10 + 20 + 40) / np.sqrt(3))
    widget.close()


def test_both_toolkits_carry_the_shared_title():
    from cellier.gui.anywidget.visuals import AnywidgetClippingPlanesControls
    from cellier.gui.qt.visuals import QtClippingPlanesControls

    assert QtClippingPlanesControls.DEFAULT_TITLE == CLIPPING_PLANES_TITLE
    assert AnywidgetClippingPlanesControls.DEFAULT_TITLE == "Clipping planes"


# -- the panel ------------------------------------------------------------------


def test_the_panel_offers_it_only_when_asked(controller):
    from cellier.convenience import ClippingPlanesControl
    from cellier.convenience.layout._shared import appearance_specs
    from tests.convenience._controls_lists import panel

    visual, store = _add_points(controller)

    def kinds(config):
        return [spec.kind for spec in appearance_specs(visual, config, store).specs]

    assert "clipping_planes" not in kinds(panel("points"))
    asked = panel("points", None, ClippingPlanesControl())
    assert "clipping_planes" in kinds(asked)
    spec = next(
        spec
        for spec in appearance_specs(visual, asked, store).specs
        if spec.kind == "clipping_planes"
    )
    assert spec.title == "Clipping planes"
    assert spec.values == get_clipping_planes_data_from_visual(visual, store)


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_the_panel_builders_make_the_control(controller, toolkit):
    from cellier.convenience import ClippingPlanesControl
    from cellier.convenience.layout._shared import appearance_specs
    from tests.convenience._controls_lists import panel

    visual, store = _add_points(controller)
    controller.add_canvas(scene_id=controller.get_visual_scene_id(visual.id))
    visual.clipping_planes = (
        ClippingPlane.from_point_normal(
            store.data_coordinate_system, (0, 0, 9), (0, 0, 1)
        ),
    )
    config = panel("points", None, ClippingPlanesControl())
    spec = next(
        spec
        for spec in appearance_specs(visual, config, store).specs
        if spec.kind == "clipping_planes"
    )
    if toolkit == "qt":
        from cellier.convenience.gui._appearance_widgets_qt import QT_BUILDERS

        widget = QT_BUILDERS["clipping_planes"](spec, [visual.id], controller)
        _QTBOT[-1].addWidget(widget.widget)
    elif toolkit == "terminal":
        from cellier.convenience.gui._appearance_widgets_terminal import (
            TERMINAL_BUILDERS,
        )

        widget = TERMINAL_BUILDERS["clipping_planes"](spec, [visual.id], controller)
    else:
        from cellier.convenience.gui._appearance_widgets import ANYWIDGET_BUILDERS

        widget = ANYWIDGET_BUILDERS["clipping_planes"](spec, [visual.id], controller)
    assert _n_rows(widget) == 1
    assert widget.editor.rows[0]["position"] == 9.0


# -- the gizmo toggle -----------------------------------------------------------


def _gizmo_scene(controller, names="zyx"):
    """A points visual with two planes in a scene that has a 3D canvas."""
    visual, store = _add_points(controller, names)
    scene_id = controller.get_visual_scene_id(visual.id)
    controller.add_canvas(scene_id=scene_id)
    system = store.data_coordinate_system
    point, normal = [0.0] * len(names), [0.0] * len(names)
    normal[-1] = 1.0
    planes = []
    for x in (9.0, 20.0):
        point[-1] = x
        planes.append(ClippingPlane.from_point_normal(system, point, normal))
    visual.clipping_planes = tuple(planes)
    return visual, store, controller.get_canvas_ids(scene_id)[0]


def _make_wired(toolkit, controller, visual, store, visual_ids=None):
    """The control with its gizmo on *visual* in the scene's canvas, wired."""
    (canvas_id,) = controller.get_canvas_ids(controller.get_visual_scene_id(visual.id))
    data = {
        **get_clipping_planes_data_from_visual(visual, store),
        **get_clipping_plane_gizmo_data(controller, visual.id, canvas_id),
    }
    visual_ids = visual.id if visual_ids is None else visual_ids
    if toolkit == "qt":
        from cellier.gui.qt.visuals import QtClippingPlanesControls

        control = QtClippingPlanesControls(visual_ids, **data)
        _QTBOT[-1].addWidget(control.widget)
    elif toolkit == "terminal":
        from cellier.gui.terminal.visuals import TerminalClippingPlanesControls

        control = TerminalClippingPlanesControls(visual_ids, **data)
    else:
        from cellier.gui.anywidget.visuals import AnywidgetClippingPlanesControls

        control = AnywidgetClippingPlanesControls(visual_ids, **data)
    controller.connect_widget(control, subscription_specs=control.subscription_specs())
    return control


def _gizmo_states(widget) -> list[tuple[bool, str]]:
    """``(on, why blocked)`` of each row's toggle, as drawn."""
    if hasattr(widget, "comm"):
        return [(row["gizmo"], row["gizmo_blocked"]) for row in widget.rows]
    if hasattr(widget, "_list"):
        return gizmo_states(widget)
    return [
        (
            row.gizmo.isChecked(),
            "" if row.gizmo.isEnabled() else row.gizmo.toolTip(),
        )
        for row in widget._rows
    ]


def test_the_gizmo_data_is_for_the_visual_and_canvas_named(controller):
    visual, store, canvas_id = _gizmo_scene(controller)
    scene_id = controller.get_visual_scene_id(visual.id)
    first, second = visual.clipping_planes

    data = get_clipping_plane_gizmo_data(controller, visual.id, canvas_id)
    assert set(data) == {"gizmo_target", "gizmo_plane", "gizmo_blocked"}
    assert data["gizmo_target"] == ClippingPlaneGizmoTarget(
        visual_id=visual.id, canvas_id=canvas_id, scene_id=scene_id
    )
    assert data["gizmo_plane"] is None
    assert data["gizmo_blocked"](str(first.id)) == ""

    # The plane that has the canvas's gizmo now, if it is this visual's.
    controller.add_clipping_plane_gizmo(visual.id, canvas_id, second.id)
    data = get_clipping_plane_gizmo_data(controller, visual.id, canvas_id)
    assert data["gizmo_plane"] == str(second.id)
    other = controller.add_points(data=store, scene_id=scene_id, name="other")
    data = get_clipping_plane_gizmo_data(controller, other.id, canvas_id)
    assert data["gizmo_plane"] is None


def test_the_gizmo_data_refuses_ids_that_do_not_go_together(controller):
    visual, _store, canvas_id = _gizmo_scene(controller)
    with pytest.raises(KeyError):
        get_clipping_plane_gizmo_data(controller, uuid4(), canvas_id)
    with pytest.raises(KeyError):
        get_clipping_plane_gizmo_data(controller, visual.id, uuid4())

    # A canvas of another scene.
    elsewhere = controller.add_scene(displayed_axes=("z", "y", "x"), name="elsewhere")
    controller.add_canvas(scene_id=elsewhere.id)
    (other_canvas,) = controller.get_canvas_ids(elsewhere.id)
    with pytest.raises(ValueError, match="does not show scene"):
        get_clipping_plane_gizmo_data(controller, visual.id, other_canvas)

    # A scene with no canvas has nothing to name: there is no lazy binding.
    bare, _ = _add_points(controller, name="bare")
    assert controller.get_canvas_ids(controller.get_visual_scene_id(bare.id)) == []


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_the_gizmo_target_must_be_one_of_the_controls_visuals(controller, toolkit):
    visual, store, _canvas_id = _gizmo_scene(controller)
    scene_id = controller.get_visual_scene_id(visual.id)
    other = controller.add_points(data=store, scene_id=scene_id, name="other")
    with pytest.raises(ValueError, match="not one of the visuals"):
        _make_wired(toolkit, controller, visual, store, visual_ids=[other.id])
    # One of a group is fine: the control edits both, the gizmo edits one.
    widget = _make_wired(toolkit, controller, visual, store, [other.id, visual.id])
    assert widget.editor.has_gizmo


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_a_control_given_no_gizmo_target_draws_no_toggle(controller, toolkit):
    visual, store = _add_points(controller)
    widget = _make(toolkit, visual.id, visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "add")
    assert not widget.editor.has_gizmo
    if toolkit == "qt":
        assert widget._row(0).gizmo.isHidden()
    elif toolkit == "terminal":
        assert "Gizmo" not in widget._row(0).buttons.buttons
    else:
        assert "gizmo" not in widget.rows[0]
        _act(widget, "gizmo", 0, True)  # ignored
    assert controller._plane_gizmos == {}


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_the_toggle_puts_the_gizmo_on_one_plane_at_a_time(controller, toolkit):
    visual, store, canvas_id = _gizmo_scene(controller)
    widget = _make_wired(toolkit, controller, visual, store)
    first, second = visual.clipping_planes
    assert _gizmo_states(widget) == [(False, ""), (False, "")]

    _act(widget, "gizmo", 0, True)
    assert controller.get_plane_gizmo(canvas_id).plane_id == first.id
    assert _gizmo_states(widget) == [(True, ""), (False, "")]

    # The other row: the canvas's one gizmo moves there.
    _act(widget, "gizmo", 1, True)
    assert controller.get_plane_gizmo(canvas_id).plane_id == second.id
    assert _gizmo_states(widget) == [(False, ""), (True, "")]

    _act(widget, "gizmo", 1, False)
    assert controller.get_plane_gizmo(canvas_id) is None
    assert _gizmo_states(widget) == [(False, ""), (False, "")]
    assert widget.error == ""


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_the_toggle_follows_a_gizmo_opened_and_closed_elsewhere(controller, toolkit):
    visual, store, canvas_id = _gizmo_scene(controller)
    widget = _make_wired(toolkit, controller, visual, store)
    first, second = visual.clipping_planes

    session = controller.add_clipping_plane_gizmo(visual.id, canvas_id, second.id)
    assert _gizmo_states(widget) == [(False, ""), (True, "")]
    # A control built now starts from the gizmo there is.
    late = _make_wired(toolkit, controller, visual, store)
    assert _gizmo_states(late) == [(False, ""), (True, "")]

    # Its plane is removed: the session ends itself and the toggle clears.
    _act(widget, "remove", 1)
    assert session.closed
    assert _gizmo_states(widget) == [(False, "")]
    assert _gizmo_states(late) == [(False, "")]

    # A disabled plane can have one, and keeps it when toggled.
    _act(widget, "enabled", 0, False)
    _act(widget, "gizmo", 0, True)
    _act(widget, "enabled", 0, True)
    assert controller.get_plane_gizmo(canvas_id).plane_id == first.id
    assert _gizmo_states(widget) == [(True, "")]


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_two_controls_on_one_canvas_share_the_gizmo(controller, toolkit):
    visual, store, canvas_id = _gizmo_scene(controller)
    scene_id = controller.get_visual_scene_id(visual.id)
    other = controller.add_points(data=store, scene_id=scene_id, name="other")
    other.clipping_planes = (
        ClippingPlane.from_point_normal(
            store.data_coordinate_system, (0, 0, 30), (0, 0, 1)
        ),
    )
    a = _make_wired(toolkit, controller, visual, store)
    b = _make_wired(toolkit, controller, other, store)

    _act(a, "gizmo", 0, True)
    _act(b, "gizmo", 0, True)
    assert controller.get_plane_gizmo(canvas_id).visual_id == other.id
    assert _gizmo_states(a) == [(False, ""), (False, "")]
    assert _gizmo_states(b) == [(True, "")]


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
async def test_the_toggle_is_blocked_in_2d_with_the_reason(controller, toolkit):
    visual, store, canvas_id = _gizmo_scene(controller)
    widget = _make_wired(toolkit, controller, visual, store)
    scene = controller.get_scene(controller.get_visual_scene_id(visual.id))
    _act(widget, "gizmo", 0, True)

    scene.dims.selection.displayed_axes = (1, 2)
    assert controller.get_plane_gizmo(canvas_id) is None
    states = _gizmo_states(widget)
    assert [on for on, _ in states] == [False, False]
    assert all("2D" in why for _, why in states)

    scene.dims.selection.displayed_axes = (0, 1, 2)
    assert _gizmo_states(widget) == [(False, ""), (False, "")]


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
async def test_a_plane_tilted_on_a_hidden_axis_is_blocked(controller, toolkit):
    visual, store, _canvas_id = _gizmo_scene(controller, "tzyx")
    widget = _make_wired(toolkit, controller, visual, store)
    assert _gizmo_states(widget) == [(False, ""), (False, "")]
    _act(widget, "component", 0, [0, 0.5])  # a component on t
    (on, why), untouched = _gizmo_states(widget)
    assert not on
    assert "component on t" in why
    assert untouched == (False, "")


async def test_a_refused_request_shows_its_reason_and_leaves_the_toggle_off(controller):
    visual, store, canvas_id = _gizmo_scene(controller)
    widget = _make_wired("anywidget", controller, visual, store)
    scene = controller.get_scene(controller.get_visual_scene_id(visual.id))
    # The front end has not drawn the block yet and sends the click anyway.
    scene.dims.selection.displayed_axes = (1, 2)
    _act(widget, "gizmo", 0, True)
    assert controller.get_plane_gizmo(canvas_id) is None
    assert "3D canvas" in widget.error
    assert not widget.rows[0]["gizmo"]


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_the_panel_builders_give_the_control_its_gizmo(controller, toolkit):
    from cellier.convenience import ClippingPlanesControl
    from cellier.convenience.layout._shared import appearance_specs
    from tests.convenience._controls_lists import panel

    visual, store, canvas_id = _gizmo_scene(controller)
    config = panel("points", None, ClippingPlanesControl())
    spec = next(
        spec
        for spec in appearance_specs(visual, config, store).specs
        if spec.kind == "clipping_planes"
    )
    if toolkit == "qt":
        from cellier.convenience.gui._appearance_widgets_qt import QT_BUILDERS

        builder = QT_BUILDERS["clipping_planes"]
    elif toolkit == "terminal":
        from cellier.convenience.gui._appearance_widgets_terminal import (
            TERMINAL_BUILDERS,
        )

        builder = TERMINAL_BUILDERS["clipping_planes"]
    else:
        from cellier.convenience.gui._appearance_widgets import ANYWIDGET_BUILDERS

        builder = ANYWIDGET_BUILDERS["clipping_planes"]
    # The builder selects nothing: with no target named there is no toggle.
    assert not builder(spec, [visual.id], controller).editor.has_gizmo

    widget = builder(spec, [visual.id], controller, (visual.id, canvas_id))
    if toolkit == "qt":
        _QTBOT[-1].addWidget(widget.widget)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    assert widget.editor.has_gizmo
    _act(widget, "gizmo", 1, True)
    assert controller.get_plane_gizmo(canvas_id) is not None
    assert _gizmo_states(widget) == [(False, ""), (True, "")]


def test_the_explicit_api_is_exported_from_cellier_gui():
    """What a hand-built control is made from needs no private import."""
    import cellier.gui as gui
    from cellier.gui import _clipping_planes

    for name in (
        "ClippingPlaneGizmoTarget",
        "get_axis_bounds_from_store",
        "get_clipping_plane_gizmo_data",
        "get_clipping_planes_data_from_visual",
    ):
        assert name in gui.__all__
        assert getattr(gui, name) is getattr(_clipping_planes, name)


# -- a plane's outline ----------------------------------------------------------


def _outlined_plane():
    from cellier.transform import Axis, CoordinateSystem
    from cellier.visuals import ClippingPlane, PlaneOutline

    system = CoordinateSystem(
        name="data", axes=tuple(Axis(name=n, axis_type="space") for n in "zyx")
    )
    outline = PlaneOutline(enabled=True, color=(1.0, 0.0, 0.0, 1.0), width=3.0)
    plane = ClippingPlane.from_point_normal(
        system, (4, 0, 0), (1, 0, 0), outline=outline
    )
    return system, plane, outline


def test_a_row_carries_its_plane_s_outline_both_ways():
    system, plane, outline = _outlined_plane()
    rows = rows_from_planes([plane])
    assert rows[0]["outline"] == {
        "enabled": True,
        "color": [1.0, 0.0, 0.0, 1.0],
        "width": 3.0,
    }
    assert planes_from_rows(rows, system.id)[0].outline == outline
    # A row with no outline entry is a plane with none.
    del rows[0]["outline"]
    assert planes_from_rows(rows, system.id)[0].outline.enabled is False


def test_an_edit_of_a_row_keeps_the_plane_s_outline():
    """The front ends have no control for an outline yet and may send a row
    back without one: the plane keeps the outline it has."""
    from cellier.gui._clipping_planes import ClippingPlanesEditor

    system, plane, outline = _outlined_plane()
    sent: list = []
    editor = ClippingPlanesEditor(
        visual_ids=[uuid4()],
        coordinate_system=system.id,
        axis_names=["z", "y", "x"],
        bounds=[[0, 10], [0, 10], [0, 10]],
        planes=rows_from_planes([plane]),
        source_id=uuid4(),
        emit=sent.append,
        show=lambda rows, error: None,
    )
    editor.set_position(0, 6.0)
    assert sent[-1].clipping_planes[0].outline == outline
    assert sent[-1].clipping_planes[0].id == plane.id

    bare = [{k: v for k, v in row.items() if k != "outline"} for row in editor.rows]
    bare[0]["enabled"] = False
    editor.set_rows(bare)
    assert sent[-1].clipping_planes[0].enabled is False
    assert sent[-1].clipping_planes[0].outline == outline


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_a_row_draws_and_colours_its_plane_s_outline(controller, toolkit):
    """A box and a colour per row."""
    from cellier.visuals import PlaneOutline

    visual, store = _add_points(controller)
    faint = PlaneOutline(color=(1.0, 1.0, 1.0, 0.5), width=5.0)
    plane = ClippingPlane.from_point_normal(
        store.data_coordinate_system, (0, 0, 20), (0, 0, 1), outline=faint
    )
    controller.set_clipping_planes(visual.id, (plane,))
    widget = _make(toolkit, [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    assert _outline_shown(widget, 0) == (False, "#ffffff")

    _act(widget, "outline", 0, True)
    assert visual.clipping_planes[0].outline.enabled is True
    assert visual.clipping_planes[0].id == plane.id

    _act(widget, "outline_color", 0, "#ff8000")
    outline = visual.clipping_planes[0].outline
    # The alpha and the width, which the row has no entry for, are kept.
    assert outline.color == pytest.approx((1.0, 128 / 255, 0.0, 0.5))
    assert outline.width == 5.0
    assert outline.enabled is True
    assert _outline_shown(widget, 0) == (True, "#ff8000")
    assert visual.clipping_planes[0].plane == plane.plane  # it did not move

    # A move from the control keeps the outline.
    _act(widget, "position", 0, 5.0)
    assert visual.clipping_planes[0].plane.offset == 5.0
    assert visual.clipping_planes[0].outline == outline

    _act(widget, "outline", 0, False)
    assert visual.clipping_planes[0].outline.enabled is False
    assert visual.clipping_planes[0].outline.color == pytest.approx(outline.color)
    assert widget.error == ""
    widget.close()


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_an_outline_set_from_code_is_shown_and_sends_nothing(controller, toolkit):
    from cellier.visuals import PlaneOutline

    visual, store = _add_points(controller)
    plane = ClippingPlane.from_point_normal(
        store.data_coordinate_system, (0, 0, 20), (0, 0, 1)
    )
    controller.set_clipping_planes(visual.id, (plane,))
    widget = _make(toolkit, [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    updates: list = []
    widget.changed.connect(updates.append)

    green = PlaneOutline(enabled=True, color=(0.0, 1.0, 0.0, 1.0))
    controller.set_clipping_planes(
        visual.id, (plane.model_copy(update={"outline": green}),)
    )
    assert _outline_shown(widget, 0) == (True, "#00ff00")
    assert updates == []
    widget.close()


def test_a_cancelled_colour_dialog_changes_nothing(controller):
    visual, store = _add_points(controller)
    plane = ClippingPlane.from_point_normal(
        store.data_coordinate_system, (0, 0, 20), (0, 0, 1)
    )
    controller.set_clipping_planes(visual.id, (plane,))
    widget = _make("qt", [visual.id], visual, store)
    controller.connect_widget(widget, subscription_specs=widget.subscription_specs())
    _act(widget, "outline_color", 0, None)
    assert visual.clipping_planes == (plane,)
    widget.close()


def test_outline_colours_convert_between_a_picker_and_a_plane():
    from cellier.gui._clipping_planes import (
        outline_color,
        outline_hex,
        with_outline_field,
    )

    assert outline_hex({"color": [1.0, 0.5, 0.0, 0.25]}) == "#ff8000"
    assert outline_hex(None) == "#ffffff"
    assert outline_color("#ff8000", alpha=0.25) == pytest.approx(
        [1.0, 128 / 255, 0.0, 0.25]
    )
    assert outline_color((0.1, 0.2, 0.3), alpha=0.5) == [0.1, 0.2, 0.3, 0.5]
    assert outline_color((0.1, 0.2, 0.3, 0.9), alpha=0.5) == [0.1, 0.2, 0.3, 0.9]
    for bad in ("red", "#12345", "#gggggg", (1.0, 0.0)):
        with pytest.raises(ValueError, match="colour"):
            outline_color(bad)
    entry = with_outline_field({"color": [0, 0, 0, 0.5], "width": 4.0}, color="#ffffff")
    assert entry == {"enabled": False, "color": [1.0, 1.0, 1.0, 0.5], "width": 4.0}
    with pytest.raises(ValueError):
        with_outline_field(None, color=(2.0, 0.0, 0.0))
