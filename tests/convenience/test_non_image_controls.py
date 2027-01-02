"""``controls=`` for the non-image visual types.

Every ``add_*`` method takes a ``controls=`` list of control models.

The highest-value tests here are the end-to-end ones: a list naming every
field of a visual type produces a dock containing the expected controls.
That is what proves the vocabulary, the widgets and the plumbing line up --
they are three separate declarations and nothing else checks that they
agree.
"""

from __future__ import annotations

import pytest

from cellier.convenience import AppearanceControls, OrthoViewer, Viewer
from cellier.convenience._backend import ANYWIDGET_BACKEND
from cellier.convenience._hosts import QtLayoutHost
from cellier.convenience.gui._controls_config import (
    FIELD_KINDS,
    BoundingBoxControl,
    DatasetInfoControl,
    FieldControls,
    ImageControl,
    LevelOfDetailControl,
    LoadingIndicator,
    validate_controls,
)
from cellier.convenience.layout._shared import (
    appearance_specs,
    appearance_targets,
)
from cellier.convenience.layout._walk import build_appearance_widgets, render_dock
from cellier.scene.dims import spatial_axes
from cellier.visuals import MultiscaleImageAppearance, MultiscaleImageSingleAppearance
from cellier.visuals._mesh_memory import MeshFlatAppearance, MeshPhongAppearance
from tests.convenience._controls_lists import panel

_PANELS = ("xy", "xz", "yz", "vol")


def _add(viewer, kind, stores, **kwargs):
    """Add one visual of *kind* to *viewer*, forwarding ``controls=``."""
    if kind == "labels":
        return viewer.add_labels(stores["labels"], **kwargs)
    if kind == "mesh":
        return viewer.add_mesh(
            stores["mesh"], appearance=MeshFlatAppearance(), **kwargs
        )
    if kind == "points":
        return viewer.add_points(stores["points"], **kwargs)
    if kind == "lines":
        return viewer.add_lines(stores["lines"], **kwargs)
    if kind == "graph":
        return viewer.add_graph(stores["graph"], **kwargs)
    raise AssertionError(kind)


KINDS = ["labels", "mesh", "points", "lines", "graph"]


def _visual_ids(viewer) -> list:
    """Every visual of *viewer*'s scenes."""
    scenes = viewer.controller._model.scenes.values()
    return [visual.id for scene in scenes for visual in scene.visuals]


@pytest.fixture
def stores(labels_store, mesh_store, points_store, lines_store, graph_store):
    return {
        "labels": labels_store,
        "mesh": mesh_store,
        "points": points_store,
        "lines": lines_store,
        "graph": graph_store,
    }


# ---------------------------------------------------------------------------
# The signatures record the list
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_viewer_add_records_the_list(kind, stores):
    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"))
    config = panel(kind)

    visual = _add(viewer, kind, stores, controls=config)

    assert viewer._controls_configs == {visual.id: config}
    # A copy: editing the caller's list afterwards does not change the dock.
    assert viewer._controls_configs[visual.id] is not config


@pytest.mark.parametrize("kind", KINDS)
def test_viewer_add_with_an_empty_list_records_nothing(kind, stores):
    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"))
    _add(viewer, kind, stores, controls=[])
    assert viewer._controls_configs == {}


@pytest.mark.parametrize("viewer_cls", [Viewer, OrthoViewer])
@pytest.mark.parametrize("kind", KINDS)
def test_a_refused_list_adds_no_visual(viewer_cls, kind, stores):
    """The list is checked before anything is added."""
    kwargs = {"displayed_axes": ("y", "x")} if viewer_cls is Viewer else {}
    viewer = viewer_cls(spatial_axes("z", "y", "x"), **kwargs)

    with pytest.raises(TypeError, match="list the controls to show"):
        _add(viewer, kind, stores, controls=True)
    with pytest.raises(ValueError, match="ImageControl is not available"):
        _add(viewer, kind, stores, controls=[ImageControl(fields=["visible"])])

    assert viewer._controls_configs == {}
    assert _visual_ids(viewer) == []


@pytest.mark.parametrize("kind", KINDS)
def test_viewer_add_without_controls_records_nothing(kind, stores):
    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"))
    _add(viewer, kind, stores)
    assert viewer._controls_configs == {}


@pytest.mark.parametrize("kind", KINDS)
def test_ortho_add_records_the_2d_and_3d_groups(kind, stores):
    ortho = OrthoViewer(spatial_axes("z", "y", "x"))
    config = panel(kind)

    visuals = _add(ortho, kind, stores, controls=config)

    ids_2d = [visuals[key].id for key in ("xy", "xz", "yz")]
    vol_id = visuals["vol"].id
    assert ortho._controls_configs == {ids_2d[0]: config, vol_id: config}
    # One list for both groups: a re-keyed group is followed by identity.
    assert ortho._controls_configs[ids_2d[0]] is ortho._controls_configs[vol_id]
    assert ortho._visual_groups == {ids_2d[0]: ids_2d, vol_id: [vol_id]}


@pytest.mark.parametrize("kind", KINDS)
def test_ortho_add_without_controls_records_nothing(kind, stores):
    ortho = OrthoViewer(spatial_axes("z", "y", "x"))
    _add(ortho, kind, stores)
    assert ortho._controls_configs == {}
    assert ortho._visual_groups == {}


def test_add_labels_multiscale_takes_the_multiscale_controls(multiscale_labels_store):
    from cellier.visuals._labels import MultiscaleLabelsAppearance

    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"))
    config = [LevelOfDetailControl()]

    visual = viewer.add_labels_multiscale(
        multiscale_labels_store,
        appearance=MultiscaleLabelsAppearance(),
        controls=config,
    )

    assert viewer._controls_configs == {visual.id: config}


# ---------------------------------------------------------------------------
# End to end: a default panel per visual type
# ---------------------------------------------------------------------------

EXPECTED_DEFAULT_TITLES = {
    "labels": [
        "Visible",
        "Opacity",
        "Render mode",
        "Smooth geometry level",
        "Salt",
        "Background label",
        "Bounding box",
    ],
    "mesh": [
        "Visible",
        "Opacity",
        "Color",
        "Side",
        "Wireframe",
        "Wireframe thickness",
        "Bounding box",
    ],
    "points": ["Visible", "Opacity", "Color", "Size", "Size space", "Bounding box"],
    "lines": [
        "Visible",
        "Opacity",
        "Color",
        "Thickness",
        "Thickness space",
        "Bounding box",
    ],
    "graph": [
        "Visible",
        "Opacity",
        "Nodes visible",
        "Node color",
        "Node size",
        "Node size space",
        "Edges visible",
        "Edge color",
        "Edge thickness",
        "Edge thickness space",
        "Bounding box",
    ],
}


@pytest.mark.parametrize("kind", KINDS)
def test_every_field_builds_the_full_qt_dock(qtbot, kind, stores):
    """The highest-value test in the group.

    It fails if the vocabulary, the widget catalog and the plumbing disagree
    anywhere -- a valid field with no widget, a widget with no table entry, a
    list the renderer cannot resolve.
    """
    from tests.convenience._qt_acceptance import assert_panel_renders, control_labels

    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="qt")
    _add(viewer, kind, stores, controls=panel(kind))

    container = render_dock(AppearanceControls(), viewer, QtLayoutHost(), [])

    assert control_labels(container) == EXPECTED_DEFAULT_TITLES[kind]
    assert_panel_renders(container)


@pytest.mark.parametrize("kind", KINDS)
def test_every_field_builds_the_same_anywidget_dock(kind, stores):
    """Same names, same order, other toolkit."""
    from tests.convenience._qt_acceptance import control_labels_anywidget

    viewer = Viewer(
        spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="anywidget"
    )
    _add(viewer, kind, stores, controls=panel(kind))
    (target,) = appearance_targets(viewer)

    built = build_appearance_widgets(
        target.visual,
        target.config,
        viewer.controller,
        target.visual_ids,
        backend=ANYWIDGET_BACKEND,
    )

    assert control_labels_anywidget(built) == EXPECTED_DEFAULT_TITLES[kind]


def test_dataset_info_reaches_both_docks(qtbot, multiscale_image_store):
    """The block is a control like any other, on both front ends.

    It was anywidget-only for as long as the config carried pre-formatted HTML,
    which Qt has nothing to do with; rows are what both toolkits can render, so
    the parity assertion the other controls get now covers this one too.
    """
    from tests.convenience._qt_acceptance import (
        assert_panel_renders,
        control_labels,
        control_labels_anywidget,
    )

    rows = [("Scale levels", "2"), ("Data type", "float32")]
    expected = ["Image", "Bounding box", "Data fetch status", "Dataset info"]

    qt_viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="qt")
    qt_viewer.add_image_multiscale(
        multiscale_image_store,
        appearance=MultiscaleImageAppearance(),
        controls=[
            ImageControl(fields=["color_map"]),
            BoundingBoxControl(),
            LoadingIndicator(),
            DatasetInfoControl(info=rows),
        ],
        single=MultiscaleImageSingleAppearance(color_map="viridis", clim=(0.0, 1.0)),
    )
    container = render_dock(AppearanceControls(), qt_viewer, QtLayoutHost(), [])
    assert control_labels(container) == expected
    assert_panel_renders(container)

    any_viewer = Viewer(
        spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="anywidget"
    )
    any_viewer.add_image_multiscale(
        multiscale_image_store,
        appearance=MultiscaleImageAppearance(),
        controls=[
            ImageControl(fields=["color_map"]),
            BoundingBoxControl(),
            LoadingIndicator(),
            DatasetInfoControl(info=rows),
        ],
        single=MultiscaleImageSingleAppearance(color_map="viridis", clim=(0.0, 1.0)),
    )
    (target,) = appearance_targets(any_viewer)
    built = build_appearance_widgets(
        target.visual,
        target.config,
        any_viewer.controller,
        target.visual_ids,
        backend=ANYWIDGET_BACKEND,
    )
    assert control_labels_anywidget(built) == expected


def test_dataset_info_rows_reach_each_front_end_as_data(qtbot):
    """The rows are displayed, not parsed, so both widgets carry them verbatim."""
    from cellier.gui.anywidget import AnywidgetDatasetInfo
    from cellier.gui.qt import QtDatasetInfo

    rows = [("Path", "<b>a & b</b>")]

    any_widget = AnywidgetDatasetInfo(rows)
    assert any_widget.rows == [["Path", "<b>a & b</b>"]]

    from PySide6.QtWidgets import QLabel

    qt_widget = QtDatasetInfo(rows)
    form = qt_widget._inline_form
    values = [
        form.itemAt(row, form.ItemRole.FieldRole).widget().text()
        for row in range(form.rowCount())
    ]
    assert values == ["<b>a & b</b>"]
    assert isinstance(form.itemAt(0, form.ItemRole.FieldRole).widget(), QLabel)


@pytest.mark.parametrize("kind", KINDS)
def test_an_empty_list_shows_no_panel(qtbot, kind, stores):
    """An empty list asks for no controls, so the visual is not offered."""
    from qtpy.QtWidgets import QLabel

    from cellier.convenience.layout._controls_dock import APPEARANCE_PLACEHOLDER

    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="qt")
    _add(viewer, kind, stores, controls=[])

    assert appearance_targets(viewer) == []
    container = render_dock(AppearanceControls(), viewer, QtLayoutHost(), [])
    labels = [label.text() for label in container.findChildren(QLabel)]
    assert APPEARANCE_PLACEHOLDER in labels


def test_a_phong_mesh_gets_its_own_fields(qtbot, mesh_store):
    """``FieldControls`` covers both mesh models.

    ``wireframe`` is flat-only and ``shininess`` phong-only; the list names
    the fields of the model the visual carries.
    """
    from tests.convenience._qt_acceptance import control_labels

    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="qt")
    # A phong mesh warns about scene lighting, which is unrelated to controls.
    with pytest.warns(UserWarning, match="requires lights"):
        viewer.add_mesh(
            mesh_store,
            appearance=MeshPhongAppearance(),
            controls=panel("mesh", MeshPhongAppearance()),
        )

    assert control_labels(
        render_dock(AppearanceControls(), viewer, QtLayoutHost(), [])
    ) == [
        "Visible",
        "Opacity",
        "Color",
        "Side",
        "Shininess",
        "Flat shading",
        "Bounding box",
    ]


def test_the_labels_combo_offers_the_models_own_render_modes(qtbot, labels_store):
    """In-memory labels: the labels modes, and no image render modes."""
    from cellier.gui.qt.visuals import QtLabelsRenderModeCombo

    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="qt")
    visual = viewer.add_labels(labels_store, controls=[FieldControls(["render_mode"])])

    spec = appearance_specs(visual, viewer._controls_configs[visual.id]).specs[0]
    widget = QtLabelsRenderModeCombo(visual.id, **spec.values)

    assert widget.choices == (
        "iso_categorical",
        "flat_categorical",
        "smooth_iso",
        "smooth_geometry",
        "plane",
    )
    assert "mip" not in widget.choices


# ---------------------------------------------------------------------------
# Editing a rendered control reaches the model
# ---------------------------------------------------------------------------


def test_a_rendered_control_writes_the_model(qtbot, points_store):
    from cellier.convenience.layout._spec import AppearanceControls

    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="qt")
    visual = viewer.add_points(points_store, controls=[FieldControls(["size"])])

    container = render_dock(AppearanceControls(), viewer, QtLayoutHost(), [])
    from PySide6.QtWidgets import QDoubleSpinBox

    container.findChild(QDoubleSpinBox).setValue(12.0)

    assert visual.appearance.size == pytest.approx(12.0)


def test_an_ortho_non_image_edit_reaches_the_2d_panels(qtbot, points_store):
    """The ortho appearance fan-out, for a non-image visual type.

    The dock starts on the first group, the 2D views; the 3D panel has its
    own control.
    """
    from cellier.convenience.layout._spec import AppearanceControls

    ortho = OrthoViewer(spatial_axes("z", "y", "x"))
    visuals = ortho.add_points(points_store, controls=[FieldControls(["size"])])

    container = render_dock(AppearanceControls(), ortho, QtLayoutHost(), [])
    from PySide6.QtWidgets import QDoubleSpinBox

    container.findChild(QDoubleSpinBox).setValue(9.5)

    for key in ("xy", "xz", "yz"):
        assert visuals[key].appearance.size == pytest.approx(9.5)
    assert visuals["vol"].appearance.size != pytest.approx(9.5)


def test_a_visible_toggle_reaches_the_model_on_its_own_event(qtbot, mesh_store):
    """``visible`` travels on ``VisualVisibilityChangedEvent``.

    It is the one field routed specially, and now the first row of every
    default panel, so it is worth an end-to-end check rather than only the
    widget-level one.
    """
    from cellier.convenience.layout._spec import AppearanceControls

    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="qt")
    visual = viewer.add_mesh(
        mesh_store,
        appearance=MeshFlatAppearance(),
        controls=[FieldControls(["visible"])],
    )
    assert visual.appearance.visible is True

    container = render_dock(AppearanceControls(), viewer, QtLayoutHost(), [])
    from PySide6.QtWidgets import QCheckBox

    container.findChild(QCheckBox).setChecked(False)

    assert visual.appearance.visible is False


# ---------------------------------------------------------------------------
# A field the visual's model lacks
# ---------------------------------------------------------------------------


def test_a_field_the_mesh_model_lacks_warns_and_builds_the_rest(qtbot, mesh_store):
    """No quiet drop: every name is one the caller wrote."""
    from tests.convenience._qt_acceptance import control_labels

    viewer = Viewer(spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="qt")
    viewer.add_mesh(
        mesh_store,
        appearance=MeshFlatAppearance(),
        controls=[FieldControls(["shininess", "wireframe", "visible"])],
    )

    with pytest.warns(UserWarning, match=r"\['shininess'\]"):
        container = render_dock(AppearanceControls(), viewer, QtLayoutHost(), [])

    assert control_labels(container) == ["Wireframe", "Visible"]


def test_colormap_mode_is_not_in_the_labels_vocabulary():
    """It is ``frozen=True``; a control for it could only raise."""
    with pytest.raises(ValueError, match="colormap_mode"):
        validate_controls([FieldControls(["colormap_mode"])], "labels", "labels")


def test_the_shared_widget_table_agrees_with_the_field_classes():
    """One name per control, not two that happen to match.

    ``APPEARANCE_FIELD_WIDGETS`` names each single-field control for the
    toolkit-neutral spec layer, and each widget class names itself with
    ``_label`` -- and the class is what actually gets drawn, in both
    toolkits.  Letting the two drift would mean a panel whose controls
    are named one thing and asserted to be named another.
    """
    from cellier.gui._appearance_fields import (
        APPEARANCE_FIELD_WIDGETS,
        field_widget_class,
    )

    for kind, (_stem, title) in APPEARANCE_FIELD_WIDGETS.items():
        for toolkit in ("qt", "anywidget", "terminal"):
            widget_class = field_widget_class(kind, toolkit)
            assert widget_class._label == title, (
                f"{widget_class.__name__}._label != "
                f"APPEARANCE_FIELD_WIDGETS[{kind!r}] title"
            )


def test_composite_default_titles_match_the_shared_vocabulary():
    """The same check for the controls that read several fields at once.

    A composite's ``DEFAULT_TITLE`` is what it calls itself when constructed
    directly; ``_CONTROL_TITLES`` is what the renderers pass it.  They are two
    declarations of one name, so they are pinned together.
    """
    from cellier.convenience.layout._shared import _CONTROL_TITLES
    from cellier.gui.anywidget import AnywidgetDatasetInfo
    from cellier.gui.anywidget.render import (
        AnywidgetLabelsOutlineControls,
        AnywidgetVisualOcclusionControls,
        AnywidgetVisualOutlineControls,
        AnywidgetVisualPickingControls,
    )
    from cellier.gui.anywidget.visuals import (
        AnywidgetAABBWidget,
        AnywidgetClippingPlanesControls,
        AnywidgetGaussianSplatControls,
        AnywidgetImageControls,
        AnywidgetLevelOfDetailControls,
        AnywidgetLoadingConfigControls,
        AnywidgetLoadingIndicator,
        AnywidgetLodConfigControls,
        AnywidgetMeshSectionControls,
        AnywidgetRenderPlanesControls,
        AnywidgetTrailControls,
    )
    from cellier.gui.qt import QtDatasetInfo
    from cellier.gui.qt.render import (
        QtLabelsOutlineControls,
        QtVisualOcclusionControls,
        QtVisualOutlineControls,
        QtVisualPickingControls,
    )
    from cellier.gui.qt.visuals import (
        QtAABBWidget,
        QtClippingPlanesControls,
        QtGaussianSplatControls,
        QtImageControls,
        QtLevelOfDetailControls,
        QtLoadingConfigControls,
        QtLoadingIndicator,
        QtLodConfigControls,
        QtMeshSectionControls,
        QtRenderPlanesControls,
        QtTrailControls,
    )
    from cellier.gui.terminal._dataset_info import TerminalDatasetInfo
    from cellier.gui.terminal.visuals import (
        TerminalImageControls,
        TerminalLevelOfDetailControls,
        TerminalLoadingIndicator,
    )

    composites = {
        "image": (QtImageControls, AnywidgetImageControls, TerminalImageControls),
        "multiscale_gaussian_splat": (
            QtGaussianSplatControls,
            AnywidgetGaussianSplatControls,
        ),
        "level_of_detail": (
            QtLevelOfDetailControls,
            AnywidgetLevelOfDetailControls,
            TerminalLevelOfDetailControls,
        ),
        "aabb": (QtAABBWidget, AnywidgetAABBWidget),
        "trail": (QtTrailControls, AnywidgetTrailControls),
        "loading": (
            QtLoadingIndicator,
            AnywidgetLoadingIndicator,
            TerminalLoadingIndicator,
        ),
        "loading_config": (QtLoadingConfigControls, AnywidgetLoadingConfigControls),
        "mesh_section": (QtMeshSectionControls, AnywidgetMeshSectionControls),
        "clipping_planes": (
            QtClippingPlanesControls,
            AnywidgetClippingPlanesControls,
        ),
        "render_planes": (QtRenderPlanesControls, AnywidgetRenderPlanesControls),
        "lod_config": (QtLodConfigControls, AnywidgetLodConfigControls),
        "visual_outline": (QtVisualOutlineControls, AnywidgetVisualOutlineControls),
        "labels_outline": (QtLabelsOutlineControls, AnywidgetLabelsOutlineControls),
        "visual_occlusion": (
            QtVisualOcclusionControls,
            AnywidgetVisualOcclusionControls,
        ),
        "visual_picking": (QtVisualPickingControls, AnywidgetVisualPickingControls),
        "dataset_info": (QtDatasetInfo, AnywidgetDatasetInfo, TerminalDatasetInfo),
    }
    assert set(composites) == set(_CONTROL_TITLES)

    for kind, classes in composites.items():
        for widget_class in classes:
            assert widget_class.DEFAULT_TITLE == _CONTROL_TITLES[kind], (
                f"{widget_class.__name__}.DEFAULT_TITLE != _CONTROL_TITLES[{kind!r}]"
            )


def test_every_valid_field_name_has_a_widget():
    """A name is valid only if a widget exists for it, on every visual kind.

    A name that passes validation and then renders nothing is a silent
    failure; widening a vocabulary past the widgets would reintroduce it.
    """
    from cellier.gui._appearance_fields import APPEARANCE_FIELD_WIDGETS

    assert FIELD_KINDS
    for visual_kind, fields in FIELD_KINDS.items():
        for field, kind in fields.items():
            composite = kind in ("image", "multiscale_gaussian_splat")
            assert kind in APPEARANCE_FIELD_WIDGETS or composite, (
                f"{visual_kind}.{field} -> {kind} has no widget"
            )


# ── sectioned dataset info reaches both front ends ───────────────────────────


def _sectioned_info():
    """A DatasetInfo exercising all three block shapes."""
    import numpy as np

    from cellier.data._dataset_info import DatasetInfo, MatrixSection, RowSection

    return DatasetInfo(
        sections=[
            RowSection(None, [("Name", "store"), ("Store type", "in-memory points")]),
            RowSection("Axes", [("z", "space, um"), ("y", "space, um")]),
            MatrixSection(
                "World to data",
                np.array([[0.5, 0.0, -1.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]),
                row_labels=["z", "y", "1"],
                col_labels=["z", "y", "1"],
            ),
            RowSection("Scale levels", [("s0", "8 x 8")], collapsed=True),
        ]
    )


def test_sections_reach_the_anywidget_front_end(qtbot):
    """The anywidget block could previously draw only a flat row list.

    A store's affine and per-level shapes were reachable from Qt alone, so a
    notebook user saw strictly less than a desktop one.
    """
    from cellier.gui.anywidget import AnywidgetDatasetInfo

    widget = AnywidgetDatasetInfo.from_info(_sectioned_info())
    kinds = [(s["kind"], s["label"]) for s in widget.sections]
    assert kinds == [
        ("rows", None),
        ("rows", "Axes"),
        ("matrix", "World to data"),
        ("rows", "Scale levels"),
    ]
    # The matrix crosses as pre-formatted text so both toolkits round alike.
    matrix = widget.sections[2]
    assert matrix["values"][0] == ["0.5", "0", "-1"]
    assert matrix["col_labels"] == ["z", "y", "1"]
    assert widget.sections[3]["collapsed"] is True


def test_sections_reach_the_qt_front_end(qtbot):
    """The Qt twin draws the same four blocks."""
    from PySide6.QtWidgets import QTableWidget, QWidget

    from cellier.gui.qt import QtDatasetInfo

    widget = QtDatasetInfo.from_info(_sectioned_info())
    root = widget.widget

    nested = [
        child._toggle_btn.text()
        for child in root.findChildren(QWidget)
        if type(child).__name__ == "QCollapsible" and child is not root
    ]
    assert nested == ["Axes", "Scale levels"]

    tables = root.findChildren(QTableWidget)
    assert len(tables) == 1
    table = tables[0]
    assert (table.rowCount(), table.columnCount()) == (3, 3)
    assert table.item(0, 0).text() == "0.5"
    assert table.item(0, 2).text() == "-1"


def test_both_front_ends_agree_on_matrix_formatting(qtbot):
    """One ``.4g`` formatting rule, not one per toolkit."""
    from PySide6.QtWidgets import QTableWidget

    from cellier.gui.anywidget import AnywidgetDatasetInfo
    from cellier.gui.qt import QtDatasetInfo

    info = _sectioned_info()
    any_values = AnywidgetDatasetInfo.from_info(info).sections[2]["values"]

    # Bind the wrapper: dropping it collects the Qt tree out from under us.
    qt_widget = QtDatasetInfo.from_info(info)
    table = qt_widget.widget.findChildren(QTableWidget)[0]
    qt_values = [
        [table.item(row, col).text() for col in range(table.columnCount())]
        for row in range(table.rowCount())
    ]
    assert qt_values == any_values


# -- Long values must not widen the dock ---------------------------------------

LONG_PATH = "https://example.org/" + "/".join(["a-long-path-segment"] * 20)


class _PathStore:
    """The least a store needs for ``QtDatasetInfo.from_store``."""

    def __init__(self, path: str) -> None:
        self._path = path

    def dataset_info(self):
        from cellier.data._dataset_info import DatasetInfo, RowSection

        return DatasetInfo(
            sections=[
                RowSection(None, [("Path", self._path), ("Data type", "uint16")]),
                RowSection("Scale levels", [("s0", self._path)], collapsed=True),
            ]
        )


def test_a_long_path_does_not_widen_the_dataset_info_block(qtbot):
    """A store's URL is elided, not allowed to set the width of the block."""
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication, QLabel

    from cellier.gui.qt import QtDatasetInfo

    short = QtDatasetInfo.from_store(_PathStore("a-long-path-segment"))
    long = QtDatasetInfo.from_store(_PathStore(LONG_PATH))

    assert long.widget.minimumSizeHint().width() == (
        short.widget.minimumSizeHint().width()
    )
    # The preferred width is bounded too: past the cap, length adds nothing.
    medium = QtDatasetInfo.from_store(_PathStore(LONG_PATH[:60]))
    assert long.widget.sizeHint().width() == medium.widget.sizeHint().width()

    # The full value is still there to read and copy.
    label = next(
        child for child in long.widget.findChildren(QLabel) if child.text() == LONG_PATH
    )

    def ask_for_tooltip() -> str:
        point = QPoint(2, 2)
        help_event = QHelpEvent(QEvent.Type.ToolTip, point, label.mapToGlobal(point))
        QApplication.sendEvent(label, help_event)
        return label.toolTip()

    label.resize(120, label.sizeHint().height())
    assert label.is_elided()
    assert ask_for_tooltip() == LONG_PATH
    label.resize(label.fontMetrics().horizontalAdvance(LONG_PATH) + 20, 20)
    assert not label.is_elided()
    assert ask_for_tooltip() == ""


def test_a_long_path_does_not_widen_the_qt_dock(qtbot, multiscale_image_store):
    """The side dock asks for the same width whatever the path's length.

    The dock is as wide as its content's minimum size hint, so one unbroken
    value used to push it across most of the window, block collapsed or not.
    """
    from cellier.convenience.layout._qt_renderer import (
        _scroll_dock_widget,
        _wrap_dock_widget,
    )

    def dock_width(path: str) -> int:
        viewer = Viewer(
            spatial_axes("z", "y", "x"), displayed_axes=("y", "x"), gui="qt"
        )
        viewer.add_image_multiscale(
            multiscale_image_store,
            appearance=MultiscaleImageAppearance(),
            controls=[
                ImageControl(fields=["color_map"]),
                BoundingBoxControl(),
                LoadingIndicator(),
                DatasetInfoControl(info=[("Path", path), ("Data type", "float32")]),
            ],
            single=MultiscaleImageSingleAppearance(
                color_map="viridis", clim=(0.0, 1.0)
            ),
        )
        container = render_dock(AppearanceControls(), viewer, QtLayoutHost(), [])
        content = _wrap_dock_widget(container, "left")
        content.setMinimumWidth(QtLayoutHost.DEFAULT_DOCK_MIN_WIDTH)
        area = _scroll_dock_widget(content)
        return area.minimumSizeHint().width()

    assert dock_width(LONG_PATH) == dock_width("a.zarr")
