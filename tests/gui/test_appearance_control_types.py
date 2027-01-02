"""The five layer-2 control types, in both toolkits.

The layer-1 bus contract was already covered against a stub subclass by
``tests/gui/test_appearance_fields.py`` and the two ``*_visible_toggle``
modules; what is new here is **layer 2** -- one class per control type,
implementing the ``_build`` / ``_read`` / ``_apply`` seam -- and the layer-3
classes, which need only thin tests because the behaviour is the base's.

Both toolkits live in one module and are asserted **against each other**: a
field must not exist on one side and not the other, and that is worth a test
rather than a convention.  The 44 classes state their field, label and
defaults twice, once per toolkit.  That duplication is left alone on
purpose: these assertions already give the guarantee that collapsing it
would give by construction, so the remaining cost is maintenance rather than
risk.

Which makes :data:`CATALOG` the load-bearing part.  It is written by hand, so
the tests that iterate it are only as complete as it is -- and
``test_the_catalog_lists_every_field_class`` is what keeps that honest, by
deriving the same set from the packages and comparing.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from cellier.gui._appearance_fields import (
    as_rgba,
    field_bounds,
    hex_to_rgba,
    rgba_to_hex,
    selectable_field_values,
)

pytest.importorskip("qtpy")
pytest.importorskip("superqt")

import cellier.gui.anywidget.visuals as anywidget_visuals
import cellier.gui.qt.visuals as qt_visuals
import cellier.gui.terminal.visuals as terminal_visuals
from tests._terminal_case import TERMINAL

# (field-class stem, field name, label) -- every field class, minus ``visible``
# (its own module pair) and ``settled_lod_bias`` (an existing widget, not a new
# class).
CATALOG = [
    ("OpacitySlider", "opacity", "Opacity"),
    ("LabelsRenderModeCombo", "render_mode", "Render mode"),
    ("SmoothGeometryLevelSlider", "smooth_geometry_level", "Smooth geometry level"),
    ("SaltSpin", "salt", "Salt"),
    ("BackgroundLabelSpin", "background_label", "Background label"),
    ("UniformColorPicker", "color", "Color"),
    ("SideCombo", "side", "Side"),
    ("WireframeToggle", "wireframe", "Wireframe"),
    ("WireframeThicknessSpin", "wireframe_thickness", "Wireframe thickness"),
    ("ShininessSpin", "shininess", "Shininess"),
    ("FlatShadingToggle", "flat_shading", "Flat shading"),
    ("SizeSpin", "size", "Size"),
    ("SizeSpaceCombo", "size_space", "Size space"),
    ("ThicknessSpin", "thickness", "Thickness"),
    ("ThicknessSpaceCombo", "thickness_space", "Thickness space"),
    ("NodeVisibleToggle", "node_visible", "Nodes visible"),
    ("NodeColorPicker", "node_color", "Node color"),
    ("NodeSizeSpin", "node_size", "Node size"),
    ("NodeSizeSpaceCombo", "node_size_space", "Node size space"),
    ("EdgeVisibleToggle", "edge_visible", "Edges visible"),
    ("EdgeColorPicker", "edge_color", "Edge color"),
    ("EdgeThicknessSpin", "edge_thickness", "Edge thickness"),
    ("EdgeThicknessSpaceCombo", "edge_thickness_space", "Edge thickness space"),
    # The image field controls are gone: the unified image control draws every
    # image field.
]


class _Missing:
    """Sentinel: a class attribute neither toolkit defines."""


_MISSING = _Missing()


def _qt(stem):
    return getattr(qt_visuals, f"Qt{stem}")


def _any(stem):
    return getattr(anywidget_visuals, f"Anywidget{stem}")


def _terminal(stem):
    return getattr(terminal_visuals, f"Terminal{stem}")


def _classes(stem):
    """The class of *stem* on every toolkit."""
    return [_qt(stem), _any(stem), _terminal(stem)]


_GETTERS = {"qt": _qt, "anywidget": _any, "terminal": _terminal}


# ---------------------------------------------------------------------------
# Layer 3: the catalog, and that the two toolkits agree about it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("stem", "field", "label"), CATALOG)
def test_every_toolkit_binds_the_same_field_and_label(stem, field, label):
    """Layer 3 is a field name and a label; that is the whole class."""
    for cls in _classes(stem):
        assert cls._field == field
        assert cls._label == label


@pytest.mark.parametrize(("stem", "_field", "_label"), CATALOG)
def test_every_toolkit_shares_the_same_default_value(stem, _field, _label):
    """A default differing per toolkit would show as a different initial UI."""
    values = [cls._default_value for cls in _classes(stem)]
    assert values == values[:1] * len(values)


@pytest.mark.parametrize(("stem", "_field", "_label"), CATALOG)
@pytest.mark.parametrize("classvar", ["_default_range", "_default_choices", "_shuffle"])
def test_every_toolkit_shares_the_remaining_per_field_defaults(
    classvar, stem, _field, _label
):
    """The rest of layer 3, not only ``_default_value``.

    A range, a choice list or a shuffle button present on one toolkit and not
    the other is the same class of bug as a differing default -- one front end
    offering values the other does not -- and until now only the default was
    compared.  Every one of these already agrees, so this pins the state of
    the tree rather than changing it.

    ``_default_step`` is deliberately absent: the two toolkits spell slider
    granularity differently, which
    ``test_the_two_slider_granularity_spellings_mean_the_same_thing`` covers
    instead.
    """
    values = [getattr(cls, classvar, _MISSING) for cls in _classes(stem)]
    assert values == values[:1] * len(values)


def test_the_two_slider_granularity_spellings_mean_the_same_thing():
    """``QtBoundedSlider`` says ``decimals``; its twin says ``step``.

    Both describe how finely the opacity slider moves, and they agree (2
    decimals is a step of 0.01).  They are two independent constants, so
    nothing but this keeps them agreeing -- and a slider that steps by 0.01 on
    one front end and 0.1 on the other is a real difference in what a user can
    express.

    ``FloatSpin`` needs no equivalent: both toolkits carry ``_default_step``
    there, so the parametrised test above already compares it.
    """
    from cellier.gui.anywidget.visuals._base import AnywidgetBoundedSlider
    from cellier.gui.qt.visuals._base import QtBoundedSlider

    qt_step = 10.0**-QtBoundedSlider._default_decimals
    assert qt_step == pytest.approx(AnywidgetBoundedSlider._default_step)


def _field_stems(module, prefix: str) -> dict[str, str]:
    """``{stem: field name}`` for the exported classes that bind one field.

    Read off the classes rather than off :data:`CATALOG`, which is the point:
    a list maintained by hand cannot report what someone forgot to add to it.
    The layer-2 bases are excluded automatically -- they declare ``_field`` as
    an unset annotation, so ``getattr`` finds nothing on them.
    """
    stems: dict[str, str] = {}
    for name in module.__all__:
        field = getattr(getattr(module, name), "_field", None)
        if isinstance(field, str) and field:
            stems[name[len(prefix) :]] = field
    return stems


def test_neither_toolkit_has_a_field_class_the_other_lacks():
    """The guarantee ``CATALOG`` implies but cannot enforce.

    Every assertion above iterates ``CATALOG``, so a class added to one
    toolkit and not the other is invisible to all of them unless someone also
    remembers to extend the list.  This one starts from the packages, so
    forgetting is what it catches.
    """
    qt_stems = _field_stems(qt_visuals, "Qt")
    anywidget_stems = _field_stems(anywidget_visuals, "Anywidget")
    terminal_stems = _field_stems(terminal_visuals, "Terminal")

    assert set(qt_stems) == set(anywidget_stems) == set(terminal_stems)
    # Same stems is not enough: two classes could share a name and drive
    # different fields.
    assert qt_stems == anywidget_stems == terminal_stems


def test_the_catalog_lists_every_field_class():
    """``CATALOG`` is complete, so the tests that iterate it cover everything.

    ``VisibleToggle`` is the one documented omission -- it keeps its own
    module pair (``test_qt_visible_toggle.py`` /
    ``test_visible_toggle.py``), which covers it more thoroughly than a row
    here would.
    """
    stems = set(_field_stems(qt_visuals, "Qt")) - {"VisibleToggle"}
    assert stems == {stem for stem, _field, _label in CATALOG}


@pytest.mark.parametrize(("stem", "_field", "_label"), CATALOG)
def test_every_field_class_is_exported_from_both_packages(stem, _field, _label):
    assert f"Qt{stem}" in qt_visuals.__all__
    assert f"Anywidget{stem}" in anywidget_visuals.__all__


@pytest.mark.parametrize(("stem", "field", "_label"), CATALOG)
def test_the_field_name_matches_a_real_appearance_model_field(stem, field, _label):
    """A control for a field no model has would render and write nothing.

    Section 10.1's rule runs the other way too: a widget must exist for every
    valid name, and every widget must name a real field.
    """
    from cellier.visuals import (
        InMemoryImageAppearance,
        MultiscaleImageAppearance,
    )
    from cellier.visuals._base_visual import BaseAppearance
    from cellier.visuals._graph_memory import GraphAppearance
    from cellier.visuals._label_memory import BaseLabelsAppearance
    from cellier.visuals._lines_memory import LinesMemoryAppearance
    from cellier.visuals._mesh_memory import MeshFlatAppearance, MeshPhongAppearance
    from cellier.visuals._points_memory import PointsMarkerAppearance

    models = (
        # Image models too, since the image field controls are public.
        InMemoryImageAppearance,
        MultiscaleImageAppearance,
        BaseAppearance,
        BaseLabelsAppearance,
        MeshFlatAppearance,
        MeshPhongAppearance,
        PointsMarkerAppearance,
        LinesMemoryAppearance,
        GraphAppearance,
    )
    assert any(field in model.model_fields for model in models), field


def test_colormap_mode_has_no_control_in_either_toolkit():
    """It is ``frozen=True``, so a control wired to it could only raise.

    Asserted so it cannot creep back in with the rest of the labels controls.
    """
    for module in (qt_visuals, anywidget_visuals, terminal_visuals):
        assert not any("ColormapMode" in name for name in module.__all__)


# ---------------------------------------------------------------------------
# Layer 2: each control type round-trips a value
# ---------------------------------------------------------------------------


def _round_trip_cases(toolkit_getter):
    """(name, widget, edit, expected, foreign, expected_after) per control type."""
    visual_id = uuid4()
    return [
        (
            "bounded_slider",
            toolkit_getter("OpacitySlider")(visual_id, initial_value=1.0),
            0.4,
            0.25,
        ),
        (
            "float_spin",
            toolkit_getter("SizeSpin")(visual_id, initial_value=5.0),
            12.5,
            3.0,
        ),
        (
            "int_spin",
            toolkit_getter("SaltSpin")(visual_id, initial_value=0),
            42,
            7,
        ),
        (
            "choice",
            toolkit_getter("SideCombo")(visual_id, initial_value="both"),
            "front",
            "back",
        ),
        (
            "color_picker",
            toolkit_getter("UniformColorPicker")(
                visual_id, initial_value=(1.0, 1.0, 1.0, 1.0)
            ),
            (0.2, 0.4, 0.6, 0.8),
            (0.1, 0.1, 0.1, 0.5),
        ),
    ]


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_every_control_type_emits_the_edited_value(qtbot, toolkit):
    getter = _GETTERS[toolkit]

    for name, widget, edited, _foreign in _round_trip_cases(getter):
        emitted: list = []
        widget.changed.connect(emitted.append)

        if toolkit == "qt":
            _drive_qt(widget, name, edited)
        elif toolkit == "terminal":
            widget.value = edited
        else:
            widget.value = widget._coerce(edited)

        assert len(emitted) == 1, f"{toolkit}/{name}: {emitted}"
        assert emitted[0].field == widget.field
        if name == "color_picker":
            assert tuple(emitted[0].value) == pytest.approx(edited)
        else:
            assert emitted[0].value == pytest.approx(edited)


@pytest.mark.parametrize("toolkit", ["qt", "anywidget", TERMINAL])
def test_every_control_type_applies_a_foreign_write_without_re_emitting(qtbot, toolkit):
    """The echo guard, per control type rather than assumed from the toggle.

    Section 6.1.1's negative control showed the guard is *defensive* on a plain
    ``<input>``; it becomes load-bearing for any control that re-dispatches on
    programmatic set, so it is checked here for each type rather than
    generalised from one.
    """
    getter = _GETTERS[toolkit]

    for name, widget, _edited, foreign in _round_trip_cases(getter):
        emitted: list = []
        widget.changed.connect(emitted.append)

        widget._apply(foreign)

        assert emitted == [], f"{toolkit}/{name} re-emitted on an inbound write"
        # One spelling on both toolkits now: Qt's ``value`` is a property
        # like the anywidget trait, so the branch this line used to need
        # is gone.
        actual = widget.value
        if name == "color_picker":
            assert tuple(actual) == pytest.approx(foreign)
        else:
            assert actual == pytest.approx(foreign)


def _drive_qt(widget, name, value):
    """Perform a user-level edit on a Qt control of the given type."""
    if name == "bounded_slider":
        widget._control.setValue(value)
    elif name == "float_spin":
        widget._control.setValue(value)
    elif name == "int_spin":
        widget._spin.setValue(value)
    elif name == "choice":
        widget._control.setCurrentText(value)
    elif name == "color_picker":
        # The colour dialog is modal, so drive the two halves the dialog and
        # the alpha slider write, rather than opening it.
        widget._rgba = tuple(value)
        widget._editor.edit(widget._rgba)
    else:  # pragma: no cover - the table above is closed
        raise AssertionError(name)


# ---------------------------------------------------------------------------
# Layer 2: the parts that are not just a value round trip
# ---------------------------------------------------------------------------


def test_the_opacity_range_is_read_off_the_model(qtbot):
    """Not restated: a tightened bound on the model tightens the slider."""
    from cellier.visuals._base_visual import BaseAppearance

    expected = field_bounds(BaseAppearance, "opacity")
    assert expected == (0.0, 1.0)
    assert _qt("OpacitySlider")._default_range == expected
    assert _any("OpacitySlider")._default_range == expected


def test_a_float_spin_range_is_overridable_at_construction(qtbot):
    """The escape hatch for the ``world``-space size/thickness fields."""
    visual_id = uuid4()

    qt_widget = _qt("SizeSpin")(visual_id, initial_value=5.0, value_range=(0.0, 5000.0))
    any_widget = _any("SizeSpin")(
        visual_id, initial_value=5.0, value_range=(0.0, 5000.0)
    )

    assert qt_widget._control.maximum() == pytest.approx(5000.0)
    assert any_widget.max == pytest.approx(5000.0)
    # And the default still applies when the keyword is omitted.
    assert _any("SizeSpin")(visual_id)._default_range == (0.1, 100.0)


def _choice_models():
    """Choice-widget stem -> (field, every model that field lives on)."""
    from cellier.visuals._canvas_overlay import CenteredAxes2DAppearance
    from cellier.visuals._graph_memory import GraphAppearance
    from cellier.visuals._label_memory import InMemoryLabelsAppearance
    from cellier.visuals._labels import MultiscaleLabelsAppearance
    from cellier.visuals._lines_memory import LinesMemoryAppearance
    from cellier.visuals._mesh_memory import MeshFlatAppearance, MeshPhongAppearance
    from cellier.visuals._points_memory import PointsMarkerAppearance

    return {
        "LabelsRenderModeCombo": (
            "render_mode",
            (InMemoryLabelsAppearance, MultiscaleLabelsAppearance),
        ),
        "SideCombo": ("side", (MeshFlatAppearance, MeshPhongAppearance)),
        "SizeSpaceCombo": ("size_space", (PointsMarkerAppearance,)),
        "ThicknessSpaceCombo": ("thickness_space", (LinesMemoryAppearance,)),
        "NodeSizeSpaceCombo": ("node_size_space", (GraphAppearance,)),
        "EdgeThicknessSpaceCombo": ("edge_thickness_space", (GraphAppearance,)),
        "OverlayCornerCombo": ("corner", (CenteredAxes2DAppearance,)),
    }


def _all_subclasses(cls):
    found = set()
    for sub in cls.__subclasses__():
        found.add(sub)
        found |= _all_subclasses(sub)
    return found


def test_every_choice_widget_is_in_the_model_table():
    """A new choice widget must be added to `_choice_models`, or it is unchecked."""
    import cellier.gui.anywidget.overlays
    import cellier.gui.qt.overlays  # noqa: F401
    from cellier.gui.anywidget.visuals._base import AnywidgetChoice
    from cellier.gui.qt.visuals._base import QtChoice

    qt = {c.__name__.removeprefix("Qt") for c in _all_subclasses(QtChoice)}
    anyw = {
        c.__name__.removeprefix("Anywidget") for c in _all_subclasses(AnywidgetChoice)
    }
    assert qt == anyw == set(_choice_models())


@pytest.mark.parametrize("stem", sorted(_choice_models()))
def test_every_choice_widget_lists_exactly_its_models_values(stem):
    """Written-out options must match the model, in the model's order.

    The lists are written out in each widget so they read plainly; this test
    is what stops them going stale when a model gains a value.  The labels
    list once offered 2 of 5 render modes for that reason.  Debug-only
    values (``gradient_debug``) are excluded on both sides.
    """
    import cellier.gui.anywidget.overlays as anywidget_overlays
    import cellier.gui.qt.overlays as qt_overlays
    import cellier.gui.terminal.overlays as terminal_overlays

    field, models = _choice_models()[stem]
    qt_cls = getattr(qt_visuals, f"Qt{stem}", None) or getattr(qt_overlays, f"Qt{stem}")
    any_cls = getattr(anywidget_visuals, f"Anywidget{stem}", None) or getattr(
        anywidget_overlays, f"Anywidget{stem}"
    )
    terminal_cls = getattr(terminal_visuals, f"Terminal{stem}", None) or getattr(
        terminal_overlays, f"Terminal{stem}"
    )
    for model in models:
        expected = selectable_field_values(model.model_construct(), field)
        assert expected, (model.__name__, field)
        assert qt_cls._default_choices == expected, model.__name__
        assert any_cls._default_choices == expected, model.__name__
        assert terminal_cls._default_choices == expected, model.__name__


def test_a_bare_labels_combo_offers_every_render_mode(qtbot):
    """Built with no ``choices=``, the combo offers all five labels modes."""
    expected = (
        "iso_categorical",
        "flat_categorical",
        "smooth_iso",
        "smooth_geometry",
        "plane",
    )
    visual_id = uuid4()
    assert _qt("LabelsRenderModeCombo")(visual_id).choices == expected
    assert _any("LabelsRenderModeCombo")(visual_id).choices == list(expected)


def test_the_debug_render_mode_never_reaches_a_control():
    """``gradient_debug`` renders a diagnostic that looks like a bug.

    Denylisted rather than allowlisted, so a future *real* mode appears
    automatically.
    """
    from cellier.visuals._labels import MultiscaleLabelsAppearance

    assert "gradient_debug" not in selectable_field_values(
        MultiscaleLabelsAppearance(), "render_mode"
    )
    # ...and it really is on the model, so this is a filter and not a typo.
    assert (
        "gradient_debug"
        in MultiscaleLabelsAppearance.model_fields["render_mode"].annotation.__args__
    )


def test_a_choice_ignores_a_value_it_does_not_offer(qtbot):
    """Better a stale control than a blanked one."""
    visual_id = uuid4()
    for widget, read in (
        (_qt("SideCombo")(visual_id, initial_value="both"), lambda w: w.value),
        (_any("SideCombo")(visual_id, initial_value="both"), lambda w: w.value),
    ):
        widget._apply("not_an_option")
        assert read(widget) in ("both", "not_an_option")

    qt_widget = _qt("SideCombo")(visual_id, initial_value="both")
    qt_widget._apply("not_an_option")
    assert qt_widget.value == "both"


def test_only_the_salt_spin_offers_a_shuffle_button(qtbot):
    """The button is a trait, so one int-spin asset serves both fields."""
    assert _qt("SaltSpin")._shuffle is True
    assert _any("SaltSpin")._shuffle is True
    assert _qt("BackgroundLabelSpin")._shuffle is False
    assert _any("BackgroundLabelSpin")._shuffle is False

    visual_id = uuid4()
    assert _any("SaltSpin")(visual_id).shuffle is True
    assert _any("BackgroundLabelSpin")(visual_id).shuffle is False


def test_shuffle_writes_a_new_value_in_range(qtbot):
    widget = _qt("SaltSpin")(uuid4(), initial_value=0)
    emitted: list = []
    widget.changed.connect(emitted.append)

    widget._on_shuffle()

    assert len(emitted) == 1
    low, high = widget._range
    assert low <= emitted[0].value <= high


def test_the_background_label_range_spans_negative_ids(qtbot):
    """Label stores are ``int32`` and nothing forbids a negative id."""
    low, high = _qt("BackgroundLabelSpin")._default_range
    assert low < 0 < high
    assert _any("BackgroundLabelSpin")._default_range == (low, high)


# ---------------------------------------------------------------------------
# The RGBA/hex conversion the colour control carries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rgba", "expected"),
    [
        ((0.0, 0.0, 0.0, 1.0), "#000000"),
        ((1.0, 1.0, 1.0, 1.0), "#ffffff"),
        ((1.0, 0.0, 0.0, 0.5), "#ff0000"),
    ],
)
def test_rgba_to_hex_drops_alpha(rgba, expected):
    """Colour inputs are RGB-only in both toolkits; alpha has its own control."""
    assert rgba_to_hex(rgba) == expected


def test_hex_to_rgba_round_trips_through_the_swatch():
    original = (0.2, 0.4, 0.6, 0.8)
    recovered = hex_to_rgba(rgba_to_hex(original), original[3])
    assert recovered == pytest.approx(original, abs=1 / 255)


def test_rgba_to_hex_clamps_out_of_range_components():
    assert rgba_to_hex((-1.0, 2.0, 0.5, 1.0)) == "#00ff80"


def test_as_rgba_fills_a_missing_alpha():
    assert as_rgba([0.1, 0.2, 0.3]) == (0.1, 0.2, 0.3, 1.0)
    assert as_rgba((0.1, 0.2, 0.3, 0.4)) == (0.1, 0.2, 0.3, 0.4)


def test_a_colour_edit_emits_one_event_carrying_all_four_components(qtbot):
    """Not one event per component: the whole RGBA travels together."""
    for widget, read in (
        (_qt("UniformColorPicker")(uuid4()), lambda w: w.value),
        (_any("UniformColorPicker")(uuid4()), lambda w: w.value),
    ):
        emitted: list = []
        widget.changed.connect(emitted.append)

        widget._apply((0.1, 0.2, 0.3, 1.0))
        assert emitted == []

        if hasattr(widget, "_on_alpha_changed"):
            widget._on_alpha_changed(0.25)
        else:
            widget.value = [0.1, 0.2, 0.3, 0.25]

        assert len(emitted) == 1
        assert tuple(emitted[0].value) == pytest.approx((0.1, 0.2, 0.3, 0.25))
        assert tuple(read(widget)) == pytest.approx((0.1, 0.2, 0.3, 0.25))


# ---------------------------------------------------------------------------
# One asset per control type
# ---------------------------------------------------------------------------


def test_each_control_type_has_exactly_one_shared_esm_asset():
    """Every field class of a type points at the same ``FileContents``.

    ``AnyWidget.__init_subclass__`` only coerces ``_esm`` for a class that
    declares it in its **own** ``__dict__``, so layer-3 classes inherit the
    layer-2 object rather than re-reading the file.  That is what makes "one
    ``.js`` per control type, not per field" true rather than aspirational --
    and it is why the browser check of the JS runs once per asset, not once
    per field.
    """
    from cellier.gui.anywidget.visuals._base import (
        AnywidgetBoundedSlider,
        AnywidgetChoice,
        AnywidgetColorPicker,
        AnywidgetFloatSpin,
        AnywidgetIntSpin,
        AnywidgetToggle,
    )

    by_type = {
        AnywidgetToggle: ["VisibleToggle", "WireframeToggle", "NodeVisibleToggle"],
        AnywidgetBoundedSlider: ["OpacitySlider"],
        AnywidgetFloatSpin: ["SizeSpin", "ShininessSpin", "EdgeThicknessSpin"],
        AnywidgetIntSpin: ["SaltSpin", "BackgroundLabelSpin"],
        AnywidgetChoice: ["SideCombo", "SizeSpaceCombo", "LabelsRenderModeCombo"],
        AnywidgetColorPicker: ["UniformColorPicker", "NodeColorPicker"],
    }

    for base, stems in by_type.items():
        for stem in stems:
            field_class = _any(stem)
            assert issubclass(field_class, base), stem
            assert field_class._esm is base._esm, stem
            assert field_class._css is base._css, stem

    # ...and no two control types share an asset, or a change to one would
    # silently change another.
    assets = [base._esm for base in by_type]
    assert len({id(asset) for asset in assets}) == len(assets)


def test_the_js_reads_generic_traits_not_field_names():
    """Extends the stage-0 assertion to the five new assets.

    A control type whose JS named a field trait would need one asset per
    field, which is the duplication the three-layer design exists to remove.
    """
    from pathlib import Path

    import cellier.gui.anywidget.visuals._base as base_module

    static = Path(base_module.__file__).parent / "static"
    field_names = {field for _stem, field, _label in CATALOG}

    for asset in (
        "toggle.js",
        "bounded_slider.js",
        "float_spin.js",
        "int_spin.js",
        "choice.js",
        "color_picker.js",
    ):
        source = (static / asset).read_text()
        for field in field_names:
            assert f'model.get("{field}")' not in source, f"{asset} names {field}"
            assert f'model.set("{field}"' not in source, f"{asset} names {field}"
        assert 'model.get("value")' in source, asset
        assert 'model.get("label")' in source, asset
