"""Every column has exactly one role, and a wrong declaration says what is wrong."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from cellier.data import (
    ChannelColumn,
    ColorColumns,
    DownsampledAxis,
    GaussianSplatDeclaration,
    SlicedAxis,
    build_levels,
)
from cellier.transform import Axis
from tests.data._gaussian_splat import COLOR, declaration, space, steps, table


def _declare(**kwargs):
    return GaussianSplatDeclaration(**declaration(**kwargs))


def test_a_column_without_a_role_is_refused_by_name():
    source = table(50) | {"mystery": np.zeros(50)}
    with pytest.raises(ValueError, match=r"without a role: \['mystery'\]"):
        build_levels(source, None, **declaration())


def test_a_role_without_a_column_is_refused_by_name():
    source = table(50)
    del source["sigma_y"]
    with pytest.raises(ValueError, match=r"not in the source: \['sigma_y'\]"):
        build_levels(source, None, **declaration())


def test_a_dropped_column_is_not_copied():
    source = table(50) | {"mystery": np.zeros(50)}
    store = build_levels(source, None, **declaration(drop=("mystery",)))
    assert "mystery" not in store.levels[0].columns
    assert "photons" in store.levels[0].columns


def test_a_sliced_column_may_also_be_an_attribute_and_nothing_else_may():
    _declare(
        attributes=("photons", "round_source"),
        axes=(steps(column="round_source"), space("z"), space("y"), space("x")),
    )
    with pytest.raises(ValidationError, match="'sigma_x' has two roles"):
        _declare(attributes=("sigma_x",))
    with pytest.raises(ValidationError, match="'channel' has two roles"):
        _declare(drop=("channel",))


def test_a_colour_column_has_one_role():
    declared = _declare(color=COLOR)
    assert declared.color_columns == ("red", "green", "blue", "alpha")
    assert {"r", "g", "b", "a"} <= set(declared.source_columns)
    with pytest.raises(ValidationError, match="'r' has two roles"):
        _declare(color=COLOR, attributes=("r",))
    with pytest.raises(ValidationError, match="'r' has two roles"):
        _declare(color=ColorColumns(red="r", green="r", blue="b"))
    # The source may use the stored names.
    named = ColorColumns(red="red", green="green", blue="blue")
    assert _declare(color=named).color_columns == declared.color_columns


def test_a_declaration_without_a_colour_does_not_mention_it():
    """Releases without the field refuse it, and can read these files."""
    for mode in ("python", "json"):
        assert "color" not in _declare().model_dump(mode=mode)
    for declared in (_declare(), _declare(color=COLOR)):
        text = declared.model_dump_json()
        assert GaussianSplatDeclaration.model_validate_json(text) == declared


def test_the_json_schema_has_the_fields():
    for mode in ("validation", "serialization"):
        schema = GaussianSplatDeclaration.model_json_schema(mode=mode)
        assert set(schema["properties"]) == set(GaussianSplatDeclaration.model_fields)


def test_an_attribute_may_not_take_the_name_of_a_stored_column():
    with pytest.raises(ValidationError, match="named 'weight'"):
        _declare(attributes=("weight",))
    with pytest.raises(ValidationError, match="named 'red'"):
        _declare(attributes=("red",))
    # The step column is stored under the axis's name.
    with pytest.raises(ValidationError, match="named 'round'"):
        _declare(attributes=("round",))


@pytest.mark.parametrize("n", [0, 1, 4])
def test_two_or_three_downsampled_axes(n):
    axes = [space(name) for name in "wzyx"][:n]
    with pytest.raises(ValidationError, match=f"two or three DownsampledAxis.*got {n}"):
        _declare(axes=tuple(axes))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "exactly one of values"),
        ({"values": (0, 1), "edges": (0, 1)}, "exactly one of values"),
        ({"values": (1, 1)}, "strictly increasing"),
        ({"edges": (0, 5, 3)}, "strictly increasing"),
        ({"edges": (0,)}, "makes no step"),
        ({"values": ()}, "makes no step"),
        ({"values": (0.0, float("nan"))}, "finite"),
    ],
)
def test_a_sliced_axis_states_its_steps(kwargs, message):
    axis = Axis(name="t", axis_type="time", sampling="discrete")
    with pytest.raises(ValidationError, match=message):
        SlicedAxis(axis, column="t", **kwargs)


def test_the_axes_must_be_of_their_kind():
    with pytest.raises(ValidationError, match="sampling='discrete'"):
        SlicedAxis(Axis(name="t", axis_type="time"), column="t", values=(0,))
    with pytest.raises(ValidationError, match="axis_type='space'"):
        DownsampledAxis(
            Axis(name="t", axis_type="time"), column="t", first_cell=1.0, sigma=1.0
        )
    with pytest.raises(ValidationError, match="sampling='continuous'"):
        DownsampledAxis(
            Axis(name="x", axis_type="space", sampling="discrete"),
            column="x",
            first_cell=1.0,
            sigma=1.0,
        )


@pytest.mark.parametrize("field", ["first_cell", "sigma"])
def test_the_cell_and_the_sigma_are_required(field):
    kwargs = {"column": "x", "first_cell": 1.0, "sigma": 1.0}
    del kwargs[field]
    with pytest.raises(ValidationError, match=field):
        DownsampledAxis(Axis(name="x", axis_type="space"), **kwargs)


@pytest.mark.parametrize("sigma", [0.0, -1.0, float("inf")])
def test_a_constant_sigma_must_be_positive(sigma):
    with pytest.raises(ValidationError, match="finite number above 0"):
        space("x", sigma=sigma)


def test_at_most_256_steps_in_total():
    ok = (
        steps("a", values=tuple(range(16))),
        steps("b", values=tuple(range(16))),
        space("y"),
        space("x"),
    )
    assert _declare(axes=ok).n_steps == 256
    too_many = (steps("a", values=tuple(range(257))), space("y"), space("x"))
    with pytest.raises(ValidationError, match=r"257 \(a\) = 257"):
        _declare(axes=too_many)


@pytest.mark.parametrize("size", [0, 1, 3, 100, 512])
def test_block_size_is_a_power_of_two(size):
    with pytest.raises(ValidationError, match="power of two"):
        _declare(block_size=size)


@pytest.mark.parametrize(("size", "levels"), [(2, 2), (128, 8), (256, 9)])
def test_the_levels_a_block_size_allows(size, levels):
    """The coarsest cell is one base cell."""
    assert _declare(block_size=size).max_levels == levels


def test_channel_names_are_unique():
    with pytest.raises(ValidationError, match="unique"):
        ChannelColumn("channel", names=("a", "a"))


def test_axis_names_are_unique():
    with pytest.raises(ValidationError, match="axis names must be unique"):
        _declare(axes=(space("x"), space("x", column="y", sigma=1.0)))


def test_the_declaration_round_trips_as_json():
    declared = _declare()
    text = declared.model_dump_json(by_alias=True)
    assert GaussianSplatDeclaration.model_validate_json(text) == declared


def test_an_unknown_field_is_refused():
    with pytest.raises(ValidationError, match="extra"):
        space("x", cell=3.0)
