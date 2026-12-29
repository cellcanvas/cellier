"""What each column of a localization source is.

Every source column has exactly one role, and the level builder refuses a
column it was not told about.  Nothing is inferred from names or types.
"""

from __future__ import annotations

import itertools
import math
from typing import Annotated, Any, Literal, Union

from pydantic import (
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

from cellier._model import CellierModel
from cellier.transform import Axis  # noqa: TC001

#: Steps allowed in total, over every sliced axis together.
MAX_STEPS: int = 256

#: The stored columns of a colour per localization.  Reserved whether or not
#: one is declared, so that a name means the same in every store.
RESERVED_COLUMNS: tuple[str, ...] = ("red", "green", "blue", "alpha")


class SlicedAxis(CellierModel):
    """A short discrete axis (an imaging round, a time window).

    Rows never merge across its steps, and the position on it is the **step
    index** (0, 1, 2, ...).  A visual's transform maps that to real time or to
    round numbers.

    Parameters
    ----------
    axis : Axis
        The data axis.  Must be ``sampling="discrete"``.  May be given as the
        first positional argument.
    column : str
        The source column.
    values : tuple of float, optional
        The exact values of the steps, strictly increasing.
    edges : tuple of float, optional
        Half-open windows ``[edges[i], edges[i + 1])``, strictly increasing.
        Exactly one of *values* and *edges* is given.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["sliced"] = "sliced"
    axis: Axis
    column: str
    values: tuple[float, ...] | None = None
    edges: tuple[float, ...] | None = None

    def __init__(self, axis: Axis | None = None, /, **data: Any) -> None:
        if axis is not None:
            data["axis"] = axis
        super().__init__(**data)

    @model_validator(mode="after")
    def _check(self) -> SlicedAxis:
        name = self.axis.name
        if self.axis.sampling != "discrete":
            raise ValueError(
                f"SlicedAxis '{name}': its Axis must be sampling='discrete', since a "
                f"position on it is a step index."
            )
        if (self.values is None) == (self.edges is None):
            raise ValueError(
                f"SlicedAxis '{name}': give exactly one of values= (the exact steps) "
                f"and edges= (half-open windows)."
            )
        field = "values" if self.values is not None else "edges"
        numbers = getattr(self, field)
        if len(numbers) < (1 if field == "values" else 2):
            raise ValueError(f"SlicedAxis '{name}': {field} makes no step.")
        if not all(math.isfinite(v) for v in numbers) or any(
            b <= a for a, b in itertools.pairwise(numbers)
        ):
            raise ValueError(
                f"SlicedAxis '{name}': {field} must be finite and strictly "
                f"increasing, got {numbers}."
            )
        return self

    @property
    def n_steps(self) -> int:
        """Number of steps."""
        if self.values is not None:
            return len(self.values)
        return len(self.edges) - 1


class DownsampledAxis(CellierModel):
    """A spatial axis: rows merge into cells along it.

    Parameters
    ----------
    axis : Axis
        The data axis.  Must be ``axis_type="space"`` and
        ``sampling="continuous"``.  May be given as the first positional
        argument.
    column : str
        The source column of the positions.
    first_cell : float
        The cell that merges into one row at level 1, in data units.  It
        doubles with every further level.
    sigma : str or float
        The localization precision (a standard deviation) along this axis: a
        source column, or one number in data units for every row.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["downsampled"] = "downsampled"
    axis: Axis
    column: str
    first_cell: float = Field(gt=0, allow_inf_nan=False)
    sigma: str | float

    def __init__(self, axis: Axis | None = None, /, **data: Any) -> None:
        if axis is not None:
            data["axis"] = axis
        super().__init__(**data)

    @model_validator(mode="after")
    def _check(self) -> DownsampledAxis:
        name = self.axis.name
        if self.axis.axis_type != "space":
            raise ValueError(
                f"DownsampledAxis '{name}': its Axis must be axis_type='space', got "
                f"'{self.axis.axis_type}'."
            )
        if self.axis.sampling != "continuous":
            raise ValueError(
                f"DownsampledAxis '{name}': its Axis must be sampling='continuous', "
                f"since a position on it is measured."
            )
        if not isinstance(self.sigma, str) and not (
            math.isfinite(self.sigma) and self.sigma > 0
        ):
            raise ValueError(
                f"DownsampledAxis '{name}': sigma must be a column name or a finite "
                f"number above 0, got {self.sigma}."
            )
        return self


GaussianSplatAxis = Annotated[
    Union[SlicedAxis, DownsampledAxis], Field(discriminator="kind")
]


class ChannelColumn(CellierModel):
    """The column that says which channel a row belongs to.

    Parameters
    ----------
    column : str
        The source column: an integer from 0 to ``len(names) - 1``.  May be
        given as the first positional argument.
    names : tuple of str
        The channel names, in order.
    """

    model_config = ConfigDict(frozen=True)

    column: str
    names: tuple[str, ...]

    def __init__(self, column: str | None = None, /, **data: Any) -> None:
        if column is not None:
            data["column"] = column
        super().__init__(**data)

    @field_validator("names")
    @classmethod
    def _check_names(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        if not names or len(set(names)) != len(names):
            raise ValueError(
                f"ChannelColumn: names must be unique and not empty, got {names}."
            )
        return names


class ColorColumns(CellierModel):
    """The columns of a colour per localization.

    Colours are sRGB.  Each column is ``uint8``, or floating point from 0 to
    1; both are stored as ``uint8``.  Merged rows hold the mean of their
    localizations' colours in linear light, weighted by alpha, and the mean
    alpha.

    Parameters
    ----------
    red, green, blue : str
        The source columns.
    alpha : str or None
        The source column of the alpha; ``None`` (default) is opaque.
    """

    model_config = ConfigDict(frozen=True)

    red: str
    green: str
    blue: str
    alpha: str | None = None

    @property
    def columns(self) -> dict[str, str]:
        """The source column of each component that has one."""
        found = {name: getattr(self, name) for name in RESERVED_COLUMNS}
        return {name: column for name, column in found.items() if column is not None}


class GaussianSplatDeclaration(CellierModel):
    """The role of every column of a source, and the grid to build on.

    The arguments of `build_levels`, as one model.  It is written into every
    Parquet footer, so opening a store needs no arguments.

    Parameters
    ----------
    axes : tuple of SlicedAxis or DownsampledAxis
        The data axes, in data-axis order: two or three `DownsampledAxis` and
        any number of `SlicedAxis`.
    channel : ChannelColumn or None
        The channel column; ``None`` for one channel without a name.
    color : ColorColumns or None
        The columns of a colour per localization; ``None`` for no colours.
    attributes : tuple of str
        Columns kept in level 0 and read by picks only.
    drop : tuple of str
        Columns that are not copied.
    block_size : int
        Cells along a side of a brick.  A power of two.
    """

    model_config = ConfigDict(frozen=True)

    axes: tuple[GaussianSplatAxis, ...]
    channel: ChannelColumn | None = None
    color: ColorColumns | None = None
    attributes: tuple[str, ...] = ()
    drop: tuple[str, ...] = ()
    block_size: int = 128

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any):
        # No return type: with one, the JSON schema would lose the fields.
        # Releases without colours refuse the field, and can read these files.
        data = handler(self)
        if self.color is None:
            data.pop("color", None)
        return data

    @model_validator(mode="after")
    def _check(self) -> GaussianSplatDeclaration:
        n = len(self.downsampled)
        if n not in (2, 3):
            raise ValueError(
                f"two or three DownsampledAxis are needed, got {n}: the spatial axes "
                f"of the localizations."
            )
        names = [a.axis.name for a in self.axes]
        if len(set(names)) != len(names):
            raise ValueError(f"axis names must be unique, got {names}.")
        size = self.block_size
        if not 2 <= size <= 256 or size & (size - 1):
            raise ValueError(
                f"block_size must be a power of two from 2 to 256, got {size}."
            )
        if self.n_steps > MAX_STEPS:
            raise ValueError(
                f"at most {MAX_STEPS} steps in total over the sliced axes, got "
                + " x ".join(f"{a.n_steps} ({a.axis.name})" for a in self.sliced)
                + f" = {self.n_steps}.  Use fewer, wider steps."
            )
        self._check_roles()
        self._check_stored_names()
        return self

    def _roles(self) -> list[tuple[str, str]]:
        """``(column, role)`` for every column named, in order."""
        roles = []
        for a in self.axes:
            roles.append((a.column, f"{a.kind} axis '{a.axis.name}'"))
        for a in self.downsampled:
            if isinstance(a.sigma, str):
                roles.append((a.sigma, f"sigma of '{a.axis.name}'"))
        if self.channel is not None:
            roles.append((self.channel.column, "channel"))
        if self.color is not None:
            roles += [(c, name) for name, c in self.color.columns.items()]
        roles += [(c, "attribute") for c in self.attributes]
        roles += [(c, "drop") for c in self.drop]
        return roles

    def _check_roles(self) -> None:
        seen: dict[str, str] = {}
        sliced = {a.column for a in self.sliced}
        for column, role in self._roles():
            if column not in seen:
                seen[column] = role
                continue
            if column in sliced and role == "attribute":
                continue
            raise ValueError(
                f"column '{column}' has two roles: {seen[column]} and {role}.  Only "
                f"the source of a SlicedAxis may also be an attribute."
            )

    def _check_stored_names(self) -> None:
        """Refuse an attribute or an axis whose stored name is another's."""
        seen: set[str] = set()
        names = [
            *self.position_columns,
            *self.sigma_columns,
            *self.covariance_columns,
            *self.key_columns,
            "weight",
            "first_row",
            "row_count",
            *RESERVED_COLUMNS,
        ]
        for name in [*names, *self.attributes]:
            if name in seen:
                raise ValueError(
                    f"two columns of the levels would be named '{name}'.  Rename the "
                    f"axis or the attribute."
                )
            seen.add(name)

    # -- what the axes are ----------------------------------------------

    @property
    def sliced(self) -> tuple[SlicedAxis, ...]:
        """The sliced axes, in data-axis order."""
        return tuple(a for a in self.axes if isinstance(a, SlicedAxis))

    @property
    def downsampled(self) -> tuple[DownsampledAxis, ...]:
        """The downsampled axes, in data-axis order."""
        return tuple(a for a in self.axes if isinstance(a, DownsampledAxis))

    @property
    def downsampled_axes(self) -> tuple[int, ...]:
        """The data axes that are downsampled."""
        return tuple(
            i for i, a in enumerate(self.axes) if isinstance(a, DownsampledAxis)
        )

    @property
    def sliced_axes(self) -> tuple[int, ...]:
        """The data axes that are sliced."""
        return tuple(i for i, a in enumerate(self.axes) if isinstance(a, SlicedAxis))

    @property
    def step_shape(self) -> tuple[int, ...]:
        """Steps of each sliced axis."""
        return tuple(a.n_steps for a in self.sliced)

    @property
    def n_steps(self) -> int:
        """Steps in total, over every sliced axis."""
        return math.prod(self.step_shape)

    @property
    def n_channels(self) -> int:
        """Number of channels."""
        return 1 if self.channel is None else len(self.channel.names)

    @property
    def max_levels(self) -> int:
        """Levels whose cells are no larger than a base cell."""
        return self.block_size.bit_length()

    # -- the columns of the levels --------------------------------------

    @property
    def pairs(self) -> tuple[tuple[int, int], ...]:
        """Index pairs of a covariance's stored values."""
        n = len(self.downsampled)
        return tuple((i, j) for i in range(n) for j in range(i, n))

    @property
    def position_columns(self) -> tuple[str, ...]:
        """Stored position columns, one per downsampled axis."""
        return tuple(a.axis.name for a in self.downsampled)

    @property
    def sigma_columns(self) -> tuple[str, ...]:
        """Stored sigma columns of level 0."""
        return tuple(f"sigma_{n}" for n in self.position_columns)

    @property
    def covariance_columns(self) -> tuple[str, ...]:
        """Stored covariance columns of the merged levels."""
        n = self.position_columns
        return tuple(f"cov_{n[i]}{n[j]}" for i, j in self.pairs)

    @property
    def variance_columns(self) -> tuple[str, ...]:
        """The diagonal ones of `covariance_columns`."""
        return tuple(f"cov_{n}{n}" for n in self.position_columns)

    @property
    def key_columns(self) -> tuple[str, ...]:
        """Stored channel and step columns, as they are sorted."""
        channel = () if self.channel is None else ("channel",)
        return (*channel, *(a.axis.name for a in self.sliced))

    @property
    def color_columns(self) -> tuple[str, ...]:
        """Stored colour columns, ``uint8`` at every level; none without a colour."""
        return () if self.color is None else RESERVED_COLUMNS

    def draw_columns(self, level: int) -> tuple[str, ...]:
        """The columns a draw reads at *level*, as they are stored."""
        if level == 0:
            shape = self.sigma_columns
        else:
            shape = ("weight", *self.covariance_columns)
        return (*self.position_columns, *shape, *self.color_columns)

    @property
    def source_columns(self) -> tuple[str, ...]:
        """The source columns the builder reads."""
        roles = [c for c, role in self._roles() if role != "drop"]
        return tuple(dict.fromkeys(roles))

    def check_columns(self, columns: list[str]) -> None:
        """Require that *columns* are exactly the columns with a role.

        Raises
        ------
        ValueError
            Listing the columns without a role and the roles without a column.
        """
        known = {c for c, _ in self._roles()}
        named = dict.fromkeys(c for c, _ in self._roles())
        missing = [c for c in named if c not in columns]
        unknown = [c for c in columns if c not in known]
        problems = []
        if unknown:
            problems.append(
                f"columns without a role: {unknown}.  Give each a role, or list it "
                f"in attributes= (kept) or drop= (not copied)"
            )
        if missing:
            problems.append(f"columns that are not in the source: {missing}")
        if problems:
            raise ValueError(
                "; ".join(problems) + f".  The source has {list(columns)}."
            )
