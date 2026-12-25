"""Gaussian splats that are rewritten every frame."""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import PrivateAttr, field_validator

from cellier.data._base_data_store import BaseDataStore
from cellier.data._dataset_info import DatasetInfo, RowSection, format_bytes
from cellier.data.gaussian_splat._color import pack_colors

#: One splat, as the splat shaders read it: position, weight, the six numbers
#: of the covariance (``cov_a`` holds 00, 01, 02, 11 and ``cov_b`` 12, 22),
#: the splat's own colour (sRGB, red, green, blue, alpha) and the channel
#: number.  Positions and covariances are in
#: data coordinates, data axis order; a 2D store leaves the third zero.  The
#: same layout as ``cellier.render._splats.INSTANCE_DTYPE``, stated here so
#: that the data layer does not import the renderer.
SPLAT_INSTANCE_DTYPE = np.dtype(
    [
        ("position", "<f4", 3),
        ("weight", "<f4"),
        ("cov_a", "<f4", 4),
        ("cov_b", "<f4", 2),
        ("color", "u1", 4),
        ("channel", "<u4"),
    ]
)

#: Where each covariance entry ``(row, column)`` goes in an instance.
_COVARIANCE_SLOTS = (
    ("cov_a", 0, 0, 0),
    ("cov_a", 1, 0, 1),
    ("cov_a", 2, 0, 2),
    ("cov_a", 3, 1, 1),
    ("cov_b", 0, 1, 2),
    ("cov_b", 1, 2, 2),
)


class GaussianSplatMemoryStore(BaseDataStore):
    """Gaussian splats rewritten as often as every frame.

    The store holds the latest frame and announces each write as a
    ``"contents"`` change, which the render visual answers by writing the
    frame into its GPU buffer: no reslice, no reads, no rate cap.  Its extent
    is the declared ``bounds``, not the splats, so camera fit and the scene
    box stay still while the splats move.

    Write from the thread that runs the viewer's event loop.  The splats are
    not saved with a viewer: a loaded store has its bounds and no splats
    until the next write.

    Parameters
    ----------
    bounds : tuple[tuple[float, float], ...]
        ``(low, high)`` per data axis, 2 or 3 axes, in data coordinates.
        Reassigning it is an ``"extent"`` change.
    name : str
        Human-readable label.
    id : UUID4
        Unique identifier.
    data_coordinate_systems : list[DataCoordinateSystem]
        One system with one axis per bound.  Empty by default, in which case
        the store takes the scene's world axes when it is added to a scene.
    level_scales, level_translations : list[tuple[float, ...]]
        Unused by this single-resolution store.
    level_transforms : list[AffineTransform]
        The level 0 identity.  Not normally passed.

    Examples
    --------
    >>> store = GaussianSplatMemoryStore(bounds=((0, 10), (0, 10), (0, 10)))
    >>> store.write(np.random.uniform(0, 10, (1000, 3)), sigma=0.5)
    >>> store.n_splats
    1000
    """

    store_type: Literal["gaussian_splat_memory"] = "gaussian_splat_memory"
    _EXTENT_FIELDS: ClassVar[frozenset[str]] = frozenset({"bounds"})
    DATASET_INFO_LABEL: ClassVar[str] = "in-memory Gaussian splats"
    name: str = "gaussian_splat_memory_store"
    bounds: tuple[tuple[float, float], ...]

    _instances: np.ndarray = PrivateAttr(
        default_factory=lambda: np.zeros(0, SPLAT_INSTANCE_DTYPE)
    )
    _frame: int = PrivateAttr(default=0)

    @field_validator("bounds")
    @classmethod
    def _check_bounds(
        cls, bounds: tuple[tuple[float, float], ...]
    ) -> tuple[tuple[float, float], ...]:
        if len(bounds) not in (2, 3):
            raise ValueError(f"bounds needs 2 or 3 axes; got {len(bounds)}.")
        for low, high in bounds:
            if not low < high:
                raise ValueError(
                    f"each bound must be (low, high) with low < high; got {bounds}."
                )
        return tuple((float(low), float(high)) for low, high in bounds)

    # ------------------------------------------------------------------
    # What it holds
    # ------------------------------------------------------------------

    @property
    def ndim(self) -> int:
        """Number of data axes: 2 or 3."""
        return len(self.bounds)

    @property
    def axis_extents(self) -> tuple[tuple[float, float], ...]:
        """The declared ``bounds``."""
        return self.bounds

    @property
    def instances(self) -> np.ndarray:
        """The latest frame, of `SPLAT_INSTANCE_DTYPE`.  Do not write to it."""
        return self._instances

    @property
    def n_splats(self) -> int:
        """Splats in the latest frame."""
        return len(self._instances)

    @property
    def frame(self) -> int:
        """How many frames have been written; a reader compares it to its own."""
        return self._frame

    def dataset_info(self) -> DatasetInfo:
        """Describe the store: splats, axes, bounds, memory."""
        rows = [
            *self._identity_rows(),
            ("Splats", f"{self.n_splats:,}"),
            ("Dimensions", str(self.ndim)),
            ("Bounds", ", ".join(f"{low:g} to {high:g}" for low, high in self.bounds)),
            ("Frames written", f"{self._frame:,}"),
            ("Memory", format_bytes(self._instances.nbytes)),
        ]
        return DatasetInfo(sections=[RowSection(None, rows)])

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def write_instances(self, instances: np.ndarray) -> None:
        """Replace the splats with an array packed by the caller.

        The array is kept, not copied: do not write to it until the next
        call.  This is the fast path for callers that pack in a compiled
        kernel; `write` packs columns with NumPy.

        Parameters
        ----------
        instances : np.ndarray
            One-dimensional, of `SPLAT_INSTANCE_DTYPE`.  A splat with weight
            0 or less, or a channel the visual does not draw, costs no fill.
            ``color`` is the splat's own sRGB colour and alpha.  An array
            that starts as ``np.zeros`` has alpha 0, which is transparent:
            fill ``color`` with 255 for opaque white.

        Raises
        ------
        TypeError
            If *instances* is not a one-dimensional array of the dtype.
        """
        if (
            not isinstance(instances, np.ndarray)
            or instances.dtype != SPLAT_INSTANCE_DTYPE
            or instances.ndim != 1
        ):
            raise TypeError(
                "instances must be a one-dimensional array of SPLAT_INSTANCE_DTYPE; "
                f"got {getattr(instances, 'dtype', type(instances))} with shape "
                f"{getattr(instances, 'shape', None)}."
            )
        self._instances = np.ascontiguousarray(instances)
        self._frame += 1
        self.notify_changed("contents")

    def write(
        self,
        positions: Any,
        weights: Any = None,
        sigma: Any = None,
        covariance: Any = None,
        channel: Any = 0,
        colors: Any = None,
    ) -> None:
        """Replace the splats from columns.

        Parameters
        ----------
        positions : array-like
            ``(n, ndim)``, data coordinates, data axis order.
        weights : array-like or None
            ``(n,)``, or ``None`` for 1 each.  Splats of weight 0 or less are
            not drawn.
        sigma : float, array-like or None
            Isotropic standard deviation in data units, one number or
            ``(n,)``.  Give this or ``covariance``; neither means 1.
        covariance : array-like or None
            ``(n, ndim, ndim)`` symmetric, data units squared.
        channel : int or array-like
            The channel number of every splat, or ``(n,)``.  Default 0.
        colors : array-like or None
            The splats' own sRGB colours: one, ``(3,)`` or ``(4,)``, or one
            per splat, ``(n, 3)`` or ``(n, 4)``.  ``uint8`` (copied as is, the
            fastest) or floats from 0 to 1; three numbers are opaque.
            ``None`` is opaque white.

        Raises
        ------
        ValueError
            If the shapes do not fit, if both ``sigma`` and ``covariance``
            are given, or if a colour is out of range.
        TypeError
            If ``colors`` is neither ``uint8`` nor floating point.
        """
        positions = np.asarray(positions, np.float32)
        ndim = self.ndim
        if positions.ndim != 2 or positions.shape[1] != ndim:
            raise ValueError(
                f"positions must be (n, {ndim}); got shape {positions.shape}."
            )
        if sigma is not None and covariance is not None:
            raise ValueError("give sigma or covariance, not both.")
        n = len(positions)
        instances = np.zeros(n, SPLAT_INSTANCE_DTYPE)
        instances["position"][:, :ndim] = positions
        instances["weight"] = 1.0 if weights is None else _column(weights, n, "weights")
        instances["channel"] = _column(channel, n, "channel", np.uint32)
        if covariance is not None:
            covariance = np.asarray(covariance, np.float32)
            if covariance.shape != (n, ndim, ndim):
                raise ValueError(
                    f"covariance must be ({n}, {ndim}, {ndim}); "
                    f"got shape {covariance.shape}."
                )
            for field, slot, row, column in _COVARIANCE_SLOTS:
                if row < ndim and column < ndim:
                    instances[field][:, slot] = covariance[:, row, column]
        else:
            variance = np.square(_column(1.0 if sigma is None else sigma, n, "sigma"))
            for field, slot, row, column in _COVARIANCE_SLOTS:
                if row == column and row < ndim:
                    instances[field][:, slot] = variance
        instances["color"] = 255 if colors is None else pack_colors(colors, n)
        self.write_instances(instances)


def _column(value: Any, n: int, name: str, dtype: Any = np.float32) -> np.ndarray:
    """*value* as ``(n,)``, from one number or a column."""
    column = np.asarray(value, dtype)
    if column.ndim == 0:
        return np.full(n, column, dtype)
    if column.shape != (n,):
        raise ValueError(f"{name} must be one number or ({n},); got {column.shape}.")
    return column
