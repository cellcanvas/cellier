"""The scale of a Gaussian splat store's axes in the world."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from cellier.transform import NonAffineTransformError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cellier.transform import BaseTransform


def linear_part(
    transform: BaseTransform, downsampled: Sequence[int], sliced: Sequence[int]
) -> np.ndarray:
    """The linear part of data to world on the downsampled axes.

    Parameters
    ----------
    transform : BaseTransform
        Data to world.
    downsampled, sliced : Sequence[int]
        The data axes of each role.

    Returns
    -------
    np.ndarray
        ``(n_world, n_downsampled)`` float64.

    Raises
    ------
    NonAffineTransformError
        If the transform is not affine on the downsampled axes.
    """
    affine = transform.to_affine()
    if affine is not None:
        return np.asarray(affine.linear, np.float64)[:, list(downsampled)]
    affine = transform.restrict(dict.fromkeys(sliced, 0.0)).to_affine()
    if affine is None:
        raise NonAffineTransformError(
            "the transform is not affine on the downsampled axes"
        )
    return np.asarray(affine.linear, np.float64)


def world_per_data(linear: np.ndarray) -> float:
    """World units per data unit, one number whatever the direction.

    ``det(A^T A) ** (1 / (2 n))`` of the linear part ``A`` on ``n`` axes: the
    edge of a cube of the same volume.
    """
    n = linear.shape[1]
    return float(np.linalg.det(linear.T @ linear) ** (1.0 / (2 * n)))
