"""sRGB colours of splats: into bytes, and to and from linear light."""

from __future__ import annotations

import numpy as np


def _to_linear(value: np.ndarray) -> np.ndarray:
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


#: Linear light of each sRGB byte.
LINEAR_OF_BYTE: np.ndarray = _to_linear(np.arange(256) / 255.0)


def bytes_of_linear(value: np.ndarray) -> np.ndarray:
    """Linear light, 0 to 1, as sRGB bytes."""
    value = np.clip(value, 0.0, 1.0)
    encoded = np.where(
        value <= 0.0031308, value * 12.92, 1.055 * value ** (1 / 2.4) - 0.055
    )
    return bytes_of_floats(encoded)


def bytes_of_floats(value: np.ndarray) -> np.ndarray:
    """Numbers from 0 to 1 as bytes, to the nearest."""
    return np.rint(value * 255.0).astype(np.uint8)


def pack_colors(colors: object, n: int) -> np.ndarray:
    """A caller's sRGB colours as ``uint8`` RGBA.

    Parameters
    ----------
    colors : array-like
        ``(3,)``, ``(4,)``, ``(n, 3)`` or ``(n, 4)``: ``uint8``, or floats
        from 0 to 1.
    n : int
        The number of splats.

    Returns
    -------
    np.ndarray
        ``(4,)`` or ``(n, 4)``.  Three numbers are opaque.
    """
    colors = np.asarray(colors)
    shape = colors.shape
    if shape not in ((3,), (4,), (n, 3), (n, 4)):
        raise ValueError(
            f"colors must be one colour, (3,) or (4,), or one per splat, ({n}, 3) or "
            f"({n}, 4); got shape {shape}."
        )
    if colors.dtype != np.uint8:
        if not np.issubdtype(colors.dtype, np.floating):
            raise TypeError(
                f"colors must be uint8, or floats from 0 to 1; got {colors.dtype}."
            )
        # Written so that a NaN fails too.
        if colors.size and not (colors.min() >= 0 and colors.max() <= 1):
            raise ValueError("colors given as floats must be finite and from 0 to 1.")
        colors = bytes_of_floats(colors)
    if shape[-1] == 4:
        return colors
    opaque = np.full((*shape[:-1], 4), 255, np.uint8)
    opaque[..., :3] = colors
    return opaque
