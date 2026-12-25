"""NumPy stencils: which pixels a fractional position reads, and their weights.

A `Stencil` is the sparse read-out H of a raster y at M positions, row by row:

    (H y)ₘ = ∑ₛ wₘₛ y[iₘₛ],

with S taps iₘₛ on the raster flattened row-major. The conventions are those of
the functax plans geoops uses on JAX carriers (``extent="cells"``,
``boundary="edge"``): pixel centres sit at the integers, a position is inside
within half a pixel of the outer centres, and a tap past the edge reads the edge
pixel. NumPy input takes these, so it needs no JAX and compiles nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np


if TYPE_CHECKING:
    from jaxtyping import Bool, Float, Int


__all__ = ["Stencil", "pixel_stencil"]


class Stencil(NamedTuple):
    """The taps of M positions on a flat raster, their weights, and who is inside."""

    indices: Int[np.ndarray, "obs tap"]
    weights: Float[np.ndarray, "obs tap"]
    valid: Bool[np.ndarray, " obs"]


def pixel_stencil(
    shape: tuple[int, int],
    row: Float[np.ndarray, " obs"],
    col: Float[np.ndarray, " obs"],
    method: str,
) -> Stencil:
    """The stencil of an ``(H, W)`` raster at fractional ``(row, col)`` positions.

    Args:
        shape: The raster's ``(H, W)``.
        row: The fractional row of each position, finite, centres at the integers.
        col: The fractional column of each position.
        method: ``"nearest"`` (one tap, a tie to the lower pixel) or
            ``"bilinear"`` (four taps).

    Returns:
        The `Stencil`; a position off the raster is not valid.

    Example:
        >>> import numpy as np
        >>> h = pixel_stencil((2, 3), np.array([0.5]), np.array([1.25]), "bilinear")
        >>> h.indices.tolist(), h.weights.tolist(), h.valid.tolist()
        ([[1, 2, 4, 5]], [[0.375, 0.125, 0.375, 0.125]], [True])
    """
    height, width = shape
    row_taps, row_weights = _axis_taps(row, height, method)
    col_taps, col_weights = _axis_taps(col, width, method)
    # the tensor product of the two axes, row taps outermost
    taps_shape = (len(row), row_taps.shape[1] * col_taps.shape[1])
    indices = row_taps[:, :, None] * width + col_taps[:, None, :]
    indices = indices.reshape(taps_shape)
    weights = (row_weights[:, :, None] * col_weights[:, None, :]).reshape(taps_shape)
    inside_rows = (row >= -0.5) & (row <= height - 0.5)
    inside_cols = (col >= -0.5) & (col <= width - 0.5)
    return Stencil(indices, weights, inside_rows & inside_cols)


def _axis_taps(
    position: Float[np.ndarray, " obs"], size: int, method: str
) -> tuple[Int[np.ndarray, "obs tap"], Float[np.ndarray, "obs tap"]]:
    """The taps and weights along one axis of ``size`` pixels, taps past an end on it."""
    if method == "nearest":
        # a tie, k + ½, goes to pixel k
        taps = np.ceil(position - 0.5)[:, None]
        weights = np.ones_like(taps)
    else:
        lower = np.floor(position)
        # t = u − ⌊u⌋, and the weights 1 − t and t
        offset = position - lower
        taps = np.stack([lower, lower + 1], axis=-1)
        weights = np.stack([1 - offset, offset], axis=-1)
    return np.clip(taps, 0, size - 1).astype(np.intp), weights
