"""NumPy stencils: which pixels a fractional position reads, and their weights.

A `Stencil` is the sparse read-out H of a raster y at M positions, row by row:

    (H y)ₘ = ∑ₛ wₘₛ y[iₘₛ],

with S taps iₘₛ on the raster flattened row-major. The conventions are those of
the functax plans geoops uses on JAX carriers (``extent="cells"``,
``boundary="edge"``): pixel centres sit at the integers, a position is inside
within half a pixel of the outer centres, and a tap past the edge reads the edge
pixel (the cubic B-spline mirrors it instead, as its prefilter does). NumPy input
takes these, so it needs no JAX and compiles nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy import ndimage, sparse


if TYPE_CHECKING:
    from jaxtyping import Bool, Float, Int, Num


__all__ = ["ReadOut", "Stencil", "pixel_stencil", "read_out", "spline_coefficients"]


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
        row: The fractional row of each position, centres at the integers.
        col: The fractional column of each position.
        method: ``"nearest"`` (one tap, a tie to the lower pixel),
            ``"bilinear"`` (four taps), ``"cubic"`` (Keys, a = −½, 16 taps) or
            ``"cubic_spline"`` (16 taps on the `spline_coefficients` of the raster).

    Returns:
        The `Stencil`; a position off the raster, or not finite, is not valid.

    Example:
        >>> import numpy as np
        >>> h = pixel_stencil((2, 3), np.array([0.5]), np.array([1.25]), "bilinear")
        >>> h.indices.tolist(), h.weights.tolist(), h.valid.tolist()
        ([[1, 2, 4, 5]], [[0.375, 0.125, 0.375, 0.125]], [True])
    """
    height, width = shape
    inside_rows = (row >= -0.5) & (row <= height - 0.5)
    inside_cols = (col >= -0.5) & (col <= width - 0.5)
    valid = inside_rows & inside_cols
    # a missing position reads pixel (0, 0); it is not valid
    finite = np.isfinite(row) & np.isfinite(col)
    row = np.where(finite, row, 0.0)
    col = np.where(finite, col, 0.0)
    row_taps, row_weights = _axis_taps(row, height, method)
    col_taps, col_weights = _axis_taps(col, width, method)
    # the tensor product of the two axes, row taps outermost
    taps_shape = (len(row), row_taps.shape[1] * col_taps.shape[1])
    indices = row_taps[:, :, None] * width + col_taps[:, None, :]
    indices = indices.reshape(taps_shape)
    weights = (row_weights[:, :, None] * col_weights[:, None, :]).reshape(taps_shape)
    return Stencil(indices, weights, valid)


class ReadOut(NamedTuple):
    """H as a sparse matrix, applied both ways: ``readout(y)`` and ``adjoint(z)``.

    With 𝒮 the B-spline prefilter (the identity for the other schemes), the
    values at the positions are H 𝒮 y, and the adjoint spreads 𝒮ᵀ Hᵀ z.
    """

    matrix: sparse.csr_array
    shape: tuple[int, int]
    valid: Bool[np.ndarray, " obs"]
    prefilter: bool

    def __call__(self, image: Num[np.ndarray, "h w"]) -> Float[np.ndarray, " obs"]:
        """H 𝒮 y; a position off the raster reads NaN."""
        source = image.astype(np.float64)
        if self.prefilter:
            source = spline_coefficients(source)
        return np.where(self.valid, self.matrix @ source.ravel(), np.nan)

    def adjoint(self, values: Num[np.ndarray, " obs"]) -> Float[np.ndarray, "h w"]:
        """𝒮ᵀ Hᵀ z; a position off the raster adds nothing."""
        spread = (self.matrix.T @ values).reshape(self.shape)
        if self.prefilter:
            # 𝒮 inverts B, whose first and last rows the mirror doubles. D B is
            # symmetric for D halving those rows, so 𝒮ᵀ = D 𝒮 D⁻¹
            scale = np.outer(*(_mirror_scale(size) for size in self.shape))
            spread = scale * spline_coefficients(spread / scale)
        return spread


def read_out(
    shape: tuple[int, int],
    row: Float[np.ndarray, " obs"],
    col: Float[np.ndarray, " obs"],
    method: str,
) -> ReadOut:
    """`pixel_stencil` as a sparse matrix, for a caller that needs the adjoint too.

    Example:
        >>> import numpy as np
        >>> h = read_out((2, 3), np.array([0.5]), np.array([1.5]), "bilinear")
        >>> h(np.arange(6.0).reshape(2, 3)).tolist()
        [3.0]
        >>> h.adjoint(np.ones(1)).tolist()
        [[0.0, 0.25, 0.25], [0.0, 0.25, 0.25]]
    """
    stencil = pixel_stencil(shape, row, col, method)
    n_obs, n_taps = stencil.indices.shape
    weights = np.where(stencil.valid[:, None], stencil.weights, 0.0)
    matrix = sparse.csr_array(
        (weights.ravel(), stencil.indices.ravel(), np.arange(n_obs + 1) * n_taps),
        shape=(n_obs, shape[0] * shape[1]),
    )
    return ReadOut(matrix, shape, stencil.valid, method == "cubic_spline")


def _mirror_scale(size: int) -> Float[np.ndarray, " size"]:
    """D's diagonal: ½ at both ends, where the mirror doubles B's off-diagonal."""
    scale = np.ones(size)
    if size > 1:
        scale[[0, -1]] = 0.5
    return scale


def spline_coefficients(image: Num[np.ndarray, "*batch h w"]) -> np.ndarray:
    """The cubic B-spline coefficients of every ``(H, W)`` image, mirrored at the edges.

    A B-spline does not pass through its coefficients, so a ``"cubic_spline"``
    stencil reads these in place of the pixels.
    """
    coefficients = image
    for axis in (-2, -1):
        coefficients = ndimage.spline_filter1d(
            coefficients, order=3, axis=axis, mode="mirror"
        )
    return coefficients


def _axis_taps(
    position: Float[np.ndarray, " obs"], size: int, method: str
) -> tuple[Int[np.ndarray, "obs tap"], Float[np.ndarray, "obs tap"]]:
    """The taps and weights along one axis of ``size`` pixels, taps past an end on it."""
    if method == "nearest":
        # a tie, k + ½, goes to pixel k; one off the raster to the closest edge
        taps = np.ceil(position - 0.5)[:, None]
        return _on_edge(taps, size), np.ones_like(taps)
    lower = np.floor(position)
    # t = u − ⌊u⌋ ∈ [0, 1)
    t = position - lower
    if method == "bilinear":
        taps = np.stack([lower, lower + 1], axis=-1)
        return _on_edge(taps, size), np.stack([1 - t, t], axis=-1)
    taps = np.stack([lower - 1, lower, lower + 1, lower + 2], axis=-1)
    s = 1 - t
    if method == "cubic":
        # Keys's kernel at the distances 1 + t, t, 1 − t and 2 − t, with a = −½
        weights = [
            ((-0.5 * t + 1) * t - 0.5) * t,
            (1.5 * t - 2.5) * t * t + 1,
            (1.5 * s - 2.5) * s * s + 1,
            ((-0.5 * s + 1) * s - 0.5) * s,
        ]
        return _on_edge(taps, size), np.stack(weights, axis=-1)
    # β³ at the same distances
    weights = [
        s**3 / 6,
        ((3 * t - 6) * t * t + 4) / 6,
        ((3 * s - 6) * s * s + 4) / 6,
        t**3 / 6,
    ]
    return _mirrored(taps, size), np.stack(weights, axis=-1)


def _on_edge(taps: np.ndarray, size: int) -> Int[np.ndarray, "obs tap"]:
    """A tap past an end reads the end pixel."""
    return np.clip(taps, 0, size - 1).astype(np.intp)


def _mirrored(taps: np.ndarray, size: int) -> Int[np.ndarray, "obs tap"]:
    """A tap past an end reads the pixel mirrored about the end centre."""
    if size == 1:
        return np.zeros(taps.shape, dtype=np.intp)
    # the raster and its mirror image repeat with this period
    period = 2 * (size - 1)
    folded = np.mod(taps, period)
    return np.minimum(folded, period - folded).astype(np.intp)
