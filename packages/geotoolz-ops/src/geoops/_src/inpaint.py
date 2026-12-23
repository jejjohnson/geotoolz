"""Gap fills solved on the holes alone: Δu = 0 or Δ²u = 0, the known pixels fixed.

The discrete problem is the one of ``functax.project.fill_gaps``: the
five-point Laplacian L with edge-repeat boundaries (the ghost pixel past the
raster edge is the edge pixel, so a neighbour off the raster adds nothing), and
for the holes z, with y₀ the image zeroed in them and Q the columns of the hole
pixels,

    laplace:     -QᵀLQ z = QᵀL y₀
    biharmonic:  (LQ)ᵀ(LQ) z = -(LQ)ᵀ L y₀.

A row reaches 1 px (Laplace) or 2 px (biharmonic), so the system holds the hole
pixels only and the rest of the raster never enters it. Holes further apart
than that do not couple: they are separate blocks of one sparse matrix, which a
direct solve factorises one by one. The cost follows the holes, not the raster.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from jaxtyping import Bool, Float


__all__ = ["fill_gaps"]

# (row, col) steps to the four neighbours of the five-point Laplacian
_NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def fill_gaps(
    image: Float[np.ndarray, "*batch row col"],
    observed: Bool[np.ndarray, "row col"],
    *,
    method: str,
) -> Float[np.ndarray, "*batch row col"]:
    """The float64 image with the unobserved pixels solved for, the others untouched.

    Algorithm:
        1. LQ, the Laplacian's columns at the hole pixels.
        2. L y₀ at the rows LQ touches, from the observed pixels.
        3. Assemble the symmetric positive definite system and factorise it
           once; every leading index is a right-hand side.

    Args:
        image: ``(*batch, H, W)`` values; the unobserved pixels are never read.
        observed: ``(H, W)`` mask, ``True`` at the pixels kept as they are; at
            least one is.
        method: ``"laplace"`` (Δu = 0) or ``"biharmonic"`` (Δ²u = 0) in the holes.

    Returns:
        A new array, ``(*batch, H, W)``.

    Raises:
        ValueError: ``method`` is unknown, or no pixel is observed.

    Example:
        >>> image = np.array([[0.0, 1.0, np.nan, np.nan, 0.0]])
        >>> fill_gaps(image, np.isfinite(image), method="laplace").round(6).tolist()
        [[0.0, 1.0, 0.666667, 0.333333, 0.0]]
        >>> fill_gaps(image, np.isfinite(image), method="biharmonic").round(6).tolist()
        [[0.0, 1.0, 1.0, 0.5, 0.0]]
    """
    # the solver is loaded only when a gap is filled
    from scipy import sparse
    from scipy.sparse.linalg import splu

    if method not in ("laplace", "biharmonic"):
        raise ValueError(f"method is 'laplace' or 'biharmonic', got {method!r}")
    filled = np.array(image, dtype=np.float64)
    holes = np.flatnonzero(~observed)
    if holes.size == 0:
        return filled
    if holes.size == observed.size:
        raise ValueError("fill_gaps needs at least one observed pixel")
    # a view: writing the holes below writes ``filled``
    flat = filled.reshape(-1, observed.size)
    flat[:, holes] = 0.0

    # --- LQ ---
    columns = np.arange(holes.size)
    degree = np.zeros(holes.size)
    touched, touching = [], []
    for neighbour, inside in _neighbours(holes, observed.shape):
        degree += inside
        touched.append(neighbour[inside])
        touching.append(columns[inside])
    weights = np.concatenate([np.ones(sum(map(len, touched))), -degree])
    rows, row_of = np.unique(np.concatenate([*touched, holes]), return_inverse=True)
    hole_columns = sparse.csc_matrix(
        (weights, (row_of, np.concatenate([*touching, columns]))),
        shape=(rows.size, holes.size),
    )

    # --- L y₀ at the rows of LQ ---
    laplacian = np.zeros((flat.shape[0], rows.size))
    for neighbour, inside in _neighbours(rows, observed.shape):
        here, there = rows[inside], neighbour[inside]
        laplacian[:, inside] += flat[:, there] - flat[:, here]

    if method == "laplace":
        at_holes = np.searchsorted(rows, holes)
        # -QᵀLQ z = QᵀL y₀
        system = -hole_columns[at_holes]
        rhs = laplacian[:, at_holes].T
    else:
        # (LQ)ᵀ(LQ) z = -(LQ)ᵀ L y₀
        system = hole_columns.T @ hole_columns
        rhs = -(hole_columns.T @ laplacian.T)
    # symmetric positive definite: a symmetric ordering, and no pivoting
    factor = splu(
        system.tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    flat[:, holes] = factor.solve(rhs).T
    return filled


def _neighbours(
    pixels: np.ndarray, shape: tuple[int, ...]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The four neighbours of flat pixel indices, and whether each is on the raster."""
    height, width = shape
    row, col = np.divmod(pixels, width)
    return [
        (
            pixels + down * width + right,
            (row + down >= 0)
            & (row + down < height)
            & (col + right >= 0)
            & (col + right < width),
        )
        for down, right in _NEIGHBOURS
    ]
