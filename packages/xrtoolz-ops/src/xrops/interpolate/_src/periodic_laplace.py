"""The harmonic fill on a periodic longitude: Δu = 0 in the holes, solved directly.

The discrete problem is the five-point Laplacian on the hole cells alone. A
row at the first or last latitude mirrors, so its neighbour off the grid adds
nothing, and the first and last longitudes are neighbours. For the holes z,
with n_i the number of neighbours of hole i, that is

    n_i z_i - Σ (its hole neighbours) = Σ (its known neighbours),

a sparse symmetric positive definite system, factorised once. The fill runs
once per field and is irregular (the holes set the matrix), so it stays on
SciPy rather than JAX.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float


# (lat, lon) steps to the four neighbours of the five-point Laplacian
_NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def fill_periodic_laplace(
    field: Float[np.ndarray, "lat lon"],
) -> Float[np.ndarray, "lat lon"]:
    """The float64 field with its non-finite cells solved for, the others untouched.

    Args:
        field: Values on a grid whose last axis is periodic. At least one cell
            is finite.

    Returns:
        A new array of the same shape.

    Raises:
        ValueError: If no cell is finite.

    Example:
        >>> field = np.array([[np.nan, 2.0, 0.0, 4.0]])
        >>> fill_periodic_laplace(field).round(6).tolist()
        [[3.0, 2.0, 0.0, 4.0]]
    """
    # the solver is loaded only when a gap is filled
    from scipy import sparse
    from scipy.sparse.linalg import splu

    filled = np.array(field, dtype=np.float64)
    hole = ~np.isfinite(filled)
    if hole.all():
        raise ValueError("fill_periodic_laplace needs at least one finite cell")
    lat, lon = np.nonzero(hole)
    if lat.size == 0:
        return filled
    n_lat, n_lon = filled.shape
    unknowns = np.arange(lat.size)
    unknown_at = np.full(filled.shape, -1)
    unknown_at[hole] = unknowns

    degree = np.zeros(lat.size)
    rhs = np.zeros(lat.size)
    rows, columns = [], []
    for down, right in _NEIGHBOURS:
        inside = (lat + down >= 0) & (lat + down < n_lat)
        here = unknowns[inside]
        there = (lat[inside] + down, (lon[inside] + right) % n_lon)
        unknown = hole[there]
        degree[here] += 1.0
        rows.append(here[unknown])
        columns.append(unknown_at[there][unknown])
        rhs[here[~unknown]] += filled[there][~unknown]
    row, column = np.concatenate(rows), np.concatenate(columns)
    # n_i z_i - Σ z_j = Σ u_known
    system = sparse.diags(degree) - sparse.coo_matrix(
        (np.ones(row.size), (row, column)), shape=(lat.size, lat.size)
    )
    # symmetric positive definite: a symmetric ordering, and no pivoting
    factor = splu(
        system.tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    filled[hole] = factor.solve(rhs)
    return filled


__all__ = ["fill_periodic_laplace"]
