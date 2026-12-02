"""A grid warped through a functax plan: ``Reproject(engine="interp")`` (#644).

A warp is one linear read-out built from the geometry. The centres c_k of
the target pixels go through φ, the map from the target CRS to the source
CRS, once on the host with pyproj, X_{*,k} = φ(c_k); a functax scheme then
plans H on the source grid at X_*, and every frame and band is
f̂(X_*) = H y. The source transform enters the plan as an array, so the
plan and its apply trace under ``jit`` on a JAX carrier.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyproj
from geoarray import GeoArray, Grid


__all__ = ["target_coordinates", "warp"]


def target_coordinates(target: Grid, source_crs: pyproj.CRS | None) -> np.ndarray:
    """X_* = φ(c): the target pixel centres in the source CRS, ``(M, 2)``.

    Row-major over the target (M = H′·W′), x then y. A centre pyproj cannot
    map comes back non-finite, and the plan marks it invalid.

    Example:
        >>> grid = Grid((10.0, 0.0, 0.0, 0.0, -10.0, 20.0), "EPSG:32613", (2, 2))
        >>> target_coordinates(grid, grid.crs).tolist()
        [[5.0, 15.0], [15.0, 15.0], [5.0, 5.0], [15.0, 5.0]]
    """
    from functax.geometry import pixel_centres

    x, y = pixel_centres(target)
    if source_crs is not None and target.crs is not None and target.crs != source_crs:
        # φ: target CRS -> source CRS, in (x, y) order whatever the axis order
        to_source = pyproj.Transformer.from_crs(target.crs, source_crs, always_xy=True)
        x, y = to_source.transform(x, y)
    return np.stack([np.ravel(x), np.ravel(y)], axis=-1).astype(np.float64)


def warp(
    gt: GeoArray,
    target: Grid,
    scheme: Any,
    boundary: str,
    coordinates: np.ndarray,
) -> tuple[Any, Any]:
    """f̂(X_*) = H y on every frame and band, and the fill of the result.

    A source pixel is nodata when any of its bands is non-finite or the
    fill (`GeoArray.valid_mask`, each frame on its own). Nodata is zeroed
    before the plan, and a target pixel that reads it with a non-zero
    weight is written with the fill in every band, as is one off the
    source grid. A float input keeps its dtype; an integer
    one keeps it under ``nearest`` and becomes float64 otherwise.

    Args:
        gt: The source carrier ``(..., H, W)``, NumPy or JAX.
        target: The target grid.
        scheme: The functax scheme (`resolve_scheme`).
        boundary: The scheme's edge boundary (`resolve_scheme`).
        coordinates: X_*, ``(H′·W′, 2)`` in ``gt``'s CRS (`target_coordinates`).

    Returns:
        The values ``(..., H′, W′)`` on JAX, and the output fill value.
    """
    import jax.numpy as jnp
    from functax.interp import Linear, Nearest, Policies

    policies = Policies(
        outside="nan", missing="propagate", boundary=boundary, extent="cells"
    )
    if isinstance(scheme, Nearest | Linear):
        source, points = _affine_source(gt, coordinates)
    else:
        source, points = _index_source(gt, coordinates)
    plan = scheme.plan(source, points, policies=policies)
    data = jnp.asarray(gt.data)
    # y: every frame and band flattened once, (..., H, W) -> (..., N)
    flat = data.reshape(*data.shape[:-2], gt.height * gt.width)
    # a pixel is nodata when any of its bands is (valid_mask's rule); frames
    # (time) stay apart, so each frame reads its own valid pixels
    valid_pixels = jnp.asarray(gt.valid_mask(keep_time=True))
    for axis, dim in enumerate(gt.dims[:-2]):
        if dim != "time":
            valid_pixels = jnp.expand_dims(valid_pixels, axis)
    pixels = valid_pixels.reshape(*valid_pixels.shape[:-2], gt.height * gt.width)
    usable = jnp.broadcast_to(pixels, flat.shape)
    clean = jnp.where(usable, flat, jnp.zeros((), flat.dtype))
    # f̂ = H 𝒮(y) for every frame and band at once
    values = plan(clean)
    taps = plan.read.indices
    # a nodata tap with weight > 0 leaves the target pixel unsupported
    supported = jnp.all(usable[..., taps] | (plan.read.weights == 0), axis=-1)
    valid = supported & plan.valid
    floating = flat.dtype.kind in "fc"
    if floating or isinstance(scheme, Nearest):
        # a float input keeps its dtype; nearest copies values, so any dtype
        values = values.astype(flat.dtype)
    fill = gt.fill_value
    if values.dtype.kind in "fc":
        fill = fill if floating and fill is not None else float("nan")
    # an integer carrier without a fill cannot mark nodata, and 0 may be data:
    # unsupported targets read 0 (as the GDAL engine writes them) and no value
    # is declared nodata
    written = 0 if fill is None else fill
    out = jnp.where(valid, values, jnp.asarray(written, dtype=values.dtype))
    return out.reshape(*data.shape[:-2], *target.shape), fill


def _affine_source(gt: GeoArray, coordinates: np.ndarray) -> tuple[Any, Any]:
    """The source as its ``AffineGrid`` and X_* as points in its CRS."""
    import jax.numpy as jnp
    from functax.geometry import AffineGrid, Points

    source = AffineGrid(jnp.asarray(gt.transform), (gt.height, gt.width))
    return source, Points(jnp.asarray(coordinates))


def _index_source(gt: GeoArray, coordinates: np.ndarray) -> tuple[Any, Any]:
    """The source in pixel-index space and X_* as fractional (row, col).

    The same read-out as on the ``AffineGrid``: pixel (i, j) has its centre at
    (i + ½, j + ½) and its cell from i to i + 1, and a target x maps to
    (row, col) through T⁻¹. functax's cubic and spline plans refuse an
    ``AffineGrid`` source (an ``IndexError`` while checking its axes), so the
    wider schemes read the equivalent ``RectilinearGrid`` instead.
    """
    import jax.numpy as jnp
    from functax.geometry import Axis, Points, RectilinearGrid

    a, b, c, d, e, f = (
        jnp.asarray(gt.transform, dtype=jnp.float64)[k] for k in range(6)
    )
    x = jnp.asarray(coordinates[:, 0])
    y = jnp.asarray(coordinates[:, 1])
    # (col, row) = A⁻¹ (x − c, y − f), with A = [[a, b], [d, e]]
    determinant = a * e - b * d
    dx, dy = x - c, y - f
    col = (e * dx - b * dy) / determinant
    row = (a * dy - d * dx) / determinant

    def axis(n: int) -> Any:
        edges = jnp.arange(n + 1, dtype=jnp.float64)
        return Axis(edges[:-1] + 0.5, edges=edges)

    source = RectilinearGrid((axis(gt.height), axis(gt.width)))
    return source, Points(jnp.stack([row, col], axis=-1))
