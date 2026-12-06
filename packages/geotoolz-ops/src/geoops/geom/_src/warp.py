"""A grid warped through a functax plan: ``Reproject(engine="interp")`` (#644).

A warp is one linear read-out built from the geometry. The centres c_k of
the target pixels go through φ, the map from the target CRS to the source
CRS, once on the host with pyproj, X_{*,k} = φ(c_k); a functax scheme then
plans H on the source grid at X_*, and every frame and band is
f̂(X_*) = H y. The source transform enters the plan as an array, so the
plan and its apply trace under ``jit`` on a JAX carrier.

The plan itself is `coordinate_plan` (#863): H on a source grid's index space,
read at fractional (row, col) positions the caller gives. A warp computes
those positions from the target grid through T⁻¹; SAR geocoding takes them
from the radar geometry, and terrain flattening needs H's adjoint.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyproj
from geoarray import GeoArray, Grid

from geoops._src.optional import optional_module
from geoops.geom._src.array import resolve_scheme


__all__ = ["coordinate_plan", "target_coordinates", "warp"]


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
    from functax.interp import Nearest

    row, col = _source_indices(gt, coordinates)
    plan = coordinate_plan(
        (gt.height, gt.width), row, col, scheme=scheme, boundary=boundary
    )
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


def coordinate_plan(
    source_shape: tuple[int, int],
    row: Any,
    col: Any,
    *,
    scheme: Any = "linear",
    boundary: str | None = None,
    outside: str = "nan",
) -> Any:
    """H: a functax plan reading an ``(H, W)`` grid at N fractional (row, col).

    Pixel (i, j) has its centre at (row, col) = (i, j) and its cell from
    i − ½ to i + ½, so an integer position reads that pixel exactly and a
    position is inside the grid when it lies in [−½, H − ½] × [−½, W − ½]
    (functax's ``extent="cells"``). For a source image y, flattened row-major
    to n = H·W values, the plan is the sparse matrix H ∈ ℝ^{N×n} with
    (H y)ₖ = Σᵢ wₖᵢ yᵢ, the scheme's weights (bilinear: the four neighbours).
    ``plan(y)`` is H y, ``(..., n) → (..., N)``, and ``plan.adjoint(z)`` is
    Hᵀ z, ``(..., N) → (..., n)``: it scatters each point's value into the
    pixels it reads with the same weights. Under ``outside="nan"`` a point
    off the grid reads NaN forward and contributes nothing to the adjoint.

    The positions may be NumPy or JAX, and the plan traces under ``jit``. The
    plan's dtype follows JAX's: build and apply it under
    ``jax.enable_x64(True)`` for float64 weights.

    Args:
        source_shape: The source grid's ``(H, W)``.
        row: The fractional row of each point, ``(N,)``; integers are taken as
            floats.
        col: The fractional column of each point, ``(N,)``.
        scheme: A ``resampling`` name of `Reproject(engine="interp")`
            (``"nearest"``, ``"linear"`` / ``"bilinear"``, ``"cubic"`` /
            ``"bicubic"``, ``"cubic_spline"``) or a functax scheme instance.
        boundary: How taps past the edge read (functax's ``boundary``);
            ``None`` takes the scheme's (``"edge"``, and ``"mirror"`` for the
            B-spline, whose prefilter needs it).
        outside: functax's ``outside`` policy for points off the grid
            (``functax.interp.Policies``): ``"nan"`` (invalid, NaN forward and
            nothing in the adjoint), ``"clamp"`` (read at the nearest point of
            the grid), ``"extrapolate"`` (the scheme's taps past the edge) or
            ``"raise"`` (an error when the plan is built). functax checks it.

    Returns:
        A ``functax.interp.Plan`` with ``N`` targets on the flat source.

    Raises:
        ValueError: The shapes are wrong or the scheme name is unknown; for a
            bad ``outside``, functax's ``PolicyError``, and under
            ``outside="raise"`` its ``OutsideDomainError`` for a point off the
            grid (both ``ValueError``).
        ImportError: functax's plans are missing (the ``[interp]`` extra).

    Example:
        >>> import numpy as np
        >>> plan = coordinate_plan((2, 3), np.array([0.0, 0.5]), np.array([1.0, 1.5]))
        >>> image = np.arange(6.0)  # [[0, 1, 2], [3, 4, 5]] flattened
        >>> np.asarray(plan(image)).tolist()
        [1.0, 3.0]
        >>> np.asarray(plan.adjoint(np.ones(2))).tolist()
        [0.0, 1.25, 0.25, 0.0, 0.25, 0.25]
    """
    import jax.numpy as jnp

    if len(source_shape) != 2:
        raise ValueError(
            f"coordinate_plan: source_shape is (H, W), got {tuple(source_shape)!r}"
        )
    if isinstance(scheme, str):
        scheme, default_boundary = resolve_scheme(scheme)
    else:
        default_boundary = "mirror" if type(scheme).__name__ == "BSpline" else "edge"
    interp = optional_module(
        "functax.interp", "interp", feature="geoops.geom.coordinate_plan"
    )
    geometry = optional_module(
        "functax.geometry", "interp", feature="geoops.geom.coordinate_plan"
    )
    rows = jnp.asarray(row)
    cols = jnp.asarray(col)
    # functax's geometry takes float positions only: integer pixels become float
    real = jnp.result_type(float)
    if not jnp.issubdtype(rows.dtype, jnp.floating):
        rows = rows.astype(real)
    if not jnp.issubdtype(cols.dtype, jnp.floating):
        cols = cols.astype(real)
    if rows.ndim != 1 or rows.shape != cols.shape:
        raise ValueError(
            "coordinate_plan: row and col are two (N,) arrays, got shapes "
            f"{rows.shape} and {cols.shape}"
        )
    policies = interp.Policies(
        outside=outside,
        missing="propagate",
        boundary=default_boundary if boundary is None else boundary,
        extent="cells",
    )

    def axis(n: int) -> Any:
        # nodes at the pixel centres 0 … n − 1, cells from −½ to n − ½
        edges = jnp.arange(n + 1, dtype=rows.dtype) - 0.5
        return geometry.Axis(edges[:-1] + 0.5, edges=edges)

    height, width = (int(n) for n in source_shape)
    source = geometry.RectilinearGrid((axis(height), axis(width)))
    points = geometry.Points(jnp.stack([rows, cols], axis=-1))
    return scheme.plan(source, points, policies=policies)


def _source_indices(gt: GeoArray, coordinates: np.ndarray) -> tuple[Any, Any]:
    """X_* as fractional (row, col) on ``gt``, pixel centres at the integers.

    (col + ½, row + ½) = A⁻¹ (x − c, y − f), with A = [[a, b], [d, e]]. The
    transform enters as an array, so the positions trace with a JAX carrier.
    """
    import jax.numpy as jnp

    a, b, c, d, e, f = (
        jnp.asarray(gt.transform, dtype=jnp.float64)[k] for k in range(6)
    )
    x = jnp.asarray(coordinates[:, 0])
    y = jnp.asarray(coordinates[:, 1])
    determinant = a * e - b * d
    dx, dy = x - c, y - f
    col = (e * dx - b * dy) / determinant - 0.5
    row = (a * dy - d * dx) / determinant - 0.5
    return row, col
