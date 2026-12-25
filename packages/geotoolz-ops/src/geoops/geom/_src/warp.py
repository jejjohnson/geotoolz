"""A grid warped through one sparse read-out: ``Reproject(engine="interp")`` (#644).

A warp is one linear read-out built from the geometry. The centres c_k of
the target pixels go through φ, the map from the target CRS to the source
CRS, once on the host with pyproj, X_{*,k} = φ(c_k); H then reads the source
grid at X_*, and every frame and band is f̂(X_*) = H y.

On a JAX carrier (`warp`) a functax scheme plans H. The source transform enters
the plan as an array, so the plan and its apply trace under ``jit``. On a NumPy
carrier (`warp_numpy`) H has the same taps and weights from
`geoops.geom._src.stencil`, without JAX (#1005).

The plan itself is `coordinate_plan` (#863): H on a source grid's index space,
read at fractional (row, col) positions the caller gives. A warp computes
those positions from the target grid through T⁻¹; SAR geocoding takes them
from the radar geometry, and terrain flattening needs H's adjoint.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
from functax.geometry import to_pixel
from geoarray import GeoArray, Grid

from geoops._src.optional import optional_module
from geoops.geom._src.array import resolve_scheme
from geoops.geom._src.stencil import pixel_stencil, spline_coefficients


if TYPE_CHECKING:
    from jaxtyping import Bool, Float, Num


__all__ = ["coordinate_plan", "target_coordinates", "warp", "warp_numpy"]

# Sweeps of `_extend_valid`. On the 0-2500 m DEM of #896 the valid pixels beside a
# 24 px hole are 66 m off with zeros in the hole, 0.43 m after 32 sweeps, and
# 0.14 m after 64, where the exact Laplace fill gives 0.16 m.
_EXTENSION_SWEEPS = 64

# Targets planned and read at once by `warp`, in whole rows. A plan and its
# read-out take some 260 + 25 S + 16 B S bytes a target, with S taps (1 to 16) and
# B bands: about 110 MB a block for 16 taps and 4 bands.
_BLOCK_TARGETS = 2**16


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
    before the plan, or under a B-spline of order 2 or more, whose prefilter
    reads whole lines, filled from the valid pixels around it (`_extend_valid`),
    so the targets beside a hole keep their values. A target pixel that reads it with a non-zero
    weight is written with the fill in every band, as is one off the
    source grid. A float input keeps its dtype; an integer
    one keeps it under ``nearest`` and becomes float64 otherwise.

    The coefficients c = 𝒮(y) are fitted once over the source; the target is
    then planned and read in blocks of rows, so the working memory follows the
    block (`_BLOCK_TARGETS`) and not the target. The values do not depend on the
    blocks.

    Args:
        gt: The source carrier ``(..., H, W)``, on JAX.
        target: The target grid.
        scheme: The functax scheme (`resolve_scheme`).
        boundary: The scheme's edge boundary (`resolve_scheme`).
        coordinates: X_*, ``(H′·W′, 2)`` in ``gt``'s CRS (`target_coordinates`).

    Returns:
        The values ``(..., H′, W′)``, and the output fill value.
    """
    import jax
    import jax.numpy as jnp
    from functax.interp import Identity, Nearest
    from jax.core import Tracer

    data = jnp.asarray(gt.data)
    shape = (gt.height, gt.width)
    # a pixel is nodata when any of its bands is (valid_mask's rule); frames
    # (time) stay apart, so each frame reads its own valid pixels
    valid_pixels = _valid_pixels(gt)
    clean = jnp.where(valid_pixels, data, jnp.zeros((), data.dtype))

    def plan_at(centres: Any) -> Any:
        row, col = _source_indices(gt, centres)
        return coordinate_plan(shape, row, col, scheme=scheme, boundary=boundary)

    # --- c = 𝒮(y), once ---
    # 𝒮 depends on the source grid and the scheme alone: any target's plan has it
    fit = plan_at(coordinates[:1]).fit
    # 𝒮 is the identity but for a B-spline, whose prefilter mixes every pixel of
    # a line into its neighbours: a hole of zeros would reach the valid targets
    if not isinstance(fit, Identity):
        clean = _extend_valid(clean, valid_pixels)
    # every frame and band flattened once, (..., H, W) -> (..., N)
    coefficients = fit.apply(clean.reshape(*data.shape[:-2], -1))
    # per pixel, not per band: (..., 1, N) broadcasts over the bands
    usable = valid_pixels.reshape(*valid_pixels.shape[:-2], -1)

    # nearest copies values
    copies = isinstance(scheme, Nearest)
    dtype, fill, written = _output_fill(gt, copies, jnp.result_type(float))

    # --- f̂ = H c, a block of target rows at a time ---
    def read(centres: Any) -> Any:
        """The targets at ``centres``, ``(R, 2) -> (..., R)``."""
        plan = plan_at(centres)
        values = plan.read.apply(coefficients)
        # a nodata tap with weight > 0 leaves the target pixel unsupported
        taps = usable[..., plan.read.indices]
        supported = jnp.all(taps | (plan.read.weights == 0), axis=-1)
        nodata = jnp.asarray(written, dtype=dtype)
        return jnp.where(supported & plan.valid, values.astype(dtype), nodata)

    n_targets = coordinates.shape[0]
    size = max(1, _BLOCK_TARGETS // target.width) * target.width
    out_shape = (*data.shape[:-2], *target.shape)
    if n_targets <= size:
        return read(coordinates).reshape(out_shape), fill
    starts = range(0, n_targets, size)
    if isinstance(data, Tracer):
        # one trace of ``read``, whatever the number of blocks
        blocks = np.stack([_block(coordinates, start, size) for start in starts])
        values = jnp.moveaxis(jax.lax.map(read, jnp.asarray(blocks)), 0, -2)
        values = values.reshape(*data.shape[:-2], -1)
    else:
        parts = [
            read(_block(coordinates, start, size)).block_until_ready()
            for start in starts
        ]
        values = jnp.concatenate(parts, axis=-1)
    return values[..., :n_targets].reshape(out_shape), fill


def warp_numpy(
    gt: GeoArray, target: Grid, resampling: str, coordinates: np.ndarray
) -> tuple[np.ndarray, Any]:
    """`warp` of a NumPy carrier, on SciPy: the same values without JAX.

    Args:
        gt: The source carrier ``(..., H, W)``, on NumPy.
        target: The target grid.
        resampling: ``"nearest"``, ``"bilinear"``, ``"cubic"`` or
            ``"cubic_spline"`` (`interp_resampling`).
        coordinates: X_*, ``(H′·W′, 2)`` in ``gt``'s CRS (`target_coordinates`).

    Returns:
        The values ``(..., H′, W′)``, and the output fill value.
    """
    data = np.asarray(gt.data)
    valid_pixels = _valid_pixels(gt)
    whole = bool(valid_pixels.all())
    clean = data if whole else np.where(valid_pixels, data, np.zeros((), data.dtype))
    # --- c = 𝒮(y), once ---
    if resampling == "cubic_spline":
        if not whole:
            clean = _extend_valid_numpy(clean, valid_pixels)
        clean = spline_coefficients(clean.astype(np.result_type(clean, np.float64)))
    # every frame and band flattened once, (..., H, W) -> (F, N)
    n_source = gt.height * gt.width
    fields = clean.reshape(-1, n_source)
    dtype, fill, written = _output_fill(gt, resampling == "nearest", np.dtype(float))
    # each frame's bands share its nodata, (..., 1, N) -> (F, N) without a copy
    usable = np.broadcast_to(valid_pixels, data.shape).reshape(-1, n_source)

    # --- f̂ = H c, a block of target rows at a time ---
    n_targets = coordinates.shape[0]
    out = np.empty((fields.shape[0], n_targets), dtype=dtype)
    size = max(1, _BLOCK_TARGETS // target.width) * target.width
    transform = np.asarray(gt.transform, dtype=np.float64)
    for start in range(0, n_targets, size):
        block = slice(start, start + size)
        rowcol = to_pixel(transform, coordinates[block])
        stencil = pixel_stencil(
            (gt.height, gt.width), rowcol[:, 0], rowcol[:, 1], resampling
        )
        reads_nothing = stencil.weights == 0
        for band, field in enumerate(fields):
            taps = field.take(stencil.indices)
            if resampling == "nearest":
                values = taps[:, 0]
            else:
                # f̂ₖ = ∑ₛ wₖₛ c[iₖₛ]
                values = np.einsum("ks,ks->k", taps, stencil.weights)
            supported = stencil.valid
            if not whole:
                # a nodata tap with weight > 0 leaves the target unsupported
                is_data = usable[band].take(stencil.indices)
                supported = supported & (is_data | reads_nothing).all(axis=-1)
            out[band, block] = np.where(supported, values.astype(dtype), written)
    return out.reshape(*data.shape[:-2], *target.shape), fill


def _valid_pixels(gt: GeoArray) -> Any:
    """Where ``gt`` holds data, broadcastable to it.

    A pixel is nodata when any of its bands is (`GeoArray.valid_mask`'s rule);
    frames (time) stay apart, so each frame reads its own valid pixels.
    """
    valid_pixels = gt.valid_mask(keep_time=True)
    for axis, dim in enumerate(gt.dims[:-2]):
        if dim != "time":
            valid_pixels = gt.xp.expand_dims(valid_pixels, axis)
    return valid_pixels


def _output_fill(gt: GeoArray, copies: bool, real: Any) -> tuple[Any, Any, Any]:
    """The warp's output dtype, its fill value, and what a nodata target holds.

    A float input keeps its dtype, and so does any input under a scheme that
    ``copies`` values; an integer one becomes ``real`` otherwise.
    """
    floating = gt.dtype.kind in "fc"
    dtype = gt.dtype if floating or copies else real
    fill = gt.fill_value
    if dtype.kind in "fc":
        fill = fill if floating and fill is not None else float("nan")
    # an integer carrier without a fill cannot mark nodata, and 0 may be data:
    # unsupported targets read 0 (as the GDAL engine writes them) and no value
    # is declared nodata
    return dtype, fill, 0 if fill is None else fill


def _block(coordinates: np.ndarray, start: int, size: int) -> np.ndarray:
    """``size`` centres from ``start``, the last one repeated past the end.

    Equal blocks compile once, and stack for ``lax.map``.
    """
    block = coordinates[start : start + size]
    return np.pad(block, ((0, size - len(block)), (0, 0)), mode="edge")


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


def _extend_valid(data: Any, valid: Any) -> Any:
    """``data`` with its nodata filled smoothly from the valid pixels around it.

    Every sweep sets each nodata pixel to the mean of its known neighbours (of
    the four), and a pixel is known once a sweep has reached it. So the valid
    values grow one pixel a sweep into a hole, and later sweeps smooth them
    (Jacobi steps for Δu = 0). It serves the B-spline prefilter, which weighs a
    pixel d away by (2 - √3)ᵈ: what lies deeper than the sweeps reach, left at
    0, weighs less than 10⁻³⁶. A fixed number of local sweeps costs the same
    whatever the holes, and traces.

    Args:
        data: ``(..., H, W)``, finite; the values at nodata are not read. An
            integer array is extended as float.
        valid: The valid pixels, broadcastable to ``data``.

    Returns:
        The extended array; the valid pixels are unchanged.
    """
    import jax
    import jax.numpy as jnp

    if not jnp.issubdtype(data.dtype, jnp.inexact):
        data = data.astype(jnp.result_type(float))
    valid = jnp.broadcast_to(valid, data.shape)
    start = (jnp.where(valid, data, 0), valid, valid)
    extended, _, _ = jax.lax.fori_loop(0, _EXTENSION_SWEEPS, _extend_once, start)
    return extended


def _extend_valid_numpy(
    data: Num[np.ndarray, "*batch h w"], valid: Bool[np.ndarray, "*#batch h w"]
) -> Float[np.ndarray, "*batch h w"]:
    """`_extend_valid` on NumPy, sweeping the nodata pixels alone."""
    height, width = data.shape[-2:]
    border = [(0, 0)] * (data.ndim - 2) + [(1, 1), (1, 1)]
    # a border of pixels that are never known, so every neighbour exists
    extended = np.pad(data.astype(np.result_type(data, np.float64)), border)
    known = np.pad(np.broadcast_to(valid, data.shape), border)
    steps = (-(width + 2), width + 2, -1, 1)
    for index in np.ndindex(data.shape[:-2]):
        values = extended[index].reshape(-1)
        is_known = known[index].astype(np.float64).reshape(-1)
        hole = np.zeros((height + 2, width + 2), dtype=bool)
        hole[1:-1, 1:-1] = is_known.reshape(hole.shape)[1:-1, 1:-1] == 0
        pixels = np.flatnonzero(hole)
        if pixels.size == 0:
            continue
        neighbours = [pixels + step for step in steps]
        for _ in range(_EXTENSION_SWEEPS):
            total = sum(values.take(neighbour) for neighbour in neighbours)
            count = sum(is_known.take(neighbour) for neighbour in neighbours)
            values[pixels] = total / np.maximum(count, 1)
            is_known[pixels] = count > 0
    return extended[..., 1:-1, 1:-1]


def _extend_once(_: Any, state: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
    """One sweep of `_extend_valid` on (values, known, valid); unknown values are 0."""
    import jax.numpy as jnp

    values, known, valid = state
    total = _neighbour_sum(values)
    count = _neighbour_sum(known.astype(values.dtype))
    reached = ~valid & (count > 0)
    mean = total / jnp.maximum(count, 1)
    return jnp.where(reached, mean, values), known | reached, valid


def _neighbour_sum(values: Any) -> Any:
    """The sum of the four neighbours; off the raster counts as 0."""
    import jax.numpy as jnp

    padded = jnp.pad(values, [(0, 0)] * (values.ndim - 2) + [(1, 1), (1, 1)])
    rows = padded[..., :-2, 1:-1] + padded[..., 2:, 1:-1]
    cols = padded[..., 1:-1, :-2] + padded[..., 1:-1, 2:]
    return rows + cols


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
