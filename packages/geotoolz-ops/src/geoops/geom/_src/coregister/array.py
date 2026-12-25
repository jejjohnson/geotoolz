"""Tier-A array primitives for cross-modality coregistration.

The two-tier discipline (``_src/array.py`` pure numpy / scipy; the
sibling ``_src/operators.py`` carrier-aware) mirrors the rest of
geotoolz. Operators wrap these primitives and add GeoArray /
GeoDataFrame / xvec metadata handling.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import einx
import numpy as np
from functax.geometry import to_pixel
from functax.interp import inverse_distance_direct
from geoarray import DIMS, GeoArray

from geoops._src.engine import reproject_onto
from geoops._src.geo import affine_of
from geoops._src.optional import optional_module
from geoops._src.shape import require_ndim
from geoops.geom._src.array import resolve_resampling
from geoops.geom._src.stencil import pixel_stencil


if TYPE_CHECKING:
    from affine import Affine
    from jaxtyping import Bool, Float, Num
    from scipy.spatial import KDTree


def _require_axis_aligned(transform: Any, op_name: str) -> None:
    """Reject affine transforms with rotation / shear terms.

    ``_pixel_center_coords`` and the bin-edge logic in
    `points_to_raster_binned` derive ``x``/``y`` from only the ``a/c``
    and ``e/f`` affine terms. For non-axis-aligned grids (``b != 0`` or
    ``d != 0``) that's silently wrong — the world coordinates would
    drop the rotation/shear contribution. Fail loudly upfront
    rather than emit misregistered output. ``transform`` is an ``Affine``,
    six numbers or a ``(6,)`` array.
    """
    transform = affine_of(transform)
    if transform.b != 0.0 or transform.d != 0.0:
        raise ValueError(
            f"{op_name} requires an axis-aligned affine "
            "(rotation/shear terms b and d must be 0); got "
            f"b={transform.b!r}, d={transform.d!r}. Reproject to an "
            "axis-aligned grid first (e.g. via "
            "`gz.geom.Reproject(dst_crs=...)`)."
        )


def _pixel_center_coords(
    transform: Any, shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(x_centers, y_centers)`` for a raster from its affine.

    Returns 1-D arrays of length ``W`` and ``H`` respectively — the
    pixel-center coordinates suitable for an xarray-backed extraction.
    Requires an axis-aligned affine (no rotation/shear) — call
    ``_require_axis_aligned`` first.
    """
    transform = affine_of(transform)
    h, w = shape[-2], shape[-1]
    x = transform.c + transform.a * (np.arange(w) + 0.5)
    y = transform.f + transform.e * (np.arange(h) + 0.5)
    return x, y


def _pixel_center_xy(transform: Any, shape: tuple[int, ...]) -> np.ndarray:
    """Row-major ``(H * W, 2)`` XY array of every pixel center."""
    x_centers, y_centers = _pixel_center_coords(transform, shape)
    yy, xx = np.meshgrid(y_centers, x_centers, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel()])


def _pixel_center_tree(transform: Any, shape: tuple[int, ...]) -> KDTree:
    """KDTree over the pixel centers (row-major flat pixel indices)."""
    from scipy.spatial import KDTree

    return KDTree(_pixel_center_xy(transform, shape))


def _values_to_dataarray(values: np.ndarray, transform: Any, op_name: str) -> Any:
    """Wrap ``(H, W)`` / ``(C, H, W)`` values in a pixel-center-coord DataArray.

    The result has ``x`` / ``y`` 1-D coords at pixel centers and a
    ``band`` dim for 3-D input. Errors (non-axis-aligned affine,
    unsupported rank) name ``op_name``.
    """
    xr = optional_module("xarray", "vector-cube", feature=op_name)

    _require_axis_aligned(transform, op_name)
    arr = np.asarray(values)
    require_ndim(arr, (2, 3), op_name)
    x, y = _pixel_center_coords(transform, arr.shape)
    if arr.ndim == 2:
        return xr.DataArray(arr, dims=("y", "x"), coords={"x": x, "y": y})
    return xr.DataArray(
        arr,
        dims=("band", "y", "x"),
        coords={"band": np.arange(arr.shape[0]), "x": x, "y": y},
    )


def reproject_like(
    src_values: Num[np.ndarray, "*batch h w"],
    src_transform: Affine,
    src_crs: Any,
    *,
    dst_shape: tuple[int, int],
    dst_transform: Affine,
    dst_crs: Any,
    resampling: Literal[
        "nearest", "bilinear", "cubic", "cubic_spline", "lanczos", "average"
    ] = "bilinear",
    fill_value: float | None = None,
) -> Num[np.ndarray, "*batch dst_h dst_w"]:
    """Reproject ``src`` onto the destination grid in one shot.

    Composes the (reproject CRS) + (resample to dst pixel grid)
    steps that ``Reproject`` + ``Resample`` would do back-to-back.
    Delegates to :func:`georeader.read.read_reproject` (through
    `geoops._src.engine.reproject_onto`), so a grid that only differs by an
    integer pixel offset is read without warping.

    Args:
        src_values: Source pixel values, ``(H, W)`` or ``(..., H, W)``.
        src_transform: Affine transform of the source grid.
        src_crs: CRS of the source grid.
        dst_shape: Destination spatial shape ``(H', W')``.
        dst_transform: Affine transform of the destination grid.
        dst_crs: CRS of the destination grid.
        resampling: Rasterio resampling kernel name.
        fill_value: Nodata value of the source, also written to
            destination pixels no source pixel covers. ``None`` means
            ``NaN`` for floating input and ``0`` otherwise.

    Returns:
        The warped values on the destination grid, same leading dims
        and dtype as ``src_values``.
    """
    values = np.asarray(src_values)
    if fill_value is None:
        fill_value = np.nan if np.issubdtype(values.dtype, np.floating) else 0
    src = GeoArray(
        values, src_transform, src_crs, fill_value=fill_value, dims=DIMS[-values.ndim :]
    )
    return np.asarray(
        reproject_onto(
            src,
            dst_crs=dst_crs,
            dst_transform=affine_of(dst_transform),
            shape=dst_shape,
            resampling=resolve_resampling(resampling),
            dst_nodata=fill_value,
            feature="geoops.geom",
        )
    )


def points_to_raster_binned(
    points_xy: Float[np.ndarray, "n 2"],
    point_values: Num[np.ndarray, " n"],
    *,
    dst_shape: tuple[int, int],
    dst_transform: Affine,
    stat: Literal["mean", "median", "sum", "count", "max", "min"] = "mean",
) -> Float[np.ndarray, "h w"]:
    """Bin scattered point measurements onto a regular grid.

    Uses ``scipy.stats.binned_statistic_2d`` with the destination
    grid's pixel edges as bins. North-up (negative ``e``) and west-up
    (negative ``a``) grids are handled: the output keeps the raster
    convention (row 0 = first row of the affine, col 0 = first column).

    Args:
        points_xy: Point coordinates as an ``(N, 2)`` XY array in the
            destination grid's CRS.
        point_values: Parallel ``(N,)`` array of measurement values.
        dst_shape: Destination spatial shape ``(H, W)``.
        dst_transform: Affine transform of the destination grid (must
            be axis-aligned).
        stat: Per-cell reduction statistic.

    Returns:
        The binned ``float64`` ``(H, W)`` grid; cells with no points
        are ``NaN`` (``0`` for ``stat="count"``).

    Raises:
        ValueError: If ``dst_transform`` has rotation / shear terms.
    """
    from scipy.stats import binned_statistic_2d

    _require_axis_aligned(dst_transform, "points_to_raster_binned")
    dst_transform = affine_of(dst_transform)
    xy = np.asarray(points_xy, dtype=np.float64)
    h, w = dst_shape
    # The affine maps pixel (col, row) corners → CRS coords; an H x W
    # grid has W+1 x edges and H+1 y edges.
    x_edges = dst_transform.c + dst_transform.a * np.arange(w + 1)
    y_edges = dst_transform.f + dst_transform.e * np.arange(h + 1)
    # binned_statistic_2d requires monotonically-increasing edges.
    # rasterio's "north-up" affine has negative `e`, which makes y_edges
    # decrease; "west-up" rasters with negative `a` likewise make x_edges
    # decrease. Sort each axis independently and flip the corresponding
    # output dimension so the result keeps the raster convention.
    flip_y = y_edges[0] > y_edges[-1]
    flip_x = x_edges[0] > x_edges[-1]
    y_edges_sorted = y_edges[::-1] if flip_y else y_edges
    x_edges_sorted = x_edges[::-1] if flip_x else x_edges

    stat_out, _, _, _ = binned_statistic_2d(
        xy[:, 0],
        xy[:, 1],
        point_values,
        statistic=stat,
        bins=[x_edges_sorted, y_edges_sorted],
    )
    # `binned_statistic_2d` returns shape (n_x_bins, n_y_bins); swap to
    # the (H, W) raster convention, with rows = y.
    result = einx.id("x y -> y x", stat_out)
    if flip_y:
        result = result[::-1, :]
    if flip_x:
        result = result[:, ::-1]
    return result.astype(np.float64)


def points_to_raster_idw(
    points_xy: Float[np.ndarray, "n 2"],
    point_values: Num[np.ndarray, "*batch n"],
    *,
    dst_shape: tuple[int, int],
    dst_transform: Affine,
    k: int = 8,
    power: float = 2.0,
    max_radius: float | None = None,
    valid: Bool[np.ndarray, " n"] | None = None,
    workers: int = 1,
) -> Float[np.ndarray, "*batch h w"]:
    """Inverse-distance-weight scattered points onto a regular grid.

    Each pixel centre takes the IDW mean of its ``k`` nearest points,
    ``ŷ = ∑ⱼ wⱼ yⱼ`` with ``wⱼ ∝ max(dⱼ, 10⁻¹²)⁻ᵖ``, through
    ``functax.interp.inverse_distance_direct`` (SciPy): a pixel centre on a
    point takes that point's value.

    Args:
        points_xy: Point coordinates as an ``(N, 2)`` XY array in the
            destination grid's CRS.
        point_values: ``(N,)`` or ``(*batch, N)`` measurement values, the
            points last.
        dst_shape: Destination spatial shape ``(H, W)``.
        dst_transform: Affine transform of the destination grid (must
            be axis-aligned).
        k: Number of nearest points per pixel (clamped to ``N``).
        power: Inverse-distance exponent.
        max_radius: Optional distance ceiling in CRS units; pixels whose
            nearest point is farther than this are ``NaN``.
        valid: Optional ``(N,)`` mask; ``False`` points are left out.
        workers: Threads of the neighbour search, ``-1`` for every core. Leave it
            at 1 when the calls already run in parallel (dask, a data loader).

    Returns:
        The ``float64`` ``(*batch, H, W)`` grid; all-``NaN`` for an empty
        cloud.

    Raises:
        ValueError: If ``dst_transform`` has rotation / shear terms.
    """
    _require_axis_aligned(dst_transform, "points_to_raster_idw")
    xy = np.asarray(points_xy, dtype=np.float64)
    values = np.asarray(point_values, dtype=np.float64)
    h, w = dst_shape
    # Empty cloud → all-NaN raster (well-defined rather than an empty search).
    if xy.shape[0] == 0 or (valid is not None and not np.any(valid)):
        return np.full((*values.shape[:-1], h, w), np.nan, dtype=np.float64)
    result, nearest = inverse_distance_direct(
        xy,
        values,
        _pixel_center_xy(dst_transform, (h, w)),
        k=k,
        power=power,
        valid=valid,
        workers=workers,
    )
    if max_radius is not None:
        # Mask pixels whose nearest point exceeds the radius.
        result = np.where(nearest > max_radius, np.nan, result)
    return result.reshape(*values.shape[:-1], h, w)


def raster_to_point_cloud(
    raster_values: Num[np.ndarray, "*batch h w"],
    raster_transform: Affine,
    cloud_xy: Float[np.ndarray, "n 2"],
    *,
    k: int = 1,
    max_radius: float | None = None,
    method: Literal["nearest", "bilinear", "idw"] = "nearest",
    power: float = 2.0,
    workers: int = 1,
) -> Float[np.ndarray, "*batch n"]:
    """Sample raster values onto each point in a point cloud.

    ``"nearest"`` finds the pixel by index arithmetic, the closest edge pixel
    for a point off the raster; ``"idw"`` reads the pixel centres through the
    inverse-distance weights of `points_to_raster_idw`;
    ``"bilinear"`` interpolates between pixel centers with
    ``xarray.DataArray.interp`` (points outside the pixel-center hull
    are ``NaN``).

    Args:
        raster_values: Raster pixel values, ``(H, W)`` or ``(C, H, W)``.
        raster_transform: Affine transform of the raster grid (must be
            axis-aligned).
        cloud_xy: Point coordinates as an ``(N, 2)`` XY array in the
            raster's CRS (extra columns are ignored).
        k: Number of nearest pixels per point (``k > 1`` is only
            meaningful for ``method="idw"``; clamped to ``H * W``).
        max_radius: Optional distance ceiling in CRS units; points
            farther than this from any pixel centre get ``NaN``.
        method: ``"nearest"``, ``"bilinear"``, or ``"idw"``.
        power: Inverse-distance exponent for ``method="idw"``.
        workers: Threads of the ``"idw"`` neighbour search, ``-1`` for every core. Leave it
            at 1 when the calls already run in parallel (dask, a data loader).

    Returns:
        Sampled values, ``(N,)`` for 2-D input or ``(C, N)`` for
        multi-band input; ``NaN`` at a point with a non-finite position. ``float64``, except that an empty cloud keeps
        the raster dtype and ``"bilinear"`` without ``max_radius`` keeps
        xarray's interpolation dtype.

    Raises:
        ValueError: If the raster is not 2-D / 3-D or its affine has
            rotation / shear terms.
    """
    arr = np.asarray(raster_values)
    xy = np.asarray(cloud_xy, dtype=np.float64)[:, :2]
    if method == "bilinear":
        return _sample_bilinear(arr, raster_transform, xy, max_radius)
    _require_axis_aligned(raster_transform, "raster_to_point_cloud")
    require_ndim(arr, (2, 3), "raster_to_point_cloud")
    if xy.shape[0] == 0:
        return np.zeros((*arr.shape[:-2], 0), dtype=arr.dtype)

    flat = arr.reshape(*arr.shape[:-2], -1)
    if method == "nearest":
        result, nearest = _nearest_pixels(flat, raster_transform, arr.shape[-2:], xy)
    else:
        # k is clamped to the H * W pixels
        result, nearest = inverse_distance_direct(
            _pixel_center_xy(raster_transform, arr.shape),
            flat,
            xy,
            k=k,
            power=power,
            workers=workers,
        )
    # Out-of-radius gate: use the *closest* pixel's distance.
    if max_radius is not None:
        result[..., nearest > max_radius] = np.nan
    return result


def _nearest_pixels(
    flat: Num[np.ndarray, "*batch pixel"],
    transform: Any,
    shape: tuple[int, int],
    xy: Float[np.ndarray, "n 2"],
) -> tuple[Float[np.ndarray, "*batch n"], Float[np.ndarray, " n"]]:
    """The value of the pixel nearest to each point, and the distance to its centre.

    On an axis-aligned raster the nearest centre has the nearest row and the
    nearest column. A non-finite point reads ``NaN``, at distance ``inf``.
    """
    finite = np.isfinite(xy).all(axis=1)
    rowcol = to_pixel(np.asarray(affine_of(transform)[:6]), xy[finite])
    stencil = pixel_stencil(shape, rowcol[:, 0], rowcol[:, 1], "nearest")
    pixels = stencil.indices[:, 0]
    values = np.full((*flat.shape[:-1], len(xy)), np.nan)
    values[..., finite] = flat[..., pixels]
    x_centers, y_centers = _pixel_center_coords(transform, shape)
    row, col = np.divmod(pixels, shape[1])
    distances = np.full(len(xy), np.inf)
    distances[finite] = np.hypot(
        xy[finite, 0] - x_centers[col], xy[finite, 1] - y_centers[row]
    )
    return values, distances


def _sample_bilinear(
    arr: np.ndarray, transform: Any, xy: np.ndarray, max_radius: float | None
) -> np.ndarray:
    """Bilinear branch of `raster_to_point_cloud`."""
    da = _values_to_dataarray(arr, transform, "raster_to_point_cloud")
    if xy.shape[0] == 0:
        return np.zeros((*arr.shape[:-2], 0), dtype=arr.dtype)
    interp = da.interp(x=("point", xy[:, 0]), y=("point", xy[:, 1]))
    values = np.asarray(interp.values)
    if max_radius is not None:
        # Mask out points whose nearest pixel center is beyond the radius.
        distances, _ = _pixel_center_tree(transform, arr.shape).query(xy, k=1)
        values = values.astype(np.float64, copy=True)
        values[..., distances > max_radius] = np.nan
    return values
