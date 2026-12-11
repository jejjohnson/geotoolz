"""The georeader engine boundary: geotoolz carriers in, georeader out, and back.

Some operators still compute through georeader's functions (reprojection,
mosaics, rasterize / vectorize, georeferencing, windowed reads, solar
geometry). Those take and return georeader ``GeoTensor`` / ``GeoData``, so
every such call goes through this module: `to_engine` on the way in,
`from_engine` on the way out. Nothing else in geoops touches a
``GeoTensor``, and replacing an engine call later changes no public API.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from affine import Affine
from geoarray import GeoArray, RasterSource

from geoops._src.geo import is_geotensor, reject_georeader
from geoops._src.optional import optional_module, optional_name


__all__ = ["from_engine", "is_off_grid", "reproject_onto", "to_engine", "warp_onto"]


def to_engine(x: Any, op_name: str = "geotoolz") -> Any:
    """``x`` as georeader expects it: a ``GeoTensor`` or ``GeoData``.

    A `GeoArray` becomes a ``GeoTensor`` sharing its memory (JAX data is
    copied to the host first); a `RasterSource` becomes a ``GeoData``
    view read window by window. A georeader object handed in by a user
    (a ``GeoTensor``, a reader) is refused: only geotoolz carriers cross
    into the engine, so a constructor-held ``GeoTensor`` cannot slip
    through. Anything else is returned unchanged.

    Raises:
        TypeError: ``x`` is already a georeader object; the message names
            the ``geoarray.interop.georeader`` bridge to convert it with.
        ImportError: georeader is not installed; the message names
            ``geotoolz-ops[sensors]``.
    """
    if isinstance(x, GeoArray | RasterSource):
        optional_module("georeader", "sensors", feature=op_name)
    from geoarray.interop.georeader import source_to_georeader, to_georeader

    if isinstance(x, GeoArray):
        return to_georeader(x.to_numpy())
    if isinstance(x, RasterSource):
        return source_to_georeader(x)
    reject_georeader(x, op_name)
    return x


def from_engine(result: Any) -> Any:
    """A georeader ``GeoTensor`` as a `GeoArray` (zero-copy); else unchanged."""
    if is_geotensor(result):
        from geoarray.interop.georeader import from_georeader

        return from_georeader(result)
    return result


#: Pixel offsets closer than this to a whole number are grid-aligned.
_WHOLE_PIXEL = 1e-6

#: GDAL's warp needs a CRS even when source and destination share an unknown
#: one. Any CRS does then: the same CRS on both sides maps the two pixel grids
#: through their transforms alone. The result keeps ``None``.
_STAND_IN_CRS = "EPSG:3857"


def reproject_onto(
    gt: GeoArray,
    *,
    dst_crs: Any,
    dst_transform: Affine,
    shape: tuple[int, int],
    resampling: Any,
    dst_nodata: Any = None,
    feature: str = "geotoolz",
) -> GeoArray:
    """``georeader.read.read_reproject`` of ``gt`` onto a destination grid.

    The destination is ``dst_crs`` and ``dst_transform`` with spatial
    ``shape`` ``(H, W)``; the leading dims of ``gt`` are kept. A source in
    the destination's CRS with its pixel size, shifted by a whole number of
    pixels, is a window read (bit-exact), as in georeader.

    georeader takes that window read whenever the shift has at most three
    decimals, not only when it is whole, and floors it, so a source 0.3 px
    off the grid lands one pixel out and is not interpolated. Such a source
    is warped here with ``rasterio.warp.reproject``, as georeader does for
    every other source (same nodata, dtype and boolean handling).

    Args:
        gt: The source carrier.
        dst_crs: Destination CRS (anything georeader accepts).
        dst_transform: Destination affine transform.
        shape: Destination spatial shape ``(H, W)``.
        resampling: A ``rasterio.enums.Resampling`` member.
        dst_nodata: Written where no source pixel contributes; ``None`` (or
            a falsy value, as in georeader) means the source's fill.
        feature: What needs it, for the install hint.

    Returns:
        The reprojected carrier on the destination grid.
    """
    read = optional_name("georeader", "read", "sensors", feature=feature)
    window_type = optional_name("rasterio.windows", "Window", "raster", feature=feature)
    engine_gt = to_engine(gt, feature)
    height, width = int(shape[0]), int(shape[1])
    if _off_grid(engine_gt, dst_crs, dst_transform, feature):
        src_nodata = engine_gt.fill_value_default
        # georeader's own default: a falsy dst_nodata falls back to the source fill.
        return from_engine(
            _warp(
                engine_gt,
                dst_crs,
                dst_transform,
                (height, width),
                resampling,
                src_nodata=src_nodata,
                dst_nodata=dst_nodata or src_nodata,
            )
        )
    return from_engine(
        read.read_reproject(
            engine_gt,
            dst_crs=dst_crs,
            dst_transform=dst_transform,
            window_out=window_type(0, 0, width, height),
            resampling=resampling,
            dst_nodata=dst_nodata,
        )
    )


def is_off_grid(
    gt: GeoArray, dst_crs: Any, dst_transform: Affine, feature: str = "geotoolz"
) -> bool:
    """Whether ``gt`` shares the destination's CRS and pixel size but not its grid.

    Such a source is shifted by a fraction of a pixel, the case
    `reproject_onto` warps itself instead of handing it to georeader.
    """
    return _off_grid(to_engine(gt, feature), dst_crs, dst_transform, feature)


def _off_grid(
    engine_gt: Any, dst_crs: Any, dst_transform: Affine, feature: str
) -> bool:
    """Same CRS and pixel size as the destination, shifted by a fraction of a pixel."""
    window_utils = optional_name(
        "georeader", "window_utils", "sensors", feature=feature
    )
    if dst_crs is not None and not window_utils.compare_crs(dst_crs, engine_gt.crs):
        return False
    src = engine_gt.transform
    if (src.a, src.b, src.d, src.e) != (
        dst_transform.a,
        dst_transform.b,
        dst_transform.d,
        dst_transform.e,
    ):
        return False
    col, row = ~src * (dst_transform.c, dst_transform.f)
    return (
        abs(col - round(col)) >= _WHOLE_PIXEL or abs(row - round(row)) >= _WHOLE_PIXEL
    )


def warp_onto(
    gt: GeoArray,
    *,
    dst_transform: Affine,
    shape: tuple[int, int],
    resampling: Any,
    nodata: Any,
    feature: str = "geotoolz",
) -> GeoArray:
    """GDAL's warp of ``gt`` onto another pixel grid in its own CRS.

    Every source pixel equal to ``nodata`` (NaN matching NaN) is left out
    of the kernel, and ``nodata`` is written where no valid source pixel
    contributes. With ``nodata=None`` every source pixel is valid. Integer
    and boolean bands keep their dtype (a boolean band is warped as
    ``float32`` and thresholded at ½, as georeader does).

    Args:
        gt: The source carrier.
        dst_transform: Destination affine transform, in ``gt``'s CRS.
        shape: Destination spatial shape ``(H, W)``.
        resampling: A ``rasterio.enums.Resampling`` member.
        nodata: The source's and the destination's nodata, or ``None``.
        feature: What needs it, for the install hint.

    Returns:
        The warped carrier on the destination grid, its fill ``nodata``.
    """
    engine_gt = to_engine(gt, feature)
    return from_engine(
        _warp(
            engine_gt,
            engine_gt.crs,
            dst_transform,
            (int(shape[0]), int(shape[1])),
            resampling,
            src_nodata=nodata,
            dst_nodata=nodata,
        )
    )


def _warp(
    engine_gt: Any,
    dst_crs: Any,
    dst_transform: Affine,
    shape: tuple[int, int],
    resampling: Any,
    *,
    src_nodata: Any,
    dst_nodata: Any,
) -> Any:
    """georeader's warp path of ``read_reproject`` for an in-memory ``GeoTensor``.

    GDAL before 3.11 has no half-precision type, and a boolean band is
    interpolated as weights, so both are warped as ``float32`` and brought
    back to their dtype (a boolean thresholded at ½).
    """
    reproject = optional_name(
        "rasterio.warp", "reproject", "raster", feature="geoops engine"
    )
    geotensor = optional_name(
        "georeader.geotensor", "GeoTensor", "sensors", feature="geoops engine"
    )
    values = np.asarray(engine_gt.values)
    is_bool = values.dtype == bool
    promote = is_bool or values.dtype == np.float16
    nodata = dst_nodata
    if is_bool and nodata is not None:
        nodata = bool(nodata)
    # With no nodata, pixels no source pixel covers start at 0.
    out = np.full(
        (*values.shape[:-2], *shape), 0 if nodata is None else nodata, values.dtype
    )
    source = values.astype(np.float32) if promote else values
    crs = engine_gt.crs if dst_crs is None else dst_crs
    src_crs = engine_gt.crs
    if src_crs is None and crs is None:
        src_crs = warp_crs = _STAND_IN_CRS
    else:
        warp_crs = crs
    for index in np.ndindex(values.shape[:-2]):
        target = out[index].astype(np.float32) if promote else out[index]
        reproject(
            source[index],
            target,
            src_transform=engine_gt.transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=warp_crs,
            src_nodata=src_nodata,
            dst_nodata=float(nodata) if promote and nodata is not None else nodata,
            resampling=resampling,
        )
        if is_bool:
            out[index] = target > 0.5
        elif promote:
            out[index] = target
    return geotensor(out, transform=dst_transform, crs=crs, fill_value_default=nodata)
