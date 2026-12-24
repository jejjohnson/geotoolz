"""EMIT openers: the L2B methane enhancement and the L2A mask.

The L2B opener assumes the NetCDF container (the raster on ``(y, x)`` with the plume
enhancement and, optionally, its uncertainty). The distributed
``EMIT_L2B_CH4ENH`` GeoTIFFs and their ``EMIT_L2B_CH4SENS`` /
``EMIT_L2B_CH4UNCERT`` companions are not read here — ``rioxarray`` is
not an ``geoproducts`` dependency — convert them to NetCDF first (e.g.
with ``rioxarray.open_rasterio(...).to_netcdf``).
"""

from __future__ import annotations

from collections.abc import Hashable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from geocontracts import CH4_ENHANCEMENT

from geoproducts._src.extras import require
from geoproducts.local._src.openers._common import (
    RASTER_DIMS,
    attach_companions,
    attach_scene_time,
    finish_rasters,
    promote_lonlat,
)


if TYPE_CHECKING:
    import xarray as xr


# Name of the enhancement raster in the distributed EMIT_L2B_CH4ENH files;
# the registry alias (``ch4_enhancement``) is accepted as well.
_PLUME_COMPLEX = "methane_plume_complex"
# Variables of the L2A MASK file, with the name their flag axis gets.
_MASK_AXES = {"mask": "band", "band_mask": "packed"}


def open_emit_ch4_l2b(
    path: str | Path,
    *,
    sensitivity_path: str | Path | None = None,
    uncertainty_path: str | Path | None = None,
    glt_path: str | Path | None = None,
) -> xr.Dataset:
    """Open an EMIT L2B CH4 enhancement scene as a flat CF Dataset.

    The raster carries the plume enhancement (ppm m) as either
    ``methane_plume_complex`` (the distributed variable name) or
    ``ch4_enhancement`` (the registry alias) — renamed to
    ``ch4_enhancement`` — and, when present, ``ch4_uncertainty`` on
    ``(y, x)``. The enhancement is returned as stored: it is the
    matched-filter score α̂ = A α + ε, never divided by the sensitivity A.

    ``sensitivity_path`` and ``uncertainty_path`` add the per-pixel
    ``ch4_sensitivity`` (unitless) and ``ch4_uncertainty`` (ppm m) from
    their own files (``EMIT_L2B_CH4SENS`` / ``EMIT_L2B_CH4UNCERT``). Each
    holds ``ch4_sensitivity`` / ``ch4_uncertainty`` or a single ``(y, x)``
    variable, must have the enhancement's ``(y, x)`` shape and, for every
    one of ``lon`` / ``lat`` / ``x`` / ``y`` both files carry, the same
    values to 1e-6; nothing is resampled. The uncertainty carries
    ``uncertainty_of = "truth"`` (the standard deviation of α̂ / A, as
    JPL's SPIIRE uses it; the user guides do not say, so this is
    unverified) unless the file records otherwise.

    All three rasters are returned as floats with the product's -9999
    no-data value as ``NaN``, recorded as ``source_fill_value``.

    With ``glt_path`` the scene is orthorectified through EMIT's
    geometric lookup table: ``glt_x`` / ``glt_y`` hold the 1-based
    raw-pixel column / row that fills each orthorectified cell (``0``
    marks no data), and the 2-D ``lon`` / ``lat`` of the orthorectified
    grid come from the GLT file's own ``lon`` / ``lat`` variables or,
    failing that, its GDAL ``geotransform`` attribute (the full
    six-coefficient affine, rotation terms included). The companions are
    checked against the raw grid first and go through the same table.
    Without a GLT, 2-D ``lon`` / ``lat`` are taken from the raster file
    itself when it has them. A scalar ``time`` variable on the raster
    survives orthorectification and becomes the scene timestamp.

    Args:
        path: NetCDF raster with ``methane_plume_complex`` /
            ``ch4_enhancement`` on ``(y, x)`` (EMIT's ``downtrack`` /
            ``crosstrack`` dims are renamed).
        sensitivity_path: Optional sensitivity raster NetCDF.
        uncertainty_path: Optional uncertainty raster NetCDF; replaces a
            ``ch4_uncertainty`` the scene file carries.
        glt_path: Optional geometric lookup table NetCDF.

    Returns:
        Scene Dataset on ``(time, y, x)`` (``time`` of length 1 when the
        file exposes a timestamp) with 2-D ``lon`` / ``lat`` coordinates.

    Raises:
        KeyError: If neither ``methane_plume_complex`` nor
            ``ch4_enhancement`` is in the raster, or a companion has no
            single raster variable.
        ProductGridError: If a companion is not on the enhancement's grid.
        ValueError: If the GLT exposes neither ``lon``/``lat`` nor a
            ``geotransform``.

    Example:
        >>> scene = open_emit_ch4_l2b(  # doctest: +SKIP
        ...     "scene_CH4ENH.nc",
        ...     sensitivity_path="scene_CH4SENS.nc",
        ...     uncertainty_path="scene_CH4UNCERT.nc",
        ... )
        >>> scene["ch4_sensitivity"].dims  # doctest: +SKIP
        ('time', 'y', 'x')
    """
    xr = require("xarray", "geoproducts.local", "local")
    ds = xr.open_dataset(path)
    ds = ds.rename({k: v for k, v in RASTER_DIMS.items() if k in ds.dims})
    candidates = (CH4_ENHANCEMENT.for_source("emit"), _PLUME_COMPLEX)
    name = next((n for n in candidates if n in ds.data_vars), None)
    if name is None:
        raise KeyError(f"{path!s} has none of {candidates!r}")
    ds = ds.rename({name: CH4_ENHANCEMENT.name}) if name != CH4_ENHANCEMENT.name else ds
    ds = attach_companions(
        ds, sensitivity_path=sensitivity_path, uncertainty_path=uncertainty_path
    )
    if glt_path is not None:
        ds = orthorectify(ds, glt_path)
    ds = promote_lonlat(ds)
    ds = finish_rasters(ds)
    return attach_scene_time(ds)


def open_emit_l2a_mask(
    path: str | Path,
    *,
    glt_path: str | Path | None = None,
) -> xr.Dataset:
    """Open an EMIT L2A MASK file as a flat Dataset.

    ``mask`` holds one flag or auxiliary quantity per ``band`` (cloud,
    cirrus, water, …) and ``band_mask``, when the file has it, one bit per
    spectral band packed into bytes along ``packed``. Both come back with
    that axis first, the layout `geoops.qa.EMITL2AMask` and
    `geoops.qa.EMITBandMask` read. Nothing is decoded into a single flag
    here, and the bytes of ``band_mask`` are returned as stored, since
    every byte value can be data.

    Without ``glt_path`` the Dataset is on the swath, where
    `geoops.qa.EMITBandMask` has to run: it takes a minimum along each
    detector column, and an orthorectified column is no longer one
    detector element. Send its result through :func:`orthorectify`. With
    ``glt_path`` both variables are orthorectified as they are, on the
    grid of :func:`open_emit_ch4_l2b` with the same table.

    Args:
        path: NetCDF file with ``mask`` and optionally ``band_mask`` on
            EMIT's ``downtrack`` / ``crosstrack`` dims (or ``y`` / ``x``)
            and one more, whatever its name and position.
        glt_path: Optional geometric lookup table NetCDF.

    Returns:
        Dataset with ``mask`` on ``(band, y, x)`` and, if present,
        ``band_mask`` on ``(packed, y, x)``. Orthorectified, both are
        floats with ``NaN`` where the table has no pixel.

    Raises:
        KeyError: If the file has no ``mask`` variable.
        ValueError: If a variable is not on ``(y, x)`` and one more dim,
            or the GLT exposes neither ``lon``/``lat`` nor a
            ``geotransform``.

    Example:
        >>> swath = open_emit_l2a_mask("scene_MASK.nc")  # doctest: +SKIP
        >>> swath["mask"].dims  # doctest: +SKIP
        ('band', 'y', 'x')
    """
    xr = require("xarray", "geoproducts.local", "local")
    ds = xr.open_dataset(path, mask_and_scale={"band_mask": False})
    ds = ds.rename({k: v for k, v in RASTER_DIMS.items() if k in ds.dims})
    if "mask" not in ds.data_vars:
        raise KeyError(f"{path!s} has no 'mask' variable")
    flags = {}
    for name, axis in _MASK_AXES.items():
        if name not in ds.data_vars:
            continue
        da = ds[name]
        extra = [dim for dim in da.dims if dim not in ("y", "x")]
        if da.ndim != 3 or len(extra) != 1:
            raise ValueError(
                f"{path!s}: {name!r} is on {da.dims!r}, expected (y, x) and one more"
            )
        # (y, x, bands) → (band, y, x)
        flags[name] = xr.Variable(
            (axis, "y", "x"), da.transpose(extra[0], "y", "x").values, da.attrs
        )
    promoted = promote_lonlat(ds)
    lonlat = {n: promoted[n] for n in ("lon", "lat") if n in promoted.coords}
    out = xr.Dataset(flags, coords=lonlat, attrs=ds.attrs)
    return out if glt_path is None else orthorectify(out, glt_path)


def orthorectify(ds: xr.Dataset, glt: xr.Dataset | str | Path) -> xr.Dataset:
    """Send every variable of an EMIT swath through its lookup table.

    out(…, i, j) = ds(…, glt_y(i, j) − 1, glt_x(i, j) − 1) where both
    indices are positive, and ``NaN`` where the table holds ``0`` (no data).
    It is a gather: no value is interpolated.

    The 2-D ``lon`` / ``lat`` of the result come from the table's own
    ``lon`` / ``lat`` or, failing that, its GDAL ``geotransform`` attribute
    (all six coefficients). A scalar ``time`` on ``ds`` is kept.

    Args:
        ds: Swath Dataset on ``(y, x)`` (or EMIT's ``downtrack`` /
            ``crosstrack``). Leading dims are kept, and a variable without
            both raster dims is dropped.
        glt: The geometric lookup table, as a Dataset or a NetCDF path,
            with the 1-based column ``glt_x`` and row ``glt_y``.

    Returns:
        Dataset on the table's ``(y, x)``, every variable a float.

    Raises:
        ValueError: If the GLT exposes neither ``lon``/``lat`` nor a
            ``geotransform``.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> swath = xr.Dataset({"flag": (("y", "x"), np.array([[0, 1]]))})
        >>> glt = xr.Dataset(
        ...     {
        ...         "glt_x": (("ortho_y", "ortho_x"), np.array([[2, 1, 0]])),
        ...         "glt_y": (("ortho_y", "ortho_x"), np.array([[1, 1, 0]])),
        ...     },
        ...     attrs={"geotransform": [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]},
        ... )
        >>> orthorectify(swath, glt)["flag"].values
        array([[ 1.,  0., nan]])
    """
    xr = require("xarray", "geoproducts.local", "local")
    if not isinstance(glt, xr.Dataset):
        glt = xr.open_dataset(glt)
    ds = ds.rename({k: v for k, v in RASTER_DIMS.items() if k in ds.dims})
    glt = glt.rename({k: v for k, v in RASTER_DIMS.items() if k in glt.dims})
    gx = glt["glt_x"].values.astype(np.int64)
    gy = glt["glt_y"].values.astype(np.int64)
    valid = (gx > 0) & (gy > 0)
    iy = np.where(valid, gy - 1, 0)
    ix = np.where(valid, gx - 1, 0)
    out: dict[str, tuple[tuple[Hashable, ...], np.ndarray, dict]] = {}
    for name, da in ds.data_vars.items():
        if not {"y", "x"} <= set(da.dims):
            continue
        da = da.transpose(..., "y", "x")
        # (…, Y, X) → (…, H, W)
        arr = da.values[..., iy, ix].astype(float)
        arr[..., ~valid] = np.nan
        out[str(name)] = (da.dims, arr, dict(da.attrs))
    if "lon" in glt.variables and "lat" in glt.variables:
        lon = glt["lon"].values
        lat = glt["lat"].values
    elif "geotransform" in glt.attrs:
        # GDAL order: [ulx, a, b, uly, d, e] — b / d are the rotation terms.
        ulx, a, b, uly, d, e = (float(v) for v in glt.attrs["geotransform"])
        jj, ii = np.indices(gx.shape)
        lon = ulx + (ii + 0.5) * a + (jj + 0.5) * b
        lat = uly + (ii + 0.5) * d + (jj + 0.5) * e
    else:
        raise ValueError("GLT carries neither lon/lat variables nor a geotransform")
    coords: dict[str, object] = {
        "lon": (
            ("y", "x"),
            lon,
            {"standard_name": "longitude", "units": "degrees_east"},
        ),
        "lat": (
            ("y", "x"),
            lat,
            {"standard_name": "latitude", "units": "degrees_north"},
        ),
    }
    if "time" in ds.variables and ds["time"].ndim == 0:
        coords["time"] = ds["time"]  # scene timestamp, see attach_scene_time
    return xr.Dataset(out, coords=coords, attrs=dict(ds.attrs))
