"""Helpers shared by the scene-style (EMIT / AVIRIS-3 / GHGSat) openers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from geocontracts import CH4_ENHANCEMENT, CH4_SENSITIVITY, apply_cf_attrs

from geoproducts._src.extras import require
from geoproducts.local._src.errors import ProductGridError


if TYPE_CHECKING:
    import xarray as xr


_COORD_RENAMES = {"latitude": "lat", "longitude": "lon"}
#: Raw raster dims of the EMIT products (and its lookup table) -> ``y`` / ``x``.
RASTER_DIMS = {"downtrack": "y", "crosstrack": "x", "ortho_y": "y", "ortho_x": "x"}
#: Name of the per-pixel matched-filter uncertainty raster.
UNCERTAINTY = "ch4_uncertainty"
#: No-data value of the EMIT and AVIRIS-3 L2B greenhouse-gas rasters.
PRODUCT_FILL = -9999.0
#: Largest coordinate difference two rasters on one grid may show.
GRID_ATOL = 1e-6
_GRID_COORDS = ("lon", "lat", "x", "y")
# Where a converted GeoTIFF keeps its CRS: the grid-mapping variable rioxarray
# writes, and the CF / GDAL attributes that hold the WKT.
_GRID_MAPPINGS = ("spatial_ref", "crs")
_CRS_ATTRS = ("crs_wkt", "spatial_ref")
_UNCERTAINTY_ATTRS = {
    "long_name": "Methane enhancement uncertainty (1-sigma)",
    "units": "ppm m",
    # SPIIRE's cost treats u as the standard deviation of the enhancement
    # divided by the sensitivity ("truth"); the product user guides do not
    # say which quantity it is, so this default is unverified.
    "uncertainty_of": "truth",
}


def promote_lonlat(ds: xr.Dataset) -> xr.Dataset:
    """Rename ``latitude``/``longitude`` to ``lat``/``lon`` and make them coords.

    Args:
        ds: Dataset whose geolocation may sit in data variables under
            either the CF long names or the short ``lat``/``lon`` names.

    Returns:
        Dataset with ``lon``/``lat`` as coordinates (when present).
    """
    ds = ds.rename({k: v for k, v in _COORD_RENAMES.items() if k in ds.variables})
    promote = [n for n in ("lon", "lat") if n in ds.data_vars]
    return ds.set_coords(promote) if promote else ds


def attach_scene_time(ds: xr.Dataset) -> xr.Dataset:
    """Give a single-scene Dataset a length-1 ``time`` dimension.

    The scene timestamp is taken from a scalar ``time`` variable when the
    file carries one, otherwise from the ``time_coverage_start`` global
    attribute. Datasets that already have a ``time`` dimension, or expose
    neither, are returned unchanged. The length-1 axis is what lets
    :meth:`~geoproducts.local.LocalL2Source.open` concatenate several scenes
    along ``time``.

    Args:
        ds: Scene dataset on ``(y, x)``.

    Returns:
        Dataset with a ``time`` dimension of length 1 when a timestamp
        could be found.
    """
    if "time" in ds.dims:
        return ds
    if "time" in ds.variables and ds["time"].ndim == 0:
        return ds.set_coords("time").expand_dims("time")
    start = ds.attrs.get("time_coverage_start")
    if start is None:
        return ds
    ts = pd.Timestamp(start)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ds.expand_dims(time=[ts.to_datetime64()])


def open_raster(path: str | Path) -> xr.Dataset:
    """Open a single-band raster NetCDF on ``(y, x)``.

    EMIT's raw dims are renamed to ``y`` / ``x``, a length-1 ``band`` axis
    (what ``rioxarray`` writes for a GeoTIFF) is squeezed out, and
    ``latitude`` / ``longitude`` become ``lat`` / ``lon`` coordinates.

    Args:
        path: NetCDF raster.

    Returns:
        The raster Dataset.
    """
    xr = require("xarray", "geoproducts.local", "local")
    ds = xr.open_dataset(path)
    ds = ds.rename({k: v for k, v in RASTER_DIMS.items() if k in ds.dims})
    if ds.sizes.get("band") == 1:
        ds = ds.squeeze("band", drop=True)
    return promote_lonlat(ds)


def pick_raster(ds: xr.Dataset, names: Sequence[str], path: str | Path) -> str:
    """Name of the raster variable in ``ds``.

    The first of ``names`` present wins; failing that, the only data
    variable on ``(y, x)`` (a converted GeoTIFF holds one band under a
    generic name).

    Args:
        ds: Raster Dataset.
        names: Accepted variable names, in order of preference.
        path: The file, for the error message.

    Returns:
        The variable name.

    Raises:
        KeyError: If none of ``names`` is present and the file has no
            single ``(y, x)`` variable.
    """
    found = next((n for n in names if n in ds.data_vars), None)
    if found is not None:
        return found
    spatial = [str(n) for n, da in ds.data_vars.items() if {"y", "x"} <= set(da.dims)]
    if len(spatial) == 1:
        return spatial[0]
    raise KeyError(
        f"{path!s} has none of {tuple(names)!r} and {len(spatial)} (y, x) "
        f"variables ({spatial!r}); expected exactly one"
    )


def grid_crs(ds: xr.Dataset) -> str | None:
    """The CRS of a raster's grid mapping, as whitespace-normalised WKT.

    The grid-mapping variable is the one a data variable names in its
    ``grid_mapping`` attribute or encoding, else ``spatial_ref`` or ``crs``
    (what ``rioxarray`` writes for a GeoTIFF); its WKT is the ``crs_wkt``
    or ``spatial_ref`` attribute.

    Args:
        ds: Raster Dataset.

    Returns:
        The WKT, or ``None`` when the raster carries no grid mapping.
    """
    named = [
        da.attrs.get("grid_mapping") or da.encoding.get("grid_mapping")
        for da in ds.data_vars.values()
    ]
    for name in (*named, *_GRID_MAPPINGS):
        if not name or name not in ds.variables:
            continue
        attrs = ds[name].attrs
        for key in _CRS_ATTRS:
            if key in attrs:
                return " ".join(str(attrs[key]).split())
    return None


def lonlat_from_projection(ds: xr.Dataset) -> xr.Dataset:
    """Add 2-D ``lon`` / ``lat`` to a projected raster that lacks them.

    The projected ``x`` / ``y`` centres are transformed from the raster's
    grid mapping (:func:`grid_crs`) to WGS 84 longitude and latitude with
    ``pyproj``, so a projected scene (AVIRIS-3, in UTM) can be subset by a
    geographic box like a swath. A raster that already has ``lon`` and
    ``lat``, or has no grid mapping or no ``x`` / ``y``, is returned as is.

    Args:
        ds: Raster Dataset on ``(y, x)``.

    Returns:
        The Dataset with ``lon`` / ``lat`` coordinates on ``(y, x)``.

    Raises:
        ImportError: Without ``pyproj``, with the extra to install.
    """
    if "lon" in ds.variables and "lat" in ds.variables:
        return ds
    crs = grid_crs(ds)
    if crs is None or "x" not in ds.coords or "y" not in ds.coords:
        return ds
    try:
        from pyproj import Transformer
    except ImportError as exc:  # pragma: no cover - pyproj ships with [local]
        raise ImportError(
            "Geolocating a projected raster requires the 'pyproj' package. "
            "Install with: pip install 'geotoolz-products[local]'"
        ) from exc
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    x, y = np.meshgrid(ds["x"].values, ds["y"].values)
    lon, lat = transformer.transform(x, y)
    return ds.assign_coords(
        lon=(("y", "x"), lon, {"standard_name": "longitude", "units": "degrees_east"}),
        lat=(("y", "x"), lat, {"standard_name": "latitude", "units": "degrees_north"}),
    )


def require_same_grid(scene: xr.Dataset, other: xr.Dataset, path: str | Path) -> None:
    """Check that ``other`` is on the grid of ``scene``.

    The ``(y, x)`` shapes must match, the grid mappings must name the same
    CRS when both carry one (equal projected coordinates in two UTM zones
    are two places), and every coordinate among ``lon``, ``lat``, ``x`` and
    ``y`` that both carry must agree to within :data:`GRID_ATOL`.

    Args:
        scene: The enhancement raster.
        other: A companion raster.
        path: The companion's file, named in the error.

    Raises:
        ProductGridError: If the shapes, the CRS or the coordinates differ.
    """
    shape = (scene.sizes.get("y"), scene.sizes.get("x"))
    other_shape = (other.sizes.get("y"), other.sizes.get("x"))
    if shape != other_shape:
        raise ProductGridError(
            f"{path!s} is on a {other_shape[0]} by {other_shape[1]} (y, x) grid; "
            f"the enhancement is on {shape[0]} by {shape[1]}"
        )
    crs = grid_crs(scene)
    other_crs = grid_crs(other)
    if crs is not None and other_crs is not None and crs != other_crs:
        raise ProductGridError(
            f"{path!s} is in another coordinate reference system than the enhancement"
        )
    for name in _GRID_COORDS:
        if name not in scene.variables or name not in other.variables:
            continue
        ref = np.asarray(scene[name].values, dtype=float)
        val = np.asarray(other[name].values, dtype=float)
        if ref.shape != val.shape or not np.allclose(
            ref, val, rtol=0.0, atol=GRID_ATOL, equal_nan=True
        ):
            raise ProductGridError(
                f"{path!s}: {name!r} differs from the enhancement's by more "
                f"than {GRID_ATOL}"
            )


def attach_companions(
    ds: xr.Dataset,
    *,
    sensitivity_path: str | Path | None,
    uncertainty_path: str | Path | None,
) -> xr.Dataset:
    """Add the sensitivity and uncertainty rasters to the enhancement scene.

    Each companion is read with :func:`open_raster`, its variable found
    with :func:`pick_raster` (``ch4_sensitivity`` / ``ch4_uncertainty``
    or the file's only ``(y, x)`` variable), checked against the scene's
    grid and stored as stored: no cast, no masking, no resampling. A
    companion ``ch4_uncertainty`` replaces one the scene file carries.

    Args:
        ds: Enhancement scene on ``(y, x)``.
        sensitivity_path: Sensitivity raster, or ``None``.
        uncertainty_path: Uncertainty raster, or ``None``.

    Returns:
        The scene with ``ch4_sensitivity`` / ``ch4_uncertainty`` added.

    Raises:
        ProductGridError: If a companion is not on the scene's grid.
        KeyError: If a companion has no recognisable raster variable.
    """
    xr = require("xarray", "geoproducts.local", "local")
    companions = (
        (CH4_SENSITIVITY.name, sensitivity_path),
        (UNCERTAINTY, uncertainty_path),
    )
    for name, path in companions:
        if path is None:
            continue
        other = open_raster(path)
        raw = pick_raster(other, (name,), path)
        require_same_grid(promote_lonlat(ds), other, path)
        da = other[raw]
        ds[name] = xr.Variable(da.dims, da.values, dict(da.attrs))
    return ds


def as_float(da: xr.DataArray) -> xr.DataArray:
    """``da`` with a floating dtype: floats are kept, integers become float64."""
    if np.issubdtype(da.dtype, np.floating):
        return da
    return da.astype(np.float64)


def fill_to_nan(da: xr.DataArray, fill: float) -> xr.DataArray:
    """Replace ``fill`` by ``NaN`` and record it as ``source_fill_value``.

    Args:
        da: Floating-point raster.
        fill: The product's no-data value.

    Returns:
        The masked raster.
    """
    out = da.where(da != fill)
    out.attrs = {**da.attrs, "source_fill_value": fill}
    return out


def finish_rasters(ds: xr.Dataset, *, flare_value: float | None = None) -> xr.Dataset:
    """Float dtype, no-data as ``NaN`` and CF attributes on the CH4 rasters.

    Applies to ``ch4_enhancement``, ``ch4_sensitivity`` and
    ``ch4_uncertainty`` where present. The dtype step comes first and is
    separate from the masking: :data:`PRODUCT_FILL` becomes ``NaN`` in all
    three, and ``flare_value`` (AVIRIS-3 marks flares with ``-1`` in its
    sensitivity and uncertainty) becomes ``NaN`` in the two companions.

    Args:
        ds: Scene Dataset.
        flare_value: Flare marker of the companions, or ``None``.

    Returns:
        The scene with the three rasters finished.
    """
    for name in (CH4_ENHANCEMENT.name, CH4_SENSITIVITY.name, UNCERTAINTY):
        if name not in ds.data_vars:
            continue
        da = as_float(ds[name])
        da = fill_to_nan(da, PRODUCT_FILL)
        if flare_value is not None and name != CH4_ENHANCEMENT.name:
            attrs = {**da.attrs, "flare_value": flare_value}
            da = da.where(da != flare_value)
            da.attrs = attrs
        if name == UNCERTAINTY:
            da.attrs = {**_UNCERTAINTY_ATTRS, **da.attrs}
        else:
            da = apply_cf_attrs(da, name)
        ds[name] = da
    return ds
