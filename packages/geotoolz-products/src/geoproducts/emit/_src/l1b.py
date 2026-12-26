"""EMIT L1B radiance in sensor geometry: `open_l1b` (lazy) and `read_l1b`.

An EMIT L1B RAD granule is a NetCDF-4 file:

- ``radiance`` on ``(downtrack, crosstrack, bands)``, float32 in
  µW cm⁻² sr⁻¹ nm⁻¹, with −9999 for bad pixels;
- ``sensor_band_parameters/wavelengths`` and ``fwhm`` on ``bands``, in nm;
- ``location/lat``, ``lon`` on ``(downtrack, crosstrack)`` and
  ``location/glt_x``, ``glt_y`` on ``(ortho_y, ortho_x)``;
- root attributes ``geotransform`` (GDAL order) and ``spatial_ref`` (WKT)
  for the map grid the GLT indexes, and ``time_coverage_start``.

The OBS file has ``obs`` on ``(downtrack, crosstrack, bands)`` with its band
labels in ``sensor_band_parameters/observation_bands``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
from geoarray import VIEWING_ANGLES, FrozenAttrs, GeoArray, GeoSwath, Scene
from geoarray.coords import LabelAxis, SpectralAxis
from geocontracts import L1_RADIANCE_SCENE, TOA_SPECTRAL_RADIANCE

from geoproducts._src.contracts import ProductContract
from geoproducts._src.extras import require


#: EMIT's no-data value for radiance and observation angles.
FILL_VALUE = -9999.0
#: What `open_l1b` and `read_l1b` return, by name.
CONTRACTS: dict[str, ProductContract] = {
    name: ProductContract((L1_RADIANCE_SCENE,), "L1B")
    for name in ("open_l1b", "read_l1b")
}
#: Factor from a file's radiance units to µW cm⁻² sr⁻¹ nm⁻¹. Files spell the
#: units freely, so a spelling is looked up without case and separators.
_TO_CANONICAL = {
    "uw/cm2/sr/nm": 1.0,
    "uwcm-2sr-1nm-1": 1.0,
    "w/m2/sr/um": 0.1,
    "wm-2sr-1um-1": 0.1,
    "mw/m2/sr/nm": 0.1,
    "mwm-2sr-1nm-1": 0.1,
}
#: The four angles of ``obs=``, in this order (that of
#: `geoarray.VIEWING_ANGLES`), and the OBS band label each one is read from
#: (matched on these leading words, case-insensitively).
ANGLES: tuple[tuple[str, str], ...] = (
    ("solar_zenith", "to-sun zenith"),
    ("solar_azimuth", "to-sun azimuth"),
    ("sensor_zenith", "to-sensor zenith"),
    ("sensor_azimuth", "to-sensor azimuth"),
)
_FEATURE = "emit.read_l1b"


def _modules() -> tuple[Any, Any, Any]:
    """xarray, dask.array and geocloud.hdf (with h5py): the ``[emit]`` extra."""
    xr = require("xarray", _FEATURE, "emit")
    dask_array = require("dask.array", _FEATURE, "emit")
    require("h5py", _FEATURE, "emit")
    hdf = require("geocloud.hdf", _FEATURE, "emit")
    return xr, dask_array, hdf


@dataclass(frozen=True)
class _Lazy:
    """One HDF5 variable that dask reads block by block through `geocloud.hdf`.

    Each read opens the file with ``geocloud.hdf.open_hdf5`` (local or
    ranged remote reads), so nothing stays open between reads and the
    graph pickles. ``bands``, when given, are the file positions the last
    axis selects, read in one fancy index per block.
    """

    source: str
    name: str
    shape: tuple[int, ...]
    dtype: np.dtype
    bands: tuple[int, ...] | None = None

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __getitem__(self, key: Any) -> np.ndarray:
        from geocloud.hdf import open_hdf5

        key = key if isinstance(key, tuple) else (key,)
        key = key + (slice(None),) * (self.ndim - len(key))
        with open_hdf5(self.source) as f:
            var = f[self.name]
            if self.bands is None:
                return np.asarray(var[key])
            wanted = np.asarray(self.bands)[key[-1]]
            # h5py's fancy index takes unique, increasing positions only
            unique, inverse = np.unique(wanted, return_inverse=True)
            block = np.asarray(var[(*key[:-1], unique.tolist())])
            return block[..., inverse]


def _lazy(dask_array: Any, source: str, var: Any, name: str, bands: Any = None) -> Any:
    """``var`` of ``source`` as a dask array (bands: positions on the last axis)."""
    shape = tuple(int(n) for n in var.shape)
    if bands is not None:
        bands = tuple(int(b) for b in bands)
        shape = (*shape[:-1], len(bands))
    lazy = _Lazy(source, name, shape, np.dtype(var.dtype), bands)
    return dask_array.from_array(
        lazy, chunks="auto", meta=np.empty((0,) * len(shape), dtype=var.dtype)
    )


def _source(location: str | Path, what: str) -> str:
    """``location`` as the string `geocloud.hdf` opens; a missing local file raises."""
    from geocloud.store import local_path

    local = local_path(location)
    if local is not None and not local.is_file():
        raise FileNotFoundError(f"emit.open_l1b: no {what} file at {location}")
    return str(location)


def _name(source: str) -> str:
    return source.rstrip("/").rsplit("/", 1)[-1]


def _first_with(
    hdf: Any, names: tuple[str, ...], candidates: Sequence[tuple[str, str]]
) -> tuple[str, str]:
    """The first ``(file, group)`` that holds every one of ``names``."""
    for source, group in candidates:
        with hdf.open_hdf5(source) as f:
            if all(f"{group}/{name}".lstrip("/") in f for name in names):
                return source, group
    where = ", ".join(f"{_name(s)}:{g or '/'}" for s, g in candidates)
    raise KeyError(f"emit.open_l1b: no group holds {names} (looked in {where})")


def _band_index(bands: Any, wavelengths: np.ndarray) -> np.ndarray:
    """The file's band positions that ``bands`` selects."""
    n = wavelengths.size
    if bands is None:
        return np.arange(n)
    if isinstance(bands, slice):
        return np.arange(n)[bands]
    if isinstance(bands, tuple):
        if len(bands) != 2:
            raise ValueError(
                "emit.open_l1b: a tuple is a (low, high) wavelength window in nm; "
                f"pass band positions as a list, got {bands!r}"
            )
        low, high = (float(b) for b in bands)
        if low > high:
            raise ValueError(f"emit.open_l1b: window {bands!r} has low > high")
        index = np.flatnonzero((wavelengths >= low) & (wavelengths <= high))
        if index.size == 0:
            raise ValueError(
                f"emit.open_l1b: no band centre in [{low}, {high}] nm (the "
                f"granule covers {wavelengths.min():.1f}–{wavelengths.max():.1f} nm)"
            )
        return index
    index = np.asarray(bands, dtype=np.int64).reshape(-1)
    if index.size and (index.min() < -n or index.max() >= n):
        raise IndexError(f"emit.open_l1b: band positions {bands!r} outside 0…{n - 1}")
    return np.arange(n)[index]


def _acquired_at(hdf: Any, root: Any, source: str) -> str:
    """``time_coverage_start`` as an ISO 8601 string in UTC."""
    stamp = hdf.time_attr(root, "time_coverage_start")
    if stamp is None:
        raise KeyError(f"emit.open_l1b: {_name(source)} has no time_coverage_start")
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return stamp.astimezone(UTC).isoformat()


def _transform(gdal: Any) -> tuple[float, ...]:
    """GDAL's (c, a, b, f, d, e) as geoarray's (a, b, c, d, e, f)."""
    c, a, b, f, d, e = (float(v) for v in np.asarray(gdal).reshape(-1))
    return (a, b, c, d, e, f)


def _fill(hdf: Any, var: Any) -> float:
    return float(np.asarray(hdf.attr(var, "_FillValue", FILL_VALUE)).reshape(-1)[0])


def _radiance_factor(units: Any) -> float:
    """What multiplies a radiance in ``units`` to give µW cm⁻² sr⁻¹ nm⁻¹."""
    spelling = str(units).lower().replace("µ", "u").replace("μ", "u")
    spelling = re.sub(r"[\s^*.]+", "", spelling)
    if spelling not in _TO_CANONICAL:
        raise ValueError(
            f"emit.open_l1b: cannot convert radiance in {units!r} to "
            f"{TOA_SPECTRAL_RADIANCE.units!r}"
        )
    return _TO_CANONICAL[spelling]


def _angles(
    xr: Any, dask_array: Any, hdf: Any, source: str, shape: tuple[int, int]
) -> Any:
    """The four angle bands of the OBS file as ``(angle, row, col)``, lazily."""
    with hdf.open_hdf5(source) as f:
        if "obs" not in f:
            raise KeyError(f"emit.open_l1b: {_name(source)} has no obs variable")
        var = f["obs"]
        labels = [
            str(v.decode() if isinstance(v, bytes) else v).strip().lower()
            for v in f["sensor_band_parameters/observation_bands"][()]
        ]
        index = []
        for name, prefix in ANGLES:
            hits = [i for i, label in enumerate(labels) if label.startswith(prefix)]
            if len(hits) != 1:
                raise KeyError(
                    f"emit.open_l1b: {_name(source)} has {len(hits)} observation "
                    f"bands starting {prefix!r} (for {name}); expected one"
                )
            index.append(hits[0])
        if tuple(var.shape[:2]) != shape:
            raise ValueError(
                f"emit.open_l1b: {_name(source)} is {tuple(var.shape[:2])} pixels, "
                f"the radiance {shape}"
            )
        data = _lazy(dask_array, source, var, "obs", index).transpose(2, 0, 1)
        fill = _fill(hdf, var)
    return xr.Variable(
        ("angle", "row", "col"), data, attrs={"units": "degree", "fill_value": fill}
    )


def open_l1b(
    radiance: str | Path,
    *,
    loc: str | Path | None = None,
    obs: str | Path | None = None,
    bands: slice | Sequence[int] | tuple[float, float] | None = None,
) -> Any:
    """Open an EMIT L1B radiance granule lazily, as an xarray ``Dataset``.

    Nothing is read until the data is used: every variable is a dask array
    (``chunks="auto"``) whose blocks are read through `geocloud.hdf` (h5py,
    ranged reads for a remote file), and ``bands`` selects before any
    read, so a CH₄ window of 2,100–2,450 nm reads about 50 of the 285 bands.
    Radiance is in µW cm⁻² sr⁻¹ nm⁻¹, converted when the file has other units; −9999
    marks bad radiance (``fill_value`` in the variable's attrs), and the GLT
    keeps EMIT's 1-based indices with 0 for no pixel. `read_l1b` turns the
    result into a `geoarray.Scene`.

    Args:
        radiance: The L1B RAD NetCDF file: a local path or any URI
            `geocloud.hdf` reads (``s3://``, ``https://``, …), read in byte
            ranges.
        loc: The L1B LOC file. Its ``lat`` / ``lon`` (at its root or in its
            ``location`` group) replace those of the RAD file's ``location``
            group, and its GLT is used when the RAD file has none.
        obs: The L1B OBS file: adds ``angles`` (sun and sensor zenith and
            azimuth, in degrees) on ``(angle, row, col)``.
        bands: Band positions (a slice or a list of ints), or a
            ``(low, high)`` tuple: a wavelength window in nm, both ends
            included. ``None`` keeps all bands.

    Returns:
        A ``Dataset`` with ``radiance`` on ``(band, row, col)``; coordinates
        ``band`` (``"B001"``… by position in the file), ``wavelength`` and
        ``fwhm`` (nm), 2-D ``lat`` / ``lon``; ``glt_x`` / ``glt_y`` on
        ``(ortho_y, ortho_x)``; optionally ``angles``; and attrs
        ``granule_id`` (the file name's stem), ``acquired_at`` (ISO 8601,
        UTC), ``glt_transform`` (``(a, b, c, d, e, f)``) and ``glt_crs``
        (WKT).

    Raises:
        ImportError: The ``[emit]`` extra (xarray, dask, geotoolz-cloud with
            h5py) is not installed.
        FileNotFoundError: A file does not exist.
        KeyError: A variable or attribute the granule needs is missing.
        ValueError: ``bands`` selects nothing, the files disagree on the
            swath's size, or the radiance has units that are not known here.
        IndexError: A band position is outside the granule.

    Example:
        >>> from geoproducts import emit
        >>> ds = emit.open_l1b(  # doctest: +SKIP
        ...     "EMIT_L1B_RAD_001_20220827T060753_2223904_013.nc",
        ...     bands=(2100.0, 2450.0),
        ... )
        >>> ds["radiance"].dims  # doctest: +SKIP
        ('band', 'row', 'col')
    """
    xr, dask_array, hdf = _modules()
    rad = _source(radiance, "radiance")
    loc_src = None if loc is None else _source(loc, "LOC")
    obs_src = None if obs is None else _source(obs, "OBS")

    geo_candidates = [(rad, "location")]
    glt_candidates = [(rad, "location")]
    if loc_src is not None:
        geo_candidates = [(loc_src, ""), (loc_src, "location"), *geo_candidates]
        glt_candidates += [(loc_src, "location"), (loc_src, "")]
    with hdf.open_hdf5(rad) as f:
        if "radiance" not in f:
            raise KeyError(f"emit.open_l1b: {_name(rad)} has no radiance variable")
        var = f["radiance"]
        wavelengths = np.asarray(
            f["sensor_band_parameters/wavelengths"][()], dtype=np.float64
        )
        fwhm = np.asarray(f["sensor_band_parameters/fwhm"][()], dtype=np.float64)
        index = _band_index(bands, wavelengths)
        shape = (int(var.shape[0]), int(var.shape[1]))
        data = _lazy(dask_array, rad, var, "radiance", index).transpose(2, 0, 1)
        fill = _fill(hdf, var)
        factor = _radiance_factor(hdf.attr(var, "units", TOA_SPECTRAL_RADIANCE.units))
        if factor != 1.0:
            data = dask_array.where(data == fill, data, data * np.float32(factor))
        rad_attrs = {
            "units": TOA_SPECTRAL_RADIANCE.units,
            "standard_name": TOA_SPECTRAL_RADIANCE.standard_name,
            "fill_value": fill,
        }
        acquired_at = _acquired_at(hdf, f, rad)

    geo_src, geo_group = _first_with(hdf, ("lat", "lon"), geo_candidates)
    glt_src, glt_group = _first_with(hdf, ("glt_x", "glt_y"), glt_candidates)

    with hdf.open_hdf5(geo_src) as f:
        prefix = f"{geo_group}/".lstrip("/")
        lat_var, lon_var = f[f"{prefix}lat"], f[f"{prefix}lon"]
        if tuple(lat_var.shape) != shape:
            raise ValueError(
                f"emit.open_l1b: lat/lon are {tuple(lat_var.shape)} pixels, the "
                f"radiance {shape}"
            )
        lat = _lazy(dask_array, geo_src, lat_var, f"{prefix}lat")
        lon = _lazy(dask_array, geo_src, lon_var, f"{prefix}lon")

    with hdf.open_hdf5(glt_src) as f:
        prefix = f"{glt_group}/".lstrip("/")
        glt_x = _lazy(dask_array, glt_src, f[f"{prefix}glt_x"], f"{prefix}glt_x")
        glt_y = _lazy(dask_array, glt_src, f[f"{prefix}glt_y"], f"{prefix}glt_y")
        for key in ("geotransform", "spatial_ref"):
            if key not in f.attrs:
                raise KeyError(f"emit.open_l1b: {_name(glt_src)} has no {key}")
        glt_transform = _transform(f.attrs["geotransform"])
        glt_crs = str(hdf.attr(f, "spatial_ref"))

    swath = ("row", "col")
    variables: dict[str, Any] = {
        "radiance": xr.Variable(("band", *swath), data, attrs=rad_attrs),
        "glt_x": xr.Variable(("ortho_y", "ortho_x"), glt_x),
        "glt_y": xr.Variable(("ortho_y", "ortho_x"), glt_y),
    }
    coords: dict[str, Any] = {
        "band": ("band", [f"B{i + 1:03d}" for i in index]),
        "wavelength": ("band", wavelengths[index], {"units": "nm"}),
        "fwhm": ("band", fwhm[index], {"units": "nm"}),
        "lat": (swath, lat, {"units": "degrees_north"}),
        "lon": (swath, lon, {"units": "degrees_east"}),
    }
    if obs_src is not None:
        variables["angles"] = _angles(xr, dask_array, hdf, obs_src, shape)
        coords["angle"] = ("angle", [name for name, _ in ANGLES])
    attrs = {
        "granule_id": _name(rad).rsplit(".", 1)[0],
        "acquired_at": acquired_at,
        "glt_transform": glt_transform,
        "glt_crs": glt_crs,
    }
    return xr.Dataset(variables, coords=coords, attrs=attrs)


def read_l1b(
    radiance: str | Path,
    *,
    loc: str | Path | None = None,
    obs: str | Path | None = None,
    bands: slice | Sequence[int] | tuple[float, float] | None = None,
) -> Scene:
    """Read an EMIT L1B radiance granule as a `geoarray.Scene`.

    The swath stays in sensor geometry: rows run along track and columns
    across, with lat and lon per pixel; nothing is resampled. The GLT comes
    along so a caller can orthorectify later: map cell (i, j) takes the
    swath pixel (``glt[1, i, j] − 1``, ``glt[0, i, j] − 1``), and 0 means no
    pixel. Only the selected bands are read (see `open_l1b`, which this
    loads; a `GeoSwath` holds NumPy or JAX data, so the lazy form is the
    ``Dataset``).

    Args:
        radiance: The L1B RAD NetCDF file (a local path or a URI).
        loc: The L1B LOC file, for lat / lon (see `open_l1b`).
        obs: The L1B OBS file, for the scene's ``geometry``.
        bands: Band positions, or a ``(low, high)`` wavelength window in nm.

    Returns:
        A `Scene` with the granule's id and UTC time, ``sensor="EMIT"`` and,
        with ``obs=``, its ``geometry``: a `GeoSwath` ``(4, H, W)`` in degrees
        with the angles ``sza``, ``saa``, ``vza`` and ``vaa``.

        Its ``data`` is a ``GeoSwath["band row col"]``: radiance
        ``(C, H, W)`` float32 in µW cm⁻² sr⁻¹ nm⁻¹ (converted when the file
        has other units) with ``fill_value`` −9999 (a pixel with the fill in
        any band is nodata), a `SpectralAxis` with the band centres and FWHM
        in nm, and attrs:

        - ``glt``: a `GeoArray` ``(2, H_g, W_g)`` int32 (``glt_x``, then
          ``glt_y``) on the map grid it indexes, fill 0;
        - ``glt_transform`` ``(a, b, c, d, e, f)`` and ``glt_crs`` (WKT),
          that grid;
        - ``granule_id``, ``acquired_at`` (a UTC ``datetime``),
          ``wavelengths`` and ``fwhm`` (nm, per band), ``units`` and
          ``standard_name``.

        ``fwhm`` is not one of geoarray's per-band attrs keys, so a later
        band selection on the swath slices the `SpectralAxis` (and
        ``wavelengths``) but leaves ``attrs["fwhm"]`` whole.

    Raises:
        ImportError: The ``[emit]`` extra is not installed.
        FileNotFoundError: A file does not exist.
        KeyError: A variable or attribute the granule needs is missing.
        ValueError: ``bands`` selects nothing, the files disagree on the
            swath's size, or the radiance has units that are not known here.
        IndexError: A band position is outside the granule.

    Example:
        >>> from geoproducts import emit
        >>> scene = emit.read_l1b(  # doctest: +SKIP
        ...     "EMIT_L1B_RAD_001_20220827T060753_2223904_013.nc",
        ...     bands=(2100.0, 2450.0),
        ... )
        >>> scene.data.dims  # doctest: +SKIP
        ('band', 'row', 'col')
    """
    ds = open_l1b(radiance, loc=loc, obs=obs, bands=bands).load()
    rad = ds["radiance"]
    wavelengths = tuple(float(v) for v in ds["wavelength"].values)
    fwhm = tuple(float(v) for v in ds["fwhm"].values)
    lat = np.asarray(ds["lat"].values, dtype=np.float64)
    lon = np.asarray(ds["lon"].values, dtype=np.float64)
    glt_data = np.stack([ds["glt_x"].values, ds["glt_y"].values])
    glt = GeoArray(
        np.nan_to_num(glt_data, nan=0).astype(np.int32),
        ds.attrs["glt_transform"],
        pyproj.CRS.from_wkt(ds.attrs["glt_crs"]),
        0,
        FrozenAttrs(band_names=("glt_x", "glt_y")),
        dims=("band", "y", "x"),
    )
    attrs: dict[str, Any] = {
        "granule_id": ds.attrs["granule_id"],
        "acquired_at": datetime.fromisoformat(ds.attrs["acquired_at"]),
        "glt": glt,
        "glt_transform": tuple(ds.attrs["glt_transform"]),
        "glt_crs": ds.attrs["glt_crs"],
        "wavelengths": wavelengths,
        "fwhm": fwhm,
        "units": rad.attrs["units"],
        "standard_name": rad.attrs["standard_name"],
    }
    geometry = None
    if "angles" in ds:
        angles = ds["angles"]
        # ANGLES lists the angles in the order of VIEWING_ANGLES
        geometry = GeoSwath(
            np.asarray(angles.values),
            lat,
            lon,
            dims="angle row col",
            coords=(LabelAxis("angle", VIEWING_ANGLES),),
            fill_value=angles.attrs["fill_value"],
            attrs=FrozenAttrs(units="degree"),
        )
    data = GeoSwath(
        np.asarray(rad.values),
        lat,
        lon,
        dims="band row col",
        coords=(
            SpectralAxis(
                tuple(map(str, ds["band"].values)),
                wavelength_nm=wavelengths,
                fwhm_nm=fwhm,
            ),
        ),
        fill_value=rad.attrs["fill_value"],
        attrs=FrozenAttrs(attrs),
    )
    return Scene(
        data=data,
        geometry=geometry,
        scene_id=attrs["granule_id"],
        time=attrs["acquired_at"],
        sensor="EMIT",
    )
