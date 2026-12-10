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

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
from geoarray import FrozenAttrs, GeoArray, GeoSwath
from geoarray.coords import LabelAxis, SpectralAxis

from geoproducts._src.extras import require


#: EMIT's no-data value for radiance and observation angles.
FILL_VALUE = -9999.0
#: The four angles ``obs=`` attaches, in this order, and the OBS band label
#: each one is read from (matched on these leading words, case-insensitively).
ANGLES: tuple[tuple[str, str], ...] = (
    ("solar_zenith", "to-sun zenith"),
    ("solar_azimuth", "to-sun azimuth"),
    ("sensor_zenith", "to-sensor zenith"),
    ("sensor_azimuth", "to-sensor azimuth"),
)
_SWATH_DIMS = {"downtrack": "row", "crosstrack": "col", "bands": "band"}
_FEATURE = "emit.read_l1b"


def _xarray() -> Any:
    """xarray, with the dask and h5netcdf it opens granules with ([emit] extra)."""
    xr = require("xarray", _FEATURE, "emit")
    require("dask.array", _FEATURE, "emit")
    require("h5netcdf", _FEATURE, "emit")
    return xr


def _open(xr: Any, path: str | Path, group: str | None = None) -> Any:
    """One group of a granule, lazily and as stored (no masking or scaling)."""
    return xr.open_dataset(
        path,
        group=group,
        engine="h5netcdf",
        chunks="auto",
        mask_and_scale=False,
        decode_times=False,
    )


def _existing(path: str | Path, what: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"emit.open_l1b: no {what} file at {path}")
    return path


def _first_with(
    xr: Any, names: tuple[str, ...], candidates: Sequence[tuple[Path, str | None]]
) -> tuple[Any, Path]:
    """The first ``(file, group)`` that holds every one of ``names``."""
    for path, group in candidates:
        try:
            ds = _open(xr, path, group)
        except OSError:
            # h5netcdf raises OSError for a group the file does not have
            continue
        if all(name in ds.variables for name in names):
            return ds, path
    where = ", ".join(f"{p.name}:{g or '/'}" for p, g in candidates)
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


def _acquired_at(attrs: Any, path: Path) -> str:
    """``time_coverage_start`` as an ISO 8601 string in UTC."""
    if "time_coverage_start" not in attrs:
        raise KeyError(f"emit.open_l1b: {path.name} has no time_coverage_start")
    stamp = datetime.fromisoformat(str(attrs["time_coverage_start"]))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return stamp.astimezone(UTC).isoformat()


def _transform(gdal: Any) -> tuple[float, ...]:
    """GDAL's (c, a, b, f, d, e) as geoarray's (a, b, c, d, e, f)."""
    c, a, b, f, d, e = (float(v) for v in np.asarray(gdal).reshape(-1))
    return (a, b, c, d, e, f)


def _angles(xr: Any, obs: Path, shape: tuple[int, int]) -> Any:
    """The four angle bands of the OBS file as ``(angle, row, col)``, lazily."""
    root = _open(xr, obs)
    if "obs" not in root.variables:
        raise KeyError(f"emit.open_l1b: {obs.name} has no obs variable")
    labels = [
        str(v.decode() if isinstance(v, bytes) else v).strip().lower()
        for v in _open(xr, obs, "sensor_band_parameters")["observation_bands"].values
    ]
    index = []
    for name, prefix in ANGLES:
        hits = [i for i, label in enumerate(labels) if label.startswith(prefix)]
        if len(hits) != 1:
            raise KeyError(
                f"emit.open_l1b: {obs.name} has {len(hits)} observation bands "
                f"starting {prefix!r} (for {name}); expected one"
            )
        index.append(hits[0])
    var = root["obs"].variable
    if tuple(var.shape[:2]) != shape:
        raise ValueError(
            f"emit.open_l1b: {obs.name} is {tuple(var.shape[:2])} pixels, the "
            f"radiance {shape}"
        )
    angles = var.isel(bands=index).transpose("bands", "downtrack", "crosstrack")
    fill = var.attrs.get("_FillValue", FILL_VALUE)
    return xr.Variable(
        ("angle", "row", "col"),
        angles.data,
        attrs={"units": "degree", "fill_value": float(np.asarray(fill).item())},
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
    (``chunks="auto"``), and ``bands`` selects before any read, so a CH₄
    window of 2,100–2,450 nm reads about 50 of the 285 bands. Values are as
    stored: −9999 marks bad radiance (``fill_value`` in the variable's
    attrs), and the GLT keeps EMIT's 1-based indices with 0 for no pixel.
    `read_l1b` turns the result into a `geoarray.GeoSwath`.

    Args:
        radiance: The L1B RAD NetCDF file (local path).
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
        ImportError: The ``[emit]`` extra (xarray, dask, h5netcdf) is not
            installed.
        FileNotFoundError: A file does not exist.
        KeyError: A variable or attribute the granule needs is missing.
        ValueError: ``bands`` selects nothing, or the files disagree on the
            swath's size.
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
    xr = _xarray()
    rad_path = _existing(radiance, "radiance")
    loc_path = None if loc is None else _existing(loc, "LOC")
    obs_path = None if obs is None else _existing(obs, "OBS")

    root = _open(xr, rad_path)
    if "radiance" not in root.variables:
        raise KeyError(f"emit.open_l1b: {rad_path.name} has no radiance variable")
    params = _open(xr, rad_path, "sensor_band_parameters")
    wavelengths = np.asarray(params["wavelengths"].values, dtype=np.float64)
    fwhm = np.asarray(params["fwhm"].values, dtype=np.float64)
    index = _band_index(bands, wavelengths)

    var = root["radiance"].variable
    shape = (int(var.sizes["downtrack"]), int(var.sizes["crosstrack"]))
    data = var.isel(bands=index).transpose("bands", "downtrack", "crosstrack").data
    fill = float(np.asarray(var.attrs.get("_FillValue", FILL_VALUE)).item())
    rad_attrs = {"units": var.attrs.get("units", "uW cm-2 sr-1 nm-1")}
    rad_attrs["fill_value"] = fill

    geo_candidates: list[tuple[Path, str | None]] = [(rad_path, "location")]
    if loc_path is not None:
        geo_candidates = [(loc_path, None), (loc_path, "location"), *geo_candidates]
    geo, _ = _first_with(xr, ("lat", "lon"), geo_candidates)
    glt_candidates: list[tuple[Path, str | None]] = [(rad_path, "location")]
    if loc_path is not None:
        glt_candidates += [(loc_path, "location"), (loc_path, None)]
    glt, glt_path = _first_with(xr, ("glt_x", "glt_y"), glt_candidates)
    glt_root = root if glt_path == rad_path else _open(xr, glt_path)

    lat = geo["lat"].variable
    if tuple(lat.shape) != shape:
        raise ValueError(
            f"emit.open_l1b: lat/lon are {tuple(lat.shape)} pixels, the radiance "
            f"{shape}"
        )
    swath = ("row", "col")
    variables: dict[str, Any] = {
        "radiance": xr.Variable(("band", *swath), data, attrs=rad_attrs),
        "glt_x": xr.Variable(("ortho_y", "ortho_x"), glt["glt_x"].data),
        "glt_y": xr.Variable(("ortho_y", "ortho_x"), glt["glt_y"].data),
    }
    if obs_path is not None:
        variables["angles"] = _angles(xr, obs_path, shape)
    names = [f"B{i + 1:03d}" for i in index]
    coords: dict[str, Any] = {
        "band": ("band", names),
        "wavelength": ("band", wavelengths[index], {"units": "nm"}),
        "fwhm": ("band", fwhm[index], {"units": "nm"}),
        "lat": (swath, lat.data, {"units": "degrees_north"}),
        "lon": (swath, geo["lon"].data, {"units": "degrees_east"}),
    }
    if obs_path is not None:
        coords["angle"] = ("angle", [name for name, _ in ANGLES])
    attrs = {
        "granule_id": rad_path.stem,
        "acquired_at": _acquired_at(root.attrs, rad_path),
        "glt_transform": _transform(glt_root.attrs["geotransform"]),
        "glt_crs": str(glt_root.attrs["spatial_ref"]),
    }
    return xr.Dataset(variables, coords=coords, attrs=attrs)


def read_l1b(
    radiance: str | Path,
    *,
    loc: str | Path | None = None,
    obs: str | Path | None = None,
    bands: slice | Sequence[int] | tuple[float, float] | None = None,
) -> GeoSwath:
    """Read an EMIT L1B radiance granule as a ``GeoSwath["band row col"]``.

    The swath stays in sensor geometry: rows run along track and columns
    across, with lat and lon per pixel; nothing is resampled. The GLT comes
    along so a caller can orthorectify later: map cell (i, j) takes the
    swath pixel (``glt[1, i, j] − 1``, ``glt[0, i, j] − 1``), and 0 means no
    pixel. Only the selected bands are read (see `open_l1b`, which this
    loads; a `GeoSwath` holds NumPy or JAX data, so the lazy form is the
    ``Dataset``).

    Args:
        radiance: The L1B RAD NetCDF file (local path).
        loc: The L1B LOC file, for lat / lon (see `open_l1b`).
        obs: The L1B OBS file, for ``attrs["angles"]``.
        bands: Band positions, or a ``(low, high)`` wavelength window in nm.

    Returns:
        Radiance ``(C, H, W)`` float32 in µW cm⁻² sr⁻¹ nm⁻¹ with
        ``fill_value`` −9999 (a pixel with the fill in any band is nodata), a
        `SpectralAxis` with the band centres and FWHM in nm, and attrs:

        - ``glt``: a `GeoArray` ``(2, H_g, W_g)`` int32 (``glt_x``, then
          ``glt_y``) on the map grid it indexes, fill 0;
        - ``glt_transform`` ``(a, b, c, d, e, f)`` and ``glt_crs`` (WKT),
          that grid;
        - ``granule_id``, ``acquired_at`` (a UTC ``datetime``),
          ``wavelengths`` and ``fwhm`` (nm, per band), ``units``;
        - with ``obs=``, ``angles``: a `GeoSwath` ``(4, H, W)`` in degrees
          on the same lat / lon, its ``angle`` labels ``solar_zenith``,
          ``solar_azimuth``, ``sensor_zenith``, ``sensor_azimuth``.

        ``fwhm`` is not one of geoarray's per-band attrs keys, so a later
        band selection on the swath slices the `SpectralAxis` (and
        ``wavelengths``) but leaves ``attrs["fwhm"]`` whole.

    Raises:
        ImportError: The ``[emit]`` extra is not installed.
        FileNotFoundError: A file does not exist.
        KeyError: A variable or attribute the granule needs is missing.
        ValueError: ``bands`` selects nothing, or the files disagree on the
            swath's size.
        IndexError: A band position is outside the granule.

    Example:
        >>> from geoproducts import emit
        >>> scene = emit.read_l1b(  # doctest: +SKIP
        ...     "EMIT_L1B_RAD_001_20220827T060753_2223904_013.nc",
        ...     bands=(2100.0, 2450.0),
        ... )
        >>> scene.dims  # doctest: +SKIP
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
    }
    if "angles" in ds:
        angles = ds["angles"]
        attrs["angles"] = GeoSwath(
            np.asarray(angles.values),
            lat,
            lon,
            dims="angle row col",
            coords=(LabelAxis("angle", tuple(map(str, ds["angle"].values))),),
            fill_value=angles.attrs["fill_value"],
            attrs=FrozenAttrs(units="degree"),
        )
    return GeoSwath(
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
