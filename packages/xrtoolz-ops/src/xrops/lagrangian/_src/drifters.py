"""Observed drifters as trajectory Datasets: the GDP and the Copernicus archives.

Both archives store one row per position. A trajectory Dataset has one row per
drifter and one column per time, so each reader collects the rows it wants and
``_on_common_times`` spreads them over the times at which any drifter reports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from geocontracts import BBox, TimeRange

from xrops.lagrangian._src.schema import make_trajectory, validate_trajectory


#: The GDP variables along the tracks that are kept by default, where present.
GDP_VARIABLES = ("ve", "vn", "sst", "temp", "drogue_status")

#: The same for a Copernicus in-situ file.
CMEMS_VARIABLES = ("EWCT", "NSCT", "TEMP", "DROGUE_TEST")

#: Copernicus in-situ flags of values not to use: 3 and 4 are bad, 9 is missing.
_BAD_FLAGS = (3, 4, 9)

#: Slack on the first and last date of a drifter. GDP rounds them down to the day.
_DATE_MARGIN = np.timedelta64(2, "D")


def from_gdp(
    source: str | Path | xr.Dataset,
    *,
    time: TimeRange | None = None,
    bbox: BBox | None = None,
    variables: Sequence[str] | None = None,
) -> xr.Dataset:
    """Drifters of the Global Drifter Program, as a trajectory Dataset.

    Reads the ragged archives that NOAA publishes, hourly or 6-hourly: all
    drifters end to end along ``obs``, and ``rowsize`` positions for each along
    ``traj``. Only the drifters asked for are read, so the archive can stay in
    its bucket.

    The whole archive does not fit in the dense form of a trajectory Dataset
    (19,396 drifters by 35 years of hours), so give ``time`` with it.

    Args:
        source: A NetCDF file, a Zarr store (a path or URL that ends in
            ``.zarr``), or the archive already opened. Open it with
            ``decode_timedelta=False``.
        time: The window to read, both ends included, or ``None`` for all.
        bbox: Keep the drifters with a position in this box during ``time``.
            Their tracks are kept whole, also outside the box: a track cut at the
            edge cannot be compared with one that crosses it.
        variables: Variables on ``obs`` to keep next to the positions, or
            ``None`` for velocity, temperature and drogue, where present.

    Returns:
        A Dataset that follows the schema of :mod:`xrops.lagrangian`, on every
        time at which one of the drifters has a position and NaN where another
        has none. ``particle_id`` is the GDP id. The variables along the track
        are floats, so ``drogue_status`` is 1, 0 or NaN. What GDP knows of each
        drifter (``WMO``, ``deploy_date``, ``drogue_lost_date``, …) is on
        ``particle``, under its own name.

    Raises:
        KeyError: If the archive has not one of ``variables``.
        ValueError: If ``source`` is not a ragged GDP archive, or no drifter is
            left.

    Example:
        One month of the Gulf Stream, from NOAA's public bucket:

        ```python
        drifters = from_gdp(
            "https://noaa-oar-hourly-gdp-pds.s3.amazonaws.com/latest/gdp-v2.01.1.zarr",
            time=TimeRange.parse("2019-06-01", "2019-06-30"),
            bbox=BBox(-70, -50, 30, 45),
        )
        with_drogue = drifters[["lon", "lat"]].where(drifters.drogue_status == 1)
        ```

    References:
        Elipot, S. et al. (2016). A global surface drifter data set at hourly
        resolution. J. Geophys. Res. Oceans 121, 2937-2966.
    """
    ds = source if isinstance(source, xr.Dataset) else _open(source)
    ids = "id" if "id" in ds.variables else "ID"
    missing = [
        name for name in (ids, "rowsize", "time", "lon", "lat") if name not in ds
    ]
    if missing:
        raise ValueError(
            f"not a ragged GDP archive: it has no variable {missing}. Expected the "
            "layout of gdp-v2.01.1, with 'rowsize' positions for each drifter"
        )
    each, row = ds["rowsize"].dims[0], ds["lon"].dims[0]
    names = _present(ds, variables, GDP_VARIABLES)

    # --- the drifters that report during the window, by their dates ---
    sizes = ds["rowsize"].values.astype(np.int64)
    first = np.cumsum(sizes) - sizes
    chosen = sizes > 0
    if time is not None and {"start_date", "end_date"} <= set(ds.variables):
        begin, end = _window(time)
        dates = [ds[name].values for name in ("start_date", "end_date")]
        # a drifter without a date is kept, and its positions decide
        chosen &= ~(dates[0] > end + _DATE_MARGIN)
        chosen &= ~(dates[1] < begin - _DATE_MARGIN)
    drifter = np.flatnonzero(chosen)

    # --- their positions ---
    owner = np.repeat(drifter, sizes[drifter])
    counted = np.cumsum(sizes[drifter]) - sizes[drifter]
    rows = np.arange(owner.size) + np.repeat(first[drifter] - counted, sizes[drifter])
    when = ds["time"].isel({row: rows}).values
    if time is not None:
        during = (when >= begin) & (when <= end)
        owner, rows, when = owner[during], rows[during], when[during]
    lon = ds["lon"].isel({row: rows}).values
    lat = ds["lat"].isel({row: rows}).values
    if bbox is not None:
        kept = np.isin(owner, np.unique(owner[_inside(lon, lat, bbox)]))
        owner, rows, when = owner[kept], rows[kept], when[kept]
        lon, lat = lon[kept], lat[kept]
    if not rows.size:
        raise ValueError(f"no drifter with a position in time={time}, bbox={bbox}")

    drifter, particle = np.unique(owner, return_inverse=True)
    out = _on_common_times(
        particle,
        when,
        lon,
        lat,
        ds[ids].values[drifter],
        {name: ds[name].isel({row: rows}) for name in names},
    )
    about = {
        str(name): ("particle", _text(ds[name].values[drifter]), ds[name].attrs)
        for name in ds.variables
        if ds[name].dims == (each,) and name not in (ids, "rowsize")
    }
    return validate_trajectory(out.assign(about))


def from_cmems_drifter(
    files: str | Path | Sequence[str | Path],
    *,
    time: TimeRange | None = None,
    bbox: BBox | None = None,
    variables: Sequence[str] | None = None,
) -> xr.Dataset:
    """Drifters of the Copernicus Marine in-situ archive, as a trajectory Dataset.

    Reads the NetCDF files of the in-situ centre (INS-TAC), one per drifter, such
    as those of ``cmems_obs-ins_glo_phy-cur_my_drifter_PT1H``, which
    ``copernicusmarine.get`` downloads.

    A position whose ``POSITION_QC`` or ``TIME_QC`` is bad or missing (3, 4, 9)
    is left out, and so is a value with such a flag of its own; the flags are
    then dropped. Of a variable on several depths, the first with a value is
    taken: a drifter measures each quantity at one depth.

    Args:
        files: One file, or several.
        time: The window to read, both ends included, or ``None`` for all.
        bbox: Keep the drifters with a position in this box during ``time``.
            Their tracks are kept whole, also outside the box.
        variables: Variables to keep next to the positions, or ``None`` for
            velocity, temperature and drogue, where present. A drifter whose file
            has not one of them is NaN there.

    Returns:
        A Dataset that follows the schema of :mod:`xrops.lagrangian`, on every
        time at which one of the drifters has a position and NaN where another
        has none. ``particle_id`` is the WMO number, −1 without one. Several
        drifters can have had the same: ``platform_code(particle)`` tells them
        apart. ``platform_name`` and ``institution`` are there as well.

    Raises:
        KeyError: If none of the files has one of ``variables``.
        ValueError: If a file is not one of the in-situ centre, or no drifter is
            left.

    Example:
        ```python
        import copernicusmarine

        got = copernicusmarine.get(
            dataset_id="cmems_obs-ins_glo_phy-cur_my_drifter_PT1H",
            dataset_part="history",
            filter="*GL_TS_DC_41015*.nc",
        )
        drifters = from_cmems_drifter([file.file_path for file in got.files])
        with_drogue = drifters[["lon", "lat"]].where(drifters.DROGUE_TEST == 1)
        ```
    """
    paths = [files] if isinstance(files, str | Path) else list(files)
    tracks = []
    for path in paths:
        with xr.open_dataset(path, decode_timedelta=False) as ds:
            track = _cmems_track(ds, path, time, bbox, variables)
            if track is not None:
                tracks.append(track.load())
    if not tracks:
        raise ValueError(
            f"no drifter with a position in time={time}, bbox={bbox}, "
            f"in {len(paths)} files"
        )
    names = list(dict.fromkeys(name for track in tracks for name in track.data_vars))
    names = [name for name in names if name not in ("LONGITUDE", "LATITUDE")]
    absent = [name for name in variables or () if name not in names]
    if absent:
        raise KeyError(f"no file has the variables {absent}")

    def joined(name: str) -> xr.DataArray:
        parts = [
            track[name]
            if name in track.variables
            else xr.full_like(track["LONGITUDE"], np.nan)
            for track in tracks
        ]
        known = next(track[name] for track in tracks if name in track.variables)
        values = np.concatenate([part.values for part in parts])
        return xr.DataArray(values, dims="TIME", attrs=known.attrs)

    codes = [str(track.attrs.get("wmo_platform_code", "")).strip() for track in tracks]
    out = _on_common_times(
        np.repeat(np.arange(len(tracks)), [track.sizes["TIME"] for track in tracks]),
        joined("TIME").values,
        joined("LONGITUDE").values,
        joined("LATITUDE").values,
        np.array([int(code) if code.isdecimal() else -1 for code in codes]),
        {name: joined(name) for name in names},
    )
    about = {
        name: ("particle", [str(t.attrs.get(name, "")).strip() for t in tracks])
        for name in ("platform_code", "platform_name", "institution")
    }
    return validate_trajectory(out.assign(about))


def _cmems_track(
    ds: xr.Dataset,
    path: Any,
    time: TimeRange | None,
    bbox: BBox | None,
    variables: Sequence[str] | None,
) -> xr.Dataset | None:
    """The good positions of one file and its variables on TIME, or None."""
    missing = [name for name in ("TIME", "LONGITUDE", "LATITUDE") if name not in ds]
    if missing:
        raise ValueError(f"{path} is no Copernicus in-situ file: it has no {missing}")
    good = np.isfinite(ds["LONGITUDE"]) & np.isfinite(ds["LATITUDE"])
    for flag in ("TIME_QC", "POSITION_QC"):
        if flag in ds:
            good &= ~ds[flag].isin(_BAD_FLAGS)
    if time is not None:
        begin, end = _window(time)
        good &= (ds["TIME"] >= begin) & (ds["TIME"] <= end)
    ds = ds.isel(TIME=np.flatnonzero(good.values))
    if bbox is None:
        found = ds.sizes["TIME"] > 0
    else:
        found = _inside(ds["LONGITUDE"].values, ds["LATITUDE"].values, bbox).any()
    if not found:
        return None
    track = {name: ds[name].variable for name in ("LONGITUDE", "LATITUDE")}
    for name in CMEMS_VARIABLES if variables is None else variables:
        if name not in ds:
            continue
        values = ds[name]
        if f"{name}_QC" in ds:
            values = values.where(~ds[f"{name}_QC"].isin(_BAD_FLAGS))
        if "DEPTH" in values.dims:
            first = values.notnull().argmax("DEPTH")
            values = values.isel(DEPTH=first)
        track[name] = values.variable
    return xr.Dataset(track, {"TIME": ds["TIME"].variable}, ds.attrs)


def _open(path: str | Path) -> xr.Dataset:
    """An archive opened lazily, with its durations left in their own units."""
    engine = "zarr" if str(path).rstrip("/").endswith(".zarr") else None
    return xr.open_dataset(path, engine=engine, decode_timedelta=False)


def _present(
    ds: xr.Dataset, asked: Sequence[str] | None, default: Sequence[str]
) -> list[str]:
    """The variables asked for, or those of the default that ``ds`` has.

    Raises:
        KeyError: If ``ds`` has not one that was asked for.
    """
    if asked is None:
        return [name for name in default if name in ds]
    absent = [name for name in asked if name not in ds]
    if absent:
        raise KeyError(f"the archive has no variables {absent}")
    return list(asked)


def _window(time: TimeRange) -> tuple[np.datetime64, np.datetime64]:
    """The ends of the window, in UTC as ``datetime64``."""
    begin, end = (stamp.tz_convert(None) for stamp in (time.start, time.end))
    return begin.to_datetime64(), end.to_datetime64()


def _inside(lon: np.ndarray, lat: np.ndarray, bbox: BBox) -> np.ndarray:
    """Whether each position is in the box, in any convention of longitude."""
    east = (lon - bbox.lon_min) % 360.0
    return (east <= bbox.width) & (lat >= bbox.lat_min) & (lat <= bbox.lat_max)


def _text(values: np.ndarray) -> np.ndarray:
    """Fixed-width bytes as text; anything else as it is."""
    if values.dtype.kind != "S":
        return values
    return np.char.strip(np.char.decode(values, "utf-8", "replace"))


def _on_common_times(
    particle: np.ndarray,
    when: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    particle_id: np.ndarray,
    along: Mapping[str, xr.DataArray],
) -> xr.Dataset:
    """One row per drifter and one column per time, from one row per position.

    Args:
        particle: The row of each position, counted from 0.
        when: Its time.
        lon: Its longitude, in degrees.
        lat: Its latitude, in degrees.
        particle_id: The id of each drifter.
        along: Other values at the positions.
    """
    times, column = np.unique(when, return_inverse=True)

    def spread(values: np.ndarray) -> np.ndarray:
        dtype = values.dtype if values.dtype.kind == "f" else np.float32
        table = np.full((particle_id.size, times.size), np.nan, dtype=dtype)
        table[particle, column] = values
        return table

    out = make_trajectory(spread(lon), spread(lat), time=times, particle_id=particle_id)
    return out.assign(
        {
            name: (("particle", "time"), spread(values.values), values.attrs)
            for name, values in along.items()
        }
    )


__all__ = ["from_cmems_drifter", "from_gdp"]
