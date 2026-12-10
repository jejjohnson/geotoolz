"""A synthetic EMIT L1B granule: RAD, LOC and OBS files, 3 bands on a 4 × 5 swath.

The layout follows the EMIT L1B product: ``radiance`` on ``(downtrack,
crosstrack, bands)``, ``sensor_band_parameters/{wavelengths, fwhm}``,
``location/{lat, lon, glt_x, glt_y}``, root ``geotransform`` (GDAL order),
``spatial_ref`` and ``time_coverage_start``; the OBS file holds ``obs`` with
its labels in ``sensor_band_parameters/observation_bands``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest


H, W = 4, 5
WAVELENGTHS = np.array([2050.0, 2200.0, 2400.0])
FWHM = np.array([8.4, 8.5, 8.6])
GEOTRANSFORM = np.array([-104.0, 0.001, 0.0, 32.0, 0.0, -0.001])
START = "2026-10-14T17:15:12+0000"
OBS_BANDS = (
    "Path length (sensor-to-ground in meters)",
    "To-sensor azimuth (0 to 360 degrees CW from N)",
    "To-sensor zenith (0 to 90 degrees from zenith)",
    "To-sun azimuth (0 to 360 degrees CW from N)",
    "To-sun zenith (0 to 90 degrees from zenith)",
)
#: OBS band of each angle in `geoproducts.emit.ANGLES` order
OBS_INDEX = (4, 3, 2, 1)
BAD = ((0, 1), (3, 4))  # swath pixels whose radiance is −9999


@dataclass(frozen=True)
class Granule:
    """Paths and the arrays written into them."""

    rad: Path
    loc: Path
    obs: Path
    radiance: np.ndarray  # (H, W, C) as stored
    lat: np.ndarray  # (H, W) of the LOC file
    lon: np.ndarray
    rad_lat: np.ndarray  # (H, W) of the RAD file's location group
    glt_x: np.ndarray  # (H_g, W_g)
    glt_y: np.ndarray
    angles: np.ndarray  # (H, W, 5) OBS bands


def write_granule(folder: Path) -> Granule:
    """Write the three files with h5netcdf and return what is in them."""
    xr = pytest.importorskip("xarray")
    pytest.importorskip("h5netcdf")
    pytest.importorskip("dask")
    rng = np.random.default_rng(0)
    radiance = rng.uniform(0.0, 10.0, (H, W, WAVELENGTHS.size)).astype(np.float32)
    for r, c in BAD:
        radiance[r, c, :] = -9999.0
    rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    lat = 31.9 - 0.0011 * rows + 0.0002 * cols
    lon = -103.99 + 0.0012 * cols + 0.0001 * rows
    rad_lat = lat + 0.5  # differs, so the test sees which file lat came from
    glt_x = np.array([[1, 2, 3, 0], [2, 3, 4, 5], [0, 4, 5, 5]], dtype=np.int32)
    glt_y = np.array([[1, 1, 2, 0], [2, 2, 3, 3], [0, 4, 4, 3]], dtype=np.int32)
    angles = rng.uniform(0.0, 90.0, (H, W, len(OBS_BANDS))).astype(np.float32)
    attrs = {
        "geotransform": GEOTRANSFORM,
        "spatial_ref": 'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",'
        '6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",'
        '0.0174532925199433],AUTHORITY["EPSG","4326"]]',
        "time_coverage_start": START,
        "time_coverage_end": "2026-10-14T17:15:24+0000",
    }
    swath = ("downtrack", "crosstrack")
    location = xr.Dataset(
        {
            "lat": (swath, rad_lat),
            "lon": (swath, lon),
            "glt_x": (("ortho_y", "ortho_x"), glt_x),
            "glt_y": (("ortho_y", "ortho_x"), glt_y),
        }
    )
    stem = "EMIT_L1B_{}_001_20261014T171512_2428711_004.nc"
    rad = folder / stem.format("RAD")
    root = xr.Dataset({"radiance": ((*swath, "bands"), radiance)}, attrs=attrs)
    root["radiance"].encoding["_FillValue"] = np.float32(-9999.0)
    root["radiance"].attrs["units"] = "uW/cm^2/SR/nm"
    root.to_netcdf(rad, engine="h5netcdf")
    params = xr.Dataset(
        {"wavelengths": ("bands", WAVELENGTHS), "fwhm": ("bands", FWHM)}
    )
    params.to_netcdf(rad, mode="a", group="sensor_band_parameters", engine="h5netcdf")
    location.to_netcdf(rad, mode="a", group="location", engine="h5netcdf")

    loc = folder / stem.format("LOC")
    xr.Dataset({"lat": (swath, lat), "lon": (swath, lon)}, attrs=attrs).to_netcdf(
        loc, engine="h5netcdf"
    )

    obs = folder / stem.format("OBS")
    obs_root = xr.Dataset({"obs": ((*swath, "bands"), angles)}, attrs=attrs)
    obs_root["obs"].encoding["_FillValue"] = np.float32(-9999.0)
    obs_root.to_netcdf(obs, engine="h5netcdf")
    xr.Dataset({"observation_bands": ("bands", list(OBS_BANDS))}).to_netcdf(
        obs, mode="a", group="sensor_band_parameters", engine="h5netcdf"
    )
    return Granule(rad, loc, obs, radiance, lat, lon, rad_lat, glt_x, glt_y, angles)
