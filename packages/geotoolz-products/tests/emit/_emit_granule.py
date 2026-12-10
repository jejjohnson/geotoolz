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


def _write(path: Path, variables: dict[str, np.ndarray], attrs: dict) -> None:
    """An HDF5 (NetCDF-4) file of ``variables`` by path, with root ``attrs``."""
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as f:
        for key, value in attrs.items():
            f.attrs[key] = value
        for name, values in variables.items():
            if values.dtype.kind == "U":
                f.create_dataset(name, data=values.astype(h5py.string_dtype()))
                continue
            var = f.create_dataset(name, data=values)
            if name in ("radiance", "obs"):
                var.attrs["_FillValue"] = np.array([-9999.0], dtype=np.float32)
            if name == "radiance":
                var.attrs["units"] = "uW/cm^2/SR/nm"


def write_granule(folder: Path) -> Granule:
    """Write the three files with h5py and return what is in them."""
    for module in ("h5py", "xarray", "dask", "geocloud"):
        pytest.importorskip(module)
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
    stem = "EMIT_L1B_{}_001_20261014T171512_2428711_004.nc"
    rad = folder / stem.format("RAD")
    _write(
        rad,
        {
            "radiance": radiance,
            "sensor_band_parameters/wavelengths": WAVELENGTHS,
            "sensor_band_parameters/fwhm": FWHM,
            "location/lat": rad_lat,
            "location/lon": lon,
            "location/glt_x": glt_x,
            "location/glt_y": glt_y,
        },
        attrs,
    )
    loc = folder / stem.format("LOC")
    _write(loc, {"lat": lat, "lon": lon}, attrs)
    obs = folder / stem.format("OBS")
    _write(
        obs,
        {
            "obs": angles,
            "sensor_band_parameters/observation_bands": np.array(OBS_BANDS),
        },
        attrs,
    )
    return Granule(rad, loc, obs, radiance, lat, lon, rad_lat, glt_x, glt_y, angles)
