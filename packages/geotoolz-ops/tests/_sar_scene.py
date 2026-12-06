"""A synthetic Sentinel-1-like GRD scene and DEM for `TerrainCorrect` tests.

A sensor flies a straight line in ECEF along +z, 700 km out from the
equator and 600 km west of longitude 0, looking right (east) at a DEM near
(0°, 0°). The ellipsoid incidence there is about 40°. Ground range is the
arc length on the equator's circle, fitted as a quintic in slant range;
lines are 30 m apart along track and columns 30 m in ground range, and the
DEM is a 0.0001° grid (about 11 m). The swath's lat and lon are the exact
ellipsoid footprints of its pixels, and β⁰ is the same everywhere.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
from geoarray import GeoArray, GeoSwath
from geoarray.coords import Vertical
from geophysix.earth import WGS84, ecef_to_geodetic, geodetic_to_ecef
from radiomax.sar import radar_coordinates


SPEED = 7000.0
#: The sensor's (x, y) in the plane of each line.
SENSOR_XY = (WGS84.semi_major + 700e3, -600e3)
SPACING = 30.0
BETA0 = 0.1
BETA_TABLE = 500.0
SIGMA_TABLE = 400.0
DEM_STEP = 1e-4
_MARGIN = 6


def _orbit() -> SimpleNamespace:
    times = np.arange(-8, 9) * 10.0
    position = np.stack(
        [
            np.full_like(times, SENSOR_XY[0]),
            np.full_like(times, SENSOR_XY[1]),
            SPEED * times,
        ],
        axis=-1,
    )
    velocity = np.tile([0.0, 0.0, SPEED], (times.size, 1))
    return SimpleNamespace(
        orbit_time=times, orbit_position=position, orbit_velocity=velocity
    )


def _slant_of_angle(angle: np.ndarray) -> np.ndarray:
    """r of the equator point at longitude ``angle`` (radians), in its plane."""
    a = WGS84.semi_major
    x, y = SENSOR_XY
    return np.hypot(x - a * np.cos(angle), y - a * np.sin(angle))


def _srgr() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """g(r): arc length on the equator from a near edge, as a quintic in r - r₀."""
    angle = np.deg2rad(np.linspace(-0.2, 0.2, 401))
    slant = _slant_of_angle(angle)
    origin = float(slant[0])
    arc = WGS84.semi_major * (angle - angle[0])
    coefficients = np.polyfit(slant - origin, arc, 5)[::-1]
    return np.array([0.0]), np.array([origin]), coefficients[None, :], origin


def _footprint(line_time: np.ndarray, ground: np.ndarray) -> tuple[Any, Any]:
    """Lat and lon of the ellipsoid points at azimuth times and ground ranges."""
    _, srgr_origin, coefficients, _ = _srgr()
    # invert g(r) on a fine table of r
    table = np.linspace(srgr_origin[0] - 2e3, srgr_origin[0] + 6e4, 200_001)
    g_table = np.polynomial.polynomial.polyval(table - srgr_origin[0], coefficients[0])
    slant = np.interp(ground, g_table, table)
    z = SPEED * line_time
    a, b = WGS84.semi_major, WGS84.semi_minor
    rho = a * np.sqrt(1.0 - (z / b) ** 2)
    # in the line's plane: |Q - P| = r with |P| = rho; the solution east of Q
    qx, qy = SENSOR_XY
    d = np.hypot(qx, qy)
    along = (d**2 + rho**2 - slant**2) / (2.0 * d)
    across = np.sqrt(np.maximum(rho**2 - along**2, 0.0))
    ux, uy = qx / d, qy / d
    x = along * ux - across * uy
    y = along * uy + across * ux
    if np.any(y < qy):  # the other root
        x = along * ux + across * uy
        y = along * uy - across * ux
    lon, lat, _ = ecef_to_geodetic(x, y, np.broadcast_to(z, x.shape))
    return lat, lon


def dem_heights(size: int, hill: tuple[float, float] | None = None) -> np.ndarray:
    """A ``(size, size)`` DEM: flat, or a Gaussian hill (height, sigma; m) centred."""
    if hill is None:
        return np.zeros((size, size))
    height, sigma = hill
    metres = DEM_STEP * np.pi / 180.0 * WGS84.semi_major
    offset = (np.arange(size) - (size - 1) / 2.0) * metres
    y, x = np.meshgrid(offset, offset, indexing="ij")
    return height * np.exp(-(x**2 + y**2) / (2.0 * sigma**2))


def scene(
    heights: np.ndarray,
) -> tuple[GeoArray, SimpleNamespace, SimpleNamespace, GeoSwath]:
    """The DEM, annotation, calibration and DN swath around ``heights``."""
    size = heights.shape[0]
    half = size * DEM_STEP / 2.0
    dem = GeoArray(
        heights,
        transform=(DEM_STEP, 0.0, -half, 0.0, -DEM_STEP, half),
        crs="EPSG:4326",
        dims="y x",
        fill_value=np.nan,
        attrs={
            "vertical": Vertical(kind="height", units="m", positive="up", datum="WGS84")
        },
    )
    srgr_time, srgr_origin, coefficients, _ = _srgr()
    annotation = SimpleNamespace(
        **vars(_orbit()),
        first_line_time=0.0,
        azimuth_interval=SPACING / SPEED,
        ground_spacing=SPACING,
        srgr_time=srgr_time,
        srgr_origin=srgr_origin,
        srgr_coefficients=coefficients,
    )
    # size the image to the DEM's footprint, then move its first line and column
    corners = np.array(
        [[lon, lat] for lon in (-half, half) for lat in (-half, half)], dtype=float
    )
    target = np.stack(geodetic_to_ecef(corners[:, 0], corners[:, 1], 0.0), axis=-1)
    line, column = radar_coordinates(target, annotation)
    first_line = np.floor(line.min()) - _MARGIN
    first_column = np.floor(column.min()) - _MARGIN
    lines = int(np.ceil(line.max() - first_line)) + _MARGIN
    columns = int(np.ceil(column.max() - first_column)) + _MARGIN
    annotation.first_line_time = first_line * annotation.azimuth_interval
    annotation.srgr_coefficients = coefficients.copy()
    annotation.srgr_coefficients[0, 0] -= first_column * SPACING
    annotation.shape = (lines, columns)
    line_time = (
        annotation.first_line_time + np.arange(lines) * annotation.azimuth_interval
    )
    ground = (first_column + np.arange(columns)) * SPACING
    lat, lon = _footprint(line_time[:, None], ground[None, :])
    calibration = SimpleNamespace(
        beta0=np.full((lines, columns), BETA_TABLE, np.float32),
        sigma0=np.full((lines, columns), SIGMA_TABLE, np.float32),
    )
    dn = np.full((lines, columns), np.sqrt(BETA0) * BETA_TABLE)
    swath = GeoSwath(dn, lat, lon, dims="row col", fill_value=0)
    return dem, annotation, calibration, swath
