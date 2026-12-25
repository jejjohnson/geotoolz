"""Fronts as the long, connected bands of a large horizontal gradient."""

from __future__ import annotations

import numpy as np
import xarray as xr

from xrops.grad import EARTH_RADIUS, gradient
from xrops.phenomena._src.label import label_cells
from xrops.phenomena._src.schema import (
    Cells,
    LonLatGrid,
    build_objects,
    planes,
    renumber,
)
from xrops.phenomena._src.track import follow


def detect_fronts(
    ds: xr.Dataset,
    *,
    variable: str,
    gradient_threshold: float | None = None,
    min_length: float | None = None,
) -> xr.Dataset:
    """Fronts of a scalar such as temperature, salinity or density.

    A cell is in a front where the magnitude of the horizontal gradient on the
    sphere, |∇q| = √((∂q/∂x)² + (∂q/∂y)²), is at or above the threshold; cells that
    touch are one front. From one map to the next, a front is the one it overlaps
    most.

    The gradient is a centred difference, so it is that of about two cells, it is
    missing next to a missing cell, and noise in the field makes fronts: smooth a
    noisy field first.

    Args:
        ds: The field on evenly spaced ``lat`` and ``lon``, and optionally
            ``time``.
        variable: The variable.
        gradient_threshold: The smallest gradient, the unit of the variable per
            metre; the 90th percentile of the whole record if not given. That is
            a different one for each dataset, so give a number to compare two.
        min_length: Leaves out, on each map, fronts shorter than this, m.

    Returns:
        The objects Dataset (see `xrops.phenomena`). The intensity is the magnitude
        of the gradient, named ``<variable>_gradient`` in ``attrs["variable"]``.
        On (event, time) there are also

        - ``length``: the extent along the longest axis, m, which is shorter than
          the front line where it bends;
        - ``orientation``: the direction the front runs in, across the mean
          gradient, degrees anticlockwise from east, 0 to 180.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> lat, lon = np.arange(30.0, 40.0), np.arange(0.0, 20.0)
        >>> sst = 20.0 - 4.0 * np.tanh(lat - 35.0)[:, None] * np.ones(20)
        >>> ds = xr.Dataset(
        ...     {"sst": (("lat", "lon"), sst)}, coords={"lat": lat, "lon": lon}
        ... )
        >>> fronts = detect_fronts(ds, variable="sst", gradient_threshold=2e-5)
        >>> fronts.sizes["event"], float(fronts["orientation"][0])
        (1, 0.0)
    """
    timeless = "time" not in ds[variable].dims
    field = planes(ds[variable].compute()).rename("q")
    grid = LonLatGrid.of(field)
    slope = gradient(
        field,
        dims=("lon", "lat"),
        geometry="spherical",
        periodic="lon" if grid.periodic else None,
    )
    east, north = (
        slope[name].transpose(*field.dims).values for name in ("dq_dx", "dq_dy")
    )
    magnitude = np.hypot(east, north)
    if gradient_threshold is None:
        known = magnitude[np.isfinite(magnitude)]
        gradient_threshold = float(np.quantile(known, 0.9)) if known.size else np.inf
    maps = []
    # where most of the field is flat, the percentile is 0
    for strong in (magnitude >= gradient_threshold) & (magnitude > 0.0):
        objects = label_cells(
            strong[None], through_time=False, connectivity=8, periodic=grid.periodic
        )
        if min_length is not None:
            length = _length(Cells.of(objects, grid), grid)
            objects = renumber(objects, length[:, 0] >= min_length)
        maps.append((objects[0], np.ones(int(objects.max()), dtype=int)))
    labels, _ = follow(maps, grid.area)
    out = build_objects(
        labels,
        field,
        intensity=magnitude,
        timeless=timeless,
        attrs={
            "variable": f"{variable}_gradient",
            "gradient_threshold": gradient_threshold,
        },
    )
    cells = Cells.of(labels, grid)
    # --- the mean direction of ±∇q: its double angle, weighted by |∇q|² ---
    along, across = east[cells.where], north[cells.where]
    twice = np.arctan2(
        cells.sum(cells.area * 2.0 * along * across),
        cells.sum(cells.area * (along**2 - across**2)),
    )
    # the front runs a quarter turn from its gradient
    orientation = (np.rad2deg(0.5 * twice) + 90.0) % 180.0
    dims = ("event",) if timeless else ("event", "time")
    there = cells.sum(cells.area) > 0
    for name, value, attrs in (
        ("length", _length(cells, grid), {"long_name": "extent", "units": "m"}),
        (
            "orientation",
            orientation,
            {"long_name": "direction of the front from east", "units": "degrees"},
        ),
    ):
        value = np.where(there, value, np.nan)
        out[name] = (dims, value[:, 0] if timeless else value, attrs)
    return out


def _unwrapped(lon: np.ndarray, key: np.ndarray, size: int) -> np.ndarray:
    """Longitudes from the east side of the widest gap in those of each key, rad."""
    if not lon.size:
        return lon
    lon = lon % (2.0 * np.pi)
    order = np.lexsort((lon, key))
    ordered, group = lon[order], key[order]
    new = np.r_[True, group[1:] != group[:-1]]
    first = np.flatnonzero(new)
    # the gap to the west of each cell; for the first one, round to the last
    gap = np.diff(ordered, prepend=0.0)
    last = np.r_[first[1:], lon.size] - 1
    gap[first] = ordered[first] + 2.0 * np.pi - ordered[last]
    widest = np.maximum.reduceat(gap, first)
    start = np.zeros(size)
    # of equal gaps the first; written in reverse, it is what stays
    at = np.flatnonzero(gap == np.repeat(widest, last - first + 1))[::-1]
    start[group[at]] = ordered[at]
    return (lon - start[key]) % (2.0 * np.pi)


def _length(cells: Cells, grid: LonLatGrid) -> np.ndarray:
    """The extent of each event at each time along its longest axis, m.

    The axis is the first principal axis of the cells, on the plane that touches
    the sphere at their mean position.
    """
    lat = np.deg2rad(grid.lat)[cells.where[1]]
    lon = np.deg2rad(grid.lon)[cells.where[2]]
    lon = _unwrapped(lon, cells.key, cells.shape[0] * cells.shape[1])
    count = np.maximum(cells.sum(np.ones(cells.key.size)).ravel(), 1.0)

    def centred(values: np.ndarray) -> np.ndarray:
        return values - (cells.sum(values).ravel() / count)[cells.key]

    middle = (cells.sum(lat).ravel() / count)[cells.key]
    x = EARTH_RADIUS * np.cos(middle) * centred(lon)
    y = EARTH_RADIUS * centred(lat)
    # θ = ½ arctan2(2 ∑ x y, ∑ x² − y²)
    angle = 0.5 * np.arctan2(cells.sum(2.0 * x * y), cells.sum(x**2 - y**2))
    angle = angle.ravel()[cells.key]
    position = x * np.cos(angle) + y * np.sin(angle)
    return np.nan_to_num(cells.max(position) + cells.max(-position))
