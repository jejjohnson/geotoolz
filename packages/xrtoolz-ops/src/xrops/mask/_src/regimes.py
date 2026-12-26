"""Canonical geographic and data-driven regime masks."""

from __future__ import annotations

import warnings
from functools import lru_cache

import gridax
import numpy as np
import pandas as pd
import regionmask
import xarray as xr
from geophysix.earth import SPHERE, meridian_degree_length
from shapely.geometry import MultiPolygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from xrops._src.collocated import Grid, on_grid


#: One degree on the IUGG mean sphere, km (111.195).
KM_PER_DEGREE_AT_EQUATOR = float(meridian_degree_length(0.0, earth=SPHERE)) / 1e3


def distance_to_coast(ocean: xr.DataArray) -> xr.DataArray:
    """The great-circle distance from each sea cell to the nearest land cell.

    Only land inside the grid is seen, so give a domain that is wider than the box
    you score by the distance you care about, and select the box afterwards.

    Args:
        ocean: True (or 1) over the sea, and False, 0 or NaN on land, on evenly
            spaced ``(lat, lon)`` in degrees.
            Longitudes that go round the Earth wrap.

    Returns:
        The distance between cell centres [km], 0 on land, and infinity where
        the grid has no land.

    Raises:
        ValueError: If ``lat`` or ``lon`` is missing or not evenly spaced.
    """

    def kernel(wet: np.ndarray, grid: Grid) -> np.ndarray:
        return gridax.distance_to_coast(wet, grid) / 1e3

    # in memory: the nearest land can be in any chunk
    distance = on_grid(
        kernel,
        (ocean > 0).compute(),
        dims=("lon", "lat"),
        geometry="spherical",
        wrap=True,
    )
    distance.attrs = {"long_name": "distance to the coast", "units": "km"}
    return distance.rename("distance_to_coast")


def ocean_regimes(
    ocean: xr.DataArray,
    ssh_variance: xr.DataArray,
    *,
    coast_km: float = 200.0,
    equator_deg: float = 10.0,
    variance_threshold: float = 0.02,
) -> xr.DataArray:
    """The regime of each sea cell, as in the 2024 SWOT mapping challenge.

    The first rule that holds names the cell, with d the distance to the coast and
    v the variance of the sea-level anomaly over time:

    - ``"coastal"``: d ≤ ``coast_km``.
    - ``"equatorial"``: |latitude| ≤ ``equator_deg``.
    - ``"strong_eddies"``: v ≥ ``variance_threshold``.
    - ``"weak_eddies"``: v < ``variance_threshold``.

    So each cell has one regime, while those of the challenge may overlap.

    Args:
        ocean: True over the sea, on ``(lat, lon)``. Its domain must reach
            ``coast_km`` beyond the box you score: land outside it is not seen, and
            its coastal strip is lost.
        ssh_variance: v on the same grid [m²], over a year or more. Take it from a
            reference product and never from the maps being scored, or each
            method gets regimes of its own.
        coast_km: Width of the coastal strip [km].
        equator_deg: Half-width of the equatorial band [degrees].
        variance_threshold: The variance that separates strong from weak eddies
            [m²].

    Returns:
        The names, NaN on land, and on open sea whose variance is missing.

    Raises:
        ValueError: If the two are not on the same evenly spaced grid.

    Examples:
        Scores of a map along a track, by regime. The labels are on the grid, so
        each point takes that of its nearest cell first:

        ```pycon
        >>> regimes = ocean_regimes(ocean, sla.var("time"))
        >>> at_track = regimes.sel(
        ...     lat=track["lat"], lon=track["lon"], method="nearest"
        ... )
        >>> scores_by_region(
        ...     track, var_ref="ssh", var_pred="ssh_map", regions=at_track
        ... )
        ```
    """
    ocean, variance = xr.align(ocean > 0, ssh_variance, join="exact")
    rules = {
        "coastal": distance_to_coast(ocean) <= coast_km,
        "equatorial": np.abs(ocean["lat"]) <= equator_deg,
        "strong_eddies": variance >= variance_threshold,
        "weak_eddies": variance < variance_threshold,
    }
    regimes = xr.full_like(ocean, np.nan, dtype=object)
    # the last first, so that the first rule that holds is the one that stays
    for name, holds in reversed(rules.items()):
        regimes = xr.where(ocean & holds, name, regimes)
    regimes = regimes.transpose(*ocean.dims)
    regimes.attrs = {
        "long_name": "ocean regime",
        "coast_km": coast_km,
        "equator_deg": equator_deg,
        "variance_threshold": variance_threshold,
    }
    return regimes.rename("regime")


def challenge_regimes(
    distance_km: xr.DataArray,
    variance: xr.DataArray,
    *,
    ocean: xr.DataArray | None = None,
    coast_km: float = 200.0,
    variance_threshold: float = 0.02,
    equator_deg: float = 10.0,
    polar_deg: float = 70.0,
) -> xr.DataArray:
    """The six regimes of the 2023a global mapping challenge, which may overlap.

    With d the distance to the coast, v the variance of the sea-level anomaly over
    time and φ the latitude, a place at sea is:

    - ``"coastal"``: d ≤ ``coast_km``.
    - ``"offshore_strong"``: d > ``coast_km`` and v ≥ ``variance_threshold``.
    - ``"offshore_quiet"``: d > ``coast_km`` and v < ``variance_threshold``.
    - ``"equatorial"``: |φ| ≤ ``equator_deg``.
    - ``"arctic"``: φ ≥ ``polar_deg``.
    - ``"antarctic"``: φ ≤ −``polar_deg``.

    The last three go by latitude alone, so a point at 5° N near an island is both
    coastal and equatorial, and the six counts do not add up to the global one.
    :func:`ocean_regimes` gives one label to each cell instead.

    The regimes are only those of the challenge with its own two fields
    (``distance_to_nearest_coastline_60.nc`` and ``variance_cmems_dt_allsat.nc``).
    A distance or a variance of your own moves the borders, and the scores with
    them. Those two are on other grids, and the challenge interpolates each to the
    points of the track: do that first, and give both here on the points.

    Args:
        distance_km: d [km], on ``(lat, lon)`` or on the points of a track, with
            the coordinate ``lat``. See :func:`distance_to_coast`.
        variance: v [m²] at the same places.
        ocean: True over the sea, at the same places. By default the sea is where
            d is above 0.
        coast_km: Width of the coastal strip [km].
        variance_threshold: The variance that separates strong from quiet [m²].
        equator_deg: Half-width of the equatorial band [degrees].
        polar_deg: Latitude at which the polar regimes start [degrees].

    Returns:
        True inside, over ``regime`` and the dims of ``distance_km``. Open sea whose
        variance is missing is in neither offshore regime.

    Raises:
        ValueError: If the fields are not at the same places, or have no ``lat``.

    Examples:
        ```pycon
        >>> regimes = challenge_regimes(distance_to_coast(ocean), sla.var("time"))
        >>> regime_scores(sampled, track["ssh"], regimes)["mu"]
        ```
    """
    if "lat" not in distance_km.coords:
        raise ValueError("distance_km has no coordinate 'lat'.")
    sea = distance_km > 0 if ocean is None else ocean > 0
    distance, variance, sea = xr.align(distance_km, variance, sea, join="exact")
    lat = distance["lat"]
    offshore = distance > coast_km
    rules = {
        "coastal": distance <= coast_km,
        "offshore_strong": offshore & (variance >= variance_threshold),
        "offshore_quiet": offshore & (variance < variance_threshold),
        "equatorial": np.abs(lat) <= equator_deg,
        "arctic": lat >= polar_deg,
        "antarctic": lat <= -polar_deg,
    }
    inside = [(sea & holds).transpose(*distance.dims) for holds in rules.values()]
    regimes = xr.concat(
        inside, dim=pd.Index(list(rules), name="regime"), coords="minimal"
    )
    regimes.attrs = {
        "long_name": "inside the regime",
        "coast_km": coast_km,
        "variance_threshold": variance_threshold,
        "equator_deg": equator_deg,
        "polar_deg": polar_deg,
    }
    return regimes.rename("regimes")


def coastal_regions(*, distance_km: float = 200.0) -> regionmask.Regions:
    """Return a coarse two-region coastal/open-ocean partition.

    Deprecated: the continents are rectangles, which makes the whole Gulf Stream
    land. Use :func:`ocean_regimes`, or :func:`distance_to_coast` of a real land
    mask.

    Built from a hand-rolled bounding-box approximation of the major
    land masses (see :func:`_coarse_land_polygons`). The geometry is
    fixed; ``distance_km`` controls the buffer width applied to the
    landmasses to delimit the coastal band.
    """
    warnings.warn(
        "coastal_regions draws the continents as rectangles and will be removed in "
        "the next release: use xrops.mask.ocean_regimes, or "
        "xrops.mask.distance_to_coast of a land mask.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _coastal_regions(distance_km)


@lru_cache
def _coastal_regions(distance_km: float) -> regionmask.Regions:
    if distance_km < 0:
        raise ValueError("distance_km must be non-negative.")

    distance_deg = distance_km / KM_PER_DEGREE_AT_EQUATOR
    world = box(-180.0, -90.0, 180.0, 90.0)
    coastal = (
        unary_union(_coarse_land_polygons()).buffer(distance_deg).intersection(world)
    )
    open_ocean = world.difference(coastal)
    return regionmask.Regions(
        [coastal, open_ocean],
        names=["coastal", "open_ocean"],
        abbrevs=["coast", "open"],
        name=f"coastal_{distance_km:g}km",
    )


def equatorial_regions(*, lat_threshold: float = 5.0) -> regionmask.Regions:
    """Return equatorial and extra-tropical latitude bands."""
    if not 0.0 < lat_threshold < 90.0:
        raise ValueError("lat_threshold must be between 0 and 90 degrees.")

    equatorial = box(-180.0, -lat_threshold, 180.0, lat_threshold)
    extratropical = MultiPolygon(
        [
            box(-180.0, -90.0, 180.0, -lat_threshold),
            box(-180.0, lat_threshold, 180.0, 90.0),
        ]
    )
    return regionmask.Regions(
        [equatorial, extratropical],
        names=["equatorial", "extratropical"],
        abbrevs=["eq", "extra"],
        name=f"equatorial_{lat_threshold:g}deg",
    )


def eddy_regions(
    ds: xr.Dataset,
    *,
    variable: str,
    threshold: float | None = None,
    window: tuple[int, int] = (5, 5),
    lon: str = "lon",
    lat: str = "lat",
) -> xr.DataArray:
    """Return a two-class mask from local rolling variance of ``variable``.

    The variance is between neighbouring cells at one time, not of a cell over time:
    for the regimes of strong and weak eddies, use :func:`ocean_regimes`.
    """
    da = ds[variable]
    dims = (lat, lon)
    missing = [dim for dim in dims if dim not in da.dims]
    if missing:
        raise ValueError(
            f"eddy_regions variable {variable!r} is missing dims {missing}."
        )
    local_var = da.rolling({lat: window[0], lon: window[1]}, center=True).var()
    cutoff = float(local_var.median(skipna=True)) if threshold is None else threshold
    mask = xr.where(local_var >= cutoff, np.int64(1), np.int64(0))
    mask = mask.where(local_var.notnull())
    mask.name = "eddy_region"
    mask.attrs.update(
        long_name="Eddy variance regime",
        threshold=cutoff,
        high_variance_label=1,
        low_variance_label=0,
    )
    return mask


def _coarse_land_polygons() -> list[BaseGeometry]:
    """Approximate major land masses for offline coastal masks."""
    return [
        # North America
        box(-168.0, 7.0, -52.0, 72.0),
        # South America
        box(-82.0, -56.0, -34.0, 13.0),
        # Africa
        box(-18.0, -35.0, 52.0, 38.0),
        # Europe and Asia
        box(-11.0, 35.0, 180.0, 72.0),
        # Southeast Asia and Indonesia
        box(95.0, -11.0, 154.0, 8.0),
        # Australia
        box(112.0, -45.0, 154.0, -10.0),
        # New Zealand
        box(166.0, -48.0, 179.0, -34.0),
        # Arctic high-latitude land/ice
        box(-180.0, 60.0, 180.0, 83.0),
        # Antarctica
        box(-180.0, -90.0, 180.0, -60.0),
    ]


__all__ = [
    "challenge_regimes",
    "coastal_regions",
    "distance_to_coast",
    "eddy_regions",
    "equatorial_regions",
    "ocean_regimes",
]
