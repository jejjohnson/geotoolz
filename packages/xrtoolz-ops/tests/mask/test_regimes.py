"""The regimes of the ocean: distance to a real coast, and variance over time."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from geophysix.earth import great_circle_distance

from xrops.mask import (
    add_land_mask,
    challenge_regimes,
    distance_to_coast,
    ocean_regimes,
)
from xrops.mask.regimes import coastal_regions
from xrops.metrics import scores_by_region


def _sea(lat: np.ndarray, lon: np.ndarray, land) -> xr.DataArray:
    grid = xr.DataArray(
        np.ones((lat.size, lon.size), dtype=bool),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )
    return grid & ~land(grid)


def _of(regimes: xr.DataArray) -> set[str]:
    values = regimes.values.ravel()
    return set(values[~pd.isna(values)])


def test_200_km_from_a_straight_coast_at_40_north() -> None:
    lon = np.arange(290.0, 300.0, 0.25)
    ocean = _sea(np.arange(38.0, 42.1, 0.25), lon, lambda g: g["lon"] <= 292.0)
    distance = distance_to_coast(ocean).sel(lat=40.0)
    assert distance.attrs["units"] == "km"
    line = float(lon[distance.values <= 200.0].max())
    # on the sphere, not 200 / 111 degrees
    expected = lon[great_circle_distance(292.0, 40.0, lon, 40.0) <= 200e3].max()
    assert abs(line - expected) <= 0.25
    assert line > 292.0 + 200.0 / 111.0 + 0.25


def test_a_coast_across_the_seam_of_a_global_grid() -> None:
    lon = np.arange(0.0, 360.0, 1.0)
    ocean = _sea(np.arange(-5.0, 6.0), lon, lambda g: g["lon"] >= 358.0)
    distance = distance_to_coast(ocean).sel(lat=0.0)
    # 0° is two degrees from 358°, and one from 359°
    assert float(distance.sel(lon=0.0)) == pytest.approx(111.195, abs=0.01)
    assert float(distance.sel(lon=180.0)) > 1e4


def test_no_land_is_infinitely_far() -> None:
    axis = np.arange(5.0)
    assert np.isinf(distance_to_coast(_sea(axis, axis, lambda g: g["lon"] < 0))).all()


def test_regimes_of_the_gulf_stream() -> None:
    # wider than the box by the width of the strip
    lat, lon = np.arange(30.0, 47.0, 0.25), np.arange(290.0, 309.0, 0.25)
    land = add_land_mask(xr.Dataset(coords={"lat": lat, "lon": lon}))["land_mask"]
    ocean = land == 0
    # a jet north of 38°N
    variance = xr.where(ocean["lat"] > 38.0, 0.05, 0.001).broadcast_like(ocean)
    regimes = ocean_regimes(ocean, variance)
    box = {"lat": slice(33.0, 43.0), "lon": slice(295.0, 305.0)}
    inside = regimes.sel(box)
    assert _of(inside) == {"coastal", "strong_eddies", "weak_eddies"}
    # each cell of sea has a regime, and land none
    assert (regimes.notnull() == ocean).all()
    assert float((inside == "coastal").mean()) < 0.2
    # the open sea is no land
    assert ocean.sel(box).sel(lat=slice(33.0, 41.0)).all()


def test_the_rules_apply_in_order() -> None:
    lat, lon = np.arange(-20.0, 21.0), np.arange(0.0, 30.0)
    ocean = _sea(lat, lon, lambda g: g["lon"] < 1.0)
    regimes = ocean_regimes(ocean, xr.where(ocean["lon"] > 20.0, 0.02, 0.01) * ocean)
    assert regimes.sel(lat=0.0, lon=1.0) == "coastal"
    assert regimes.sel(lat=10.0, lon=25.0) == "equatorial"
    assert regimes.sel(lat=11.0, lon=25.0) == "strong_eddies"
    assert regimes.sel(lat=11.0, lon=15.0) == "weak_eddies"
    assert pd.isna(regimes.sel(lat=11.0, lon=0.0).item())


def test_regimes_split_by_a_series_and_score_a_track() -> None:
    lat, lon = np.arange(30.0, 41.0), np.arange(300.0, 311.0)
    ocean = _sea(lat, lon, lambda g: g["lon"] < 0)
    swing = xr.where(ocean["lon"] < 305.0, 0.3, 0.05)
    sign = xr.DataArray((-1.0) ** np.arange(400), dims="time")
    # variances of 0.09 and 0.0025 m²
    regimes = ocean_regimes(ocean, (swing * sign * ocean).var("time"))
    assert (regimes.sel(lon=slice(300.0, 304.0)) == "strong_eddies").all()
    assert (regimes.sel(lon=slice(305.0, 310.0)) == "weak_eddies").all()

    track = xr.Dataset(
        {
            "ssh": ("points", np.zeros(4)),
            "ssh_map": ("points", [0.3, -0.3, 0.1, -0.1]),
            "lat": ("points", [32.1, 33.2, 34.3, 35.4]),
            "lon": ("points", [301.2, 302.4, 307.1, 308.3]),
        }
    )
    at_track = regimes.sel(lat=track["lat"], lon=track["lon"], method="nearest")
    out = scores_by_region(
        track, var_ref="ssh", var_pred="ssh_map", regions=at_track, metrics=("rmse",)
    )
    assert float(out["rmse"].sel(region="strong_eddies")) == pytest.approx(0.3)
    assert float(out["rmse"].sel(region="weak_eddies")) == pytest.approx(0.1)


def test_coastal_regions_warns_every_time() -> None:
    for _ in range(2):
        with pytest.warns(DeprecationWarning, match="ocean_regimes"):
            coastal_regions()


def test_a_mask_with_nan_on_land_is_the_same_mask() -> None:
    lat, lon = np.arange(38.0, 42.1, 0.5), np.arange(290.0, 300.0, 0.5)
    ocean = _sea(lat, lon, lambda g: g["lon"] <= 292.0)
    as_numbers = ocean.astype(float).where(ocean)
    variance = xr.ones_like(ocean, dtype=float)
    xr.testing.assert_equal(distance_to_coast(as_numbers), distance_to_coast(ocean))
    xr.testing.assert_equal(
        ocean_regimes(as_numbers, variance), ocean_regimes(ocean, variance)
    )


def test_a_point_at_5_north_near_an_island_is_coastal_and_equatorial() -> None:
    lat, lon = np.arange(-20.0, 21.0), np.arange(0.0, 41.0)
    ocean = _sea(lat, lon, lambda g: (g["lat"] == 5.0) & (g["lon"] == 20.0))
    regimes = challenge_regimes(
        distance_to_coast(ocean), xr.where(ocean["lon"] > 30.0, 0.03, 0.01) * ocean
    )

    def held(lat: float, lon: float) -> list[str]:
        here = regimes.sel(lat=lat, lon=lon)
        return here["regime"].values[here.values].tolist()

    assert held(5.0, 21.0) == ["coastal", "equatorial"]
    assert held(5.0, 35.0) == ["offshore_strong", "equatorial"]
    assert held(-15.0, 5.0) == ["offshore_quiet"]
    # the island itself is in none
    assert held(5.0, 20.0) == []


def test_challenge_regimes_at_their_limits_along_a_track() -> None:
    lat = [0.0, 10.0, 10.1, 70.0, 69.9, -70.0, 30.0, 30.0]
    distance = [200.0, 201.0, 201.0, 500.0, 500.0, 500.0, 0.0, 500.0]
    variance = [0.05, 0.02, 0.019, 0.01, 0.01, 0.01, 0.01, np.nan]
    at = {"lat": ("points", lat)}
    regimes = challenge_regimes(
        xr.DataArray(distance, dims="points", coords=at),
        xr.DataArray(variance, dims="points", coords=at),
    )
    assert regimes.dims == ("regime", "points")
    expected = {
        "coastal": [0],
        "offshore_strong": [1],
        "offshore_quiet": [2, 3, 4, 5],
        "equatorial": [0, 1],
        "arctic": [3],
        "antarctic": [5],
    }
    found = {
        str(name): np.flatnonzero(regimes.sel(regime=name)).tolist()
        for name in regimes["regime"].values
    }
    assert found == expected


def test_challenge_regimes_need_the_same_places_and_their_latitudes() -> None:
    lat, lon = np.arange(3.0), np.arange(4.0)
    here = xr.DataArray(
        np.ones((3, 4)), dims=("lat", "lon"), coords={"lat": lat, "lon": lon}
    )
    with pytest.raises(ValueError):
        challenge_regimes(here, here.isel(lon=slice(2)))
    with pytest.raises(ValueError, match="lat"):
        challenge_regimes(here.drop_vars("lat"), here)
