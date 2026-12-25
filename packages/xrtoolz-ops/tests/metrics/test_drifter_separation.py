"""Particles in the currents of a map against made-up buoys (geotoolz #992)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from geophysix.earth import SPHERE

from xrops.lagrangian import make_trajectory
from xrops.metrics import drifter_separation
from xrops.ocn import geostrophic_velocities


pytest.importorskip("tracerax")

START = np.datetime64("2017-01-01", "ns")
DAY = pd.Timedelta("1D")
#: Metres per degree along a meridian.
DEGREE = np.deg2rad(1.0) * float(SPHERE.semi_major)
LAT, LON = np.arange(30.0, 45.1, 0.5), np.arange(290.0, 310.1, 0.5)


def _ssh(slope: float = 1e-6, days: int = 13) -> xr.DataArray:
    """Sea level that falls to the north, so the current is to the east."""
    level = -slope * DEGREE * (LAT[:, None] - 37.0) * np.ones(LON.size)
    return xr.DataArray(
        np.broadcast_to(level, (days, *level.shape)),
        dims=("time", "lat", "lon"),
        coords={"time": START + np.arange(days) * DAY, "lat": LAT, "lon": LON},
    )


def _wind(ssh: xr.DataArray, u: float = 0.0, v: float = 0.0) -> xr.Dataset:
    return xr.Dataset({"u": xr.full_like(ssh, u), "v": xr.full_like(ssh, v)})


def _buoys(
    ssh: xr.DataArray, *, u: float = 0.0, lon=(295.0, 297.0), lat=(35.0, 39.0)
) -> xr.Dataset:
    """Daily positions of buoys that move with the map's current, and ``u`` more.

    Both are to the east, so a buoy goes round its circle of latitude.
    """
    lat = np.asarray(lat)
    current = geostrophic_velocities(ssh.to_dataset(name="ssh"))["u"]
    speed = u + current.isel(time=0, lon=0).interp(lat=lat).values
    seconds = 86_400.0 * np.arange(ssh.sizes["time"])
    moved = np.outer(speed / (DEGREE * np.cos(np.deg2rad(lat))), seconds)
    return make_trajectory(
        np.asarray(lon)[:, None] + moved,
        np.repeat(lat[:, None], seconds.size, axis=1),
        time=ssh["time"].values,
    )


def _days(*days: int) -> list[pd.Timedelta]:
    return [day * DAY for day in days]


def test_a_current_wrong_by_10_cm_per_second() -> None:
    # against buoys at rest, in still water plus 0.1 m/s to the north
    still = _ssh(slope=0.0)
    buoys = _buoys(still)
    out = drifter_separation(
        still, buoys, leads=_days(1, 10), extra_current=_wind(still, v=0.1)
    )
    np.testing.assert_allclose(out["separation_rmse"], [8.64, 86.4], rtol=1e-6)
    np.testing.assert_allclose(out["baseline_rmse"], 0.0, atol=1e-9)
    assert out["separation_rmse"].attrs["units"] == "km"


def test_buoys_that_move_with_the_map_are_not_left() -> None:
    ssh = _ssh(days=5)
    out = drifter_separation(ssh, _buoys(ssh), leads=_days(1, 2))
    np.testing.assert_allclose(out["separation_rmse"], 0.0, atol=1e-3)
    # two releases of each buoy, on days 0 and 2
    assert out["n_pairs"].values.tolist() == [4, 4]
    assert int(out["n_releases"].sum()) == 4
    assert int(out["n_particle_left"].sum()) == int(out["n_buoy_stopped"].sum()) == 0
    # and the baseline is how far the buoys went
    assert (out["baseline_rmse"] > 9.0).all()


def test_overlapping_releases_up_to_the_last_day(monkeypatch) -> None:
    # days 0 to 3 last two days, in two batches, and day 4 lasts one
    monkeypatch.setattr("xrops.metrics._src.lagrangian._AT_ONCE", 3)
    ssh = _ssh(days=6)
    out = drifter_separation(ssh, _buoys(ssh), leads=_days(1, 2), release_every=DAY)
    np.testing.assert_allclose(out["separation_rmse"], 0.0, atol=1e-3)
    assert out["n_pairs"].values.tolist() == [10, 8]
    assert int(out["n_releases"].sum()) == 10


def test_the_wind_driven_current_has_to_be_given() -> None:
    ssh = _ssh(days=3)
    buoys = _buoys(ssh, u=0.07)
    without = drifter_separation(ssh, buoys, leads=_days(2))
    given = drifter_separation(
        ssh, buoys, leads=_days(2), extra_current=_wind(ssh, u=0.07)
    )
    # 0.07 m/s for two days
    assert float(without["separation_rmse"][0]) == pytest.approx(12.096, rel=1e-3)
    np.testing.assert_allclose(given["separation_rmse"], 0.0, atol=1e-3)


def test_a_buoy_that_stops_ends_its_pair() -> None:
    ssh = _ssh()
    buoys = _buoys(ssh).copy(deep=True)
    # one reports on days 0 to 3 and again on day 5
    buoys["lon"][0, [4, *range(6, 13)]] = np.nan
    out = drifter_separation(
        ssh, buoys, leads=_days(*range(1, 7)), release_every=pd.Timedelta("20D")
    )
    assert out["n_pairs"].values.tolist() == [2, 2, 2, 1, 1, 1]
    assert out["n_buoy_stopped"].values.tolist() == [0, 0, 0, 1, 1, 1]


def test_the_baseline_is_the_displacement_of_the_buoy() -> None:
    ssh = _ssh()
    lat = np.array([[36.0, 36.5, 37.0, 37.5]])
    buoys = make_trajectory(
        np.full((1, 4), 300.0), lat, time=START + np.arange(4) * DAY
    )
    out = drifter_separation(ssh, buoys, leads=_days(1, 2, 3))
    np.testing.assert_allclose(
        out["baseline_rmse"], np.array([0.5, 1.0, 1.5]) * DEGREE / 1e3
    )


def test_the_map_is_by_the_box_of_the_release() -> None:
    still = _ssh(slope=0.0, days=5)
    # two buoys in one box and one in another, in the longitudes of −180 to 180
    buoys = _buoys(still, lon=[295.2, 295.7, 300.5], lat=[35.2, 35.7, 40.5])
    buoys["lon"] = buoys["lon"].copy(data=buoys["lon"].values - 360.0)
    out = drifter_separation(
        still, buoys, leads=_days(1, 2), extra_current=_wind(still, v=0.1)
    )
    two = out.sel(lat_bin=35.5, lon_bin=295.5)
    # releases on days 0 and 2, for two days each
    assert (int(two["n_drifters"]), int(two["n_releases"])) == (2, 4)
    one = out.sel(lat_bin=40.5, lon_bin=300.5)
    assert (int(one["n_drifters"]), int(one["n_releases"])) == (1, 2)
    np.testing.assert_allclose(two["separation_map"], [8.64, 17.28], rtol=1e-6)
    assert int(out["separation_map"].isel(lead=0).notnull().sum()) == 2


def test_a_particle_that_leaves_the_map_ends_its_pair() -> None:
    still = _ssh(slope=0.0, days=3)
    # 1 m/s to the north from 0.5° below the edge, 55 km, for one day
    buoys = _buoys(still, lon=[300.0, 300.0], lat=[44.5, 40.0])
    out = drifter_separation(
        still, buoys, leads=_days(1), extra_current=_wind(still, v=1.0)
    )
    # two releases on each buoy, and the northern one is always lost
    assert int(out["n_pairs"][0]) == int(out["n_particle_left"][0]) == 2
    np.testing.assert_allclose(out["baseline_rmse"], 0.0, atol=1e-9)


def test_buoys_near_the_equator_are_not_released() -> None:
    level = xr.DataArray(
        np.zeros((3, 21, 11)),
        dims=("time", "lat", "lon"),
        coords={
            "time": START + np.arange(3) * DAY,
            "lat": np.arange(-10.0, 11.0),
            "lon": np.arange(11.0),
        },
    )
    time = START + np.arange(3) * DAY
    buoys = make_trajectory(
        np.full((2, 3), 5.0), np.c_[[2.0, 8.0]] * np.ones(3), time=time
    )
    out = drifter_separation(level, buoys, leads=_days(1))
    assert int(out["n_releases"].sum()) == 2
    with pytest.raises(ValueError, match="no buoy can be released"):
        drifter_separation(level, buoys.isel(particle=[0]), leads=_days(1))


def test_bad_arguments() -> None:
    ssh = _ssh()
    buoys = _buoys(ssh)
    with pytest.raises(ValueError, match="a lead must be a whole number"):
        drifter_separation(ssh, buoys, leads=[pd.Timedelta("36h")])
    with pytest.raises(ValueError, match="release_every"):
        drifter_separation(ssh, buoys, leads=_days(1), release_every=pd.Timedelta("1h"))
    with pytest.raises(ValueError, match="empty"):
        drifter_separation(ssh, buoys, leads=[])
    with pytest.raises(ValueError, match="evenly spaced"):
        drifter_separation(ssh, buoys.isel(time=[0, 1, 3]), leads=_days(1))
    with pytest.raises(ValueError, match="extra_current"):
        drifter_separation(
            ssh, buoys, leads=_days(1), extra_current=_wind(ssh.isel(lat=slice(5)))
        )


def test_a_buoy_at_the_seam_of_a_global_map_is_in_one_box() -> None:
    lat, lon = np.arange(30.0, 41.0), np.arange(0.5, 360.0)
    ssh = xr.DataArray(
        np.zeros((3, lat.size, lon.size)),
        dims=("time", "lat", "lon"),
        coords={"time": START + np.arange(3) * DAY, "lat": lat, "lon": lon},
    )
    # still water, and buoys on either side of 0 degrees
    buoys = make_trajectory(
        np.repeat([[359.75], [0.25], [358.6]], 3, axis=1),
        np.full((3, 3), 35.4),
        time=ssh["time"].values,
    )
    out = drifter_separation(ssh, buoys, leads=_days(1))
    assert out.sizes["lon_bin"] == 360
    for name, each in (("n_drifters", 1), ("n_releases", 2)):
        assert int(out[name].sum()) == 3 * each
        found = out[name].sel(lat_bin=35.5, lon_bin=[0.5, 358.5, 359.5])
        np.testing.assert_array_equal(found, each)
