"""The scores of the 2023a global challenge: by regime, by box, and at drifters."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xrops.metrics import (
    drifter_current_scores,
    effective_resolution,
    regime_scores,
    seam_scores,
)
from xrops.ocn import geostrophic_velocities


# ±1 in turn: mean 0 and variance 1 over any even run
SIGNS = np.tile([1.0, -1.0], 50)


def _points(values: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> xr.DataArray:
    coords = {"lat": ("points", lat), "lon": ("points", lon)}
    return xr.DataArray(values, dims="points", coords=coords, attrs={"units": "m"})


def _along_points(**inside: np.ndarray) -> xr.DataArray:
    names = pd.Index(list(inside), name="regime")
    return xr.DataArray(
        np.stack(list(inside.values())),
        dims=("regime", "points"),
        coords={"regime": names},
    )


@pytest.mark.parametrize("offset", [0.0, 0.3])
def test_known_variances_give_the_known_scores_whatever_the_offset(offset):
    """var(y) = 0.04; an error of 0.01 in the north and 0.0036 in the south."""
    north = np.arange(200) < 100
    truth = 0.2 * np.tile(SIGNS, 2)
    # the error is on another beat than the signal, so the two do not correlate
    beat = np.repeat([1.0, -1.0, -1.0, 1.0], 50)
    error = np.where(north, 0.1, 0.06) * beat
    lat = np.where(north, 40.0, -40.0)
    ref = _points(truth, lat, np.zeros(200))
    scores = regime_scores(
        _points(truth + error + offset, lat, np.zeros(200)),
        ref,
        _along_points(north=north, south=~north, none=np.zeros(200, bool)),
    )
    np.testing.assert_allclose(
        scores["mu"], [1 - 0.01 / 0.04, 1 - 0.0036 / 0.04, np.nan, 1 - 0.0068 / 0.04]
    )
    # the mean square does see the offset: RMS² = var + offset²
    np.testing.assert_allclose(
        scores["rmse"].sel(regime=["north", "south", "all"]),
        np.sqrt(np.array([0.01, 0.0036, 0.0068]) + offset**2),
    )
    np.testing.assert_allclose(
        scores["mu_rms"].sel(regime="all"), 1 - np.sqrt(0.0068 + offset**2) / 0.2
    )
    np.testing.assert_allclose(scores["bias"].sel(regime="north"), offset, atol=1e-12)
    assert scores["count"].values.tolist() == [100, 100, 0, 200]


def test_the_variance_of_the_challenge_is_of_the_signal_with_the_long_wave_error():
    """y = sla − lwe with var 0.04; sla itself has 0.04 + 0.05."""
    beat = np.repeat([1.0, -1.0], 50)
    sla = 0.2 * SIGNS + np.sqrt(0.05) * beat
    lat = np.zeros(100)
    ref = _points(0.2 * SIGNS, lat, lat)
    scores = regime_scores(
        _points(0.3 * SIGNS, lat, lat),
        ref,
        _along_points(sea=np.ones(100, bool)),
        ref_variance=_points(sla, lat, lat),
    ).sel(regime="sea")
    np.testing.assert_allclose(scores["mu"], 1 - 0.01 / 0.04)
    np.testing.assert_allclose(scores["mu_challenge"], 1 - 0.01 / 0.09)


def test_a_map_worse_than_zero_scores_below_zero():
    lat = np.zeros(100)
    ref = _points(0.1 * SIGNS, lat, lat)
    everywhere = _along_points(sea=np.ones(100, bool))
    flat = regime_scores(0.0 * ref, ref, everywhere).sel(regime="sea")
    np.testing.assert_allclose([flat["mu"], flat["mu_rms"]], 0.0, atol=1e-12)
    opposite = regime_scores(-ref, ref, everywhere).sel(regime="sea")
    np.testing.assert_allclose([opposite["mu"], opposite["mu_rms"]], [-3.0, -1.0])


def test_a_point_that_one_field_lacks_is_left_out():
    lat = np.zeros(100)
    ref = _points(0.1 * SIGNS, lat, lat)
    pred = ref.where(np.arange(100) >= 10, 1e3).where(np.arange(100) >= 10)
    scores = regime_scores(pred, ref, _along_points(sea=np.ones(100, bool)))
    np.testing.assert_allclose(scores["mu"], 1.0)
    assert scores["count"].values.tolist() == [90, 90]


@pytest.mark.parametrize("west", [-180.0, 0.0])
def test_regimes_on_a_grid_take_the_nearest_cell_around_the_earth(west):
    """The cell at 180° holds 175.1° to 184.9°, in either convention."""
    lon = west + np.arange(0.0, 360.0, 10.0)
    lat = np.arange(-60.0, 61.0, 10.0)
    inside = np.zeros((1, lat.size, lon.size), bool)
    inside[0, 6, np.flatnonzero(np.isclose(lon % 360.0, 180.0))] = True
    grid = xr.DataArray(
        inside,
        dims=("regime", "lat", "lon"),
        coords={"regime": ["date_line"], "lat": lat, "lon": lon},
    )
    lons = np.array([175.1, -179.9, 184.9, 174.9, 185.1, 180.0, 180.0])
    lats = np.array([0.0, 4.9, -4.9, 0.0, 0.0, 5.1, 80.0])
    ref = _points(np.arange(7.0), lats, lons)
    scores = regime_scores(ref, ref, grid)
    # the last point is off the grid: in no regime, but in the total
    assert scores["count"].values.tolist() == [3, 7]


def test_a_regional_grid_holds_nothing_outside_it():
    grid = xr.DataArray(
        np.ones((1, 3, 3), bool),
        dims=("regime", "lat", "lon"),
        coords={"regime": ["box"], "lat": [0.0, 1.0, 2.0], "lon": [10.0, 11.0, 12.0]},
    )
    lons = np.array([9.9, 10.1, 371.0, 11.9, 12.1, -170.0])
    ref = _points(np.arange(6.0), np.ones(6), lons)
    assert regime_scores(ref, ref, grid)["count"].values.tolist() == [3, 6]
    with pytest.raises(ValueError, match="no field has the coordinate"):
        regime_scores(ref.drop_vars("lon"), ref.drop_vars("lon"), grid)


def test_regime_scores_reject_what_they_cannot_match():
    lat = np.zeros(100)
    ref = _points(SIGNS, lat, lat)
    sea = _along_points(sea=np.ones(100, bool))
    with pytest.raises(ValueError, match="other numbers of points"):
        regime_scores(ref[:50], ref, sea)
    with pytest.raises(ValueError, match="another number of points"):
        regime_scores(ref[:50], ref[:50], sea)
    with pytest.raises(ValueError, match="regimes must be on"):
        regime_scores(ref, ref, sea.rename(points="cell"))
    with pytest.raises(ValueError, match="expected fields on"):
        regime_scores(ref.expand_dims("time"), ref, sea)


# --- the resolution ---


def _pass(
    wavelength_km: float, points: int = 2000
) -> tuple[xr.DataArray, xr.DataArray]:
    """White noise at the equator, and a map that has only what is longer."""
    spacing = 7.0
    white = np.random.default_rng(0).standard_normal(points)
    spectrum = np.fft.rfft(white)
    spectrum[np.fft.rfftfreq(points, spacing) > 1.0 / wavelength_km] = 0.0
    coords = {
        "time": (
            "points",
            pd.date_range("2019-01-01", periods=points, freq="1s").values,
        ),
        "lat": ("points", np.zeros(points)),
        "lon": ("points", 100.0 + spacing * np.arange(points) / 111.19),
    }
    ref = xr.DataArray(white, dims="points", coords=coords)
    return ref.copy(data=np.fft.irfft(spectrum, points)), ref


def test_the_resolution_is_the_wavelength_that_the_map_stops_at():
    pred, ref = _pass(200.0)
    where = {"lat_centers": [0.0, 40.0], "lon_centers": [130.0, 135.0]}
    out = effective_resolution(pred, ref, **where)
    # one step of wavenumber is 1/1000 km, so 1/200 is found to within one
    found = 1.0 / out["lambda_x"].sel(lat=0.0)
    np.testing.assert_allclose(found, 1 / 200.0, atol=1 / 1000.0)
    # no track at 40°
    assert out["lambda_x"].sel(lat=40.0).isnull().all()
    assert (out["n_segments"].sel(lat=40.0) == 0).all()
    np.testing.assert_allclose(
        out["lambda_x_mean"], out["lambda_x"].sel(lat=0.0).mean()
    )


def test_the_last_crossing_counts():
    """An error at 333 km too, so the ratio crosses three times."""
    pred, ref = _pass(100.0)
    bump = 3.0 * np.sin(2 * np.pi * 7.0 * np.arange(ref.size) * 3 / 1000.0)
    out = effective_resolution(pred + bump, ref, lat_centers=[0.0], lon_centers=[130.0])
    np.testing.assert_allclose(1.0 / out["lambda_x"], 1 / 100.0, atol=1 / 1000.0)


def test_a_gap_in_the_map_does_not_join_the_pass_across_it():
    pred, ref = _pass(200.0)
    n = np.arange(ref.size)
    out = effective_resolution(
        pred.where((n < 900) | (n > 1100)), ref, lat_centers=[0.0], lon_centers=[156.7]
    )
    # box 151.7° to 161.7°: samples 821 to 980, of which no segment is whole
    assert out["n_segments"].item() < 3
    assert np.isnan(out["lambda_x"].item())


def test_the_resolution_needs_a_point_in_common():
    pred, ref = _pass(200.0, points=300)
    with pytest.raises(ValueError, match="no point in common"):
        effective_resolution(pred * np.nan, ref)


# --- the seams ---


def test_the_variance_gives_the_rms_of_the_differences_of_neighbours():
    """Two patches 2 cm apart at 0°, three at 60° 0, 1 and 3 cm apart."""
    maps = np.array(
        [[[0.00, 0.00]], [[0.02, 0.01]], [[np.nan, 0.03]]]
    )  # (patch, lon, lat)
    patches = xr.DataArray(
        maps, dims=("patch", "lon", "lat"), coords={"lat": [0.0, 60.0], "lon": [5.0]}
    )
    s2 = patches.var("patch", ddof=1)
    # mean square of the pairs: 4 cm², and (1 + 9 + 4)/3 cm²; cos φ is 1 and 1/2
    expected = 1e-2 * np.sqrt((4.0 + 0.5 * 14.0 / 3.0) / 1.5)
    np.testing.assert_allclose(seam_scores(s2)["neighbour_rms"], expected)


def test_seam_scores_need_both_fields():
    s2 = xr.DataArray(np.ones((1, 2)), dims=("lon", "lat"), coords={"lat": [0, 1]})
    with pytest.raises(ValueError, match="go together"):
        seam_scores(s2, pred=_points(SIGNS, SIGNS, SIGNS))


# --- the currents ---


def _sea_level() -> xr.DataArray:
    lat, lon = np.arange(-30.0, 30.1, 0.5), np.arange(0.0, 360.0, 0.5)
    phi, lam = np.deg2rad(lat)[:, None], np.deg2rad(lon)[None]
    field = 0.3 * np.sin(6 * lam) * np.cos(8 * phi) + 0.1 * np.cos(9 * phi)
    days = pd.date_range("2019-01-01", periods=2, freq="1D")
    return xr.DataArray(
        np.stack([field, 1.5 * field]),
        dims=("time", "lat", "lon"),
        coords={
            "time": days,
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
        attrs={"units": "m"},
    )


def _bands() -> xr.DataArray:
    lat, lon = np.arange(-89.5, 90.0), np.arange(0.5, 360.0)
    band = np.abs(lat)[:, None] * np.ones(lon.size)
    return xr.DataArray(
        np.stack([band <= 10.0, band > 10.0]),
        dims=("regime", "lat", "lon"),
        coords={"regime": ["equatorial", "rest"], "lat": lat, "lon": lon},
    )


def _drifters(ssh: xr.DataArray, seed: int = 1) -> xr.Dataset:
    """Four drifters with ten reports, that move with the current of the map."""
    rng = np.random.default_rng(seed)
    shape = (4, 10)
    row = rng.integers(2, ssh.sizes["lat"] - 2, shape)
    row[0, :3] = np.flatnonzero(np.isclose(ssh["lat"], [2.0]))[0]
    column = rng.integers(0, ssh.sizes["lon"], shape)
    day = rng.integers(0, 2, shape)
    dims = ("particle", "time_step")
    at = {
        "time": xr.DataArray(day, dims=dims),
        "lat": xr.DataArray(row, dims=dims),
        "lon": xr.DataArray(column, dims=dims),
    }
    # on nodes, so nothing is lost between them
    current = geostrophic_velocities(ssh.to_dataset(name="ssh"))[["u", "v"]].isel(at)
    # and in the other convention of longitudes
    lon = (current["lon"] + 180.0) % 360.0 - 180.0
    return current.assign_coords(lon=lon).reset_coords()


def test_a_drifter_that_moves_with_the_map_scores_one():
    ssh = _sea_level()
    drifters = _drifters(ssh)
    out = drifter_current_scores(ssh, drifters, _bands())
    np.testing.assert_allclose(out["mu"].sel(regime=["rest", "all"]), 1.0, atol=1e-9)
    np.testing.assert_allclose(out["rmse"].sel(regime="all"), 0.0, atol=1e-6)
    assert out["mu"].dims == ("component", "regime")
    # the reports within 5° of the equator have no current
    assert out["scored"].dims == drifters["lat"].dims
    away = np.abs(drifters["lat"]) >= out.attrs["min_abs_lat"]
    assert not out["scored"][0, :3].any()
    assert out["scored"].where(np.abs(drifters["lat"]) > 5.5).fillna(1).all()
    assert not out["scored"].where(~away).fillna(0).any()


def test_a_still_map_scores_zero_and_one_the_other_way_scores_below():
    ssh = _sea_level()
    drifters = _drifters(ssh)
    np.testing.assert_allclose(
        drifter_current_scores(0.0 * ssh, drifters, _bands())["mu"].sel(regime="all"),
        0.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        drifter_current_scores(-ssh, drifters, _bands())["mu"].sel(regime="all"),
        -3.0,
        atol=1e-9,
    )


def test_two_maps_are_scored_on_the_reports_both_have():
    ssh = _sea_level()
    drifters = _drifters(ssh)
    gappy = ssh.where((ssh["lon"] > 90.0) & (ssh["lon"] < 270.0))
    first, second = (
        drifter_current_scores(ssh_map, drifters, _bands())["scored"]
        for ssh_map in (ssh, gappy)
    )
    both = first & second
    assert 0 < int(both.sum()) < int(first.sum())
    counts = [
        drifter_current_scores(ssh_map, drifters, _bands(), valid=both)["count"]
        for ssh_map in (ssh, gappy)
    ]
    xr.testing.assert_identical(*counts)
    assert (counts[0].sel(regime="all") == int(both.sum())).all()


def test_valid_must_be_boolean_and_of_the_same_reports():
    ssh = _sea_level()
    flat = _drifters(ssh).stack(report=("particle", "time_step")).reset_index("report")
    flat = flat.assign_coords(report=np.arange(flat.sizes["report"]))
    some = xr.DataArray(
        np.arange(flat.sizes["report"]) < 5,
        dims="report",
        coords={"report": flat["report"]},
    )
    out = drifter_current_scores(ssh, flat, _bands(), valid=some)
    assert int(out["scored"].sum()) <= 5
    with pytest.raises(ValueError):
        drifter_current_scores(ssh, flat, _bands(), valid=some[:5])
    with pytest.raises(ValueError, match="boolean"):
        drifter_current_scores(ssh, flat, _bands(), valid=some.astype(float))


def test_a_regime_unknown_at_a_point_does_not_hold_it():
    lat = np.zeros(4)
    ref = _points(np.array([1.0, -1.0, 2.0, 5.0]), lat, lat)
    inside = _along_points(some=np.array([1.0, 1.0, 1.0, np.nan]))
    out = regime_scores(0.5 * ref, ref, inside)
    assert out["count"].sel(regime="some") == 3


def test_reports_can_be_flat_and_have_other_names():
    ssh = _sea_level()
    drifters = _drifters(ssh)
    flat = drifters.stack(report=("particle", "time_step")).reset_index("report")
    flat = flat.rename(u="EWCT", v="NSCT")
    out = drifter_current_scores(ssh, flat, _bands(), u="EWCT", v="NSCT")
    same = drifter_current_scores(ssh, drifters, _bands())
    xr.testing.assert_allclose(out["mu"], same["mu"])
    assert out["scored"].dims == ("report",)
    with pytest.raises(ValueError, match="missing"):
        drifter_current_scores(ssh, flat, _bands())


def test_the_extra_current_is_added():
    ssh = _sea_level()
    drifters = _drifters(ssh)
    wind = geostrophic_velocities(ssh.to_dataset(name="ssh"))[["u", "v"]] * 0.0 + 0.1
    drifting = drifters.assign(u=drifters["u"] + 0.1, v=drifters["v"] + 0.1)
    without = drifter_current_scores(ssh, drifting, _bands()).sel(regime="all")
    np.testing.assert_allclose(without["bias"], -0.1, atol=1e-9)
    with_wind = drifter_current_scores(ssh, drifting, _bands(), extra_current=wind)
    np.testing.assert_allclose(with_wind["bias"].sel(regime="all"), 0.0, atol=1e-9)
