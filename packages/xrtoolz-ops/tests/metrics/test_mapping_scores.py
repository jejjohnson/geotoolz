"""The scores of sea-level maps: the 2020a row, the 2021a row, currents and energy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from geophysix.earth import SPHERE

from xrops.metrics import (
    along_track_scores,
    current_scores,
    map_score_row,
    map_scores,
    psd_ratio,
)
from xrops.ocn import coriolis_parameter


KM_PER_DEGREE = np.deg2rad(1.0) * float(SPHERE.semi_major) / 1e3


# ---------- on a grid -----------------------------------------------------


def _maps(values: np.ndarray, *, lat0: float = 34.0) -> xr.DataArray:
    n_time, n_lat, n_lon = values.shape
    return xr.DataArray(
        values,
        dims=("time", "lat", "lon"),
        coords={
            "time": pd.date_range("2012-10-22", periods=n_time),
            "lat": lat0 + 0.2 * np.arange(n_lat),
            "lon": 296.0 + 0.1 * np.arange(n_lon),
        },
    )


@pytest.fixture(scope="module")
def truth() -> xr.DataArray:
    return _maps(np.random.default_rng(0).normal(size=(40, 21, 80)))


def _small_and_fast(
    truth: xr.DataArray, wavelength: float, period: float
) -> xr.DataArray:
    """Noise at the scales shorter than either limit, and nothing at the others."""
    noise = np.random.default_rng(1).normal(scale=3.0, size=truth.shape)
    kappa = np.abs(np.fft.fftfreq(truth.sizes["lon"], 0.1))
    omega = np.abs(np.fft.fftfreq(truth.sizes["time"], 1.0))[:, None, None]
    short = (kappa > 1.0 / wavelength) | (omega > 1.0 / period)
    spectrum = np.fft.fft2(noise, axes=(0, 2)) * short
    return truth.copy(data=np.fft.ifft2(spectrum, axes=(0, 2)).real)


def test_map_scores_of_a_perfect_map(truth: xr.DataArray) -> None:
    out = map_scores(truth, truth)
    assert float(out["mu"]) == 1.0
    assert float(out["sigma"]) == 0.0
    assert np.isnan(out["lambda_x"]) and np.isnan(out["lambda_t"])
    # every scale is resolved, which the range tells apart from none
    assert float(out["psd_score_min"]) == 1.0


def test_map_scores_of_a_damped_map(truth: xr.DataArray) -> None:
    out = map_scores(0.9 * truth, truth)
    assert float(out["mu"]) == pytest.approx(0.9)
    assert float(out["sigma"]) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(out["score_t"], 0.9)
    # 1 − 0.1²
    np.testing.assert_allclose(out["psd_score"], 0.99)
    rmse_xy = 0.1 * np.sqrt((truth**2).mean("time"))
    xr.testing.assert_allclose(out["rmse_xy"].drop_attrs(), rmse_xy)


def test_map_scores_finds_the_scales_of_the_error(truth: xr.DataArray) -> None:
    wavelength, period = 1.6, 8.0
    out = map_scores(truth + _small_and_fast(truth, wavelength, period), truth)
    # to within one bin of each frequency
    assert abs(1.0 / float(out["lambda_x"]) - 1.0 / wavelength) < 1.0 / (80 * 0.1)
    assert abs(1.0 / float(out["lambda_t"]) - 1.0 / period) < 1.0 / 40


def test_map_scores_takes_dates_and_days(truth: xr.DataArray) -> None:
    pred = truth + _small_and_fast(truth, 1.6, 8.0)
    days = np.arange(truth.sizes["time"])
    by_date = map_score_row(pred, truth)
    by_day = map_score_row(
        pred.assign_coords(time=days), truth.assign_coords(time=days)
    )
    assert by_date == pytest.approx(by_day, rel=1e-12)


def test_mu_is_one_ratio_over_all_days(truth: xr.DataArray) -> None:
    # days of amplitude 1 and 10, all with an error of 0.5
    size = xr.where(truth["time"].dt.day % 2 == 0, 10.0, 1.0)
    ref = size * truth / np.sqrt((truth**2).mean(("lat", "lon")))
    error = 0.5 * xr.ones_like(ref)
    out = map_scores(ref + error, ref)
    pooled = 1.0 - 0.5 / np.sqrt(float((ref**2).mean()))
    assert float(out["mu"]) == pytest.approx(pooled)
    assert abs(float(out["score_t"].mean()) - pooled) > 0.1


def test_map_scores_refuses_what_it_cannot_score(truth: xr.DataArray) -> None:
    with pytest.raises(ValueError, match="days and grid"):
        map_scores(truth.assign_coords(lon=truth["lon"] + 0.05), truth)
    with pytest.raises(ValueError, match="days and grid"):
        map_scores(truth.isel(time=slice(1, None)), truth)
    with pytest.raises(ValueError, match="dims"):
        map_scores(truth.isel(lat=0), truth)
    with pytest.raises(ValueError, match="missing"):
        map_scores(truth.where(truth["lon"] > 296.5), truth)
    text = truth.assign_coords(time=[f"day {i}" for i in range(40)])
    with pytest.raises(ValueError, match="datetime64"):
        map_scores(text, text)


def test_map_score_row_is_plain_numbers(truth: xr.DataArray) -> None:
    # what pipekit_evaluate.MetricScorer accepts; xrops does not depend on it
    row = map_score_row(0.9 * truth, truth)
    assert list(row) == ["mu", "sigma", "lambda_x", "lambda_t"]
    assert all(type(value) is float for value in row.values())


# ---------- currents and energy -------------------------------------------


def _wave(shift: float = 0.0) -> xr.DataArray:
    """A wave of 2° in longitude and 0.1 m, the same at every latitude."""
    grid = _maps(np.zeros((3, 21, 80)))
    # half a cell off, so no point of the grid is on a crest
    phase = np.pi * (grid["lon"] - 296.0 + 0.05 - shift)
    return (0.1 * np.sin(phase)).broadcast_like(grid).transpose(*grid.dims)


def test_current_scores_of_a_perfect_and_a_halved_map(truth: xr.DataArray) -> None:
    out = current_scores(truth, truth)
    assert float(out["speed_score"]) == float(out["vorticity_score"]) == 1.0
    np.testing.assert_allclose(psd_ratio(truth, truth), 1.0)

    out = current_scores(0.5 * truth, truth)
    assert float(out["speed_score"]) == pytest.approx(0.5)
    assert float(out["vorticity_score"]) == pytest.approx(0.5)
    np.testing.assert_allclose(psd_ratio(0.5 * truth, truth), 0.25)


def test_a_shifted_map_has_the_energy_and_not_the_currents() -> None:
    ref, pred = _wave(), _wave(shift=0.5)
    ratio = psd_ratio(pred, ref, detrend="constant").sel(freq_lon=0.5, method="nearest")
    assert float(ratio) == pytest.approx(1.0, abs=0.01)
    out = current_scores(pred, ref)
    # q̂ − q has √2 times the size of q for a quarter of a wave
    assert float(out["vorticity_score"]) == pytest.approx(1.0 - np.sqrt(2.0), abs=0.05)
    assert float(out["speed_score"]) < 0.3


def test_current_scores_have_the_speed_of_a_wave() -> None:
    # |v| = (g/f) A k |cos kx| against no current at all
    ref = _wave()
    out = current_scores(xr.zeros_like(ref), ref)
    k = np.pi / (1e3 * KM_PER_DEGREE * np.cos(np.deg2rad(ref["lat"])))
    crest = 9.80665 / coriolis_parameter(ref["lat"]) * 0.1 * k
    expected = crest * np.abs(np.cos(np.pi * (ref["lon"] - 296.0 + 0.05)))
    inner = {"lat": slice(1, -1), "lon": slice(1, -1)}
    # a centred difference is short by sin(kΔ)/(kΔ), 1.6 % for 20 cells a wave
    np.testing.assert_allclose(
        out["speed_rmse"].isel(inner), expected.isel(inner), rtol=0.02
    )


def test_current_scores_leave_the_edge_of_the_grid_out(truth: xr.DataArray) -> None:
    out = current_scores(0.5 * truth, truth)
    missing = out["speed_rmse"].isnull()
    assert not missing.isel(lat=slice(1, -1), lon=slice(1, -1)).any()
    assert missing.isel(lat=[0, -1]).all() and missing.isel(lon=[0, -1]).all()


def test_current_scores_leave_the_equator_out() -> None:
    values = np.random.default_rng(2).normal(size=(3, 101, 20))
    ref = _maps(values, lat0=-10.0)
    pred = ref + 0.1 * np.random.default_rng(3).normal(size=values.shape)
    out = current_scores(pred, ref)
    near = np.abs(ref["lat"]) < 5.0 - 1e-9
    other = current_scores(pred.where(~near, 1e3), ref.where(~near, -7.0))
    xr.testing.assert_identical(out, other)
    assert out.attrs["min_abs_lat"] == 5.0


def test_psd_ratio_leaves_a_broken_line_out_of_both(truth: xr.DataArray) -> None:
    # a line missing in the map alone must not leave the truth's loud one in
    ref = xr.where(truth["lat"] == truth["lat"][0], 100.0 * truth, truth)
    ref = ref.transpose(*truth.dims)
    pred = ref.where(ref["lat"] != ref["lat"][0])
    np.testing.assert_allclose(psd_ratio(pred, ref), 1.0)


# ---------- along a track -------------------------------------------------


def _track(values: np.ndarray, *, seconds: np.ndarray | None = None) -> xr.DataArray:
    """Sea level every 7 km and 1 s along a meridian."""
    n = values.size
    if seconds is None:
        seconds = np.arange(n)
    lat = -60.0 + (7.0 / KM_PER_DEGREE) * np.arange(n)
    start = np.datetime64("2017-01-01", "ns")
    return xr.DataArray(
        values,
        dims="points",
        coords={
            "time": ("points", start + seconds.astype("timedelta64[s]")),
            "lon": ("points", np.full(n, 300.0)),
            "lat": ("points", lat),
        },
    )


def test_along_track_scores_of_a_perfect_map() -> None:
    ref = _track(np.random.default_rng(4).normal(size=1500))
    out = along_track_scores(ref, ref)
    assert float(out["mu"]) == 1.0
    assert float(out["sigma"]) == 0.0
    assert np.isnan(out["lambda_x"])
    np.testing.assert_allclose(out["psd_score"], 1.0)


def test_mu_is_the_mean_of_days_with_enough_points() -> None:
    # 10, 9 and 20 points on three days, with errors of 0.1, 0.9 and 0.5 of y
    day = np.repeat([0, 1, 2], [10, 9, 20])
    seconds = 86_400 * day + np.arange(day.size)
    size = np.array([1.0, 1.0, 50.0])[day]
    ref = _track(size * (-1.0) ** np.arange(day.size), seconds=seconds)
    pred = ref * (1.0 - np.array([0.1, 0.9, 0.5])[day])
    out = along_track_scores(pred, ref)
    np.testing.assert_allclose(out["score_t"], [0.9, np.nan, 0.5])
    assert out["n_points"].values.tolist() == [10, 9, 20]
    # pooled over the points it would be 0.5
    assert float(out["mu"]) == pytest.approx(0.7)
    assert float(out["sigma"]) == pytest.approx(0.2)
    # and no stretch is as long as a segment
    assert out.attrs["n_segments"] == 0
    assert np.isnan(out["lambda_x"])


def test_along_track_scores_find_the_wavelength_of_the_error() -> None:
    rng = np.random.default_rng(5)
    n = 20_000
    kappa = np.fft.rfftfreq(n, 7.0)
    # as strong as the signal from 150 km down: S falls from 1 to 0 there
    spectrum = np.fft.rfft(rng.normal(size=n)) * (kappa > 1.0 / 150.0)
    ref = _track(rng.normal(size=n)).assign_coords(lat=("points", np.zeros(n)))
    error = np.fft.irfft(spectrum, n)
    out = along_track_scores(ref + error, ref, spacing_km=7.0)
    bin_width = float(out["wavenumber"][0])
    found = 1.0 / float(out["lambda_x"])
    assert abs(found - 1.0 / 150.0) < 0.02 / 150.0 + bin_width


def test_segments_overlap_by_three_quarters_and_stop_at_a_gap() -> None:
    values = np.random.default_rng(6).normal(size=568)
    npt = 142  # the integer part of 1000 km / 7 km
    ref = _track(values)
    # windows start a quarter of their length apart
    step = npt // 4
    expected = (values.size - npt) // step + 1
    assert along_track_scores(ref, ref).attrs["n_segments"] == expected

    # 5 s in the middle: only windows inside each half are left
    seconds = np.arange(values.size) + 4 * (np.arange(values.size) >= 284)
    cut = _track(values, seconds=seconds)
    in_half = (284 - npt) // step + 1
    assert along_track_scores(cut, cut).attrs["n_segments"] == 2 * in_half
    # and a step of 4 s is no gap
    seconds = np.arange(values.size) + 3 * (np.arange(values.size) >= 284)
    whole = _track(values, seconds=seconds)
    assert along_track_scores(whole, whole).attrs["n_segments"] == expected


def test_along_track_scores_leave_out_points_off_the_map() -> None:
    ref = _track(np.random.default_rng(7).normal(size=600))
    pred = 0.9 * ref
    pred[:300] = np.nan
    out = along_track_scores(pred, ref)
    assert float(out["mu"]) == pytest.approx(0.9)
    assert out["n_points"].values.tolist() == [300]
    with pytest.raises(ValueError, match="in common"):
        along_track_scores(xr.full_like(ref, np.nan), ref)


def test_along_track_scores_do_not_depend_on_the_order_of_the_points() -> None:
    rng = np.random.default_rng(8)
    ref = _track(rng.normal(size=600))
    pred = ref + _track(rng.normal(size=600))
    order = rng.permutation(600)
    xr.testing.assert_allclose(
        along_track_scores(pred[order], ref[order]), along_track_scores(pred, ref)
    )


def test_along_track_scores_name_what_is_missing() -> None:
    ref = _track(np.ones(20))
    with pytest.raises(ValueError, match="'lat'"):
        along_track_scores(ref.drop_vars("lat"), ref.drop_vars("lat"))
    with pytest.raises(ValueError, match="numbers of points"):
        along_track_scores(ref[1:], ref)
    with pytest.raises(ValueError, match="datetime64"):
        along_track_scores(ref, ref.assign_coords(time=("points", np.arange(20))))


def test_two_series_at_other_times_are_not_one_track() -> None:
    ref = _track(np.ones(600))
    later = ref.assign_coords(time=ref["time"] + np.timedelta64(9, "D"))
    with pytest.raises(ValueError, match="not the same points"):
        along_track_scores(later, ref)
