"""Tests for thin composite metric helpers."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from diagnostix import skill


try:  # resolved-scale contours require scikit-image (the [image] extra)
    import skimage  # noqa: F401

    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False

from xrops.metrics import (
    PSDScore,
    nrmse,
    psd_score,
    psd_score_spacetime,
    resolved_scale_2d,
    rmse_skill_scores,
)


def test_nrmse_and_rmse_skill_scores_match_manual_formula() -> None:
    ref = xr.Dataset(
        {
            "ssh": (
                ("time", "lat", "lon"),
                np.array(
                    [
                        [[1.0, 2.0], [3.0, 4.0]],
                        [[2.0, 3.0], [4.0, 5.0]],
                    ]
                ),
            )
        }
    )
    pred = xr.Dataset(
        {
            "ssh": (
                ("time", "lat", "lon"),
                np.array(
                    [
                        [[2.0, 3.0], [4.0, 5.0]],
                        [[2.0, 3.0], [4.0, 7.0]],
                    ]
                ),
            )
        }
    )

    expected_rmse_t = np.array(
        [
            1.0
            - np.sqrt(np.mean(np.ones((2, 2)) ** 2))
            / np.sqrt(np.mean(ref["ssh"][0].values ** 2)),
            1.0
            - np.sqrt(np.mean(np.array([[0.0, 0.0], [0.0, 2.0]]) ** 2))
            / np.sqrt(np.mean(ref["ssh"][1].values ** 2)),
        ]
    )
    expected_rmse_xy = np.sqrt(
        np.mean(
            np.array(
                [
                    [[1.0, 1.0], [1.0, 1.0]],
                    [[0.0, 0.0], [0.0, 2.0]],
                ]
            )
            ** 2,
            axis=0,
        )
    )
    expected_leaderboard = 1.0 - 1.0 / np.sqrt(np.mean(ref["ssh"].values ** 2))

    np.testing.assert_allclose(
        nrmse(pred["ssh"], ref["ssh"], dim=("lat", "lon")).values,
        expected_rmse_t,
    )

    scores = rmse_skill_scores(pred["ssh"], ref["ssh"])
    np.testing.assert_allclose(scores["rmse_t"].values, expected_rmse_t)
    np.testing.assert_allclose(scores["rmse_xy"].values, expected_rmse_xy)
    assert float(scores["leaderboard_rmse"]) == pytest.approx(expected_leaderboard)
    assert float(scores["error_stability"]) == pytest.approx(
        np.std(expected_rmse_t, ddof=0)
    )


def test_rmse_skill_scores_identical_fields_have_perfect_skill() -> None:
    ref = xr.Dataset(
        {"ssh": (("time", "lat", "lon"), np.arange(12.0).reshape(3, 2, 2))}
    )
    scores = rmse_skill_scores(ref["ssh"], ref["ssh"])

    np.testing.assert_allclose(scores["rmse_t"].values, np.ones(3))
    np.testing.assert_allclose(scores["rmse_xy"].values, np.zeros((2, 2)))
    assert float(scores["leaderboard_rmse"]) == pytest.approx(1.0)
    assert float(scores["error_stability"]) == pytest.approx(0.0)


@pytest.mark.skipif(
    not _HAS_SKIMAGE, reason="requires scikit-image (the [image] extra)"
)
def test_resolved_scale_2d_returns_expected_wavelength_bounds() -> None:
    score = xr.DataArray(
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        ),
        dims=("freq_time", "freq_lon"),
        coords={
            "freq_time": [10.0, 20.0, 40.0, 80.0],
            "freq_lon": [1.0, 2.0, 4.0, 8.0],
        },
    )

    summary = resolved_scale_2d(score, level=0.5)

    assert summary == pytest.approx(
        {
            "lambda_space_min": 1.0 / 6.0,
            "lambda_time_min": 1.0 / 60.0,
            "lambda_space_max": 1.0 / 1.5,
            "lambda_time_max": 1.0 / 15.0,
        }
    )


@pytest.mark.skipif(
    not _HAS_SKIMAGE, reason="requires scikit-image (the [image] extra)"
)
def test_resolved_scale_2d_leaves_out_islands_and_handles_no_contour() -> None:
    disconnected = xr.DataArray(
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
        dims=("freq_time", "freq_lon"),
        coords={
            "freq_time": [10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0],
            "freq_lon": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
        },
    )

    summary = resolved_scale_2d(disconnected, level=0.5)
    assert summary["lambda_space_max"] == pytest.approx(1.0 / 1.5)
    # the island at 16 to 32 cycles is not joined to the largest scales
    assert summary["lambda_space_min"] == pytest.approx(1.0 / 6.0)
    assert summary["lambda_time_max"] == pytest.approx(1.0 / 15.0)
    assert summary["lambda_time_min"] == pytest.approx(1.0 / 60.0)

    no_contour = resolved_scale_2d(
        xr.DataArray(
            np.ones((3, 3)),
            dims=("freq_time", "freq_lon"),
            coords={"freq_time": [1.0, 2.0, 3.0], "freq_lon": [1.0, 2.0, 3.0]},
        ),
        level=0.5,
    )
    assert all(np.isnan(value) for value in no_contour.values())


@pytest.mark.skipif(
    not _HAS_SKIMAGE, reason="requires scikit-image (the [image] extra)"
)
def test_psd_score_spacetime_returns_positive_frequency_score_and_summary() -> None:
    rng = np.random.default_rng(0)
    time = np.arange(64, dtype=float)
    lat = np.array([-1.0, 0.0, 1.0])
    lon = np.arange(48, dtype=float)
    ref_field = rng.standard_normal((time.size, lat.size, lon.size))
    smoothed = (
        ref_field
        + np.roll(ref_field, 1, axis=0)
        + np.roll(ref_field, -1, axis=0)
        + np.roll(ref_field, 1, axis=2)
        + np.roll(ref_field, -1, axis=2)
    ) / 5.0
    pred_field = 0.5 * ref_field + 0.5 * smoothed

    ref = xr.Dataset(
        {"ssh": (("time", "lat", "lon"), ref_field)},
        coords={"time": time, "lat": lat, "lon": lon},
    )
    pred = xr.Dataset(
        {"ssh": (("time", "lat", "lon"), pred_field)},
        coords={"time": time, "lat": lat, "lon": lon},
    )

    score, summary = psd_score_spacetime(pred["ssh"], ref["ssh"])

    assert score["score"].dims == ("freq_lon", "freq_time")
    assert np.all(score["freq_lon"].values > 0.0)
    assert np.all(score["freq_time"].values > 0.0)
    assert 0.0 < float(score["score"].min()) < 1.0
    assert 0.0 < float(score["score"].max()) < 1.0
    assert set(summary) == {
        "lambda_space_min",
        "lambda_time_min",
        "lambda_space_max",
        "lambda_time_max",
    }
    assert all(np.isfinite(value) for value in summary.values())


def test_rmse_skill_scores_rejects_time_dim_in_space_dims() -> None:
    ds = xr.Dataset(
        {"ssh": (("time", "lat", "lon"), np.ones((2, 2, 2)))},
        coords={"time": [0, 1], "lat": [0, 1], "lon": [0, 1]},
    )
    with pytest.raises(ValueError, match="time_dim"):
        rmse_skill_scores(ds["ssh"], ds["ssh"], space_dims=("time", "lat"))


def test_psd_score_spacetime_rejects_isotropic_kwarg() -> None:
    rng = np.random.default_rng(0)
    ds = xr.Dataset(
        {"ssh": (("time", "lon"), rng.standard_normal((16, 16)))},
        coords={"time": np.arange(16.0), "lon": np.arange(16.0)},
    )
    with pytest.raises(ValueError, match="isotropic"):
        psd_score_spacetime(ds["ssh"], ds["ssh"], isotropic=True)


DAY = 86_400.0  # s: the periods of a time of dates are in seconds


def _eddies_and_waves() -> tuple[xr.DataArray, xr.DataArray]:
    """An eddy of 80 km and 10 days, and the truth with a wave the map misses."""
    days = np.datetime64("2020-01-01", "ns") + np.arange(20) * np.timedelta64(1, "D")
    # 10 km and a day apart; both waves run whole numbers of cycles
    t, y, x = np.meshgrid(
        np.arange(20.0), 10.0 * np.arange(24), 10.0 * np.arange(24), indexing="ij"
    )
    coords = {"time": days, "y": y[0, :, 0], "x": x[0, 0]}
    # northward, which a section in (time, x) would not see
    eddy = np.cos(2.0 * np.pi * (y / 80.0 - t / 10.0))
    wave = np.cos(2.0 * np.pi * (x / 30.0 - t / 4.0))
    maps = xr.DataArray(eddy, dims=("time", "y", "x"), coords=coords)
    return maps, maps + wave


def test_isotropic_psd_score_of_maps_through_time() -> None:
    maps, truth = _eddies_and_waves()
    dims = ("time", "y", "x")
    options = {"window": None, "detrend": None}
    score = psd_score(maps, truth, psd_dims=dims, isotropic=True, **options)["score"]
    assert score.dims == ("freq_time", "freq_r")
    resolved = score.sel(freq_time=1 / (10 * DAY), freq_r=1 / 80, method="nearest")
    missed = score.sel(freq_time=1 / (4 * DAY), freq_r=1 / 30, method="nearest")
    np.testing.assert_allclose([resolved, missed], [1.0, 0.0], atol=1e-12)


def _random_maps() -> xr.DataArray:
    rng = np.random.default_rng(0)
    return xr.DataArray(
        rng.standard_normal((3, 12, 16, 16)),
        dims=("region", "time", "y", "x"),
        coords={"time": np.arange(12.0), "y": np.arange(16.0), "x": np.arange(16.0)},
    )


def test_isotropic_psd_score_of_maps_averages_before_the_ratio() -> None:
    truth = _random_maps()
    maps = truth.isel(region=slice(None, None, -1)) * 0.5
    options = {"psd_dims": ("time", "y", "x"), "isotropic": True}
    want = skill.wavenumber_frequency_psd_score(
        maps.values, truth.values, 1.0, average=0
    )
    score = psd_score(maps, truth, avg_dims=["region"], **options)["score"]
    np.testing.assert_allclose(score, want.score[1:, 1:], rtol=1e-12)
    np.testing.assert_allclose(score["freq_time"], want.frequency[1:])
    np.testing.assert_allclose(score["freq_r"], want.wavenumber[1:])
    # by region, whatever the order of the dims, and lazily
    each = psd_score(maps, truth, **options)["score"]
    turned = psd_score(
        maps.transpose("x", "region", "time", "y").chunk({"region": 1}),
        truth.transpose("x", "region", "time", "y"),
        **options,
    )["score"]
    assert each.dims == ("region", "freq_time", "freq_r")
    assert turned.chunks is not None
    np.testing.assert_allclose(turned.transpose(*each.dims), each, rtol=1e-9)


@pytest.mark.skipif(
    not _HAS_SKIMAGE, reason="requires scikit-image (the [image] extra)"
)
def test_resolved_scales_of_maps_that_miss_the_short_and_the_fast() -> None:
    truth = _random_maps().isel(region=0, drop=True)
    f = np.abs(np.fft.fftfreq(12))[:, None, None]
    k = np.hypot(np.fft.fftfreq(16)[:, None], np.fft.fftfreq(16))
    # the map keeps the first 4 rings of k (steps of 1/16) and of ω (of 1/12)
    kept = (k < 4.5 / 16) & (f < 4.5 / 12)
    maps = truth.copy(data=np.fft.ifftn(np.fft.fftn(truth.values) * kept).real)
    operator = PSDScore(
        "ssh", ("time", "y", "x"), isotropic=True, window=None, detrend=None
    )
    score = operator(maps.to_dataset(name="ssh"), truth.to_dataset(name="ssh"))
    scales = resolved_scale_2d(score, space_dim="freq_r")
    # the score falls from 1 to 0 between the 4th and the 5th ring of each
    np.testing.assert_allclose(scales["lambda_space_min"], 16 / 4.5, rtol=1e-9)
    np.testing.assert_allclose(scales["lambda_time_min"], 12 / 4.5, rtol=1e-9)


def test_psd_score_refuses_the_dims_it_has_no_spectrum_for() -> None:
    maps = _random_maps()
    with pytest.raises(ValueError, match="one dim or two"):
        psd_score(maps, maps, psd_dims=("time", "y", "x"))
    for dims in (("x",), ("region", "time", "y", "x")):
        with pytest.raises(ValueError, match="exactly 2 spatial dims"):
            psd_score(maps, maps, psd_dims=dims, isotropic=True)
