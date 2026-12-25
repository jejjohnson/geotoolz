"""The test of two maps per box, one number per satellite pass."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from xrops.metrics import compare_methods_by_box, dm_test


N_PASSES, N_POINTS, SPACING_KM = 24, 16, 7.0


def _errors(
    rng: np.random.Generator, n_boxes: int, *, alike_km: float = 50.0
) -> xr.DataArray:
    """Errors of 24 passes of 16 points through boxes side by side in longitude."""
    away = SPACING_KM * np.abs(np.subtract.outer(np.arange(N_POINTS), np.arange(16)))
    factor = np.linalg.cholesky(np.exp(-away / alike_km))
    values = rng.normal(size=(n_boxes, N_PASSES, N_POINTS)) @ factor.T
    box, one, point = np.indices(values.shape)
    # an hour between passes, a second between points
    seconds = (3600 * (one * n_boxes + box) + point).ravel()
    start = np.datetime64("2017-01-01", "ns")
    return xr.DataArray(
        values.ravel(),
        dims="points",
        coords={
            "time": ("points", start + seconds.astype("timedelta64[s]")),
            "lon": ("points", box.ravel() + 0.5),
            "lat": ("points", 40.0 + point.ravel() / 16.0),
        },
    )


def _bins(n_boxes: int) -> dict[str, np.ndarray]:
    return {"lon_bins": np.arange(n_boxes + 1.0), "lat_bins": np.array([40.0, 41.0])}


def test_equal_methods_are_called_different_as_often_as_promised() -> None:
    rng = np.random.default_rng(0)
    a, b = _errors(rng, 1000), _errors(rng, 1000)
    out = compare_methods_by_box(a, b, **_bins(1000))
    assert (out["n_passes"] == N_PASSES).all()
    # 5 % ± 0.7 % (one standard error of 1000 boxes)
    assert 0.03 < float((out["p_value"] < 0.05).mean()) < 0.07
    # counting every point instead calls four boxes in ten different
    by_point = [
        float(dm_test(a[i : i + 384], b[i : i + 384])["p_value"])
        for i in range(0, 200 * 384, 384)
    ]
    assert np.mean(np.array(by_point) < 0.05) > 0.3


def test_a_worse_method_is_found_where_it_is_worse() -> None:
    rng = np.random.default_rng(1)
    n = 40
    shared = _errors(rng, n)
    worse = shared["lon"] < n / 2
    # method A has 20 % larger errors in the west, and both differ by some noise
    a = shared * xr.where(worse, 1.2, 1.0) + 0.05 * _errors(rng, n)
    b = shared + 0.05 * _errors(rng, n)
    out = compare_methods_by_box(a, b, **_bins(n)).isel(lat_bin=0)
    found = out["p_adjusted"] < 0.05
    assert float(found[: n // 2].mean()) > 0.9
    assert float(found[n // 2 :].mean()) < 0.1
    # A loses: its loss is larger
    assert (out["loss_difference"][: n // 2] > 0).all()
    # never smaller, but for the rounding of m p / m at the largest p
    assert (out["p_adjusted"] >= out["p_value"] * (1.0 - 1e-15)).all()


def test_swapping_the_methods_changes_the_sign_alone() -> None:
    rng = np.random.default_rng(2)
    a, b = _errors(rng, 5), _errors(rng, 5)
    one = compare_methods_by_box(a, b, h=2, **_bins(5))
    other = compare_methods_by_box(b, a, h=2, **_bins(5))
    np.testing.assert_allclose(one["statistic"], -other["statistic"])
    np.testing.assert_allclose(one["loss_difference"], -other["loss_difference"])
    np.testing.assert_allclose(one["p_value"], other["p_value"])


def test_the_loss_is_the_mean_over_passes_of_mean_squares() -> None:
    rng = np.random.default_rng(3)
    a, b = _errors(rng, 1), _errors(rng, 1)
    # half of the points of the first pass are missing in one method
    a[:8] = np.nan
    out = compare_methods_by_box(a, b, correction=None, **_bins(1)).squeeze()
    squares = [np.asarray(e).reshape(N_PASSES, N_POINTS) ** 2 for e in (a, b)]
    squares[1][0, :8] = np.nan
    delta = np.nanmean(squares[0], axis=1) - np.nanmean(squares[1], axis=1)
    assert float(out["loss_difference"]) == pytest.approx(delta.mean())
    # Student's t of the passes, which the corrected statistic is for h = 1
    t = delta.mean() / (delta.std(ddof=1) / np.sqrt(N_PASSES))
    assert float(out["statistic"]) == pytest.approx(t)
    assert float(out["p_adjusted"]) == float(out["p_value"])


def test_a_box_with_few_passes_is_left_out() -> None:
    rng = np.random.default_rng(4)
    a, b = _errors(rng, 6), _errors(rng, 6)
    full = compare_methods_by_box(
        a.where(a["lon"] < 5.0, drop=True),
        b.where(b["lon"] < 5.0, drop=True),
        **_bins(5),
    )
    # the sixth box keeps 9 passes
    keep = (a["lon"] < 5.0) | (a["lat"] < 0) | (_pass_of(a) < 9)
    out = compare_methods_by_box(a[keep.values], b[keep.values], **_bins(6))
    assert int(out["n_passes"][0, 5]) == 9
    last = out.isel(lat_bin=0, lon_bin=5)
    for name in ("statistic", "p_value", "p_adjusted", "loss_difference"):
        assert np.isnan(last[name])
    xr.testing.assert_allclose(out.isel(lon_bin=slice(5)), full)


def _pass_of(errors: xr.DataArray) -> xr.DataArray:
    hours = (errors["time"] - errors["time"].min()) // np.timedelta64(1, "h")
    return hours // 6


def test_a_pass_counts_once_in_each_box_it_crosses() -> None:
    a = _errors(np.random.default_rng(5), 1)
    b = 0.5 * a
    # the box splits at the middle of every pass
    bins = {"lon_bins": np.array([0.0, 1.0]), "lat_bins": np.array([40.0, 40.5, 41.0])}
    out = compare_methods_by_box(a, b, **bins)
    assert out["n_passes"].values.ravel().tolist() == [N_PASSES, N_PASSES]
    # with at least 9 points a pass, neither half is enough
    out = compare_methods_by_box(a, b, min_points=9, **bins)
    assert out["n_passes"].values.ravel().tolist() == [0, 0]
    assert np.isnan(out["p_adjusted"]).all()
