"""Tests for the coordinate encoders, variable selection and pixel metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xrops.geom import select_variables
from xrops.metrics import bias, correlation, mae, mse, nrmse, rmse
from xrops.transforms.encoders import (
    lat_90_to_180,
    lat_180_to_90,
    lon_180_to_360,
    lon_360_to_180,
)


# ---------- fixtures ---------------------------------------------------------


@pytest.fixture
def ds_global() -> xr.Dataset:
    """A tiny 3-year daily global dataset."""
    time = pd.date_range("2000-01-01", "2002-12-31", freq="1D")
    lat = np.linspace(-60.0, 60.0, 7)
    lon = np.linspace(-170.0, 170.0, 9)
    rng = np.random.default_rng(42)
    data = rng.standard_normal((len(time), len(lat), len(lon)))
    return xr.Dataset(
        {"ssh": (("time", "lat", "lon"), data)},
        coords={"time": time, "lat": lat, "lon": lon},
    )


# ---------- encoders ---------------------------------------------------------


def test_lon_360_to_180_wraps_eastern_values():
    np.testing.assert_allclose(
        lon_360_to_180(np.array([0.0, 90.0, 180.0, 200.0, 359.0])),
        np.array([0.0, 90.0, -180.0, -160.0, -1.0]),
    )


def test_lon_180_to_360_wraps_negative_values():
    np.testing.assert_allclose(
        lon_180_to_360(np.array([-180.0, -1.0, 0.0, 90.0, 179.0])),
        np.array([180.0, 359.0, 0.0, 90.0, 179.0]),
    )


def test_lon_round_trip_is_identity():
    lons = np.array([-170.0, -30.0, 0.0, 50.0, 179.0])
    np.testing.assert_allclose(lon_360_to_180(lon_180_to_360(lons)), lons)


def test_lat_180_to_90_wraps():
    np.testing.assert_allclose(
        lat_180_to_90(np.array([0.0, 45.0, 90.0, 100.0, 179.0])),
        np.array([0.0, 45.0, -90.0, -80.0, -1.0]),
    )


def test_lat_round_trip_is_identity():
    lats = np.array([-89.0, -30.0, 0.0, 30.0, 89.0])
    np.testing.assert_allclose(lat_180_to_90(lat_90_to_180(lats)), lats)


# ---------- subset -----------------------------------------------------------


def test_select_variables_accepts_single_string(ds_global):
    out = select_variables(ds_global, "ssh")
    assert list(out.data_vars) == ["ssh"]


def test_select_variables_accepts_sequence(ds_global):
    ds_global["sst"] = ds_global["ssh"] * 0.5
    out = select_variables(ds_global, ["ssh", "sst"])
    assert sorted(out.data_vars) == ["ssh", "sst"]


# ---------- metrics ----------------------------------------------------------


def _pair(values_pred, values_ref):
    ds_pred = xr.Dataset({"x": ("i", np.asarray(values_pred, dtype=float))})
    ds_ref = xr.Dataset({"x": ("i", np.asarray(values_ref, dtype=float))})
    return ds_pred, ds_ref


def test_mse_and_rmse_known_values():
    p, r = _pair([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
    assert float(mse(p["x"], r["x"], dim="i")) == pytest.approx(14.0 / 3.0)
    assert float(rmse(p["x"], r["x"], dim="i")) == pytest.approx((14.0 / 3.0) ** 0.5)


def test_mae_known_value():
    p, r = _pair([1.0, -2.0, 3.0], [0.0, 0.0, 0.0])
    assert float(mae(p["x"], r["x"], dim="i")) == pytest.approx(2.0)


def test_bias_signed():
    p, r = _pair([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
    assert float(bias(p["x"], r["x"], dim="i")) == pytest.approx(2.0)
    assert float(bias(r["x"], p["x"], dim="i")) == pytest.approx(-2.0)


def test_correlation_perfect_for_identical_series():
    p, r = _pair([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    assert float(correlation(p["x"], r["x"], dim="i")) == pytest.approx(1.0)


def test_correlation_negative_one_for_inverted_series():
    p, r = _pair([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0])
    assert float(correlation(p["x"], r["x"], dim="i")) == pytest.approx(-1.0)


def test_nrmse_is_one_for_perfect_prediction():
    p, r = _pair([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    assert float(nrmse(p["x"], r["x"], dim="i")) == pytest.approx(1.0)


def test_metrics_preserve_non_reduced_dims():
    pred = xr.Dataset(
        {"x": (("t", "i"), np.ones((3, 4)))},
        coords={"t": [10, 20, 30], "i": [0, 1, 2, 3]},
    )
    ref = xr.Dataset(
        {"x": (("t", "i"), np.zeros((3, 4)))},
        coords={"t": [10, 20, 30], "i": [0, 1, 2, 3]},
    )
    out = rmse(pred["x"], ref["x"], dim="i")
    assert out.dims == ("t",)
    np.testing.assert_allclose(out.values, np.array([1.0, 1.0, 1.0]))
