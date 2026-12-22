"""Subsetting xarray datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from geocontracts import subset_bbox, subset_time, subset_where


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


def test_subset_bbox_restricts_to_box(ds_global):
    out = subset_bbox(ds_global, lon_bnds=(-30.0, 30.0), lat_bnds=(-20.0, 20.0))
    assert float(out.lon.min()) >= -30.0
    assert float(out.lon.max()) <= 30.0
    assert float(out.lat.min()) >= -20.0
    assert float(out.lat.max()) <= 20.0


def test_subset_time_slices_range(ds_global):
    out = subset_time(ds_global, "2001-06-01", "2001-08-31")
    assert pd.Timestamp(out.time.min().values) >= pd.Timestamp("2001-06-01")
    assert pd.Timestamp(out.time.max().values) <= pd.Timestamp("2001-08-31")


def test_subset_where_drops_outside_range():
    ds = xr.Dataset({"x": ("i", np.array([-5.0, 0.0, 5.0, 10.0]))})
    out = subset_where(ds, "x", min_val=-1.0, max_val=6.0)
    np.testing.assert_array_equal(out["x"].values, np.array([0.0, 5.0]))


def test_subset_where_can_preserve_shape_with_nan():
    ds = xr.Dataset({"x": ("i", np.array([-5.0, 0.0, 5.0, 10.0]))})
    out = subset_where(ds, "x", min_val=-1.0, max_val=6.0, drop=False)
    assert np.isnan(out["x"].values[0]) and np.isnan(out["x"].values[3])
    np.testing.assert_array_equal(out["x"].values[1:3], np.array([0.0, 5.0]))
