"""Tests for the extreme-value primitives in :mod:`xrops.extremes`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xrops.extremes import (
    block_maxima,
    block_minima,
    pot_exceedances,
    pot_threshold,
    pp_counts,
    pp_stats,
)


@pytest.fixture
def ds_grid_daily() -> xr.Dataset:
    time = pd.date_range("2020-01-01", "2021-12-31", freq="1D")
    lat = np.linspace(-40.0, 40.0, 9)
    lon = np.linspace(-60.0, 60.0, 13)
    rng = np.random.default_rng(0)
    # smooth-ish signal so PSDs and interpolation make sense
    tt = np.arange(len(time))
    base = np.sin(2 * np.pi * tt / 365.25)[:, None, None]
    data = base + 0.1 * rng.standard_normal((len(time), len(lat), len(lon)))
    return xr.Dataset(
        {"ssh": (("time", "lat", "lon"), data)},
        coords={"time": time, "lat": lat, "lon": lon},
    )


# ============== extremes ===================================================


def test_block_maxima_shrinks_time(ds_grid_daily):
    out = block_maxima(ds_grid_daily["ssh"], block_size=30)
    assert out.sizes["time"] == ds_grid_daily.sizes["time"] // 30


def test_block_minima_less_than_maxima(ds_grid_daily):
    da = ds_grid_daily["ssh"].isel(lat=4, lon=6)
    max_ = block_maxima(da, block_size=30)
    min_ = block_minima(da, block_size=30)
    assert bool((min_ <= max_).all())


def test_pot_threshold_monotone_in_quantile(ds_grid_daily):
    da = ds_grid_daily["ssh"].isel(lat=4, lon=6)
    lo = float(pot_threshold(da, quantile=0.5).values)
    hi = float(pot_threshold(da, quantile=0.95).values)
    assert lo < hi


def test_pot_exceedances_masks_below_threshold(ds_grid_daily):
    da = ds_grid_daily["ssh"].isel(lat=4, lon=6)
    thr = float(pot_threshold(da, quantile=0.9).values)
    out = pot_exceedances(da, quantile=0.9)
    # remaining non-NaN values are all >= threshold
    finite = out.values[np.isfinite(out.values)]
    assert (finite >= thr).all()


def test_pp_counts_shape(ds_grid_daily):
    da = ds_grid_daily["ssh"].isel(lat=4, lon=6)
    counts = pp_counts(da, quantile=0.9, block_size=30)
    assert counts.sizes["time"] == ds_grid_daily.sizes["time"] // 30
    assert (counts.values >= 0).all()


def test_pp_stats_mean_finite(ds_grid_daily):
    da = ds_grid_daily["ssh"].isel(lat=4, lon=6)
    stats = pp_stats(da, quantile=0.9, block_size=30, statistic=np.mean)
    # Some blocks will have no exceedance -> NaN. But at least one should be finite.
    assert np.any(np.isfinite(stats.values))


def test_pp_counts_supports_gridded_input(ds_grid_daily):
    """Regression: the threshold must be broadcast over non-time dims,
    not scalarized with ``.item()`` (which fails on gridded data)."""
    counts = pp_counts(ds_grid_daily["ssh"], quantile=0.9, block_size=30)
    # Output retains lat/lon as outer dims and coarsens time.
    assert set(counts.dims) >= {"lat", "lon"}
    assert counts.sizes["time"] == ds_grid_daily.sizes["time"] // 30
    assert (counts.values >= 0).all()


def test_pp_stats_supports_gridded_input(ds_grid_daily):
    stats = pp_stats(
        ds_grid_daily["ssh"], quantile=0.9, block_size=30, statistic=np.mean
    )
    assert set(stats.dims) >= {"lat", "lon"}
    assert stats.sizes["time"] == ds_grid_daily.sizes["time"] // 30
    # At least one grid cell has exceedances across all blocks.
    assert np.any(np.isfinite(stats.values))


# ============== the old xarray implementation is the oracle (#837) ===========


def _old_counts(da, quantile, block_size, **kw):
    thr = da.quantile(quantile, dim="time")
    blocks = da.coarsen({"time": block_size}, **kw).construct(
        {"time": ("time", "_block")}
    )
    return xr.apply_ufunc(
        lambda v, t: int(np.sum(v > t)),
        blocks,
        thr,
        input_core_dims=[["_block"], []],
        vectorize=True,
    )


@pytest.mark.parametrize(
    "kw",
    [
        {"boundary": "trim", "side": "left"},
        {"boundary": "trim", "side": "right"},
        {"boundary": "pad", "side": "left"},
        {"boundary": "pad", "side": "right"},
    ],
)
def test_blocks_match_xarray_coarsen_values_and_labels(ds_grid_daily, kw):
    da = ds_grid_daily["ssh"].isel(lat=slice(0, 2), lon=slice(0, 3))
    # 731 days in 30-day blocks leaves a partial block of 11
    for fn, ref in ((block_maxima, "max"), (block_minima, "min")):
        want = getattr(da.coarsen({"time": 30}, **kw), ref)()
        got = fn(da, block_size=30, **kw)
        xr.testing.assert_allclose(got, want.transpose(*got.dims))
        # the label is the mean time of the block, not its first time
        np.testing.assert_array_equal(got["time"].values, want["time"].values)
    want = _old_counts(da, 0.9, 30, **kw)
    got = pp_counts(da, quantile=0.9, block_size=30, **kw)
    np.testing.assert_array_equal(got.transpose(*want.dims).values, want.values)
    # the old counts had no time coordinate; they are labelled like the maxima
    np.testing.assert_array_equal(
        got["time"].values, block_maxima(da, block_size=30, **kw)["time"].values
    )
    assert "quantile" in got.coords


def test_block_labels_are_block_mean_times(ds_grid_daily):
    da = ds_grid_daily["ssh"].isel(lat=4, lon=6)
    out = block_maxima(da, block_size=3)
    assert out["time"].values[0] == da["time"].values[1]  # not the first time


def test_pp_stats_matches_the_old_mean(ds_grid_daily):
    da = ds_grid_daily["ssh"].isel(lat=4, lon=6)
    thr = float(da.quantile(0.9))
    blocks = da.coarsen(time=30, boundary="trim").construct(time=("time", "_b"))
    want = xr.apply_ufunc(
        lambda v: float(np.mean(v[v > thr])) if np.any(v > thr) else np.nan,
        blocks,
        input_core_dims=[["_b"]],
        vectorize=True,
    )
    got = pp_stats(da, quantile=0.9, block_size=30)
    np.testing.assert_allclose(got.values, want.values, equal_nan=True)


def test_pot_exceedances_declustered_has_block_mean_labels(ds_grid_daily):
    da = ds_grid_daily["ssh"].isel(lat=4, lon=6)
    out = pot_exceedances(da, quantile=0.9, decluster_freq=7)
    assert out.notnull().all()
    assert 0 < out.sizes["time"] <= da.sizes["time"] // 7


def test_a_bad_boundary_or_block_is_refused(ds_grid_daily):
    da = ds_grid_daily["ssh"].isel(lat=4, lon=6)
    with pytest.raises(ValueError, match="boundary"):
        block_maxima(da, boundary="wrap")
    with pytest.raises(ValueError, match="at least 1"):
        block_maxima(da, block_size=0)
    with pytest.raises(ValueError, match="exact"):
        block_maxima(da, block_size=30, boundary="exact")


def test_without_pyrox_xtreme_the_error_names_the_extra(ds_grid_daily, monkeypatch):
    import sys

    for name in [m for m in sys.modules if m.startswith("pyrox_xtreme")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "pyrox_xtreme", None)  # import raises
    da = ds_grid_daily["ssh"].isel(lat=4, lon=6)
    for call in (
        lambda: block_maxima(da),
        lambda: block_minima(da),
        lambda: pot_threshold(da),
        lambda: pot_exceedances(da),
        lambda: pp_counts(da),
        lambda: pp_stats(da),
    ):
        with pytest.raises(ImportError, match=r"xrtoolz-ops\[extremes\]"):
            call()
