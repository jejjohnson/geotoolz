"""Marine heatwaves, in a seasonal cycle with heatwaves put into it."""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr
from diagnostix.climate import runs

from xrops.metrics.object import probability_of_detection
from xrops.phenomena import (
    DetectMarineHeatwaves,
    detect_marine_heatwaves,
    heatwave_climatology,
    match_objects,
)


DAY = np.timedelta64(1, "D")


def season(years: int = 10, noise: float = 0.3) -> xr.Dataset:
    """A seasonal cycle of 5 K with white noise, on 5 × 6 cells, daily."""
    time = np.arange("2001-01-01", f"{2001 + years}-01-01", dtype="datetime64[D]")
    rng = np.random.default_rng(1)
    cycle = 15.0 + 5.0 * np.sin(2.0 * np.pi * np.arange(time.size) / 365.25)
    sst = cycle[:, None, None] + noise * rng.normal(size=(time.size, 5, 6))
    return xr.Dataset(
        {"sst": (("time", "lat", "lon"), sst, {"units": "degC"})},
        coords={
            "time": time.astype("datetime64[ns]"),
            "lat": np.arange(40.0, 45.0),
            "lon": np.arange(6.0),
        },
    )


def warm(ds: xr.Dataset, start: str, end: str, by: float = 3.0) -> xr.Dataset:
    """The same with a heatwave in the four cells of rows 1, 2 and columns 2, 3."""
    out = ds.copy(deep=True)
    box = {"time": slice(start, end), "lat": slice(41, 42), "lon": slice(2, 3)}
    out["sst"].loc[box] += by
    return out


class TestDetectMarineHeatwaves:
    def test_a_heatwave_in_a_seasonal_cycle(self) -> None:
        ds = warm(season(), "2006-07-10", "2006-07-29")
        waves = detect_marine_heatwaves(ds)
        # white noise stays 5 days above the 90th percentile about once in 10⁵ days
        big = waves.isel(event=(waves["intensity_max"].max("time") > 2.0).values)
        assert big.sizes["event"] == 1
        assert big["start_time"].values[0] == np.datetime64("2006-07-10")
        assert big["end_time"].values[0] == np.datetime64("2006-07-29")
        assert big["duration"].values[0] == 20 * DAY
        mean = float(big["intensity_mean"].mean())
        # the 20 days in one of ten years lift the mean climatology by up to 0.3 K
        assert 2.6 < mean < 3.05
        during = waves["label"].sel(time="2006-07-15").values == int(big["event"][0])
        expected = np.zeros((5, 6), dtype=bool)
        expected[1:3, 2:4] = True
        np.testing.assert_array_equal(during, expected)
        assert int(big["polarity"][0]) == 1
        assert waves["intensity_max"].attrs["units"] == "degC"

    def test_length_and_gaps(self) -> None:
        clean = season(noise=0.0)
        clim = heatwave_climatology(clean)
        # a constant above the mean, since a noiseless threshold is at the cycle
        clim["threshold"] = clim["climatology"] + 1.0

        def found(ds: xr.Dataset, **options: int) -> list[int]:
            waves = detect_marine_heatwaves(ds, climatology=clim, **options)
            return (waves["duration"].values // DAY).tolist()

        short = warm(clean, "2005-03-01", "2005-03-04")
        assert found(short) == []
        assert found(short, min_duration=4) == [4]
        two = warm(warm(clean, "2005-03-01", "2005-03-06"), "2005-03-09", "2005-03-14")
        assert found(two) == [14]
        assert found(two, max_gap=1) == [6, 6]
        # a day that is not known ends a heatwave
        hole = two.copy(deep=True)
        hole["sst"].loc[{"time": "2005-03-07"}] = np.nan
        assert found(hole) == [6, 6]
        area = float(detect_marine_heatwaves(two, climatology=clim)["area"].max())
        kept = detect_marine_heatwaves(two, climatology=clim, min_area=1.01 * area)
        assert kept.sizes["event"] == 0

    def test_one_cell_has_the_runs_of_diagnostix(self) -> None:
        ds = season(years=6, noise=1.0)
        # red noise, so that there are runs
        ds["sst"] = ds["sst"].rolling(time=7, min_periods=1).mean()
        cell = ds.where((ds["lat"] == 40.0) & (ds["lon"] == 0.0))
        waves = detect_marine_heatwaves(cell)
        daily = heatwave_climatology(cell)["threshold"].values[:, 0, 0]
        when = cell["time"].dt
        slot = when.dayofyear.values + ((when.month > 2) & ~when.is_leap_year).values
        hot = cell["sst"].values[:, 0, 0] > daily[slot - 1]
        labels = runs(hot, min_length=5, max_gap=2)
        assert labels.max() > 3
        np.testing.assert_array_equal(waves["label"].values[:, 0, 0], labels)

    def test_a_shared_climatology_keeps_the_bias_of_a_model(self) -> None:
        truth = warm(season(), "2006-07-10", "2006-07-29")
        cold = truth.assign(sst=truth["sst"] - 4.0)
        clim = heatwave_climatology(truth)
        ref = detect_marine_heatwaves(truth, climatology=clim)
        none = match_objects(detect_marine_heatwaves(cold, climatology=clim), ref)
        assert float(probability_of_detection(none)) == 0.0
        own = match_objects(detect_marine_heatwaves(cold), ref)
        assert float(probability_of_detection(own)) == 1.0

    def test_the_operator(self) -> None:
        ds = warm(season(years=4), "2003-07-10", "2003-07-29")
        op = DetectMarineHeatwaves(min_duration=6)
        xr.testing.assert_identical(
            op(ds.chunk(time=300)), detect_marine_heatwaves(ds, min_duration=6)
        )
        assert json.dumps(op.get_config())
        clim = heatwave_climatology(ds)
        xr.testing.assert_identical(
            DetectMarineHeatwaves(climatology=clim)(ds), (detect_marine_heatwaves(ds))
        )
        named = DetectMarineHeatwaves(climatology=clim).get_config()
        assert named["climatology"] == "<xr object>"

    def test_a_calendar_without_leap_days(self) -> None:
        ds = warm(season(years=4), "2003-07-10", "2003-07-29")
        ds = ds.convert_calendar("noleap", use_cftime=True)
        assert heatwave_climatology(ds).sizes["dayofyear"] == 365
        waves = detect_marine_heatwaves(ds)
        longest = waves["duration"].max().values
        assert longest == np.timedelta64(20, "D")

    def test_a_model_without_leap_days_against_a_reference_with_them(self) -> None:
        ds = season(years=4)
        when = ds["time"].dt
        dates = (100.0 * when.month + when.day) * xr.ones_like(ds["sst"])
        ds = dates.transpose("time", "lat", "lon").to_dataset(name="sst")
        clim = heatwave_climatology(ds, half_window=0, smoothing=1)
        # every day 3 above its own date, and 2 above the threshold
        clim["threshold"] = clim["climatology"] + 1.0
        model = (ds + 3.0).convert_calendar("noleap", use_cftime=True)
        waves = detect_marine_heatwaves(model, climatology=clim)
        assert waves.sizes["event"] == 1
        np.testing.assert_allclose(waves["intensity_max"], 3.0)
        days = xr.date_range("2001-01-01", periods=30, calendar="360_day")
        other = ds.isel(time=slice(30)).assign_coords(time=days)
        with pytest.raises(ValueError, match="calendar of the data 360"):
            detect_marine_heatwaves(other, climatology=clim)

    def test_bad_input(self) -> None:
        ds = season(years=2)
        with pytest.raises(ValueError, match="one map for each day"):
            detect_marine_heatwaves(ds.isel(time=slice(None, None, 2)))
        with pytest.raises(ValueError, match="needs a 'time' dimension"):
            detect_marine_heatwaves(ds.isel(time=0))
        with pytest.raises(ValueError, match="as heatwave_climatology gives them"):
            detect_marine_heatwaves(ds, climatology=ds)
        clim = heatwave_climatology(ds)
        with pytest.raises(ValueError, match="align"):
            detect_marine_heatwaves(ds, climatology=clim.isel(lon=slice(3)))


class TestHeatwaveClimatology:
    def test_against_the_definition(self) -> None:
        ds = season(years=5).isel(lat=[0], lon=[0])
        out = heatwave_climatology(ds, percentile=80.0, smoothing=1)
        time = ds["time"]
        # 10 to 20 June of every year, for 15 June: day 167 of a leap year
        near = (time.dt.month == 6) & (time.dt.day >= 10) & (time.dt.day <= 20)
        pooled = ds["sst"].values[near.values, 0, 0]
        day = out.sel(dayofyear=167).isel(lat=0, lon=0)
        np.testing.assert_allclose(day["climatology"], pooled.mean())
        np.testing.assert_allclose(day["threshold"], np.quantile(pooled, 0.8))
