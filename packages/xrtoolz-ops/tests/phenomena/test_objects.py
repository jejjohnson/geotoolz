"""The event definition, the generic detector, the labels and the matches."""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr
from geophysix.earth import great_circle_distance

from xrops.anomaly import calculate_climatology
from xrops.grad import EARTH_RADIUS
from xrops.phenomena import (
    DetectAnomalyObjects,
    EventDefinition,
    LabelObjects,
    MatchObjects,
    detect_anomaly_objects,
    label_objects,
    match_objects,
)


KM = 1e3


def grid(n_time: int = 8, step: float = 0.25) -> xr.Dataset:
    """A quarter-degree box in the North Atlantic, daily."""
    return xr.Dataset(
        coords={
            "time": np.datetime64("2020-01-01", "ns")
            + np.arange(n_time) * np.timedelta64(1, "D"),
            "lat": np.arange(30.0, 45.0, step),
            "lon": np.arange(-60.0, -40.0, step),
        }
    )


def bump(ds: xr.Dataset, lon: float, lat: float, radius: float) -> xr.DataArray:
    """exp(−r² / 2 L²) with r the great-circle distance and L the radius, m."""
    r = great_circle_distance(ds["lon"], ds["lat"], lon, lat)
    return np.exp(-0.5 * (r / radius) ** 2).transpose("lat", "lon")


def blobs(ds: xr.Dataset, shift: float = 0.0) -> xr.Dataset:
    """Two bumps of 2 K and 3 K: days 1 to 4, and days 3 to 7."""
    day = xr.DataArray(
        np.arange(ds.sizes["time"]), dims="time", coords=ds["time"].coords
    )
    first = 2.0 * bump(ds, -55.0 + shift, 35.0, 100 * KM) * ((day >= 1) & (day <= 4))
    second = 3.0 * bump(ds, -46.0 + shift, 40.0, 150 * KM) * (day >= 3)
    return (first + second).transpose("time", "lat", "lon").to_dataset(name="sst")


class TestDetectAnomalyObjects:
    def test_blobs_are_found_where_they_are(self) -> None:
        events = detect_anomaly_objects(blobs(grid()), EventDefinition("sst", 1.0))
        assert events.sizes["event"] == 2
        for name, expected, atol in (
            ("centroid_lon", [-55.0, -46.0], 0.02),
            ("centroid_lat", [35.0, 40.0], 0.02),
            ("intensity_max", [2.0, 3.0], 0.02),
        ):
            np.testing.assert_allclose(events[name].max("time"), expected, atol=atol)
        # A exp(−r² / 2 L²) = 1 at r = L √(2 ln A); the cap of radius r has the
        # area 2 π R² (1 − cos(r / R)), and a quarter degree resolves it to 5 %
        reach = np.asarray([100, 150]) * KM * np.sqrt(2.0 * np.log([2.0, 3.0]))
        area = 2.0 * np.pi * EARTH_RADIUS**2 * (1.0 - np.cos(reach / EARTH_RADIUS))
        np.testing.assert_allclose(events["area"].max("time"), area, rtol=0.05)

    def test_the_life_of_an_event(self) -> None:
        ds = blobs(grid())
        events = detect_anomaly_objects(ds, EventDefinition("sst", 1.0))
        assert (events["start_time"] == ds["time"][[1, 3]].values).all()
        assert (events["end_time"] == ds["time"][[4, 7]].values).all()
        assert events["duration"].values.tolist() == [
            4 * 86400 * 10**9,
            5 * 86400 * 10**9,
        ]
        there = events["area"].notnull().sum("time")
        assert there.values.tolist() == [4, 5]
        # the labels and the properties say the same
        for event in (1, 2):
            days = (events["label"] == event).any(("lat", "lon"))
            assert (days == events["area"].sel(event=event).notnull()).all()

    def test_short_and_small_events_are_left_out(self) -> None:
        ds = blobs(grid())
        long = detect_anomaly_objects(ds, EventDefinition("sst", 1.0, min_duration=5))
        assert long["centroid_lat"].max("time").values.round().tolist() == [40.0]
        assert long["event"].values.tolist() == [1]
        assert np.unique(long["label"]).tolist() == [0, 1]
        big = EventDefinition("sst", 1.0, min_area=1e11)
        assert detect_anomaly_objects(ds, big).sizes["event"] == 1
        none = detect_anomaly_objects(ds, EventDefinition("sst", 9.0, min_duration=2))
        assert none.sizes["event"] == 0 and (none["label"] == 0).all()

    def test_a_climatology_as_the_baseline(self) -> None:
        # three years of a cycle, and an event in the last June
        time = np.arange("2001-01-01", "2004-01-01", dtype="datetime64[D]")
        ds = grid(step=2.5).drop_vars("time").assign_coords(time=time.astype("M8[ns]"))
        cycle = 15.0 + 8.0 * np.cos(2.0 * np.pi * ds["time"].dt.month / 12.0)
        normal = (cycle * xr.ones_like(ds["lat"] * ds["lon"])).to_dataset(name="sst")
        warm = (ds["time"] >= np.datetime64("2003-06-10")) & (
            ds["time"] <= np.datetime64("2003-06-14")
        )
        field = normal + 2.5 * warm * (ds["lat"] < 35.0)
        baseline = calculate_climatology(normal, freq="month")
        events = detect_anomaly_objects(field, EventDefinition("sst", 1.0, baseline))
        assert events.sizes["event"] == 1
        assert events["duration"].values[0] == np.timedelta64(5, "D")
        np.testing.assert_allclose(events["intensity_mean"].max(), 2.5, rtol=1e-12)
        # a threshold for the value itself; the intensity is still the departure
        raw = EventDefinition("sst", 9.4, baseline, anomaly=False)
        events = detect_anomaly_objects(
            field.sel(time=slice("2003-06-01", "2003-06-30")), raw
        )
        np.testing.assert_allclose(events["intensity_max"].max(), 2.5, rtol=1e-12)

    def test_lows_have_negative_intensities(self) -> None:
        ds = -blobs(grid())
        events = detect_anomaly_objects(ds, EventDefinition("sst", -1.0, side="below"))
        np.testing.assert_allclose(
            events["intensity_max"].min("time"), [-2.0, -3.0], atol=0.02
        )
        assert events["polarity"].values.tolist() == [-1, -1]

    def test_a_percentile_of_each_cell(self) -> None:
        ds = grid(n_time=20, step=5.0)
        rng = np.random.default_rng(0)
        shape = tuple(ds.sizes[d] for d in ("time", "lat", "lon"))
        ds["sst"] = ("time", "lat", "lon"), rng.normal(size=shape)
        events = detect_anomaly_objects(ds, EventDefinition("sst", "p90"))
        # 2 of 20 values are at or above the interpolated 90th percentile
        assert ((events["label"] > 0).sum("time") == 2).all()

    def test_one_map_and_missing_cells(self) -> None:
        ds = blobs(grid()).isel(time=4)
        ds["sst"] = ds["sst"].where(ds["lon"] < -50.0)
        events = detect_anomaly_objects(ds, EventDefinition("sst", 1.0))
        assert events["area"].dims == ("event",) and events.sizes["event"] == 1
        assert "duration" not in events and events["label"].dims == ("lat", "lon")

    def test_dask_and_datatree(self) -> None:
        ds = blobs(grid())
        op = DetectAnomalyObjects(EventDefinition("sst", 1.0))
        xr.testing.assert_identical(op(ds.chunk({"time": 2})), op(ds))
        tree = op(xr.DataTree.from_dict({"a": ds, "b": ds}))
        xr.testing.assert_identical(tree["a"].to_dataset(), op(ds))

    def test_fields_that_are_not_maps(self) -> None:
        ds = blobs(grid())
        spell = EventDefinition("sst", 1.0)
        with pytest.raises(ValueError, match=r"1-D 'lat' coordinates"):
            detect_anomaly_objects(ds.rename(lat="latitude"), spell)
        with pytest.raises(ValueError, match=r"select one \['depth'\]"):
            detect_anomaly_objects(ds.expand_dims(depth=[0.0]), spell)
        with pytest.raises(ValueError, match="'time' must increase"):
            detect_anomaly_objects(ds.isel(time=slice(None, None, -1)), spell)
        off = ds.isel(time=0, drop=True).assign_coords(lat=ds["lat"] + 0.1)
        with pytest.raises(ValueError, match="align"):
            detect_anomaly_objects(ds, EventDefinition("sst", 1.0, off))


class TestEventDefinition:
    def test_json_round_trip(self) -> None:
        spell = EventDefinition(
            "sst", "p90", min_duration=5, min_area=1e9, side="below"
        )
        config = json.loads(json.dumps(spell.to_dict()))
        assert EventDefinition.from_dict(config) == spell
        assert spell != EventDefinition("sst", "p95")
        assert spell.quantile == 0.9

    def test_a_baseline_is_named_only(self) -> None:
        baseline = blobs(grid()).isel(time=0)
        spell = EventDefinition("sst", 1.0, baseline)
        config = json.loads(json.dumps(spell.to_dict()))
        with pytest.raises(ValueError, match="baseline is not in the config"):
            EventDefinition.from_dict(config)
        assert spell == EventDefinition("sst", 1.0, baseline.copy())
        assert spell != EventDefinition("sst", 1.0, baseline + 1.0)
        assert json.dumps(DetectAnomalyObjects(spell).get_config())

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"threshold": "90"}, "percentile like 'p90'"),
            ({"threshold": "p101"}, "percentile like 'p90'"),
            ({"connectivity": 6}, "connectivity must be 4 or 8"),
            ({"side": "over"}, "side must be"),
            ({"baseline": xr.Dataset()}, "no variable 'sst'"),
        ],
    )
    def test_what_makes_no_sense(self, options: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            EventDefinition(**{"variable": "sst", "threshold": 1.0} | options)


def mask_of(rows: list[str], lon: np.ndarray | None = None) -> xr.DataArray:
    cells = np.asarray([[c == "#" for c in row] for row in rows])
    lon = np.arange(float(cells.shape[1])) if lon is None else lon
    return xr.DataArray(
        cells,
        dims=("lat", "lon"),
        coords={"lat": np.arange(float(cells.shape[0])), "lon": lon},
    )


class TestLabelObjects:
    def test_corners_connect_eight_and_not_four(self) -> None:
        mask = mask_of(["##..", "..#.", "...."])
        assert label_objects(mask).sizes["event"] == 1
        assert label_objects(mask, connectivity=4).sizes["event"] == 2

    @pytest.mark.parametrize("start", [0.0, -180.0])
    def test_objects_across_the_dateline_are_one(self, start: float) -> None:
        lon = start + np.arange(0.0, 360.0, 45.0)
        mask = mask_of(["#......#", "...#....", "#......."], lon)
        found = label_objects(mask)
        assert found["label"].values[[0, 0, 1, 2], [0, 7, 3, 0]].tolist() == [
            1,
            1,
            2,
            3,
        ]
        # halfway between the last and the first column
        apart = (float(found["centroid_lon"][0]) - (start - 22.5)) % 360.0
        assert min(apart, 360.0 - apart) < 1e-9
        assert start - 22.5 <= float(found["centroid_lon"][0]) < start + 337.5 + 1e-9
        # a regional grid has edges
        assert label_objects(mask_of(["#......#"] * 2)).sizes["event"] == 2

    def test_a_corner_across_the_dateline(self) -> None:
        lon = np.arange(0.0, 360.0, 45.0)
        mask = mask_of(["#.......", ".......#"], lon)
        assert label_objects(mask).sizes["event"] == 1
        assert label_objects(mask, connectivity=4).sizes["event"] == 2

    def test_time_connects_only_when_asked(self) -> None:
        mask = mask_of(["##..", "...."])
        moving = xr.concat([mask, mask.roll(lon=1), mask.roll(lon=3)], "time")
        moving = moving.assign_coords(time=[0, 1, 2])
        assert label_objects(moving).sizes["event"] == 4
        # days 0 and 1 share a cell; day 2 shares a cell with day 1 at neither end
        lasting = label_objects(moving, dims=("time", "lat", "lon"))
        assert lasting["duration"].values.tolist() == [2, 1, 1]
        op = LabelObjects(dims=("time", "lat", "lon"))
        xr.testing.assert_identical(op(moving), lasting)
        assert json.dumps(op.get_config())

    def test_masks_it_refuses(self) -> None:
        mask = mask_of(["##..", "...."])
        with pytest.raises(ValueError, match="must be boolean"):
            label_objects(mask.astype(int))
        with pytest.raises(ValueError, match=r"dims must be \('lat', 'lon'\)"):
            label_objects(mask, dims=("lat",))
        with pytest.raises(ValueError, match="no dim"):
            label_objects(mask, dims=("time", "lat", "lon"))
        with pytest.raises(ValueError, match="connectivity must be 4 or 8"):
            label_objects(mask, connectivity=2)


class TestMatchObjects:
    spell = EventDefinition("sst", 1.0)

    def test_identical_events_match_themselves(self) -> None:
        events = detect_anomaly_objects(blobs(grid()), self.spell)
        for options in ({}, {"method": "centroid", "threshold": 1.0}):
            matches = match_objects(events, events, **options)
            assert matches["pred"].values.tolist() == [1, 2]
            assert matches["ref"].values.tolist() == [1, 2]
            np.testing.assert_allclose(matches["iou"], 1.0, rtol=1e-12)
            np.testing.assert_allclose(matches["centroid_distance"], 0.0, atol=1e-3)
        assert matches.attrs["variable"] == "sst"
        xr.testing.assert_equal(
            matches["area_pred"].rename(event_pred="event"), events["area"]
        )

    def test_disjoint_events_have_no_match(self) -> None:
        ds = grid()
        ours = detect_anomaly_objects(blobs(ds).sel(lon=ds["lon"]), self.spell)
        far = blobs(ds).assign_coords(lat=ds["lat"]).roll(lat=30)
        theirs = detect_anomaly_objects(far, self.spell)
        matches = match_objects(ours, theirs, threshold=1e-9)
        assert matches.sizes["pair"] == 0
        assert matches.sizes["event_pred"] == matches.sizes["event_ref"] == 2

    def test_the_overlap_is_of_area(self) -> None:
        # rows at the equator and at 60° N, where a cell has half the area
        lat = np.asarray([0.0, 60.0])
        ours = mask_of(["##", "##"]).assign_coords(lat=lat)
        theirs = mask_of(["##", ".."]).assign_coords(lat=lat)
        a, b = label_objects(ours), label_objects(theirs)
        expected = float((b["area"] / a["area"])[0])
        assert expected != 0.5
        np.testing.assert_allclose(match_objects(a, b)["iou"], expected, rtol=1e-12)

    def test_the_best_pair_goes_first(self) -> None:
        ref = label_objects(mask_of(["######....", ".........."]))
        pred = label_objects(mask_of(["##.####...", ".........."]))
        matches = match_objects(pred, ref)
        # overlaps of 2/6 and 3/7: the second takes the event, the first has none
        assert (matches["pred"].item(), matches["ref"].item()) == (2, 1)
        np.testing.assert_allclose(matches["iou"], 3 / 7, rtol=1e-12)
        assert match_objects(pred, ref, threshold=0.5).sizes["pair"] == 0

    def test_the_distance_of_a_known_shift(self) -> None:
        ds = grid()
        ours = detect_anomaly_objects(blobs(ds, shift=0.5), self.spell)
        theirs = detect_anomaly_objects(blobs(ds), self.spell)
        matches = match_objects(ours, theirs, method="centroid", threshold=60 * KM)
        expected = great_circle_distance(
            0.0, np.asarray([35.0, 40.0]), 0.5, [35.0, 40.0]
        )
        np.testing.assert_allclose(matches["centroid_distance"], expected, rtol=0.01)
        near = match_objects(ours, theirs, method="centroid", threshold=44 * KM)
        assert near["ref"].values.tolist() == [2]

    def test_selected_events_only(self) -> None:
        events = detect_anomaly_objects(blobs(grid()), self.spell)
        matches = match_objects(events.isel(event=[1]), events)
        assert (matches["pred"].item(), matches["ref"].item()) == (2, 2)
        assert matches.sizes["event_pred"] == 1

    def test_one_map_and_no_events(self) -> None:
        some, none = mask_of(["##..", "...."]), mask_of(["....", "...."])
        found, empty = label_objects(some), label_objects(none)
        assert match_objects(found, found).sizes["pair"] == 1
        for method, threshold in (("iou", 0.1), ("centroid", 1e6)):
            matches = match_objects(found, empty, method=method, threshold=threshold)
            assert dict(matches.sizes) == {"event_pred": 1, "event_ref": 0, "pair": 0}

    def test_inputs_it_refuses(self) -> None:
        events = label_objects(mask_of(["##..", "...."]))
        with pytest.raises(ValueError, match="needs threshold="):
            match_objects(events, events, method="centroid")
        with pytest.raises(ValueError, match="'iou' or 'centroid'"):
            match_objects(events, events, method="nearest")
        with pytest.raises(ValueError, match="align"):
            match_objects(events, events.assign_coords(lat=[5.0, 6.0]))
        with pytest.raises(ValueError, match="objects_ref must be"):
            match_objects(events, blobs(grid()))
        assert MatchObjects().get_config() == {"method": "iou", "threshold": None}


@pytest.mark.parametrize("freq", ["day", "month"])
def test_one_map_with_a_seasonal_baseline(freq: str) -> None:
    ds = grid(n_time=40)
    sst = ds["time"].dt.dayofyear + 5.0 * bump(ds, -50.0, 37.0, 200 * KM)
    ds = sst.to_dataset(name="sst")
    normal = ds["time"].dt.dayofyear.astype(float) * xr.ones_like(sst)
    baseline = calculate_climatology(normal.to_dataset(name="sst"), freq)
    one = ds.isel(time=20)
    shift = float(
        (
            normal.isel(time=20)
            - baseline["sst"].isel({"dayofyear": 20} if freq == "day" else {"month": 0})
        )[0, 0]
    )
    events = detect_anomaly_objects(
        one, EventDefinition("sst", 2.5 + shift, baseline=baseline)
    )
    assert "time" not in events.dims and events.sizes["event"] == 1
    np.testing.assert_allclose(events["intensity_max"], 5.0 + shift, rtol=0.01)
