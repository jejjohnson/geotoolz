"""The properties of events, their counts, and the scores of their matches."""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr
from geophysix.earth import great_circle_distance

from tests.phenomena.test_objects import KM, blobs, bump, grid, mask_of
from xrops.metrics.object import (
    CentroidDistance,
    CriticalSuccessIndex,
    DurationError,
    FalseAlarmRatio,
    IntensityBias,
    IntersectionOverUnion,
    ProbabilityOfDetection,
    centroid_distance,
    critical_success_index,
    duration_error,
    false_alarm_ratio,
    intensity_bias,
    intersection_over_union,
    probability_of_detection,
)
from xrops.phenomena import (
    ContingencyTable,
    EventDefinition,
    MatchObjects,
    ObjectProperties,
    contingency_table,
    detect_anomaly_objects,
    label_objects,
    match_objects,
    object_properties,
)


SPELL = EventDefinition("sst", 1.0)
DAY = np.timedelta64(1, "D")


def events_of(ds: xr.Dataset, spell: EventDefinition = SPELL) -> xr.Dataset:
    return detect_anomaly_objects(ds, spell)


class TestObjectProperties:
    def test_the_mean_and_the_extremes_of_a_blob(self) -> None:
        ds = blobs(grid())
        ds["sss"] = (35.0 + 0.0 * ds["sst"]).assign_attrs(units="g kg-1")
        out = object_properties(events_of(ds), ds)
        np.testing.assert_allclose(out["sst_max"].max("time"), [2.0, 3.0], atol=0.02)
        assert (out["sst_min"].min("time") >= 1.0).all()
        # over the cap where A exp(−r² / 2 L²) ≥ 1, the mean is (A − 1) / ln A
        mean = [(a - 1.0) / np.log(a) for a in (2.0, 3.0)]
        np.testing.assert_allclose(out["sst_mean"].max("time"), mean, rtol=0.02)
        there = out["area"].notnull()
        np.testing.assert_allclose(out["sss_mean"].where(there, 35.0), 35.0, rtol=1e-12)
        assert out["sss_mean"].attrs["units"] == "g kg-1"
        # what the detector measured is what the statistics say
        xr.testing.assert_allclose(
            out["sst_mean"].drop_attrs(), out["intensity_mean"].drop_attrs()
        )

    def test_shape_only_without_fields(self) -> None:
        events = events_of(blobs(grid()))
        out = object_properties(events)
        assert set(out) - set(events) == {"radius", "n_cells"}
        np.testing.assert_allclose(np.pi * out["radius"] ** 2, out["area"], rtol=1e-12)
        cells = (events["label"] == 2).sum(("lat", "lon"))
        assert (out["n_cells"].sel(event=2) == cells).all()

    def test_missing_cells_and_a_field_without_time(self) -> None:
        ds = blobs(grid())
        depth = (ds["lat"] * ds["lon"] * 0.0 + 4000.0).where(ds["lon"] < -46.0)
        out = object_properties(events_of(ds), depth.to_dataset(name="depth"))
        there = out["area"].notnull()
        depths = out["depth_mean"].where(there, 4000.0)
        np.testing.assert_allclose(depths, 4000.0, rtol=1e-12)

    def test_some_events_and_one_map(self) -> None:
        ds = blobs(grid())
        events = events_of(ds)
        every = object_properties(events, ds)
        second = object_properties(events.isel(event=[1]), ds)
        xr.testing.assert_identical(second, every.isel(event=[1]))
        one = events_of(ds.isel(time=4))
        assert object_properties(one, ds.isel(time=4))["sst_max"].dims == ("event",)

    def test_what_it_refuses(self) -> None:
        ds = blobs(grid())
        events = events_of(ds)
        with pytest.raises(ValueError, match="needs ds"):
            object_properties(events, variables=["sst"])
        with pytest.raises(ValueError, match="align"):
            object_properties(events, ds.isel(lat=slice(5)))
        with pytest.raises(ValueError, match="objects must be"):
            object_properties(ds)
        op = ObjectProperties(variables=["sst"])
        xr.testing.assert_identical(op(events, ds), object_properties(events, ds))
        assert json.dumps(op.get_config())

    def test_a_record_does_not_fit_the_events_of_one_map(self) -> None:
        ds = grid(n_time=3)
        mask = bump(ds, -50.0, 37.0, 100 * KM) > 0.5
        depth = (ds["time"].dt.day * xr.ones_like(mask, dtype=float)).rename("depth")
        with pytest.raises(ValueError, match="select a time of 'depth'"):
            object_properties(label_objects(mask), depth.to_dataset())


class TestContingencyTable:
    def test_identical_events_are_all_hits(self) -> None:
        events = events_of(blobs(grid()))
        table = contingency_table(match_objects(events, events))
        assert table["hits"].values.tolist() == [0, 1, 1, 2, 2, 1, 1, 1]
        assert (table["misses"] == 0).all() and (table["false_alarms"] == 0).all()
        totals = [int(table[f"{n}_total"]) for n in ("hits", "misses", "false_alarms")]
        assert totals == [2, 0, 0]
        assert np.isnan(table["correct_negatives_total"])
        xr.testing.assert_identical(
            ContingencyTable()(match_objects(events, events)), table
        )

    def test_an_event_that_ends_too_early_misses_its_last_days(self) -> None:
        ds = blobs(grid())
        short = ds.where(ds["time"] < ds["time"][6], 0.0)
        table = contingency_table(match_objects(events_of(short), events_of(ds)))
        assert int(table["hits_total"]) == 2 and int(table["misses_total"]) == 0
        assert table["misses"].values.tolist() == [0, 0, 0, 0, 0, 0, 1, 1]
        assert (table["false_alarms"] == 0).all()

    def test_selected_events(self) -> None:
        events = events_of(blobs(grid()))
        matches = match_objects(events, events.sel(event=[2]))
        assert (matches["pred"].item(), matches["ref"].item()) == (2, 2)
        table = contingency_table(matches)
        assert (int(table["hits_total"]), int(table["false_alarms_total"])) == (1, 1)


class TestScores:
    def test_identical_events(self) -> None:
        events = events_of(blobs(grid()))
        matches = match_objects(events, events)
        assert float(probability_of_detection(matches)) == 1.0
        assert float(false_alarm_ratio(matches)) == 0.0
        assert float(critical_success_index(matches)) == 1.0
        assert float(intersection_over_union(events, events)) == 1.0
        assert (duration_error(matches) == np.timedelta64(0)).all()
        assert (intensity_bias(matches) == 0.0).all()

    def test_disjoint_events(self) -> None:
        ours = label_objects(mask_of(["##..", "...."]))
        theirs = label_objects(mask_of(["....", "..##"]))
        matches = match_objects(ours, theirs)
        assert float(probability_of_detection(matches)) == 0.0
        assert float(false_alarm_ratio(matches)) == 1.0
        assert float(critical_success_index(matches)) == 0.0
        assert float(intersection_over_union(ours, theirs)) == 0.0
        assert centroid_distance(matches).sizes["pair"] == 0

    def test_no_events_have_no_score(self) -> None:
        none = label_objects(mask_of(["....", "...."]))
        matches = match_objects(none, none)
        assert np.isnan(probability_of_detection(matches))
        assert np.isnan(false_alarm_ratio(matches))
        assert np.isnan(intersection_over_union(none, none))

    def test_two_hits_a_miss_and_a_false_alarm(self) -> None:
        ref = label_objects(mask_of(["##.##...##", ".........."]))
        pred = label_objects(mask_of(["##.##.#...", ".........."]))
        matches = match_objects(pred, ref)
        for op, function, expected in (
            (ProbabilityOfDetection(), probability_of_detection, 2 / 3),
            (FalseAlarmRatio(), false_alarm_ratio, 1 / 3),
            (CriticalSuccessIndex(), critical_success_index, 2 / 4),
        ):
            np.testing.assert_allclose(float(op(matches)), expected, rtol=1e-12)
            xr.testing.assert_identical(op(matches), function(matches))
        # 4 cells of 7 in one row, so of one area
        union = IntersectionOverUnion()
        np.testing.assert_allclose(float(union(pred, ref)), 4 / 7, rtol=1e-12)
        np.testing.assert_allclose(union(matches), [1.0, 1.0], rtol=1e-12)

    def test_known_errors_of_each_pair(self) -> None:
        ds = grid()
        day = xr.DataArray(np.arange(8), dims="time", coords=ds["time"].coords)
        normal = bump(ds, -50.0, 37.0, 120 * KM)
        moved = bump(ds, -49.5, 37.0, 120 * KM)
        truth = (3.0 * normal * ((day >= 1) & (day <= 6))).to_dataset(name="sst")
        model = (2.5 * moved * ((day >= 2) & (day <= 5))).to_dataset(name="sst")
        matches = match_objects(events_of(model), events_of(truth))
        assert duration_error(matches).values.tolist() == [-2 * DAY.astype("m8[ns]")]
        for variable in ("intensity", "sst"):
            bias = intensity_bias(matches, variable=variable)
            np.testing.assert_allclose(bias, [-0.5], atol=0.01)
        mean = [(a - 1.0) / np.log(a) for a in (2.5, 3.0)]
        bias = intensity_bias(matches, statistic="mean")
        np.testing.assert_allclose(bias, [mean[0] - mean[1]], atol=0.02)
        apart = great_circle_distance(-50.0, 37.0, -49.5, 37.0)
        np.testing.assert_allclose(centroid_distance(matches), [apart], rtol=0.02)
        xr.testing.assert_identical(DurationError()(matches), duration_error(matches))
        xr.testing.assert_identical(IntensityBias()(matches), intensity_bias(matches))
        xr.testing.assert_identical(
            CentroidDistance()(matches), centroid_distance(matches)
        )

    def test_a_low_that_is_too_weak(self) -> None:
        ds = blobs(grid())
        cold = EventDefinition("sst", -1.0, side="below")
        matches = match_objects(events_of(-0.8 * ds, cold), events_of(-ds, cold))
        # −1.6 for −2.0, and −2.4 for −3.0
        np.testing.assert_allclose(intensity_bias(matches), [0.4, 0.6], atol=0.02)

    def test_the_bias_of_another_variable(self) -> None:
        ds = blobs(grid())
        ds["sss"] = 35.0 + 0.0 * ds["sst"]
        fresher = ds.assign(sss=ds["sss"] - 1.0)
        events = events_of(ds)
        matches = match_objects(events, events)
        with pytest.raises(ValueError, match="have no 'sss_max'"):
            intensity_bias(matches, variable="sss")
        ours, theirs = (object_properties(events, x) for x in (fresher, ds))
        bias = IntensityBias(variable="sss", statistic="mean")(
            MatchObjects()(ours, theirs)
        )
        np.testing.assert_allclose(bias, [-1.0, -1.0], rtol=1e-12)
        assert json.dumps(IntensityBias().get_config())

    def test_inputs_it_refuses(self) -> None:
        events = label_objects(mask_of(["##..", "...."]))
        matches = match_objects(events, events)
        with pytest.raises(ValueError, match="have no 'duration'"):
            duration_error(matches)
        with pytest.raises(ValueError, match="statistic must be"):
            intensity_bias(matches, statistic="median")
        with pytest.raises(ValueError, match="matches must be"):
            probability_of_detection(events)
