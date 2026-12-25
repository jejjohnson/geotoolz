"""The eddy and front detectors, on fields whose events are known."""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr
from geophysix.earth import great_circle_distance
from scipy import ndimage

from tests.phenomena.test_objects import KM, bump, grid
from xrops.grad import EARTH_RADIUS
from xrops.phenomena import (
    DetectEddies,
    DetectFronts,
    detect_eddies,
    detect_fronts,
    match_objects,
)


SCHEMA = {
    "label",
    "area",
    "centroid_lon",
    "centroid_lat",
    "intensity_max",
    "intensity_mean",
    "polarity",
    "start_time",
    "end_time",
    "duration",
}


def one_map(ssh: xr.DataArray) -> xr.Dataset:
    return ssh.to_dataset(name="ssh")


class TestDetectEddies:
    def test_a_gaussian_bump(self) -> None:
        ssh = 0.2 * bump(grid(), -50.0, 37.0, 80 * KM)
        eddies = detect_eddies(one_map(ssh))
        assert eddies.sizes["event"] == 1 and int(eddies["polarity"][0]) == 1
        np.testing.assert_allclose(eddies["centroid_lon"], -50.0, atol=0.02)
        np.testing.assert_allclose(eddies["centroid_lat"], 37.0, atol=0.02)
        # the 1 cm contour is the last above the flat sea: r = L √(2 ln(A / 0.01))
        radius = 80 * KM * np.sqrt(2.0 * np.log(20.0))
        np.testing.assert_allclose(eddies["radius"], radius, rtol=0.03)
        np.testing.assert_allclose(eddies["intensity_max"], 0.19, atol=0.001)

    def test_a_high_and_a_low_side_by_side(self) -> None:
        ds = grid()
        high, low = bump(ds, -52.0, 37.0, 70 * KM), bump(ds, -49.0, 37.0, 70 * KM)
        eddies = detect_eddies(one_map(0.3 * high - 0.2 * low))
        by = eddies.isel(event=np.argsort(eddies["centroid_lon"].values))
        assert by["polarity"].values.tolist() == [1, -1]
        np.testing.assert_allclose(by["centroid_lon"], [-52.0, -49.0], atol=0.4)
        np.testing.assert_allclose(by["intensity_max"], [0.3, -0.2], atol=0.02)

    def test_the_contour_ends_where_two_eddies_meet(self) -> None:
        ds = grid()
        pair = bump(ds, -52.0, 37.0, 80 * KM) + bump(ds, -49.0, 37.0, 80 * KM)
        eddies = detect_eddies(one_map(0.2 * pair))
        assert eddies.sizes["event"] == 2
        # the saddle halfway, 0.2 · 2 exp(−d² / 2 L²)
        half = great_circle_distance(-50.5, 37.0, -49.0, 37.0)
        saddle = 0.4 * np.exp(-0.5 * (half / (80 * KM)) ** 2)
        np.testing.assert_allclose(eddies["intensity_max"], 0.2 - saddle, atol=0.011)

    def test_a_third_eddy_does_not_take_over_two_that_met(self) -> None:
        ds = grid()
        pair = bump(ds, -53.0, 37.0, 80 * KM) + bump(ds, -50.5, 37.0, 80 * KM)
        third = bump(ds, -47.0, 37.0, 80 * KM)
        eddies = detect_eddies(one_map(0.2 * pair + 0.15 * third))
        centres = np.sort(eddies["centroid_lon"].values)
        np.testing.assert_allclose(centres, [-53.0, -50.5, -47.0], atol=0.3)

    def test_a_ripple_does_not_split_an_eddy(self) -> None:
        ds = grid()
        ripple = 0.004 * np.cos(2.0 * np.pi * ds["lon"] / 0.75)
        smooth = 0.2 * bump(ds, -50.0, 37.0, 150 * KM)
        assert detect_eddies(one_map(smooth + ripple), min_amplitude=0.02).sizes == (
            detect_eddies(one_map(smooth), min_amplitude=0.02).sizes
        )
        eddies = detect_eddies(one_map(smooth + ripple), min_amplitude=0.02)
        assert eddies.sizes["event"] == 1 and float(eddies["radius"][0]) > 200 * KM

    @pytest.mark.parametrize("level", np.arange(0.0, 0.01, 0.002))
    def test_a_ripple_on_the_summit(self, level: float) -> None:
        # two peaks 1 mm above the saddle between them, at any place among contours
        ds = grid()
        ssh = 0.2 * bump(ds, -50.0, 37.0, 110 * KM)
        row = abs(ds["lat"] - 37.0) < 0.01
        for shift, value in ((-0.25, 0.2), (0.0, 0.199), (0.25, 0.2)):
            ssh = ssh.where(~(row & (abs(ds["lon"] + 50.0 - shift) < 0.01)), value)
        eddies = detect_eddies(one_map(ssh + level))
        assert eddies.sizes["event"] == 1
        np.testing.assert_allclose(eddies["intensity_max"], 0.195, atol=0.006)

    def test_a_band_round_the_globe_is_no_eddy(self) -> None:
        ds = xr.Dataset(
            coords={"lat": np.arange(-30.0, 31.0, 2.0), "lon": np.arange(0, 360.0, 2)}
        )
        ridge = 0.5 * np.exp(-((ds["lat"] / 8.0) ** 2)) * xr.ones_like(ds["lon"])
        assert detect_eddies(one_map(ridge)).sizes["event"] == 0

    def test_the_coast_and_the_edge_open_a_contour(self) -> None:
        ssh = 0.2 * bump(grid(), -50.0, 37.0, 80 * KM)
        whole = float(detect_eddies(one_map(ssh))["radius"][0])
        for cut in (ssh.where(ssh["lon"] < -48.5), ssh.sel(lon=slice(None, -48.5))):
            eddies = detect_eddies(one_map(cut))
            assert eddies.sizes["event"] == 1
            assert float(eddies["radius"][0]) < 0.8 * whole
            # the last contour stays within the distance to the coast
            reach = great_circle_distance(-50.0, 37.0, -48.5, 37.0)
            assert float(eddies["radius"][0]) < reach
        assert detect_eddies(one_map(ssh * np.nan)).sizes["event"] == 0

    def test_an_eddy_on_the_dateline(self) -> None:
        ds = xr.Dataset(
            coords={"lat": np.arange(-40.0, -20.0), "lon": np.arange(-180.0, 180.0)}
        )
        ssh = -0.3 * bump(ds, 179.5, -30.0, 200 * KM)
        eddies = detect_eddies(one_map(ssh))
        assert eddies.sizes["event"] == 1 and int(eddies["polarity"][0]) == -1
        # -180.5 and 179.5 are the same meridian
        assert abs(float(eddies["centroid_lon"][0]) % 360.0 - 179.5) < 0.05

    def test_moving_eddies_keep_their_labels(self) -> None:
        ds = grid(n_time=12)
        days = []
        for t in range(12):
            west = 0.2 * bump(ds, -46.0 - 0.1 * t, 34.0, 70 * KM)
            brief = 0.2 * bump(ds, -55.0, 41.0, 70 * KM) * (4 <= t < 7)
            days.append(west - brief)
        ssh = xr.concat(days, ds["time"]).assign_attrs(units="m").to_dataset(name="ssh")
        eddies = detect_eddies(ssh)
        assert set(eddies) == SCHEMA | {"radius"}
        assert eddies["polarity"].values.tolist() == [1, -1]
        lived = eddies["duration"].values / np.timedelta64(1, "D")
        assert lived.tolist() == [12.0, 3.0]
        track = eddies["centroid_lon"].isel(event=0)
        np.testing.assert_allclose(track, -46.0 - 0.1 * np.arange(12), atol=0.03)
        assert eddies["intensity_max"].attrs["units"] == "m"
        for lifetime in ("7D", 7):
            long = detect_eddies(ssh, min_lifetime=lifetime)
            assert long["polarity"].values.tolist() == [1]
        only = detect_eddies(ssh, min_lifetime=4, min_radius=1000 * KM)
        assert only.sizes["event"] == 0
        assert match_objects(eddies, eddies)["pred"].values.tolist() == [1, 2]

    def test_the_largest_radius(self) -> None:
        ssh = one_map(0.2 * bump(grid(), -50.0, 37.0, 80 * KM))
        eddies = detect_eddies(ssh, max_radius=100 * KM)
        assert 80 * KM < float(eddies["radius"][0]) <= 100 * KM

    def test_every_eddy_of_a_random_sea_is_one_closed_region(self) -> None:
        ds = grid()
        rng = np.random.default_rng(0)
        noise = rng.normal(size=(ds.sizes["lat"], ds.sizes["lon"]))
        smooth = ndimage.gaussian_filter(noise, 3.0)
        ssh = xr.DataArray(0.1 * smooth / smooth.std(), ds.drop_vars("time").coords)
        eddies = detect_eddies(one_map(ssh))
        assert eddies.sizes["event"] > 10
        assert {-1, 1} == set(eddies["polarity"].values.tolist())
        assert (abs(eddies["intensity_max"]) >= 0.01).all()
        assert (np.sign(eddies["intensity_mean"]) == eddies["polarity"]).all()
        label = eddies["label"].values
        assert not label[[0, -1]].any() and not label[:, [0, -1]].any()
        for event in range(1, eddies.sizes["event"] + 1):
            _, n = ndimage.label(label == event, np.ones((3, 3)))
            assert n == 1

    def test_the_operator_and_bad_arguments(self) -> None:
        ds = one_map(0.2 * bump(grid(), -50.0, 37.0, 80 * KM))
        op = DetectEddies(min_radius=10 * KM)
        xr.testing.assert_identical(op(ds.chunk()), detect_eddies(ds))
        again = DetectEddies(**json.loads(json.dumps(op.get_config())))
        assert again.get_config() == op.get_config()
        with pytest.raises(ValueError, match="must be 'closed_contour'"):
            detect_eddies(ds, method="okubo_weiss")
        with pytest.raises(ValueError, match="must be positive heights"):
            detect_eddies(ds, interval=0.0)


def front(ds: xr.Dataset, angle: float, width: float) -> xr.DataArray:
    """4 K across a front through (−50° E, 37° N) that runs ``angle`` from east."""
    x = EARTH_RADIUS * np.deg2rad(ds["lon"] + 50.0) * np.cos(np.deg2rad(37.0))
    y = EARTH_RADIUS * np.deg2rad(ds["lat"] - 37.0)
    turn = np.deg2rad(angle)
    across = y * np.cos(turn) - x * np.sin(turn)
    return (18.0 - 2.0 * np.tanh(across / width)).transpose("lat", "lon")


class TestDetectFronts:
    @pytest.mark.parametrize("angle", [0.0, 30.0, 90.0, 135.0])
    def test_the_direction_and_strength_of_a_front(self, angle: float) -> None:
        ds = front(grid(), angle, 60 * KM).to_dataset(name="sst")
        fronts = detect_fronts(ds, variable="sst", gradient_threshold=1.5e-5)
        assert fronts.sizes["event"] == 1
        # across the grid's box the metres of a degree of longitude change by 7 %
        turn = (float(fronts["orientation"][0]) - angle + 90.0) % 180.0 - 90.0
        assert abs(turn) < 3.0
        # ΔT / 2 w = 2 K / 60 km in the middle, less what two cells smooth away
        np.testing.assert_allclose(fronts["intensity_max"], 2.0 / 60e3, rtol=0.12)
        assert fronts.attrs["variable"] == "sst_gradient"

    def test_a_linear_gradient_is_one_front_across_it(self) -> None:
        ds = grid()
        sst = (20.0 - 0.8 * (ds["lat"] - 37.0)) * xr.ones_like(ds["lon"])
        ds = sst.transpose("lat", "lon").to_dataset(name="sst")
        fronts = detect_fronts(ds, variable="sst", gradient_threshold=7e-6)
        np.testing.assert_allclose(fronts["orientation"] % 180.0, 0.0, atol=1e-6)
        expected = 0.8 / (EARTH_RADIUS * np.deg2rad(1.0))
        np.testing.assert_allclose(fronts["intensity_mean"], expected, rtol=1e-6)
        assert (
            detect_fronts(ds, variable="sst", gradient_threshold=8e-6).sizes["event"]
            == 0
        )

    def test_short_fronts_are_left_out(self) -> None:
        ds = grid()
        long = front(ds, 0.0, 40 * KM).where(ds["lon"] < -45.0)
        spot = 2.0 * bump(ds, -42.0, 37.0, 50 * KM)
        sst = long.fillna(18.0 + spot).where(abs(ds["lon"] + 45.0) > 0.6)
        ds = sst.transpose("lat", "lon").to_dataset(name="sst")
        every = detect_fronts(ds, variable="sst", gradient_threshold=2e-5)
        assert every.sizes["event"] == 2
        kept = detect_fronts(
            ds, variable="sst", gradient_threshold=2e-5, min_length=500 * KM
        )
        assert kept.sizes["event"] == 1
        # from −59.75° to −45.75°, the cells with a centred difference
        length = great_circle_distance(-59.75, 37.0, -45.75, 37.0)
        np.testing.assert_allclose(kept["length"], length, rtol=0.05)

    def test_the_default_threshold_and_time(self) -> None:
        ds = grid(n_time=5)
        days = [front(ds, 0.0, 60 * KM).shift(lat=t) for t in range(5)]
        sst = xr.concat(days, ds["time"]).to_dataset(name="sst")
        fronts = detect_fronts(sst, variable="sst")
        assert set(fronts) == SCHEMA | {"length", "orientation"}
        assert fronts.sizes["event"] == 1
        assert fronts["duration"].values[0] == np.timedelta64(5, "D")
        lat = fronts["centroid_lat"].isel(event=0)
        np.testing.assert_allclose(lat.diff("time"), 0.25, atol=0.05)
        op = DetectFronts(variable="sst")
        xr.testing.assert_identical(op(sst.chunk()), fronts)
        assert json.dumps(op.get_config())

    def test_a_front_across_the_dateline_has_one_length(self) -> None:
        ds = xr.Dataset(
            coords={"lat": np.arange(-10.0, 11.0), "lon": np.arange(0.0, 360.0)}
        )
        near = abs((ds["lon"] + 180.0) % 360.0 - 180.0) < 20.0
        sst = np.tanh(ds["lat"] / 2.0) * near.where(near)
        ds = sst.transpose("lat", "lon").to_dataset(name="sst")
        fronts = detect_fronts(ds, variable="sst", gradient_threshold=3e-6)
        assert fronts.sizes["event"] == 1
        # the 39 columns less the two next to nothing
        np.testing.assert_allclose(
            fronts["length"], EARTH_RADIUS * np.deg2rad(36.0), rtol=0.03
        )

    @pytest.mark.parametrize(("west", "east"), [(40, 160), (40, 230), (300, 520)])
    def test_the_length_of_a_long_zonal_front(self, west: int, east: int) -> None:
        ds = xr.Dataset(
            coords={"lat": np.arange(-60.0, -39.0), "lon": np.arange(0.0, 360.0)}
        )
        inside = (ds["lon"] - west) % 360.0 <= east - west
        sst = np.tanh((ds["lat"] + 50.0) / 2.0) * inside.where(inside)
        ds = sst.transpose("lat", "lon").to_dataset(name="sst")
        fronts = detect_fronts(ds, variable="sst", gradient_threshold=3e-6)
        assert fronts.sizes["event"] == 1
        # the first and the last column have no centred difference
        length = EARTH_RADIUS * np.cos(np.deg2rad(50.0)) * np.deg2rad(east - west - 2)
        np.testing.assert_allclose(fronts["length"], length, rtol=0.01)

    def test_a_flat_field_has_no_front(self) -> None:
        ds = grid()
        step = xr.where(ds["lat"] > 37.0, 12.0, 10.0) * xr.ones_like(ds["lon"])
        fronts = detect_fronts(step.to_dataset(name="sst"), variable="sst")
        assert fronts.sizes["event"] == 1
        assert int((fronts["label"] > 0).any("lon").sum()) == 2
        flat = detect_fronts((0.0 * step).to_dataset(name="sst"), variable="sst")
        assert flat.sizes["event"] == 0
