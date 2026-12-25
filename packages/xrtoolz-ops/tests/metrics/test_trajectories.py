"""The scores of trajectories against reference ones (geotoolz #700)."""

from __future__ import annotations

import json

import numpy as np
import pipekit_ops
import pytest
import xarray as xr
from geophysix.earth import SPHERE

from xrops import Operator, metrics
from xrops.lagrangian import advect_particles, make_trajectory


START = np.datetime64("2020-01-01", "ns")
DAY = np.timedelta64(1, "D")
#: The length of a degree of latitude [m].
DEGREE = np.deg2rad(SPHERE.semi_major)


def _tracks(lon, lat, *, ids=None, start: int = 0) -> xr.Dataset:
    lon, lat = np.broadcast_arrays(np.asarray(lon, float), np.asarray(lat, float))
    time = START + (start + np.arange(lon.shape[1])) * DAY
    return make_trajectory(lon.copy(), lat.copy(), time=time, particle_id=ids)


@pytest.fixture
def ref() -> xr.Dataset:
    """Three drifters going 1° north a day along three meridians, from 0° N."""
    return _tracks([[0.0] * 4, [1.0] * 4, [2.0] * 4], np.arange(4.0))


@pytest.fixture
def pred() -> xr.Dataset:
    """Particle p goes (p + 1)·0.5° north a day, so particle 1 is perfect."""
    speed = np.array([[0.5], [1.0], [1.5]])
    return _tracks([[0.0] * 4, [1.0] * 4, [2.0] * 4], speed * np.arange(4.0))


@pytest.fixture
def halves() -> xr.DataArray:
    """Cells of 1°: region 0 south of 1.5° N and region 1 beyond."""
    lat, lon = np.arange(-1.0, 7.0), np.arange(-1.0, 4.0)
    return xr.DataArray(
        np.broadcast_to((lat[:, None] > 1.5).astype(int), (8, 5)),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )


# --- distances ---


def test_separation_is_the_great_circle_distance(pred, ref) -> None:
    out = metrics.separation_distance(pred, ref)
    half = 0.5 * np.arange(4.0) * DEGREE
    np.testing.assert_allclose(out, [half, np.zeros(4), half], rtol=1e-9, atol=1e-6)
    assert out.dims == ("particle", "time")
    assert out.attrs["units"] == "m"


def test_a_degree_of_longitude_shrinks_with_latitude() -> None:
    at_60 = metrics.separation_distance(
        _tracks([[0.0, 0.01]], 60.0), _tracks([[0.0, 0.0]], 60.0)
    )
    assert float(at_60[0, 1]) == pytest.approx(0.005 * DEGREE, rel=1e-6)


def test_the_date_line_is_no_distance() -> None:
    out = metrics.separation_distance(_tracks([[180.0]], 0.0), _tracks([[-180.0]], 0.0))
    assert float(out[0, 0]) == pytest.approx(0.0, abs=1e-6)


def test_rmse_reduces_over_the_dims_asked_for(pred, ref) -> None:
    distance = metrics.separation_distance(pred, ref).values
    both = metrics.trajectory_rmse(pred, ref)
    assert both.dims == ()
    assert float(both) == pytest.approx(np.sqrt((distance**2).mean()))
    curve = metrics.trajectory_rmse(pred, ref, dims="particle")
    np.testing.assert_allclose(curve, np.sqrt((distance**2).mean(axis=0)))
    each = metrics.trajectory_rmse(pred, ref, dims=["time"])
    np.testing.assert_allclose(each, np.sqrt((distance**2).mean(axis=1)))
    with pytest.raises(ValueError, match="dims must be"):
        metrics.trajectory_rmse(pred, ref, dims="lon")


def test_endpoint_is_the_last_common_time(pred, ref) -> None:
    out = metrics.endpoint_error(pred, ref)
    np.testing.assert_allclose(
        out, [1.5 * DEGREE, 0.0, 1.5 * DEGREE], rtol=1e-9, atol=1e-6
    )
    shorter = metrics.endpoint_error(pred, ref.isel(time=slice(0, 3)))
    assert shorter.time.values == START + 2 * DAY
    assert float(shorter[0]) == pytest.approx(DEGREE)


def test_cumulative_separation_and_skill(pred, ref) -> None:
    s = metrics.cumulative_separation(pred, ref)
    # ∑ d = 0.5 (1 + 2 + 3)° and ∑ l = (1 + 2 + 3)°
    np.testing.assert_allclose(s, [0.5, 0.0, 0.5], atol=1e-9)
    np.testing.assert_allclose(
        metrics.trajectory_skill(pred, ref), [0.5, 1.0, 0.5], atol=1e-9
    )
    np.testing.assert_allclose(
        metrics.trajectory_skill(pred, ref, tolerance=0.4), [0, 1, 0], atol=1e-9
    )


# --- which positions are compared ---


def test_particles_are_matched_by_id_in_the_order_of_the_reference(pred, ref) -> None:
    ref = ref.assign_coords(particle_id=("particle", [10, 20, 30]))
    shuffled = pred.assign_coords(particle_id=("particle", [10, 20, 30])).isel(
        particle=[2, 0]
    )
    out = metrics.separation_distance(shuffled, ref)
    assert out.particle_id.values.tolist() == [10, 30]
    np.testing.assert_allclose(
        out,
        metrics.separation_distance(
            pred, ref.assign_coords(particle_id=pred.particle_id)
        )
        .isel(particle=[0, 2])
        .values,
    )


def test_the_same_ids_need_not_be_unique(pred, ref) -> None:
    same = ("particle", [7, 7, 8])
    pred, ref = (ds.assign_coords(particle_id=same) for ds in (pred, ref))
    assert metrics.endpoint_error(pred, ref).sizes == {"particle": 3}
    with pytest.raises(ValueError, match="not unique"):
        metrics.endpoint_error(pred.isel(particle=[0, 1]), ref)


def test_only_common_times_count(pred, ref) -> None:
    out = metrics.separation_distance(pred.isel(time=[1, 3]), ref)
    np.testing.assert_array_equal(out.time, START + np.array([1, 3]) * DAY)


def test_nothing_in_common_is_an_error(pred, ref) -> None:
    other = ref.assign_coords(particle_id=("particle", [10, 11, 12]))
    with pytest.raises(ValueError, match="share no particle_id"):
        metrics.separation_distance(pred, other)
    later = ref.assign_coords(time=ref.time + 100 * DAY)
    with pytest.raises(ValueError, match="share no time"):
        metrics.separation_distance(pred, later)
    with pytest.raises(ValueError, match="not a trajectory"):
        metrics.separation_distance(pred, ref.drop_vars("lat"))


def test_a_drifter_that_stops_reporting_is_left_out(pred, ref) -> None:
    gone = ref.copy(deep=True)
    gone["lon"][0, 2:] = gone["lat"][0, 2:] = np.nan
    assert np.isnan(metrics.endpoint_error(pred, gone)[0])
    each = metrics.trajectory_rmse(pred, gone, dims="time")
    assert float(each[0]) == pytest.approx(np.sqrt(0.125) * DEGREE)
    assert float(metrics.cumulative_separation(pred, gone)[0]) == pytest.approx(0.5)


# --- the map ---


def test_map_puts_each_distance_where_the_reference_is(pred, ref) -> None:
    bins = {"lon_bins": [-0.5, 0.5, 2.5], "lat_bins": [0.5, 1.5, 2.5]}
    out = metrics.endpoint_error_map(pred, ref, horizons=["1D", "2D"], **bins)
    assert out["endpoint_error"].dims == ("horizon", "lat_bin", "lon_bin")
    # day 1 at 1° N: particle 0 in the west box, 1 and 2 in the east one
    np.testing.assert_allclose(
        out["endpoint_error"][0], np.array([[0.5, 0.25], [np.nan] * 2]) * DEGREE
    )
    np.testing.assert_allclose(
        out["endpoint_error"][1], np.array([[np.nan] * 2, [1.0, 0.5]]) * DEGREE
    )
    np.testing.assert_array_equal(out["count"][0], [[1, 2], [0, 0]])
    rmse = metrics.endpoint_error_map(
        pred, ref, horizons=["1D"], statistic="rmse", **bins
    )
    assert float(rmse["endpoint_error"][0, 0, 1]) == pytest.approx(
        np.sqrt(0.125) * DEGREE
    )


def test_map_takes_the_last_time_by_default(pred, ref) -> None:
    bins = {"lon_bins": [-1.0, 3.0], "lat_bins": [2.5, 3.5]}
    out = metrics.endpoint_error_map(pred, ref, **bins)
    assert out.horizon.values.tolist() == [3 * 86400 * 10**9]
    assert float(out["endpoint_error"].squeeze()) == pytest.approx(DEGREE)


def test_map_errors(pred, ref) -> None:
    bins = {"lon_bins": [-1.0, 3.0], "lat_bins": [2.5, 3.5]}
    with pytest.raises(ValueError, match="12:00:00"):
        metrics.endpoint_error_map(pred, ref, horizons=["1D", "12h"], **bins)
    with pytest.raises(ValueError, match="statistic must be"):
        metrics.endpoint_error_map(pred, ref, statistic="max", **bins)


# --- transport ---


def test_dispersion_error_is_positive_when_particles_spread_too_much(pred, ref) -> None:
    pairs = [[0, 2]]
    wide = metrics.dispersion_error(pred, ref, pairs=pairs)
    assert float(wide) > 0
    assert float(metrics.dispersion_error(ref, pred, pairs=pairs)) == -float(wide)
    # on one meridian: D² = t² against 0, over t = 0..3
    apart = metrics.dispersion_error(
        _tracks(0.0, [np.arange(4.0), np.zeros(4)]), _tracks(0.0, np.zeros((2, 4)))
    )
    assert float(apart) == pytest.approx(np.mean([0, 1, 4, 9]) * DEGREE**2, rel=1e-6)


def test_dispersion_counts_the_same_pairs_on_both_sides(ref) -> None:
    lost = ref.copy(deep=True)
    lost["lon"][2, 1:] = lost["lat"][2, 1:] = np.nan
    assert float(metrics.dispersion_error(lost, ref)) == 0.0


def test_residence_time_error_by_region(pred, ref, halves) -> None:
    out = metrics.residence_time_error(pred, ref, regions=halves)
    # days in (south, north): the reference (1, 2), the slow one (2, 1), the fast
    # one (0, 3), so both are a day off in each half and the perfect one is not
    assert out.dims == ("region",)
    np.testing.assert_allclose(out, 2 / 3 * 86400)
    assert out.attrs["units"] == "s"


def test_the_gap_of_a_drifter_is_no_residence_error(ref, halves) -> None:
    gone = ref.copy(deep=True)
    gone["lon"][0, 2:] = gone["lat"][0, 2:] = np.nan
    np.testing.assert_array_equal(
        metrics.residence_time_error(ref, gone, regions=halves), 0.0
    )
    assert float(metrics.connectivity_error(ref, gone, regions=halves)) == 0.0
    # but a particle that is lost while its drifter goes on is one
    lost = metrics.residence_time_error(gone, ref, regions=halves)
    np.testing.assert_allclose(lost.sel(region="region_1"), 2 * 86400 / 3)


def test_connectivity_error_is_the_frobenius_norm(ref, halves) -> None:
    # all end in the north, against one of three that stays
    stay = ref.copy(deep=True)
    stay["lat"][0] = 0.0
    out = metrics.connectivity_error(stay, ref, regions=halves)
    assert float(out) == pytest.approx(np.sqrt(2) / 3)


# --- the operators ---


def _operators(halves: xr.DataArray) -> list[Operator]:
    return [
        metrics.SeparationDistance(),
        metrics.CumulativeSeparation(),
        metrics.TrajectoryRMSE(),
        metrics.EndpointError(),
        metrics.EndpointErrorMap(lon_bins=[-1, 3], lat_bins=[-1, 4], horizons=["1D"]),
        metrics.DispersionError(),
        metrics.ResidenceTimeError(regions=halves),
        metrics.ConnectivityError(regions=halves, visited=True),
    ]


def test_identical_trajectories_score_zero(ref, halves) -> None:
    for operator in _operators(halves):
        out = operator(ref, ref)
        out = out["endpoint_error"] if isinstance(out, xr.Dataset) else out
        assert out.notnull().all(), operator
        np.testing.assert_allclose(out, 0.0, atol=1e-6, err_msg=str(operator))
    np.testing.assert_allclose(metrics.TrajectorySkill()(ref, ref), 1.0)


def test_the_operators_run_in_a_graph(pred, ref, halves) -> None:
    for operator in [*_operators(halves), metrics.TrajectorySkill(tolerance=2.0)]:
        first, second = pipekit_ops.Input("pred"), pipekit_ops.Input("ref")
        graph = pipekit_ops.Graph(
            inputs={"pred": first, "ref": second},
            outputs={"score": operator(first, second)},
        )
        xr.testing.assert_identical(
            graph(pred=pred, ref=ref)["score"], operator(pred, ref)
        )


def test_the_configs_are_json_and_rebuild(pred, ref, halves) -> None:
    for operator in [*_operators(halves), metrics.DispersionError(pairs=[[0, 1]])]:
        config = json.loads(json.dumps(operator.get_config()))
        if operator.forbid_in_yaml:
            continue
        xr.testing.assert_identical(
            type(operator)(**config)(pred, ref), operator(pred, ref)
        )


def test_a_run_seeded_on_drifters_is_scored_against_them(ref) -> None:
    # 1° north a day is what the drifters do
    speed = DEGREE / 86400
    grid = {"lat": np.arange(-1.0, 6.0), "lon": np.arange(-1.0, 4.0)}
    flow = xr.Dataset(
        {
            "u": (("lat", "lon"), np.zeros((7, 5))),
            "v": (("lat", "lon"), np.full((7, 5), speed)),
        },
        coords=grid,
    )
    drifters = ref.assign_coords(particle_id=("particle", [300, 100, 200]))
    tracks = advect_particles(flow, drifters.isel(time=[0]), dt="6h", steps=12)
    out = metrics.EndpointError()(tracks, drifters)
    assert out.particle_id.values.tolist() == [300, 100, 200]
    np.testing.assert_allclose(out, 0.0, atol=1.0)
