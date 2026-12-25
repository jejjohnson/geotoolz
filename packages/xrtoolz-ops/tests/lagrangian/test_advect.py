"""Particle advection and the transport diagnostics (geotoolz #698, #699).

The numbers are tracerax's and diagnostix's, tested there. These tests check
what xrops adds: names, units, times, the coast, the edges and the regions.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pipekit_ops
import pytest
import regionmask
import xarray as xr
from geophysix.earth import SPHERE

from xrops.lagrangian import (
    FTLE,
    AdvectParticles,
    ConnectivityMatrix,
    PairDispersion,
    ResidenceTime,
    advect_particles,
    advect_releases,
    connectivity_matrix,
    ftle,
    make_trajectory,
    pair_dispersion,
    residence_time,
    seed_particles,
    validate_trajectory,
)


pytest.importorskip("tracerax")

#: Metres per degree along a meridian of the sphere.
DEGREE = np.deg2rad(1.0) * float(SPHERE.semi_major)
START = np.datetime64("2020-01-01", "ns")


def _flow(u, v, *, lat, lon, days: int | None = None) -> xr.Dataset:
    """(u, v) from functions of (lon, lat), steady or repeated once a day."""
    x, y = np.meshgrid(lon, lat)
    ds = xr.Dataset(
        {
            "u": (("lat", "lon"), np.broadcast_to(u(x, y), x.shape).astype(float)),
            "v": (("lat", "lon"), np.broadcast_to(v(x, y), x.shape).astype(float)),
        },
        coords={"lat": lat, "lon": lon},
    )
    if days is None:
        return ds
    times = START + np.arange(days) * np.timedelta64(1, "D")
    return ds.expand_dims(time=times)


def _at(ds: xr.Dataset, lon, lat) -> xr.Dataset:
    return seed_particles(ds, strategy="explicit", lon=lon, lat=lat, time=START)


@pytest.fixture
def northward() -> xr.Dataset:
    """1 m/s northward for three days, over 6° of latitude."""
    return _flow(
        lambda x, y: 0.0,
        lambda x, y: 1.0,
        lat=np.arange(-3.0, 4.0),
        lon=np.arange(-3.0, 4.0),
        days=3,
    )


@pytest.mark.parametrize("method", ["rk4", "rk2"])
def test_a_uniform_current_moves_particles_by_its_speed(northward, method) -> None:
    out = validate_trajectory(
        advect_particles(
            northward, _at(northward, [0.0, 1.0], [0.0, -1.0]), dt="6h", method=method
        )
    )
    # as many steps as fit in the two days of the data
    assert dict(out.sizes) == {"particle": 2, "time": 9}
    assert out.time.values[-1] == START + np.timedelta64(2, "D")
    moved = out.lat.isel(time=-1) - out.lat.isel(time=0)
    # a Heun step is off by θ²/6 of itself, with θ = 0.0034 the arc it turns
    np.testing.assert_allclose(moved, 2 * 86400 / DEGREE, rtol=3e-6)
    np.testing.assert_allclose(out.lon.isel(time=-1), [0.0, 1.0], atol=1e-10)
    assert out.lifetime_steps.values.tolist() == [8, 8]


def test_rk4_closes_an_orbit_better_than_rk2() -> None:
    # solid-body turn about (0, 0) in one day, close enough to the equator
    omega = 2 * np.pi / 86400
    grid = np.linspace(-0.5, 0.5, 11)
    ds = _flow(
        lambda x, y: -omega * y * DEGREE,
        lambda x, y: omega * x * DEGREE,
        lat=grid,
        lon=grid,
    )
    start = _at(ds, [0.1], [0.0])
    error = {}
    for method in ("rk4", "rk2"):
        end = advect_particles(ds, start, dt="2h", steps=12, method=method).isel(
            time=-1
        )
        error[method] = float(np.hypot(end.lon - 0.1, end.lat)[0])
    # local errors (ωΔt)⁵/120 and (ωΔt)³/6 of the radius 0.1°, over 12 steps
    assert error["rk4"] < 1e-3 < 1e-2 < error["rk2"]


def test_a_backward_run_returns_to_the_release(northward) -> None:
    out = advect_particles(northward, _at(northward, [0.5], [0.0]), dt="6h")
    back = advect_particles(northward, out, dt="-6h")
    assert back.time.values[-1] == START
    np.testing.assert_allclose(back.lat.values[0, ::-1], out.lat.values[0], atol=1e-10)


def test_a_particle_that_leaves_is_nan_from_then_on(northward) -> None:
    out = advect_particles(northward, _at(northward, [0.0, 0.0], [0.0, 2.5]), dt="6h")
    assert out.lifetime_steps.values.tolist() == [8, 2]
    gone = np.isnan(out.lat.values[1])
    assert gone.tolist() == [False] * 3 + [True] * 6
    # a run that starts from it keeps it out
    more = advect_particles(northward, out, dt="-6h", steps=1)
    assert np.isnan(more.lat.values[1]).all() and more.lifetime_steps[1] == 0


def test_land_is_left_out_of_the_mean_and_stops_a_particle_inside() -> None:
    lon = np.arange(6.0)
    ds = _flow(
        lambda x, y: 1.0, lambda x, y: 0.0, lat=np.array([-1.0, 0.0, 1.0]), lon=lon
    )
    ds = ds.where(ds.lon < 3.0)
    out = advect_particles(ds, _at(ds, [1.5, 4.5], [0.0, 0.0]), dt="6h", steps=12)
    # half a cell from the coast it still moves at 1 m/s, and it stops on land
    step = 6 * 3600 / DEGREE
    known = np.isfinite(out.lon.values[0])
    np.testing.assert_allclose(
        out.lon.values[0][known], 1.5 + step * np.arange(known.sum()), rtol=1e-8
    )
    assert 2.5 < np.nanmax(out.lon.values[0]) < 3.0 + step
    assert out.lifetime_steps[1] == 0


@pytest.mark.parametrize("west", [0.0, -180.0])
def test_a_global_grid_has_no_seam(west) -> None:
    lon = west + np.arange(0.0, 360.0, 10.0)
    ds = _flow(
        lambda x, y: 20.0, lambda x, y: 0.0, lat=np.array([-10.0, 0.0, 10.0]), lon=lon
    )
    out = advect_particles(ds, _at(ds, [west + 355.0], [0.0]), dt="6h", steps=8)
    assert out.lifetime_steps[0] == 8
    total = 20.0 * 2 * 86400 / DEGREE
    np.testing.assert_allclose(out.lon[0, -1], west + 355.0 + total - 360.0, atol=1e-5)


def test_errors_name_the_argument(northward) -> None:
    seeds = _at(northward, [0.0], [0.0])
    with pytest.raises(ValueError, match="leaves the times"):
        advect_particles(northward, seeds, dt="1D", steps=3)
    with pytest.raises(ValueError, match="no step of"):
        advect_particles(northward, seeds, dt="-1h")
    with pytest.raises(ValueError, match="give steps="):
        advect_particles(northward.isel(time=0, drop=True), seeds)
    with pytest.raises(ValueError, match="steps must be"):
        advect_particles(northward, seeds, steps=0)
    with pytest.raises(ValueError, match="other than 0"):
        advect_particles(northward, seeds, dt="0h")
    with pytest.raises(ValueError, match="method must be"):
        advect_particles(northward, seeds, method="rk5")
    with pytest.raises(KeyError, match="uo"):
        advect_particles(northward, seeds, u_var="uo")
    with pytest.raises(ValueError, match="select one depth"):
        advect_particles(northward.expand_dims(depth=[0.0]), seeds)
    with pytest.raises(ValueError, match="not a trajectory"):
        advect_particles(northward, northward)


# --- several releases ---


@pytest.fixture
def buoys() -> xr.Dataset:
    """Three tracks over three days: one with a gap, one near the edges."""
    lon = np.array([[0.0, 0.5, 1.0], [-1.0, np.nan, -0.5], [-2.9, 0.0, 2.9]])
    lat = np.array([[0.0, 0.5, -1.0], [1.0, np.nan, 0.0], [0.0, -1.0, 0.0]])
    return make_trajectory(
        lon,
        lat,
        time=START + np.arange(3) * np.timedelta64(1, "D"),
        particle_id=[7, 3, 5],
    )


def _swirl(days: int) -> xr.Dataset:
    """A current that varies in space and from day to day."""
    grid = np.arange(-3.0, 4.0)
    ds = _flow(
        lambda x, y: np.cos(y), lambda x, y: np.sin(x), lat=grid, lon=grid, days=days
    )
    return ds * (1.0 + 0.3 * np.arange(days))[:, None, None]


# each pair has the missing buoy, and the one that leaves by an edge
@pytest.mark.parametrize(("dt", "pair"), [("3h", [1, 2]), ("-3h", [0, 1])])
def test_releases_are_the_runs_one_by_one(buoys, dt, pair) -> None:
    ds = _swirl(5).assign_coords(time=START + np.arange(-1, 4) * np.timedelta64(1, "D"))
    starts = buoys.isel(time=pair)
    # every run compiles: Heun's step has half the reads of rk4
    found = advect_releases(ds, starts, dt=dt, steps=8, method="rk2")
    assert len(found) == 2
    for i, track in enumerate(found):
        alone = advect_particles(
            ds, starts.isel(time=[i]), dt=dt, steps=8, method="rk2"
        )
        # the clocks start at other times, so only the rounding differs
        xr.testing.assert_allclose(track, alone, rtol=0.0, atol=1e-12)
        assert track.time.values[0] == starts.time.values[i]
    assert np.isnan(found[pair.index(1)].lon[1]).all()
    assert min(int(track.lifetime_steps[2]) for track in found) < 8


def test_a_release_may_not_outlast_the_velocity(buoys) -> None:
    ds = _swirl(3)
    # the last release is on the last day of the data
    with pytest.raises(ValueError, match="covers 0 s to 21600 s from the release"):
        advect_releases(ds, buoys, dt="6h", steps=1)
    assert len(advect_releases(ds, buoys.isel(time=[0, 1]), dt="6h", steps=4)) == 2
    with pytest.raises(ValueError, match="steps must be"):
        advect_releases(ds, buoys, steps=0)
    with pytest.raises(ValueError, match="no time to release"):
        advect_releases(ds, buoys.isel(time=[]), steps=1)


def test_a_release_may_end_on_the_last_sample_to_rounding(buoys) -> None:
    # 7294.965 + 6 × 4.856 rounds past 7324.101 s
    later = START + np.array([0, 7_294_965], "timedelta64[ms]")
    end = START + np.array([0, 7_324_101], "timedelta64[ms]")
    starts = buoys.isel(time=[0, 0]).assign_coords(time=later.astype("M8[ns]"))
    ds = _swirl(2).assign_coords(time=end.astype("M8[ns]"))
    last = advect_releases(ds, starts, dt="4856ms", steps=6)[-1]
    assert last.time.values[-1] == ds.time.values[-1] and last.lifetime_steps[0] == 6


# --- diagnostics ---


def test_pair_dispersion_is_the_squared_separation() -> None:
    lat = np.array([[0.0, 0.0], [1.0, 2.0], [0.0, np.nan]])
    tracks = make_trajectory(
        np.zeros_like(lat), lat, time=START + np.arange(2) * np.timedelta64(1, "D")
    )
    one = pair_dispersion(tracks, pairs=[[0, 1]])
    np.testing.assert_allclose(one, np.array([1.0, 4.0]) * DEGREE**2, rtol=1e-6)
    assert one.attrs["units"] == "m2"
    # every pair: (1 + 0 + 1) / 3 first, then only the pair that is known
    np.testing.assert_allclose(
        pair_dispersion(tracks), np.array([2 / 3, 4.0]) * DEGREE**2, rtol=1e-6
    )
    with pytest.raises(ValueError, match="at least two"):
        pair_dispersion(tracks.isel(particle=[0]))


@pytest.fixture
def tracks() -> xr.Dataset:
    """Three particles, a day apart: one stays, one crosses, one leaves."""
    lon = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 2.0], [2.0, 1.0, 9.0]])
    return make_trajectory(
        lon, np.zeros_like(lon), time=START + np.arange(3) * np.timedelta64(1, "D")
    )


@pytest.fixture
def halves() -> xr.DataArray:
    """Cells of 1°: region 3 for lon < 1.5 and region 7 beyond."""
    lat, lon = [1.0, 0.0, -1.0], np.arange(-1.0, 4.0)
    return xr.DataArray(
        np.where(np.broadcast_to(lon, (3, 5)) < 1.5, 3, 7),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )


def test_residence_time_in_labelled_regions(tracks, halves) -> None:
    out = residence_time(tracks, regions=halves)
    assert out.region.values.tolist() == ["region_3", "region_7"]
    np.testing.assert_allclose(out / 86400, [[2, 0], [1, 1], [1, 0]])
    assert out.attrs["units"] == "s"
    # the same tracks and regions on longitudes from 0 to 360
    far = tracks.assign(lon=(tracks.lon + 360).assign_attrs(tracks.lon.attrs))
    np.testing.assert_allclose(residence_time(far, regions=halves), out)


def test_the_times_of_a_residence_go_one_way(tracks, halves) -> None:
    backward = tracks.isel(time=slice(None, None, -1))
    out = residence_time(backward, regions=halves)
    # an interval counts where it ends: the last particle now comes in from outside
    np.testing.assert_allclose(out.sum("region") / 86400, [2, 2, 2])
    with pytest.raises(ValueError, match="in order"):
        residence_time(tracks.isel(time=[0, 2, 1]), regions=halves)


def test_connectivity_at_the_end_and_on_the_way(tracks, halves) -> None:
    end = connectivity_matrix(tracks, regions=halves)
    np.testing.assert_allclose(end, [[0.5, 0.5], [0.0, 0.0]])
    assert end.dims == ("source", "target")
    visited = connectivity_matrix(tracks, regions=halves, visited=True)
    np.testing.assert_allclose(visited, [[1.0, 0.5], [1.0, 0.0]])
    nobody = connectivity_matrix(
        tracks.isel(particle=[0]),
        regions={"west": halves == 3, "east": halves == 7},
    )
    assert nobody.source.values.tolist() == ["west", "east"]
    assert np.isnan(nobody.sel(source="east")).all()


def test_a_drifter_seen_after_a_gap_is_a_visit_but_no_residence(halves) -> None:
    lon = np.array([[0.0, np.nan, 3.0]])
    track = make_trajectory(
        lon, 0.0 * lon, time=START + np.arange(3) * np.timedelta64(1, "D")
    )
    visited = connectivity_matrix(track, regions=halves, visited=True)
    np.testing.assert_allclose(visited[0], [0.0, 1.0])
    # where it was during the gap is unknown, so no time is counted
    np.testing.assert_allclose(residence_time(track, regions=halves), 0.0)


def test_regionmask_regions_need_the_cells(tracks, halves) -> None:
    west = np.array([[-2, -2], [1.4, -2], [1.4, 2], [-2, 2]])
    regions = regionmask.Regions([west], names=["Alboran"])
    with pytest.raises(ValueError, match="grid="):
        residence_time(tracks, regions=regions)
    out = residence_time(tracks, regions=regions, grid=halves.to_dataset(name="m"))
    np.testing.assert_allclose(out.sel(region="Alboran") / 86400, [2, 1, 1])
    with pytest.raises(ValueError, match="label no cell"):
        residence_time(tracks, regions=xr.full_like(halves, -1))


def test_ftle_of_a_strain_is_its_rate() -> None:
    # u = s x, v = −s y near the equator: neighbours part at the rate s
    rate = 0.5 / 86400
    grid = np.linspace(-1.0, 1.0, 21)
    ds = _flow(
        lambda x, y: rate * x * DEGREE,
        lambda x, y: -rate * y * DEGREE,
        lat=grid,
        lon=grid,
    )
    seeds = _at(ds, [0.05, 0.12, 0.95], [0.03, -0.07, 0.0])
    out = ftle(ds, seeds, integration_time="2D")
    np.testing.assert_allclose(out[:2], rate, rtol=1e-3)
    assert np.isnan(out[2])  # it leaves the grid
    assert out.attrs["units"] == "s-1" and out.lon.values[0] == 0.05
    with pytest.raises(ValueError, match="must divide"):
        ftle(ds, seeds, integration_time="90min")


def test_a_backward_ftle_sees_the_same_strain(northward) -> None:
    # v grows northward at 1e-6 s⁻¹: forward it pulls neighbours apart, backward
    # it pushes them together, and those along x keep their distance
    ds = northward.assign(v=northward.v * northward.lat * DEGREE * 1e-6)
    late = _at(ds, [0.0], [0.0]).assign_coords(time=ds.time[-1:].values)
    back = ftle(ds, late, integration_time="-2D")
    np.testing.assert_allclose(back, 0.0, atol=1e-9)


# --- operators ---


def _again(op):
    """The operator rebuilt from its config, through JSON."""
    return type(op)(**json.loads(json.dumps(op.get_config())))


def test_the_advection_operator_is_the_function(northward) -> None:
    seeds = _at(northward, [0.0, 0.5], [0.0, 0.0])
    xr.testing.assert_identical(
        _again(AdvectParticles(dt="6h", steps=2))(northward, seeds),
        advect_particles(northward, seeds, dt="6h", steps=2),
    )


def test_the_ftle_operator_is_the_function(northward) -> None:
    seeds = _at(northward, [0.0, 0.5], [0.0, 0.0])
    xr.testing.assert_identical(
        _again(FTLE(integration_time="6h", dt="3h"))(northward, seeds),
        ftle(northward, seeds, integration_time="6h", dt="3h"),
    )


def test_the_track_operators_are_the_functions(tracks, halves) -> None:
    xr.testing.assert_identical(
        _again(PairDispersion(pairs=[[0, 1]]))(tracks),
        pair_dispersion(tracks, pairs=[[0, 1]]),
    )
    xr.testing.assert_identical(
        ResidenceTime(regions=halves)(tracks), residence_time(tracks, regions=halves)
    )
    matrix = ConnectivityMatrix(regions=halves, visited=True)
    xr.testing.assert_identical(
        matrix(tracks), connectivity_matrix(tracks, regions=halves, visited=True)
    )
    assert json.loads(json.dumps(matrix.get_config()))["visited"] is True
    # the regions are not in the config, so loading one is refused
    for op in (matrix, ResidenceTime(regions=halves)):
        with pytest.raises(RuntimeError, match="forbid_in_yaml"):
            pipekit_ops.loads(pipekit_ops.dumps(op))


def test_without_tracerax_the_error_names_the_extra(northward, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "tracerax.advect", None)
    with pytest.raises(ImportError, match=r"xrtoolz-ops\[lagrangian\]"):
        advect_particles(northward, _at(northward, [0.0], [0.0]))


def test_importing_the_family_brings_no_jax() -> None:
    code = "import sys, xrops.lagrangian; print('jax' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"
