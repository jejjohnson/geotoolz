"""Relaxation weights from the coast, the open sides and the observations."""

from __future__ import annotations

import gridax
import numpy as np
import pytest
import xarray as xr

from xrops.ocn import ComputeWeightMap, compute_weight_map


PLANE = {"dims": ("x", "y"), "geometry": "cartesian"}


@pytest.fixture
def plane() -> xr.Dataset:
    """10 km cells, with land in the two western columns."""
    wet = np.ones((12, 30), dtype="int8")
    wet[:, :2] = 0
    return xr.Dataset(
        {"mask": (("y", "x"), wet)},
        coords={"x": 10e3 * np.arange(30.0), "y": 10e3 * np.arange(12.0)},
    )


@pytest.fixture
def sphere() -> xr.Dataset:
    """1° cells round the globe, with land on the first meridian, north first."""
    wet = np.ones((21, 360), dtype="int8")
    wet[:, 0] = 0
    return xr.Dataset(
        {"mask": (("lat", "lon"), wet)},
        coords={"lat": np.arange(10.0, -10.5, -1.0), "lon": np.arange(0.0, 360.0)},
    )


@pytest.mark.parametrize("profile", ["linear", "cosine", "tanh"])
def test_the_weight_falls_from_the_coast(plane, profile):
    w = compute_weight_map(
        plane, "distance_to_coast", width_km=100.0, profile=profile, **PLANE
    )
    assert w.name == "weight" and w.dims == ("y", "x")
    assert (w[:, :2] == 1.0).all()
    row = w.values[5]
    # the land ends at column 1, so column 11 is 100 km away
    assert (row[11:] == 0.0).all()
    assert (np.diff(row[1:12]) < 0.0).all()
    s = np.arange(1, 10) / 10
    expected = {
        "linear": 1 - s,
        "cosine": 0.5 * (1 + np.cos(np.pi * s)),
        "tanh": 1 - np.tanh(3 * s) / np.tanh(3),
    }[profile]
    np.testing.assert_allclose(row[2:11], expected, atol=1e-12)


def test_the_distance_wraps_round_the_globe(sphere):
    w = compute_weight_map(
        sphere, "distance_to_coast", width_km=1000.0, profile="linear"
    )
    equator = w.sel(lat=0.0)
    # one degree is 111.2 km
    np.testing.assert_allclose(equator.sel(lon=[2, 358]), 1 - 0.2224, atol=1e-4)
    # a degree of longitude is shorter at 10°
    assert float(w.sel(lat=10.0, lon=5.0)) > float(equator.sel(lon=5.0))


def test_no_land_and_dask(plane):
    kind = ("distance_to_coast",)
    sea = plane.assign(mask=xr.ones_like(plane["mask"]))
    assert (compute_weight_map(sea, *kind, width_km=50.0, **PLANE) == 0).all()
    pytest.importorskip("dask")
    xr.testing.assert_identical(
        compute_weight_map(plane.chunk(x=7), *kind, width_km=100.0, **PLANE),
        compute_weight_map(plane, *kind, width_km=100.0, **PLANE),
    )


def test_open_sides_are_gridax_sponges(plane):
    w = compute_weight_map(
        plane,
        "open_boundary",
        sides=("south", "east"),
        width_cells=5,
        profile="linear",
        **PLANE,
    )
    sponge = gridax.make_sponge((12, 30), 5, walls=((True, False), (False, True)))
    np.testing.assert_array_equal(w, 1.0 - sponge)
    assert (w[0] == 1.0).all() and (w[:, -1] == 1.0).all()
    assert float(w[-1, 0]) == 0.0


def test_south_is_south_when_latitude_falls(sphere):
    w = compute_weight_map(sphere, "open_boundary", sides=("south",), width_cells=5)
    assert (w.sel(lat=-10.0) == 1.0).all()
    assert (w.sel(lat=10.0) == 0.0).all()


def test_the_density_of_observations():
    pytest.importorskip("sklearn")
    grid = xr.Dataset(coords={"lat": np.arange(30.0, 50.0), "lon": np.arange(-30.0, 0)})
    track = xr.Dataset(
        {"ssh": ("time", np.zeros(200))},
        coords={
            "lat": ("time", np.linspace(31.0, 48.0, 200)),
            "lon": ("time", np.full(200, -15.0)),
        },
    )
    w = compute_weight_map(track, "observation_density", grid=grid, radius_km=200.0)
    assert w.dims == ("lat", "lon")
    assert float(w.max()) == 1.0 and float(w.min()) >= 0.0
    middle = w.sel(lat=40.0)
    assert float(middle.idxmax("lon")) == -15.0
    # across a long line of points the smoothed density is the Gaussian itself:
    # 3° of longitude at 40°N is 255.5 km
    expected = np.exp(-0.5 * (255.5 / 200.0) ** 2)
    ratio = float(middle.sel(lon=-12.0) / middle.sel(lon=-15.0))
    assert ratio == pytest.approx(expected, rel=0.01)

    # the same on the 2-D coordinates of a basin bundle
    lat, lon = xr.broadcast(grid["lat"], grid["lon"])
    bundle = xr.Dataset(
        coords={"lat": (("y", "x"), lat.values), "lon": (("y", "x"), lon.values)}
    )
    on_plane = compute_weight_map(
        track, "observation_density", grid=bundle, radius_km=200.0
    )
    assert on_plane.dims == ("y", "x")
    np.testing.assert_array_equal(on_plane, w)

    build = ComputeWeightMap("observation_density", radius_km=200.0)
    xr.testing.assert_identical(build(track, grid), w)

    # a track in the Pacific says nothing here
    far = track.assign_coords(lon=track["lon"] + 180.0)
    none = compute_weight_map(far, "observation_density", grid=grid, radius_km=200.0)
    assert (none == 0.0).all()


def test_the_operator_is_the_function(plane):
    options = {"width_km": 80.0, "profile": "tanh", **PLANE}
    build = ComputeWeightMap("distance_to_coast", **options)
    xr.testing.assert_identical(
        build(plane), compute_weight_map(plane, "distance_to_coast", **options)
    )


def test_errors_say_what_is_missing(plane):
    with pytest.raises(ValueError, match="kind must be"):
        compute_weight_map(plane, "sponge")
    with pytest.raises(ValueError, match="positive width_km"):
        compute_weight_map(plane, "distance_to_coast", **PLANE)
    with pytest.raises(ValueError, match="positive width_cells"):
        compute_weight_map(plane, "open_boundary", width_cells=0, **PLANE)
    with pytest.raises(ValueError, match="top"):
        compute_weight_map(
            plane, "open_boundary", width_cells=3, sides=("top",), **PLANE
        )
    with pytest.raises(ValueError, match="grid="):
        compute_weight_map(plane, "observation_density", radius_km=50.0)
    with pytest.raises(ValueError, match="profile"):
        compute_weight_map(
            plane, "distance_to_coast", width_km=9.0, profile="cubic", **PLANE
        )
