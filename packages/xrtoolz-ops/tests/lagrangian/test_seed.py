"""The trajectory schema and the seeding strategies (geotoolz #697)."""

from __future__ import annotations

import json

import numpy as np
import pipekit_ops
import pytest
import xarray as xr

from xrops.lagrangian import (
    SeedParticles,
    make_trajectory,
    seed_particles,
    validate_trajectory,
)


@pytest.fixture
def ds() -> xr.Dataset:
    return xr.Dataset(
        coords={
            "time": np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]"),
            "lat": [37.0, 36.0, 35.0],
            "lon": [-5.0, -4.0, -3.0, -2.0],
        }
    )


@pytest.fixture
def region(ds: xr.Dataset) -> xr.DataArray:
    return ((ds.lat > 35.5) & (ds.lon < -3.5)).transpose("lat", "lon")


def test_grid_takes_the_nodes_or_a_spacing(ds: xr.Dataset) -> None:
    nodes = validate_trajectory(seed_particles(ds))
    assert dict(nodes.sizes) == {"particle": 12, "time": 1}
    assert nodes.time.values[0] == ds.time.values[0]
    fine = seed_particles(ds, spacing=0.1)
    # 31 longitudes and 21 latitudes: both ends are kept
    assert fine.sizes["particle"] == 31 * 21
    assert float(fine.lon.max()) == pytest.approx(-2.0)
    assert float(fine.lat.min()) == 35.0


def test_region_keeps_the_true_cells(ds: xr.Dataset, region: xr.DataArray) -> None:
    seeds = validate_trajectory(
        seed_particles(ds, strategy="region", region=region, time="2020-01-02")
    )
    points = set(zip(seeds.lon.values[:, 0], seeds.lat.values[:, 0], strict=True))
    assert points == {(-5.0, 37.0), (-4.0, 37.0), (-5.0, 36.0), (-4.0, 36.0)}
    assert seeds.time.values[0] == np.datetime64("2020-01-02")
    fine = seed_particles(ds, strategy="region", region=region, spacing=0.4)
    assert float(fine.lon.max()) < -3.5
    assert float(fine.lat.min()) > 35.5


def test_region_on_wrapped_longitudes(ds: xr.Dataset) -> None:
    mask = xr.DataArray(
        [[True, False, False, True]],
        dims=("lat", "lon"),
        coords={"lat": [36.0], "lon": [0.0, 90.0, 180.0, -90.0]},
    )
    seeds = seed_particles(ds, strategy="region", region=mask)
    assert seeds.lon.values[:, 0].tolist() == [0.0, -90.0]


def test_explicit_points_keep_their_order(ds: xr.Dataset) -> None:
    seeds = validate_trajectory(
        seed_particles(ds, strategy="explicit", lon=[-3.0, -4.5], lat=[36.0, 35.2])
    )
    assert seeds.lon.values[:, 0].tolist() == [-3.0, -4.5]
    assert seeds.particle_id.values.tolist() == [0, 1]


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"strategy": "ring"}, ValueError, "must be one of"),
        ({"strategy": "explicit", "lon": [0.0]}, ValueError, "both lon= and lat="),
        ({"lon": [0.0], "lat": [0.0]}, ValueError, "both lon= and lat="),
        ({"strategy": "region"}, ValueError, "needs region="),
        ({"spacing": 0.0}, ValueError, "positive"),
        (
            {"strategy": "region", "region": xr.DataArray([1, 2])},
            TypeError,
            "boolean",
        ),
        (
            {"strategy": "explicit", "lon": [0.0, 1.0], "lat": [0.0]},
            ValueError,
            "one length",
        ),
    ],
)
def test_bad_arguments(ds: xr.Dataset, kwargs, error, match) -> None:
    with pytest.raises(error, match=match):
        seed_particles(ds, **kwargs)


def test_no_release_time_and_no_seed_left(ds: xr.Dataset, region) -> None:
    with pytest.raises(ValueError, match="release time="):
        seed_particles(ds.drop_vars("time"))
    with pytest.raises(ValueError, match="no particle"):
        seed_particles(ds, strategy="region", region=region & False)


def test_the_operator_is_the_function(ds: xr.Dataset, region) -> None:
    xr.testing.assert_identical(
        SeedParticles(spacing=0.5)(ds), seed_particles(ds, spacing=0.5)
    )
    explicit = SeedParticles(strategy="explicit", lon=[-4.0], lat=[36.0], time="2020")
    again = SeedParticles(**json.loads(json.dumps(explicit.get_config())))
    xr.testing.assert_identical(again(ds), explicit(ds))
    masked = SeedParticles(strategy="region", region=region)
    assert masked.get_config()["region"]["dims"] == ["lat", "lon"]
    # a config names the mask and does not hold it, so loading one is refused
    with pytest.raises(TypeError, match="boolean"):
        pipekit_ops.loads(pipekit_ops.dumps(masked))
    with pytest.raises(ValueError, match="needs region="):
        SeedParticles(strategy="region")


def test_the_validator_names_every_problem() -> None:
    good = make_trajectory(
        np.zeros((2, 1)), np.zeros((2, 1)), time=np.array(["2020"], "datetime64[ns]")
    )
    assert validate_trajectory(good) is good
    # another sampled variable, and another dim order, are fine
    validate_trajectory(good.assign(sst=good.lon * 0).transpose("time", "particle"))
    # and so are unsigned ids, as drifter files may have, which keep their values
    ids = np.array([1, 2**64 - 1], dtype="uint64")
    drifters = validate_trajectory(
        make_trajectory(good.lon, good.lat, time=good.time, particle_id=ids)
    )
    assert drifters.particle_id.values.tolist() == ids.tolist()
    bad = good.drop_vars(["lat", "particle_id"])
    bad["lon"].attrs["units"] = "m"
    bad.attrs.clear()
    with pytest.raises(ValueError) as info:
        validate_trajectory(bad)
    for part in ("'lat'", "'particle_id'", "units='degrees_east'", "featureType"):
        assert part in str(info.value)
    with pytest.raises(ValueError, match="datetime64"):
        validate_trajectory(good.assign_coords(time=[0.0]))
    with pytest.raises(ValueError, match="must have the dims"):
        validate_trajectory(good.assign(lon=good.lon.isel(time=0, drop=True)))
    with pytest.raises(TypeError, match="DataArray"):
        validate_trajectory(good.lon)
