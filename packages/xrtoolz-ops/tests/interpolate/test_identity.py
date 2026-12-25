"""The identity of the operators that sample onto held coordinates."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import xarray as xr
from pipekit_ops import Sequential, pipeline_hash

from xrops.interpolate import (
    AlongTrack,
    Bin2D,
    Grid,
    GriddataToGrid,
    Histogram2D,
    IDWToGrid,
    KDEToGrid,
    PointsToGrid,
    RegridLike,
    SampleAtPoints,
)


def _track(shift: float = 0.0, **data: float) -> xr.Dataset:
    time = np.datetime64("2020-01-01", "ns") + np.arange(3) * np.timedelta64(1, "s")
    return xr.Dataset(
        {
            "lat": ("points", np.array([40.0, 41.0, 42.0]) + shift),
            "lon": ("points", np.array([-60.0, -59.5, -59.0])),
            **{name: ("points", np.full(3, value)) for name, value in data.items()},
        },
        coords={"time": ("points", time)},
    )


def _grid(shift: float = 0.0, **data: float) -> xr.Dataset:
    lat, lon = np.arange(4.0) + shift, np.arange(5.0)
    return xr.Dataset(
        {name: (("lat", "lon"), np.full((4, 5), v)) for name, v in data.items()},
        coords={"lat": lat, "lon": lon},
    )


CASES = [(AlongTrack, _track), (SampleAtPoints, _track), (RegridLike, _grid)]


@pytest.mark.parametrize(("operator", "held"), CASES)
def test_places_change_the_hash_and_data_do_not(operator, held) -> None:
    today = pipeline_hash(operator(held(ssh=1.0)))

    assert pipeline_hash(operator(held(ssh=1.0))) == today
    assert pipeline_hash(operator(held(ssh=2.0))) == today
    assert pipeline_hash(operator(held(shift=0.5, ssh=1.0))) != today


@pytest.mark.parametrize(
    "operator",
    [Bin2D, GriddataToGrid, Histogram2D, IDWToGrid, KDEToGrid, PointsToGrid],
)
def test_the_grid_the_points_are_put_on_changes_the_hash(operator) -> None:
    first, again, shifted = (
        operator(Grid(lon=np.arange(5.0), lat=np.arange(4.0) + shift))
        for shift in (0.0, 0.0, 0.5)
    )
    assert pipeline_hash(first) == pipeline_hash(again)
    assert pipeline_hash(first) != pipeline_hash(shifted)


def test_a_pipeline_sees_the_track_inside_it() -> None:
    first, second = (Sequential([AlongTrack(_track(s))]) for s in (0.0, 0.5))
    assert pipeline_hash(first) != pipeline_hash(second)


def test_a_coordinate_carried_along_the_track_changes_the_hash() -> None:
    first, second = (
        AlongTrack(_track().assign_coords(cycle=("points", [n, n, n]))) for n in (1, 2)
    )
    assert pipeline_hash(first) != pipeline_hash(second)


def test_labels_held_as_objects_are_told_apart() -> None:
    first, second, again = (
        RegridLike(
            xr.Dataset(coords={"lat": [0.0], "lon": [0.0], "name": name}).assign_coords(
                station=("lat", np.array([name], dtype=object))
            )
        )
        for name in ("a", "b", "a")
    )
    assert pipeline_hash(first) != pipeline_hash(second)
    assert pipeline_hash(first) == pipeline_hash(again)


def test_a_data_array_target_has_the_same_places_as_its_dataset() -> None:
    grid = _grid(ssh=1.0)
    assert pipeline_hash(RegridLike(grid["ssh"])) == pipeline_hash(RegridLike(grid))


def test_a_missing_name_is_left_to_the_call() -> None:
    op = AlongTrack(_track().drop_vars("lat"))
    assert "lat" not in op.fingerprint()


def test_a_lazy_track_is_read_once_and_hashes_like_a_loaded_one() -> None:
    dask_array = pytest.importorskip("dask.array")
    dask = pytest.importorskip("dask")
    reads = []

    def read() -> np.ndarray:
        reads.append(1)
        return _track()["lat"].values

    lazy = dask_array.from_delayed(dask.delayed(read)(), shape=(3,), dtype=np.float64)
    op = AlongTrack(_track().assign(lat=("points", lazy)))

    assert pipeline_hash(op) == pipeline_hash(op) == pipeline_hash(AlongTrack(_track()))
    assert len(reads) == 1


def test_the_hash_is_the_same_in_a_new_process() -> None:
    code = (
        "import numpy as np, xarray as xr\n"
        "from pipekit_ops import pipeline_hash\n"
        "from xrops.interpolate import AlongTrack\n"
        "track = xr.Dataset({'lat': ('points', np.array([40.0, 41.0]))})\n"
        "print(pipeline_hash(AlongTrack(track, coords=('lat',))))\n"
    )
    hashes = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for seed in ("1", "2")
    }
    track = xr.Dataset({"lat": ("points", np.array([40.0, 41.0]))})
    assert hashes == {pipeline_hash(AlongTrack(track, coords=("lat",)))}
