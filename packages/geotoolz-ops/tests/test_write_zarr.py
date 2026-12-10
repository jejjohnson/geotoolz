"""`io.WriteZarr` writes the CF group `GeoArray.to_xarray` builds (#667, design D7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from geoarray import GeoArray
from pipekit_ops import Operator

from geoops import io


xr = pytest.importorskip("xarray")
zarr = pytest.importorskip("zarr")

UTM = (10.0, 0.0, 500000.0, 0.0, -10.0, 4000000.0)
LONLAT = (0.25, 0.0, -10.0, 0.0, -0.25, 45.0)
DIMS = {2: "y x", 3: "band y x", 4: "time band y x"}


def _carrier(shape: tuple[int, ...], transform: Any, crs: str, fill: Any = -9999.0):
    values = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    return GeoArray(values, transform, crs, fill_value=fill, dims=DIMS[len(shape)])


def _read(store: Any, group: str | None = None) -> GeoArray:
    ds = xr.open_zarr(store, group=group, consolidated=False)
    return GeoArray.from_xarray(ds["values"])


def _assert_same_grid(back: GeoArray, gt: GeoArray) -> None:
    np.testing.assert_array_equal(np.asarray(back), np.asarray(gt))
    assert back.dims == gt.dims
    assert back.crs == gt.crs
    np.testing.assert_allclose(back.transform, gt.transform, rtol=0, atol=1e-9)
    assert back.fill_value == gt.fill_value


@pytest.mark.parametrize("ndim", [2, 3, 4])
@pytest.mark.parametrize(
    ("transform", "crs"), [(UTM, "EPSG:32631"), (LONLAT, "EPSG:4326")]
)
def test_round_trip_through_from_xarray(
    tmp_path: Path, ndim: int, transform: Any, crs: str
) -> None:
    gt = _carrier((2, 3, 4, 5)[-ndim:], transform, crs)
    store = str(tmp_path / "out.zarr")
    io.WriteZarr(store=store, group="products/mf/S2A")(gt)
    _assert_same_grid(_read(store, "products/mf/S2A"), gt)


def test_spatial_ref_is_a_coordinate_the_variable_points_at(tmp_path: Path) -> None:
    gt = _carrier((2, 3, 4), UTM, "EPSG:32631")
    store = str(tmp_path / "out.zarr")
    io.WriteZarr(store=store)(gt)

    ds = xr.open_zarr(store, consolidated=False)
    assert "spatial_ref" in ds.coords
    assert "spatial_ref" not in ds.data_vars
    assert list(ds.data_vars) == ["values"]
    assert ds["values"].dims == ("band", "y", "x")
    assert ds["values"].attrs["grid_mapping"] == "spatial_ref"
    attrs = ds.coords["spatial_ref"].attrs
    assert attrs["GeoTransform"] == "500000.0 10.0 0.0 4000000.0 0.0 -10.0"
    assert "crs_wkt" in attrs
    # No group attributes of the old convention.
    assert not {"crs", "transform"} & set(zarr.open_group(store, mode="r").attrs)


def test_a_store_object_is_written_as_it_is() -> None:
    store = zarr.storage.MemoryStore()
    gt = _carrier((2, 3, 4), UTM, "EPSG:32631", fill=np.nan)
    io.WriteZarr(store=store, group="scene")(gt)
    back = _read(store, "scene")
    np.testing.assert_array_equal(np.asarray(back), np.asarray(gt))
    assert back.crs == gt.crs
    np.testing.assert_allclose(back.transform, gt.transform, rtol=0, atol=1e-9)
    assert np.isnan(back.fill_value)


def test_chunks_give_the_requested_chunk_shape(tmp_path: Path) -> None:
    gt = _carrier((2, 3, 4, 5), UTM, "EPSG:32631")
    store = str(tmp_path / "cube.zarr")
    io.WriteZarr(store=store, chunks={"time": 1, "band": 1, "y": 2})(gt)
    assert zarr.open_group(store, mode="r")["values"].chunks == (1, 1, 2, 5)


def test_a_second_group_leaves_the_first_intact(tmp_path: Path) -> None:
    first = _carrier((2, 3, 4), UTM, "EPSG:32631")
    second = _carrier((1, 6, 7), LONLAT, "EPSG:4326", fill=-1.0)
    store = str(tmp_path / "out.zarr")
    io.WriteZarr(store=store, group="a")(first)
    io.WriteZarr(store=store, group="b", chunks={"y": 2, "x": 2})(second)

    _assert_same_grid(_read(store, "a"), first)
    _assert_same_grid(_read(store, "b"), second)
    assert zarr.open_group(store, mode="r")["b/values"].chunks == (1, 2, 2)


def test_writing_a_group_again_replaces_it(tmp_path: Path) -> None:
    store = str(tmp_path / "out.zarr")
    io.WriteZarr(store=store, group="a")(_carrier((2, 3, 4), UTM, "EPSG:32631"))
    io.WriteZarr(store=store, group="keep")(_carrier((1, 2, 2), UTM, "EPSG:32631"))
    other = _carrier((1, 5, 6), LONLAT, "EPSG:4326")
    io.WriteZarr(store=store, group="a")(other)
    _assert_same_grid(_read(store, "a"), other)
    assert _read(store, "keep").shape == (1, 2, 2)


def test_writing_the_root_again_keeps_the_groups(tmp_path: Path) -> None:
    store = str(tmp_path / "out.zarr")
    io.WriteZarr(store=store, group="g")(_carrier((1, 2, 2), UTM, "EPSG:32631"))
    io.WriteZarr(store=store)(_carrier((2, 3, 4), UTM, "EPSG:32631"))
    other = _carrier((1, 5, 6), LONLAT, "EPSG:4326")
    io.WriteZarr(store=store)(other)
    _assert_same_grid(_read(store), other)
    assert _read(store, "g").shape == (1, 2, 2)


def test_a_slash_group_is_the_root_and_keeps_the_groups(tmp_path: Path) -> None:
    store = str(tmp_path / "out.zarr")
    io.WriteZarr(store=store, group="g")(_carrier((1, 2, 2), UTM, "EPSG:32631"))
    gt = _carrier((2, 3, 4), UTM, "EPSG:32631")
    io.WriteZarr(store=store, group="/")(gt)
    _assert_same_grid(_read(store), gt)
    assert _read(store, "g").shape == (1, 2, 2)


def test_a_root_rewrite_leaves_no_coordinate_of_the_last_one(tmp_path: Path) -> None:
    from geoarray.coords import SpectralAxis

    store = str(tmp_path / "out.zarr")
    base = _carrier((2, 3, 4), UTM, "EPSG:32631")
    labelled = base.with_data(
        np.asarray(base),
        coords=(SpectralAxis(("red", "nir"), wavelength_nm=(665.0, 842.0)),),
    )
    io.WriteZarr(store=store)(labelled)
    plain = _carrier((2, 3, 4), UTM, "EPSG:32631")
    io.WriteZarr(store=store)(plain)
    ds = xr.open_zarr(store, consolidated=False)
    assert "band" not in ds.coords and "wavelength" not in ds.coords
    assert _read(store).coords == ()


def test_the_shared_writer_refuses_arrays_on_two_grids() -> None:
    from geoops.io._src.cf import write_cf_group
    from geoops.io._src.errors import GeoToolzIOError

    a = _carrier((1, 2, 2), UTM, "EPSG:32631")
    b = _carrier((1, 2, 2), LONLAT, "EPSG:4326")
    with pytest.raises(GeoToolzIOError, match="one grid"):
        write_cf_group(
            zarr.storage.MemoryStore(), "g", {"a": a, "b": b}, feature="WriteZarr"
        )


def test_rejects_a_batched_carrier(tmp_path: Path) -> None:
    store = tmp_path / "bad.zarr"
    invalid = GeoArray(
        np.zeros((1, 1, 1, 1, 1), dtype=np.uint8),
        np.asarray([UTM], dtype=np.float64),
        "EPSG:32631",
        dims="batch time band y x",
    )
    with pytest.raises(io.GeoToolzIOError, match="2D to 4D"):
        io.WriteZarr(store=str(store))(invalid)
    assert not store.exists()


def test_config_keeps_a_uri_and_leaves_a_store_object_out() -> None:
    op = io.WriteZarr(store="out.zarr", group="g", chunks={"y": 16})
    state = json.loads(json.dumps(op.state, allow_nan=False))
    assert Operator.from_state(state).get_config() == op.get_config()

    runtime = io.WriteZarr(store=zarr.storage.MemoryStore(), group="g")
    state = json.loads(json.dumps(runtime.state, allow_nan=False))
    assert state["config"]["store"] is None
    with pytest.raises(TypeError, match="runtime store object"):
        Operator.from_state(state)
