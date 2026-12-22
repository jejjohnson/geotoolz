"""`load_tree`: one node per row, on the row's own pixels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geoarray
import numpy as np
import pandas as pd
import pytest
import shapely
from geoarray import GeoArray

from geocatalog import GeoSlice
from geocatalog.backends import IcechunkGeoCatalog, InMemoryGeoCatalog
from geocatalog.build import (
    CollectionSchema,
    build_raster_catalog,
    create_collection,
)
from tests.conftest import catalog_from_rows, needs_icechunk, needs_xarray


pytestmark = needs_xarray

WHEN = pd.Timestamp("2026-06-03T17:45:21")
ROW = {"kind": "scene", "start_time": WHEN, "end_time": WHEN}
JUNE = pd.Interval(
    pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-30"), closed="both"
)


def scene(seed: int, epsg: int, east: float, res: float = 20.0) -> GeoArray:
    """A (2, 60, 50) uint16 scene with 65535 as nodata, near 102.1 W, 32 N."""
    data = np.random.default_rng(seed).integers(0, 9999, (2, 60, 50), "uint16")
    data[:, :3, :3] = 65535
    transform = (res, 0.0, east, 0.0, -res, 3_550_000.0)
    return GeoArray(data, transform, epsg, fill_value=65535, dims="band y x")


A = scene(0, 32613, 772_000.0)
B = scene(1, 32614, 206_000.0, res=30.0)


def box(bounds: Any = (-103.0, 31.0, -101.0, 33.0), crs: str = "EPSG:4326") -> GeoSlice:
    return GeoSlice(bounds=bounds, interval=JUNE, resolution=(1.0, 1.0), crs=crs)


def load(catalog: Any, slice_: GeoSlice) -> dict[str, GeoArray]:
    from geocatalog.load import load_tree

    tree = geoarray.from_datatree(load_tree(catalog, slice_))
    return {path: carriers["values"] for path, carriers in tree.items()}


def assert_same(actual: GeoArray, expected: GeoArray) -> None:
    np.testing.assert_array_equal(actual.data, expected.data)
    assert actual.data.dtype == expected.data.dtype
    assert actual.grid == expected.grid
    assert actual.fill_value == expected.fill_value
    assert actual.dims == expected.dims


@pytest.fixture
def catalog(tmp_path: Path) -> IcechunkGeoCatalog:
    uri = str(tmp_path / "scenes.icechunk")
    create_collection(uri, CollectionSchema(cell_degrees=1.0))
    opened = IcechunkGeoCatalog.open(uri)
    with opened.transaction(message="two scenes") as txn:
        txn.put("scenes/a", A, ROW)
        txn.put("products/mf/b", B, {**ROW, "kind": "product"})
    return opened.at("main")


@needs_icechunk
def test_each_node_equals_its_scene(
    catalog: IcechunkGeoCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate C1: bit for bit, on two UTM grids, opening the repository once."""
    import geocloud.icechunk

    opened = []
    open_repo = geocloud.icechunk.open_repo
    monkeypatch.setattr(
        geocloud.icechunk,
        "open_repo",
        lambda uri, **kwargs: opened.append(uri) or open_repo(uri, **kwargs),
    )
    nodes = load(catalog, box())
    assert opened == [catalog.uri]
    assert sorted(nodes) == ["/a", "/mf/b"]
    assert_same(nodes["/a"], A)
    assert_same(nodes["/mf/b"], B)


@needs_icechunk
def test_a_node_is_the_crop_that_covers_the_box(catalog: IcechunkGeoCatalog) -> None:
    # Rows 10 to 19 and columns 20 to 24 of A, the box ending inside pixels.
    west, north = 772_000.0 + 20 * 20, 3_550_000.0 - 10 * 20
    nodes = load(
        catalog, box((west + 5, north - 195, west + 95, north - 5), "EPSG:32613")
    )
    assert_same(nodes["/a"], geoarray.crop(A, (10, 20), (10, 5)))


@needs_icechunk
@pytest.mark.parametrize(
    ("transform", "epsg"),
    [
        ((0.3, 0.0, 772_000.1, 0.0, -0.3, 3_550_000.1), 32613),
        ((1e-5, 0.0, -102.1, 0.0, -1e-5, 32.0), 4326),
    ],
)
def test_a_crop_of_fine_pixels(
    catalog: IcechunkGeoCatalog, transform: tuple[float, ...], epsg: int
) -> None:
    fine = GeoArray(A.data, transform, epsg, fill_value=65535, dims="band y x")
    with catalog.transaction(message="fine") as txn:
        txn.put("scenes/fine", fine, ROW)
    window = geoarray.crop(fine, (7, 11), (13, 17))
    nodes = load(catalog.at("main"), box(window.bounds, f"EPSG:{epsg}"))
    assert_same(nodes["/fine"], window)


@needs_icechunk
@pytest.mark.parametrize(
    "bounds", [(-180, -90, 180, 90), (-180, 0, -60, 80), (-103, -80, 170, 85)]
)
def test_a_box_much_larger_than_the_scene_keeps_all_of_it(
    catalog: IcechunkGeoCatalog, bounds: tuple[float, ...]
) -> None:
    nodes = load(catalog, box(bounds))
    assert_same(nodes["/a"], A)
    assert_same(nodes["/mf/b"], B)


@needs_icechunk
def test_scenes_and_boxes_across_the_antimeridian(catalog: IcechunkGeoCatalog) -> None:
    # Fiji: UTM 60S pixels past 180 degrees, and a lon/lat grid that ends there.
    data = np.arange(2 * 60 * 50, dtype="uint16").reshape(2, 60, 50)
    utm = GeoArray(
        data, (1e3, 0.0, 790_000.0, 0.0, -1e3, 8_130_000.0), 32760, dims="band y x"
    )
    lonlat = GeoArray(
        data, (0.02, 0.0, 179.0, 0.0, -0.02, -16.5), 4326, dims="band y x"
    )
    with catalog.transaction(message="Fiji") as txn:
        txn.put("scenes/utm", utm, ROW)
        txn.put("scenes/lonlat", lonlat, ROW)
    fiji = catalog.at("main")
    nodes = load(fiji, box(utm.bounds, "EPSG:32760"))
    assert_same(nodes["/utm"], utm)
    assert nodes["/lonlat"].bounds[2] == pytest.approx(180.0)


@needs_icechunk
@pytest.mark.parametrize(
    ("west", "bounds", "cols"),
    [
        (179.0, (-180.0, -20.0, 180.0, 0.0), slice(0, 50)),  # the whole scene
        (179.0, (-179.8, -17.0, -179.6, -16.8), slice(30, 35)),
        (285.0, (-74.8, -17.0, -74.6, -16.8), slice(5, 10)),  # 0 to 360
        (-75.0, (285.2, -17.0, 285.4, -16.8), slice(5, 10)),
    ],
    ids=["world", "past-180", "grid-0-360", "box-0-360"],
)
def test_grids_and_boxes_count_longitude_differently(
    catalog: IcechunkGeoCatalog, west: float, bounds: Any, cols: slice
) -> None:
    from geocatalog._src.formats.tree import _window

    data = np.arange(2 * 60 * 50, dtype="uint16").reshape(2, 60, 50)
    grid = (0.04, 0.0, west, 0.0, -0.04, -16.5)
    lonlat = GeoArray(data, grid, 4326, dims="band y x")
    window = _window(lonlat.grid, box(bounds))
    assert window is not None
    assert window.to_slices()[1] == cols


@needs_icechunk
def test_a_flat_product_is_cropped_before_it_is_read(
    catalog: IcechunkGeoCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zarr.core.array import AsyncArray

    flat = GeoArray(A.data[0], A.transform, A.crs, fill_value=65535, dims="y x")
    with catalog.transaction(message="flat") as txn:
        txn.put("products/flat", flat, ROW)
    west, _, _, north = flat.bounds
    corner = box((west, north - 40, west + 40, north), "EPSG:32613")
    read: list[int] = []
    real = AsyncArray._get_selection

    async def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = await real(self, *args, **kwargs)
        read.append(np.size(out))
        return out

    monkeypatch.setattr(AsyncArray, "_get_selection", counting)
    nodes = load(catalog.at("main"), corner)
    np.testing.assert_array_equal(nodes["/flat"].data, flat.data[:2, :2])
    assert max(read) < flat.data.size


@needs_icechunk
def test_one_pixel_of_a_grid_known_by_its_centres(tmp_path: Path) -> None:
    import xarray as xr
    import zarr
    from geocloud.icechunk import open_repo

    uri = str(tmp_path / "centres.icechunk")
    create_collection(uri, CollectionSchema(cell_degrees=1.0))
    opened = IcechunkGeoCatalog.open(uri)
    with opened.transaction(message="A") as txn:
        txn.put("scenes/a", A, ROW)
    session = open_repo(uri).writable_session("main")
    group = zarr.open_group(session.store, mode="a")
    del group["scenes/a/spatial_ref"].attrs["GeoTransform"]
    session.commit("no transform")
    ds = xr.open_zarr(session.store, group="scenes/a", consolidated=False)
    assert "GeoTransform" not in ds["spatial_ref"].attrs
    west, _, _, north = A.bounds
    pixel = box((west + 105, north - 95, west + 115, north - 85), "EPSG:32613")
    got = load(opened.at("main"), pixel)["/a"]
    np.testing.assert_array_equal(got.data, A.data[:, 4:5, 5:6])
    assert got.bounds == (west + 100, north - 100, west + 120, north - 80)


@needs_icechunk
def test_a_row_under_another_is_refused(catalog: IcechunkGeoCatalog) -> None:
    from geocatalog.load import load_tree

    with catalog.transaction(message="products/a under scenes/a") as txn:
        txn.put("products/a/mf", B, ROW)
    with pytest.raises(ValueError, match=r"products/a/mf would be .*scenes/a;"):
        load_tree(catalog.at("main"), box())


@needs_icechunk
def test_a_row_without_pixels_in_the_box_is_left_out(
    catalog: IcechunkGeoCatalog,
) -> None:
    from geocatalog.load import load_tree

    with pytest.raises(ValueError, match="no catalog row has pixels"):
        load_tree(catalog, box((0.0, 0.0, 1.0, 1.0)))


@needs_icechunk
def test_each_row_reads_its_own_snapshot(catalog: IcechunkGeoCatalog) -> None:
    import geoops.io
    import zarr

    from geocatalog.load import load_tree

    session = catalog.repo.writable_session("main")
    changed = A.with_data(A.data[:, ::-1])
    attrs = dict(zarr.open_group(session.store, path="scenes/a", mode="r").attrs)
    geoops.io.WriteZarr(store=session.store, group="scenes/a")(changed)
    zarr.open_group(session.store, path="scenes/a").attrs.update(attrs)
    session.commit("overwrite a")
    later = catalog.at("main")
    assert_same(load(catalog, box())["/a"], A)
    assert_same(load(later, box())["/a"], changed)

    old_scene = catalog.query(where={"kind": "scene"})
    nodes = load(old_scene.union(later.query(where={"kind": "product"})), box())
    assert_same(nodes["/a"], A)
    assert_same(nodes["/mf/b"], B)
    with pytest.raises(ValueError, match=r"scenes/a .*both give the node /a"):
        load_tree(old_scene.union(later), box())


@needs_icechunk
def test_a_group_without_a_grid_says_so(catalog: IcechunkGeoCatalog) -> None:
    import zarr

    from geocatalog.load import load_tree

    session = catalog.repo.writable_session("main")
    root = zarr.open_group(session.store, mode="a")
    empty = root.create_group("scenes/empty")
    empty.attrs.update(root["scenes/a"].attrs.asdict())
    session.commit("a row on an empty group")
    with pytest.raises(ValueError, match="scenes/empty holds no array on a grid"):
        load_tree(catalog.at("main"), box())


def test_files_give_nodes_named_after_them(tmp_path: Path) -> None:
    import rasterio

    paths = []
    for name, g in (("a_20260603", A), ("b_20260604", B)):
        path = tmp_path / f"{name}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=2,
            height=g.height,
            width=g.width,
            dtype="uint16",
            crs=f"EPSG:{g.crs.to_epsg()}",
            transform=g.grid.affine,
            nodata=65535,
        ) as dst:
            dst.write(g.data)
            dst.descriptions = ("B02", "B12")
        paths.append(path)
    files = build_raster_catalog(paths, filename_regex=r"_(?P<date>\d{8})")
    nodes = load(files, box())
    assert sorted(nodes) == ["/a_20260603", "/b_20260604"]
    assert_same(nodes["/a_20260603"], A)
    assert_same(nodes["/b_20260604"], B)
    np.testing.assert_array_equal(nodes["/b_20260604"].sel(band="B12").data, B.data[1])


def test_refuses_another_grouping_or_kind(tmp_path: Path) -> None:
    from geocatalog.load import load_tree

    row = {
        "geometry": shapely.box(-103, 31, -101, 33),
        "start_time": WHEN,
        "end_time": WHEN,
        "filepath": str(tmp_path / "a.tif"),
    }
    catalog = catalog_from_rows([row], crs="EPSG:4326")
    with pytest.raises(ValueError, match="group_by must be 'id'"):
        load_tree(catalog, box(), group_by="grid")  # type: ignore[arg-type]
    vectors = InMemoryGeoCatalog(catalog.gdf, kind="vector")
    with pytest.raises(TypeError, match="raster-kind"):
        load_tree(vectors, box())
