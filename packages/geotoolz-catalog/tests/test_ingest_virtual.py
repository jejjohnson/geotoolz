"""`ingest_virtual`: files in a collection by reference, read back exactly."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import geoarray
import numpy as np
import pandas as pd
import pytest
import rasterio
from geoarray import GeoArray
from rasterio.windows import from_bounds

from geocatalog import GeoSlice
from geocatalog.backends import (
    CatalogConflictError,
    CollectionSchemaError,
    IcechunkGeoCatalog,
)
from geocatalog.build import (
    CollectionSchema,
    VirtualIngestError,
    create_collection,
    ingest_virtual,
)
from geocatalog.load import load_tree
from tests.conftest import needs_virtual


pytestmark = needs_virtual

WHEN = pd.Timestamp("2026-06-03")
EVERYWHERE = GeoSlice(
    bounds=(-180, -90, 180, 90),
    interval=pd.Interval(WHEN, WHEN, closed="both"),
    resolution=(1.0, 1.0),
    crs="EPSG:4326",
)


def write_cog(path: Path, *, epsg: int = 32613, **profile: Any) -> np.ndarray:
    """A tiled GeoTIFF of two bands of noise, and what it holds."""
    options: dict[str, Any] = {
        "dtype": "uint16",
        "nodata": 65535,
        "count": 2,
        "height": 300,
        "width": 280,
        "tiled": True,
        "blockxsize": 128,
        "blockysize": 128,
        "compress": "deflate",
    }
    options |= profile
    shape = (options["count"], options["height"], options["width"])
    noise = np.random.default_rng(7).integers(0, 9_000, shape)
    data = noise.astype(options["dtype"])
    transform = rasterio.Affine(20, 0, 600_000, 0, -20, 3_550_000)
    with rasterio.open(
        path, "w", driver="GTiff", crs=epsg, transform=transform, **options
    ) as dst:
        dst.write(data)
    return data


def ingest(
    catalog: IcechunkGeoCatalog, *paths: Path | str, **kwargs: Any
) -> IcechunkGeoCatalog:
    """The catalog after an ingest of ``paths`` as ``scenes/<stem>``."""
    snapshot = ingest_virtual(
        catalog,
        [str(path) for path in paths],
        key=lambda url: f"scenes/{Path(url).stem}",
        row=lambda url: {"kind": "scene", "start_time": WHEN, "end_time": WHEN},
        message="files",
        **kwargs,
    )
    return catalog.at(snapshot)


def read(
    catalog: IcechunkGeoCatalog, folder: Path, box: GeoSlice = EVERYWHERE
) -> dict[str, dict[str, GeoArray]]:
    tree = load_tree(catalog, box, virtual_prefixes=(f"{folder.as_uri()}/",))
    return geoarray.from_datatree(tree)


def raw_values(catalog: IcechunkGeoCatalog, key: str) -> Any:
    """The array at ``key``, opened without authorising any file."""
    import xarray as xr

    store = catalog.repo.readonly_session(snapshot_id=catalog.snapshot).store
    return xr.open_zarr(store, group=key, consolidated=False)["values"]


@pytest.fixture
def catalog(request: pytest.FixtureRequest) -> IcechunkGeoCatalog:
    uri = f"memory://{request.node.name}"
    create_collection(uri, CollectionSchema(cell_degrees=1.0))
    return IcechunkGeoCatalog.open(uri)


# --- COGs ----------------------------------------------------------------


@pytest.mark.parametrize(
    "profile",
    [
        {},
        {"epsg": 32614, "compress": "lzw", "predictor": 2},
        {"count": 1, "compress": "zstd"},
        {"interleave": "band"},
        {"dtype": "float32", "nodata": np.nan},
        {"dtype": "float32", "nodata": None, "interleave": "band", "predictor": 3},
        {"compress": None, "nodata": None},
    ],
    ids=["deflate", "lzw", "zstd", "planar", "nan", "float-predictor", "raw"],
)
def test_cog_reads_bit_identical(
    catalog: IcechunkGeoCatalog, tmp_path: Path, profile: dict[str, Any]
) -> None:
    path = tmp_path / "s2.tif"
    want = write_cog(path, **profile)
    got = read(ingest(catalog, path), tmp_path)["/s2"]["values"]
    np.testing.assert_array_equal(np.asarray(got.data), want)
    with rasterio.open(path) as src:
        assert got.dtype == src.dtypes[0]
        assert got.crs == src.crs
        assert tuple(got.transform) == tuple(src.transform)[:6]
        np.testing.assert_equal(got.fill_value, src.nodata)


def test_no_pixel_is_copied(catalog: IcechunkGeoCatalog, tmp_path: Path) -> None:
    write_cog(tmp_path / "s2.tif")
    found = ingest(catalog, tmp_path / "s2.tif")
    session = found.repo.readonly_session(snapshot_id=found.snapshot)
    # Nine tiles of 128 pixels. The coordinates are written, so not listed
    locations = session.all_virtual_chunk_locations()
    assert len(locations) == 9
    assert set(locations) == {(tmp_path / "s2.tif").as_uri()}


def test_window_equals_rasterio(catalog: IcechunkGeoCatalog, tmp_path: Path) -> None:
    write_cog(tmp_path / "s2.tif")
    bounds = (602_000.0, 3_546_000.0, 604_000.0, 3_548_000.0)
    box = GeoSlice(
        bounds=bounds,
        interval=EVERYWHERE.interval,
        resolution=(20.0, 20.0),
        crs="EPSG:32613",
    )
    got = read(ingest(catalog, tmp_path / "s2.tif"), tmp_path, box)["/s2"]["values"]
    with rasterio.open(tmp_path / "s2.tif") as src:
        window = from_bounds(*bounds, transform=src.transform)
        np.testing.assert_array_equal(np.asarray(got.data), src.read(window=window))


def test_row_takes_its_place_from_the_file(
    catalog: IcechunkGeoCatalog, tmp_path: Path
) -> None:
    write_cog(tmp_path / "s2.tif")
    found = ingest(catalog, tmp_path / "s2.tif")
    near = found.query(bounds=(-103.95, 32.0, -103.9, 32.1))
    assert [r.filepath.rpartition("/")[2] for r in near.iter_rows()] == ["s2"]
    assert not len(found.query(bounds=(-90.0, 32.0, -89.0, 32.1)))


# --- access and change ---------------------------------------------------


def test_reading_needs_authorisation(
    catalog: IcechunkGeoCatalog, tmp_path: Path
) -> None:
    import icechunk

    write_cog(tmp_path / "s2.tif")
    found = ingest(catalog, tmp_path / "s2.tif")
    with pytest.raises(icechunk.IcechunkError):
        raw_values(found, "scenes/s2").load()


def test_replaced_file_fails_to_read(
    catalog: IcechunkGeoCatalog, tmp_path: Path
) -> None:
    import icechunk

    path = tmp_path / "s2.tif"
    write_cog(path)
    found = ingest(catalog, path)
    later = path.stat().st_mtime + 60
    os.utime(path, (later, later))
    with pytest.raises(icechunk.IcechunkError, match="has changed"):
        read(found, tmp_path)


def test_signed_url_is_refused(catalog: IcechunkGeoCatalog) -> None:
    with pytest.raises(ValueError, match="signed URL") as caught:
        ingest(catalog, "https://host/a.tif?X-Amz-Signature=SECRET")
    assert "SECRET" not in str(caught.value)


# --- refusals ------------------------------------------------------------


def test_files_without_separate_tiles_are_refused(
    catalog: IcechunkGeoCatalog, tmp_path: Path
) -> None:
    write_cog(tmp_path / "ok.tif")
    write_cog(tmp_path / "striped.tif", tiled=False, blockxsize=None, blockysize=16)
    with rasterio.open(
        tmp_path / "sparse.tif",
        "w",
        driver="GTiff",
        crs=32613,
        transform=rasterio.Affine(20, 0, 600_000, 0, -20, 3_550_000),
        dtype="uint8",
        count=1,
        height=256,
        width=256,
        tiled=True,
        blockxsize=128,
        blockysize=128,
        sparse_ok=True,
    ):
        pass
    write_cog(tmp_path / "float.tif", dtype="float32", nodata=None, predictor=3)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        write_cog(tmp_path / "masked.tif")
        with rasterio.open(tmp_path / "masked.tif", "r+") as dst:
            dst.write_mask(np.zeros((300, 280), bool))
    (tmp_path / "scene.jp2").write_bytes(b"\x00\x00\x00\x0cjP  ")
    (tmp_path / "notes.tif").write_text("not a TIFF at all")
    refused = ["striped.tif", "sparse.tif", "float.tif", "masked.tif"]
    for name in (*refused, "scene.jp2", "notes.tif"):
        with pytest.raises(VirtualIngestError, match=name):
            ingest(catalog, tmp_path / "ok.tif", tmp_path / name)
    assert not len(catalog.at("main"))


def test_one_bad_file_of_five_commits_none(
    catalog: IcechunkGeoCatalog, tmp_path: Path
) -> None:
    paths = [tmp_path / f"s{n}.tif" for n in range(5)]
    for path in paths:
        write_cog(path)
    write_cog(paths[2], tiled=False, blockxsize=None, blockysize=16)
    before = catalog.at("main").snapshot
    with pytest.raises(VirtualIngestError, match=r"s2\.tif"):
        ingest(catalog, *paths)
    assert catalog.at("main").snapshot == before


def test_missing_file_is_not_a_layout_problem(
    catalog: IcechunkGeoCatalog, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        ingest(catalog, tmp_path / "gone.tif")


def test_second_ingest_of_a_file_changes_nothing(
    catalog: IcechunkGeoCatalog, tmp_path: Path
) -> None:
    write_cog(tmp_path / "s2.tif")
    write_cog(tmp_path / "s3.tif")
    found = ingest(catalog, tmp_path / "s2.tif")
    assert ingest(found, tmp_path / "s2.tif").snapshot == found.snapshot
    assert len(ingest(found, tmp_path / "s2.tif", tmp_path / "s3.tif")) == 2


def test_another_file_under_a_key_conflicts(
    catalog: IcechunkGeoCatalog, tmp_path: Path
) -> None:
    write_cog(tmp_path / "s2.tif")
    (tmp_path / "new").mkdir()
    write_cog(tmp_path / "new" / "s2.tif", count=1)
    found = ingest(catalog, tmp_path / "s2.tif")
    with pytest.raises(CatalogConflictError, match="scenes/s2"):
        ingest(found, tmp_path / "new" / "s2.tif")


def test_ingest_onto_a_new_branch(catalog: IcechunkGeoCatalog, tmp_path: Path) -> None:
    write_cog(tmp_path / "s2.tif")
    assert len(ingest(catalog, tmp_path / "s2.tif", branch="trial")) == 1
    assert not len(catalog.at("main"))


# --- NetCDF-4 ------------------------------------------------------------


def write_sst(path: Path, *, coords: str = "f8", **encoding: Any) -> None:
    """A CMEMS-like (time, lat, lon) SST on a 0.1° grid, with no CRS variable."""
    import xarray as xr

    sst = np.random.default_rng(3).normal(290, 3, (2, 50, 60)).astype("float32")
    sst[0, :5] = np.nan
    ds = xr.Dataset(
        {"sst": (("time", "lat", "lon"), sst, {"units": "K"})},
        coords={
            "time": pd.date_range("2026-06-01", periods=2),
            "lat": (np.arange(50) * 0.1 + 24).astype(coords),
            "lon": (np.arange(60) * 0.1 - 80).astype(coords),
        },
    )
    ds["lat"].attrs["units"] = "degrees_north"
    ds["lon"].attrs["units"] = "degrees_east"
    chunks = {"chunksizes": (1, 25, 30), "zlib": True, "shuffle": True}
    ds.to_netcdf(path, engine="h5netcdf", encoding={"sst": chunks | encoding})


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"coords": "f4"},
        {"dtype": "i2", "scale_factor": 0.01, "add_offset": 290.0, "_FillValue": -999},
        {"missing_value": np.nan},
    ],
    ids=["float", "float32-coords", "packed", "nan-attribute"],
)
def test_netcdf_reads_as_xarray_does(
    catalog: IcechunkGeoCatalog, tmp_path: Path, options: dict[str, Any]
) -> None:
    import xarray as xr

    write_sst(tmp_path / "gulf.nc", **options)
    got = read(ingest(catalog, tmp_path / "gulf.nc"), tmp_path)["/gulf"]["sst"]
    with xr.open_dataset(tmp_path / "gulf.nc", engine="h5netcdf") as ds:
        np.testing.assert_array_equal(np.asarray(got.data), ds["sst"].values)
    assert got.dims == ("time", "y", "x")
    assert got.crs.to_epsg() == 4326
    np.testing.assert_allclose(
        got.transform, (0.1, 0, -80.05, 0, 0.1, 23.95), rtol=0, atol=1e-6
    )
    np.testing.assert_equal(got.fill_value, np.nan)


def test_netcdf_with_a_grid_mapping(
    catalog: IcechunkGeoCatalog, tmp_path: Path
) -> None:
    data = np.random.default_rng(0).normal(size=(3, 40, 30)).astype("float32")
    transform = (30.0, 0.0, 600_000.0, 0.0, -30.0, 3_500_000.0)
    want = GeoArray(data, transform, 32613, dims="band y x")
    ds = want.to_xarray().to_dataset(name="ch4")
    ds.to_netcdf(tmp_path / "plume.nc", engine="h5netcdf")
    # The CF attributes alone, as other software writes them.
    mapping = ds["spatial_ref"].attrs
    for name in ("crs_wkt", "spatial_ref", "GeoTransform"):
        mapping.pop(name, None)
    mapping |= {
        k: v for k, v in want.crs.to_cf().items() if k not in ("crs_wkt", "spatial_ref")
    }
    ds.to_netcdf(tmp_path / "cf.nc", engine="h5netcdf")

    found = read(ingest(catalog, tmp_path / "plume.nc", tmp_path / "cf.nc"), tmp_path)
    for node in ("/plume", "/cf"):
        got = found[node]["ch4"]
        np.testing.assert_array_equal(np.asarray(got.data), data)
        assert tuple(got.transform) == transform
        assert got.crs.to_epsg(min_confidence=20) == 32613


def test_netcdf_without_a_place_is_refused(
    catalog: IcechunkGeoCatalog, tmp_path: Path
) -> None:
    import xarray as xr

    axes = {"y": np.arange(4.0), "x": np.arange(5.0)}
    ds = xr.Dataset({"a": (("y", "x"), np.ones((4, 5)))}, coords=axes)
    ds.to_netcdf(tmp_path / "no_crs.nc", engine="h5netcdf")
    ds.drop_vars(["x", "y"]).to_netcdf(tmp_path / "no_axes.nc", engine="h5netcdf")
    ds = GeoArray(np.ones((4, 5)), (1, 0, 0, 0, -1, 9), 32613, dims="y x").to_xarray()
    ds["x"].attrs["units"] = "km"
    ds.to_dataset(name="a").to_netcdf(tmp_path / "km.nc", engine="h5netcdf")
    for name in ("no_crs.nc", "no_axes.nc", "km.nc"):
        with pytest.raises((VirtualIngestError, CollectionSchemaError), match=name):
            ingest(catalog, tmp_path / name)
