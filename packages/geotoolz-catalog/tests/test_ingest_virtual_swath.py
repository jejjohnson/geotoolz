"""`ingest_virtual` with `SwathGeoreference`: EMIT L1B granules by reference."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyproj
import pytest
import shapely
from geoarray import GeoSwath

from geocatalog._src.backends.icechunk.transaction import swath_footprint
from geocatalog.backends import (
    CatalogConflictError,
    CollectionSchemaError,
    IcechunkGeoCatalog,
)
from geocatalog.build import (
    CollectionSchema,
    SwathGeoreference,
    VirtualIngestError,
    create_collection,
    ingest_virtual,
)
from tests.conftest import needs_swath


pytestmark = needs_swath

WHEN = pd.Timestamp("2026-10-14T17:15:12")
ROWS, COLS, BANDS = 40, 50, 6
WAVELENGTHS = np.linspace(2100.0, 2450.0, BANDS)


@dataclass(frozen=True)
class Granule:
    """An EMIT L1B RAD file, its LOC file, and what is in them."""

    rad: Path
    loc: Path
    radiance: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    glt_x: np.ndarray
    glt_y: np.ndarray


@pytest.fixture
def granule(tmp_path: Path) -> Granule:
    """A synthetic granule in the EMIT layout, chunked and compressed."""
    import h5py

    rng = np.random.default_rng(0)
    radiance = rng.uniform(0, 10, (ROWS, COLS, BANDS)).astype("float32")
    radiance[3, 4] = -9999.0
    rows, cols = np.meshgrid(np.arange(ROWS), np.arange(COLS), indexing="ij")
    lat = 31.9 - 0.0011 * rows + 0.0002 * cols
    lon = -103.99 + 0.0012 * cols + 0.0001 * rows
    glt_x = rng.integers(0, COLS + 1, (45, 55), dtype="int32")
    glt_y = rng.integers(0, ROWS + 1, (45, 55), dtype="int32")
    attrs = {
        "geotransform": np.array([-104.0, 0.001, 0.0, 32.0, 0.0, -0.001]),
        "spatial_ref": pyproj.CRS.from_epsg(4326).to_wkt(),
        "time_coverage_start": "2026-10-14T17:15:12+0000",
    }
    rad = tmp_path / "EMIT_L1B_RAD_001_20261014T171512_2428711_004.nc"
    with h5py.File(rad, "w") as f:
        f.attrs.update(attrs)
        var = f.create_dataset(
            "radiance", data=radiance, chunks=(16, 25, 3), compression="gzip"
        )
        var.attrs["_FillValue"] = np.array([-9999.0], dtype="float32")
        var.attrs["units"] = "uW/cm^2/SR/nm"
        f["sensor_band_parameters/wavelengths"] = WAVELENGTHS
        f["sensor_band_parameters/fwhm"] = np.full(BANDS, 8.5)
        f["location/lat"], f["location/lon"] = lat + 0.5, lon
        f["location/glt_x"], f["location/glt_y"] = glt_x, glt_y
    loc = tmp_path / rad.name.replace("RAD", "LOC")
    with h5py.File(loc, "w") as f:
        f.attrs.update(attrs)
        f["lat"], f["lon"] = lat, lon
    return Granule(rad, loc, radiance, lat, lon, glt_x, glt_y)


@pytest.fixture
def catalog(request: pytest.FixtureRequest) -> IcechunkGeoCatalog:
    uri = f"memory://{request.node.name}"
    create_collection(uri, CollectionSchema(cell_degrees=1.0))
    return IcechunkGeoCatalog.open(uri)


def ingest(catalog: IcechunkGeoCatalog, *paths: Path) -> str:
    return ingest_virtual(
        catalog,
        [str(path) for path in paths],
        key=lambda url: "scenes/" + Path(url).stem.partition("T171512_")[2],
        row=lambda url: {"kind": "scene", "start_time": WHEN, "end_time": WHEN},
        georeference=SwathGeoreference(loc=lambda url: url.replace("RAD", "LOC")),
        message="EMIT L1B, 14 Oct 2026",
    )


def opened(catalog: IcechunkGeoCatalog, snapshot: str, folder: Path) -> Any:
    """The granule's group, with its folder authorised."""
    import xarray as xr
    from geocloud.icechunk import open_repo

    repo = open_repo(catalog.uri, virtual_prefixes=(f"{folder.as_uri()}/",))
    store = repo.readonly_session(snapshot_id=snapshot).store
    return xr.open_zarr(
        store, group="scenes/2428711_004", consolidated=False, mask_and_scale=False
    )


def test_a_granule_opens_as_a_swath(
    catalog: IcechunkGeoCatalog, granule: Granule, tmp_path: Path
) -> None:
    ds = opened(catalog, ingest(catalog, granule.rad), tmp_path)
    scene = GeoSwath.from_xarray(ds["radiance"])
    assert scene.dims == ("band", "row", "col")
    np.testing.assert_array_equal(scene.data, granule.radiance.transpose(2, 0, 1))
    np.testing.assert_array_equal(scene.lat, granule.lat)
    np.testing.assert_array_equal(scene.lon, granule.lon)
    assert scene.fill_value == -9999.0
    (axis,) = scene.coords
    assert axis.wavelength_nm == tuple(WAVELENGTHS)
    np.testing.assert_array_equal(ds["glt_x"].values, granule.glt_x)
    np.testing.assert_array_equal(ds["glt_y"].values, granule.glt_y)
    assert ds.attrs["glt_transform"] == [0.001, 0.0, -104.0, 0.0, -0.001, 32.0]


def test_the_group_matches_the_eager_reader(
    catalog: IcechunkGeoCatalog, granule: Granule, tmp_path: Path
) -> None:
    from geoproducts.emit import open_l1b

    ds = opened(catalog, ingest(catalog, granule.rad), tmp_path)
    want = open_l1b(granule.rad, loc=granule.loc).load()
    assert {*ds.variables} == {*want.variables}
    for name, var in want.variables.items():
        got = ds[name].transpose(*var.dims).values
        np.testing.assert_array_equal(got, var.values, err_msg=str(name))


def test_only_the_radiance_is_virtual(
    catalog: IcechunkGeoCatalog, granule: Granule, tmp_path: Path
) -> None:
    snapshot = ingest(catalog, granule.rad)
    session = catalog.repo.readonly_session(snapshot_id=snapshot)
    # 3 by 2 by 2 HDF5 chunks
    assert session.all_virtual_chunk_locations() == [granule.rad.as_uri()] * 12
    granule.loc.unlink()
    ds = opened(catalog, snapshot, tmp_path)
    np.testing.assert_array_equal(ds["lat"].values, granule.lat)


def test_the_row_covers_every_pixel(
    catalog: IcechunkGeoCatalog, granule: Granule
) -> None:
    (row,) = catalog.at(ingest(catalog, granule.rad)).iter_rows()
    pixels = shapely.points(granule.lon, granule.lat)
    assert shapely.intersects(shapely.buffer(row.geometry, 1e-9), pixels).all()


def test_a_second_ingest_makes_no_commit(
    catalog: IcechunkGeoCatalog, granule: Granule
) -> None:
    first = ingest(catalog, granule.rad)
    assert ingest(catalog.at("main"), granule.rad) == first
    assert catalog.at("main").snapshot == first


@pytest.mark.parametrize("which", ["rad", "loc"])
def test_a_reprocessed_granule_is_a_conflict(
    catalog: IcechunkGeoCatalog, granule: Granule, which: str
) -> None:
    ingest(catalog, granule.rad)
    path = getattr(granule, which)
    later = path.stat().st_mtime + 60
    os.utime(path, (later, later))
    with pytest.raises(CatalogConflictError, match="2428711_004"):
        ingest(catalog, granule.rad)


def test_a_replaced_file_fails_to_read(
    catalog: IcechunkGeoCatalog, granule: Granule, tmp_path: Path
) -> None:
    import icechunk

    ds = opened(catalog, ingest(catalog, granule.rad), tmp_path)
    later = granule.rad.stat().st_mtime + 60
    os.utime(granule.rad, (later, later))
    with pytest.raises(icechunk.IcechunkError, match="has changed"):
        ds["radiance"].load()


def test_another_kind_of_file_is_refused(
    catalog: IcechunkGeoCatalog, granule: Granule, tmp_path: Path
) -> None:
    import h5py

    with h5py.File(granule.rad, "r+") as f:
        del f["radiance"]
    with pytest.raises(VirtualIngestError, match=granule.rad.name):
        ingest(catalog, granule.rad)


# --- footprints ----------------------------------------------------------


def test_footprint_over_the_antimeridian_is_two_pieces() -> None:
    lat, lon = np.meshgrid(np.linspace(-2, 2, 5), np.linspace(178, 182, 9))
    footprint = swath_footprint(lat, (lon + 180) % 360 - 180)
    assert footprint.area == pytest.approx(16)
    assert footprint.bounds == (-180, -2, 180, 2)
    assert not footprint.intersects(shapely.Point(0, 0))


def test_footprint_leaves_out_pixels_without_a_place() -> None:
    lat, lon = np.meshgrid(np.linspace(0.0, 1.0, 5), np.linspace(10.0, 11.0, 5))
    lat[0, 0], lon[0, 0] = -9999.0, -9999.0
    lat[4, 4] = np.nan
    assert shapely.box(10, 0, 11, 1).contains(swath_footprint(lat, lon))
    with pytest.raises(CollectionSchemaError, match="no pixel"):
        swath_footprint(np.full((2, 2), np.nan), np.zeros((2, 2)))


def test_footprint_over_a_pole_is_refused() -> None:
    lon, lat = np.meshgrid(np.arange(0.0, 360.0, 10.0), [85.0, 88.0])
    with pytest.raises(CollectionSchemaError, match="180"):
        swath_footprint(lat, lon)
