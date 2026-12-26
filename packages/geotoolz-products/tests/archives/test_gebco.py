"""GEBCOSource: box selection, signs, longitudes, cache and errors."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from geocontracts import BATHYMETRY, ELEVATION, LAND_MASK, BBox, validate_dataset

import geoproducts
from geoproducts import gebco
from geoproducts.gebco import GEBCO_DATASETS, GEBCOSource
from geoproducts.gebco._src import source as source_module


STEP = 0.5


def _elevation(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """An elevation that tells every cell apart by its latitude and longitude."""
    return np.rint(10 * lat[:, None] + 4 * lon[None, :]).astype("int16")


@pytest.fixture
def globe(tmp_path: Path) -> Path:
    """A global file shaped like GEBCO's, at half a degree."""
    lat = np.arange(-90 + STEP / 2, 90, STEP)
    lon = np.arange(-180 + STEP / 2, 180, STEP)
    ds = xr.Dataset(
        {
            "crs": ((), 0, {"grid_mapping_name": "latitude_longitude"}),
            "elevation": (
                ("lat", "lon"),
                _elevation(lat, lon),
                {"units": "m", "grid_mapping": "crs"},
            ),
        },
        coords={
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
        attrs={"title": "The GEBCO_2026 Grid"},
    )
    path = tmp_path / "global" / "GEBCO_2026.nc"
    path.parent.mkdir()
    ds.to_netcdf(path)
    return path


@pytest.fixture
def server(globe: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GEBCOSource:
    """A source whose server is the file `globe`, with an empty cache."""
    monkeypatch.setenv("GEOPRODUCTS_CACHE", str(tmp_path / "cache"))
    for info in GEBCO_DATASETS.values():
        monkeypatch.setitem(info.extras, "url", str(globe))
    return GEBCOSource()


def test_open_gives_depth_and_land_in_the_box(server: GEBCOSource) -> None:
    ds = server.open(bbox=BBox(-10, 10, -5, 5))
    assert set(ds.data_vars) == {"bathymetry", "land_mask"}
    assert dict(ds.sizes) == {"lat": 20, "lon": 40}
    z = _elevation(ds["lat"].values, ds["lon"].values)
    np.testing.assert_array_equal(ds["bathymetry"], np.maximum(-z, 0))
    np.testing.assert_array_equal(ds["land_mask"], z >= 0)
    assert not np.signbit(ds["bathymetry"]).any()
    assert ds["bathymetry"].dtype == "float32"
    assert ds["land_mask"].dtype == "int8"
    assert ds["bathymetry"].attrs["positive"] == "down"
    assert ds["bathymetry"].attrs["standard_name"] == "sea_floor_depth_below_geoid"
    assert ds["lat"].attrs["units"] == "degrees_north"
    report = validate_dataset(ds, [BATHYMETRY, LAND_MASK])
    assert not report.issues, report.issues


def test_elevation_on_request_keeps_its_sign_and_type(server: GEBCOSource) -> None:
    ds = server.open(bbox=BBox(-10, 10, -5, 5), variables=["elevation"])
    assert list(ds.data_vars) == ["elevation"]
    z = _elevation(ds["lat"].values, ds["lon"].values)
    np.testing.assert_array_equal(ds["elevation"], z)
    assert ds["elevation"].dtype == "int16"
    assert ds["elevation"].attrs["positive"] == "up"
    assert ds["elevation"].attrs["standard_name"] == ELEVATION.standard_name


@pytest.mark.parametrize(
    ("bbox", "first", "last"),
    [
        (BBox(170, -170, 0, 5), 170.25, 189.75),  # across the antimeridian
        (BBox(350, 370, 0, 5), 350.25, 369.75),  # across Greenwich, 0 to 360
        (BBox(350, 10, 0, 5), 350.25, 369.75),
        (BBox(200, 220, 0, 5), 200.25, 219.75),
        (BBox(0, 360, 0, 5), 0.25, 359.75),
        (BBox(-180, 180, 0, 5), -179.75, 179.75),
        (BBox(25.1, 30.1, 0, 5), 25.25, 29.75),
    ],
)
def test_longitudes_follow_the_box(
    server: GEBCOSource, bbox: BBox, first: float, last: float
) -> None:
    ds = server.open(bbox=bbox, variables=["elevation"])
    lon = ds["lon"].values
    assert (lon[0], lon[-1]) == (first, last)
    np.testing.assert_array_equal(np.diff(lon), STEP)
    file_lon = (lon + 180) % 360 - 180
    np.testing.assert_array_equal(
        ds["elevation"], _elevation(ds["lat"].values, file_lon)
    )


def test_stride_samples_from_the_corner_of_the_grid(server: GEBCOSource) -> None:
    ds = server.open(bbox=BBox(170, -170, 0, 10), stride=4)
    np.testing.assert_array_equal(np.diff(ds["lon"]), 4 * STEP)
    np.testing.assert_array_equal(np.diff(ds["lat"]), 4 * STEP)
    assert (ds["lat"].values[0] - (-90 + STEP / 2)) % (4 * STEP) == 0
    with pytest.raises(ValueError, match="does not divide"):
        server.open(bbox=BBox(170, -170, 0, 10), stride=7)
    with pytest.raises(ValueError, match="1 or more"):
        server.open(bbox=BBox(0, 10, 0, 10), stride=0)


@pytest.mark.parametrize("stride", [1, 3])
def test_blocks_join_to_the_same_box(
    server: GEBCOSource, globe: Path, monkeypatch: pytest.MonkeyPatch, stride: int
) -> None:
    box = BBox(-10, 10, -20, 20)
    whole = server.open(path=globe, bbox=box, stride=stride)
    monkeypatch.setattr(source_module, "_MAX_CELLS", 100)
    xr.testing.assert_identical(server.open(path=globe, bbox=box, stride=stride), whole)


def test_the_cache_holds_the_box_and_its_provenance(
    server: GEBCOSource, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = server.open(bbox=BBox(-10, 10, -5, 5))
    (cached,) = (tmp_path / "cache" / "gebco" / "gebco_2026").iterdir()
    assert first.attrs["release"] == "gebco_2026"
    assert first.attrs["doi"] == GEBCO_DATASETS["gebco_2026"].doi

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a cached box was fetched again")

    with monkeypatch.context() as patch:
        patch.setattr(server, "download", refuse)
        again = server.open(bbox=BBox(-10.0, 10.0, -5.0, 5.0))
    xr.testing.assert_identical(first, again)

    # the checksum is of the elevations, so a second download has the same one
    copy = server.download(
        "gebco_2026", tmp_path / "copy.nc", bbox=BBox(-10, 10, -5, 5)
    )
    with xr.open_dataset(copy) as a, xr.open_dataset(cached) as b:
        assert a.attrs["elevation_sha256"] == b.attrs["elevation_sha256"]
        assert len(a.attrs["elevation_sha256"]) == 64


def test_path_reads_a_file_without_the_cache(globe: Path, tmp_path: Path) -> None:
    ds = GEBCOSource().open(path=globe, bbox=BBox(-10, 10, -5, 5))
    assert ds.sizes["lon"] == 40
    assert ds.attrs["title"] == "The GEBCO_2026 Grid"
    assert not (tmp_path / "cache").exists()
    assert GEBCOSource().open(path=globe).sizes == {"lat": 360, "lon": 720}


def test_etopo_names_and_a_grid_registered_on_its_lines(tmp_path: Path) -> None:
    # ETOPO's names, north first, and a column at both -180 and 180
    lat, lon = np.arange(90, -91, -1.0), np.arange(-180, 181, 1.0)
    z = np.broadcast_to(-lat[:, None], (lat.size, lon.size)).astype("float32")
    path = tmp_path / "etopo.nc"
    xr.Dataset(
        {"z": (("latitude", "longitude"), z)},
        coords={"latitude": lat, "longitude": lon},
    ).to_netcdf(path)
    ds = GEBCOSource().open("etopo_2022_15s", path=path, bbox=BBox(178, -178, 1, 3))
    np.testing.assert_array_equal(ds["lon"], [178, 179, 180, 181, 182])
    np.testing.assert_array_equal(ds["lat"], [1, 2, 3])
    np.testing.assert_array_equal(ds["bathymetry"][:, 0], [1, 2, 3])


def test_errors_say_what_to_do(
    server: GEBCOSource, globe: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="bbox is required"):
        server.open()
    with pytest.raises(KeyError, match="gebco_2026"):
        server.open("gebco_1999", bbox=BBox(0, 1, 0, 1))
    with pytest.raises(KeyError, match="land_mask"):
        server.open(bbox=BBox(0, 1, 0, 1), variables=["sst"])
    with pytest.raises(TypeError, match="tiles"):
        server.open(bbox=BBox(0, 1, 0, 1), tiles="auto")
    with pytest.raises(ValueError, match="no cell"):
        server.open(path=globe, bbox=BBox(0.3, 0.4, 0.3, 0.4))
    shifted = tmp_path / "shifted.nc"
    with xr.open_dataset(globe) as ds:
        ds.assign_coords(lon=ds["lon"] + 180).to_netcdf(shifted)
        ds.rename(elevation="depth").to_netcdf(tmp_path / "depth.nc")
    with pytest.raises(ValueError, match=r"\[-180, 180\]"):
        server.open(path=shifted, bbox=BBox(0, 1, 0, 1))
    with pytest.raises(ValueError, match="no 'elevation' or 'z'"):
        server.open(path=tmp_path / "depth.nc", bbox=BBox(0, 1, 0, 1))


def test_a_missing_extra_is_named(globe: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "xarray", None)
    with pytest.raises(ImportError, match=r"geotoolz-products\[gebco\]"):
        GEBCOSource().open(path=globe, bbox=BBox(0, 1, 0, 1))


@pytest.mark.parametrize(
    ("name", "dataset_id"),
    [
        ("gebco.2026", "gebco_2026"),
        ("gebco.2026.sub_ice", "gebco_2026_sub_ice"),
        ("etopo.2022", "etopo_2022_15s"),
    ],
)
def test_catalog_names(name: str, dataset_id: str) -> None:
    info = geoproducts.describe(name)
    assert info is GEBCOSource().describe(dataset_id)
    assert info.source == "gebco"
    assert info in gebco.GEBCOSource().list_datasets()


@pytest.mark.validation
@pytest.mark.live
@pytest.mark.parametrize("dataset_id", sorted(GEBCO_DATASETS))
def test_live_box(
    dataset_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEOPRODUCTS_CACHE", str(tmp_path))
    # the Challenger Deep, near 11.37 N, 142.59 E, and Everest
    deep = GEBCOSource().open(dataset_id, bbox=BBox(142.0, 143.0, 11.0, 11.5))
    assert dict(deep.sizes) == {"lat": 120, "lon": 240}
    # ETOPO is smoother there than GEBCO
    assert 10_500 < float(deep["bathymetry"].max()) < 11_100
    top = GEBCOSource().open(
        dataset_id, bbox=BBox(86.8, 87.0, 27.9, 28.1), variables=["elevation"]
    )
    assert 8_300 < float(top["elevation"].max()) < 8_900


@pytest.mark.parametrize("variables", [None, ["elevation"]])
def test_a_box_meets_its_contract(server: GEBCOSource, variables) -> None:
    box = BBox(-3.0, 3.0, -2.0, 2.0)
    ds = server.open("gebco_2026", bbox=box, variables=variables)
    assert not server.describe("gebco_2026").contract.check(ds).errors()
