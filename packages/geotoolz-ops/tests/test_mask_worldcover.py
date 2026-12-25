"""`mask.WorldCoverWaterMask` on synthetic tiles with known coastlines.

The scenes sit where four 3 degree tiles meet (9 W, 36 N) on the central
meridian of UTM zone 29, so a meridian is a straight line of constant ``x``
and every read joins tiles.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _helpers import worldcover_archive
from geoarray import GeoArray
from pyproj import Transformer

from geoops import ApplyMask, WorldCoverWaterMask


CORNER_TILES = ("N36W012", "N36W009", "N33W012", "N33W009")
CROP, WATER, WETLAND = 40, 80, 90
#: The coast is a meridian: sea to its west, land to its east.
COAST_LON = -9 + 77 / 12_000


@pytest.fixture(scope="module")
def coast(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Water west of `COAST_LON`, cropland east of it."""
    return worldcover_archive(
        tmp_path_factory.mktemp("coast"),
        {
            name: lambda lon, lat: np.where(lon < COAST_LON, WATER, CROP)
            for name in CORNER_TILES
        },
    )


def _to_utm(lon: float, lat: float) -> tuple[float, float]:
    return Transformer.from_crs(4326, 32629, always_xy=True).transform(lon, lat)


def _scene(pixel: float, *, left: float = -1200.0, n: int = 40) -> GeoArray:
    """``n x n`` pixels centred on 36 N, from ``left`` metres east of 9 W."""
    y = _to_utm(-9.0, 36.0)[1] + n * pixel / 2
    return GeoArray(
        np.zeros((1, n, n), np.float32),
        (pixel, 0.0, 500_000.0 + left, 0.0, -pixel, y),
        32629,
        dims=("band", "y", "x"),
    )


def _coverage(scene: GeoArray) -> np.ndarray:
    """The share of each column west of the coast, from the geometry alone."""
    left = scene.bounds[0] + np.arange(scene.shape[-1]) * scene.res[0]
    return np.clip((_to_utm(COAST_LON, 36.0)[0] - left) / scene.res[0], 0, 1)


@pytest.mark.parametrize("left", [-1200.0, -1185.0, -1170.0, -1160.0])
@pytest.mark.parametrize("fraction", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_a_pixel_is_water_by_its_share_of_water(
    coast: str, left: float, fraction: float
) -> None:
    scene = _scene(60.0, left=left)
    share = _coverage(scene)
    assert ((share > 0) & (share < 1)).sum() == 1  # the coast cuts one column
    mask = np.asarray(WorldCoverWaterMask(source=coast, fraction=fraction)(scene))
    # a column within a hundredth of the threshold could go either way
    clear = np.abs(share - fraction) > 0.01
    assert clear.sum() >= scene.shape[-1] - 1
    for row in mask:
        np.testing.assert_array_equal(row[clear], (share >= fraction)[clear])


@pytest.mark.parametrize("pixel", [30.0, 60.0])
def test_the_buffer_is_in_metres(coast: str, pixel: float) -> None:
    scene = _scene(pixel, left=0.0)
    plain = np.asarray(WorldCoverWaterMask(source=coast)(scene))
    grown = np.asarray(WorldCoverWaterMask(source=coast, buffer_m=300.0)(scene))
    added = (grown & ~plain).sum(axis=1) * pixel
    np.testing.assert_array_equal(added, 300.0)
    assert not (plain & ~grown).any()


def test_water_beyond_the_edge_buffers_into_the_scene(coast: str) -> None:
    coast_x = _to_utm(COAST_LON, 36.0)[0] - 500_000.0
    scene = _scene(30.0, left=coast_x + 90.0)  # land only, 90 m from the sea
    assert not np.asarray(WorldCoverWaterMask(source=coast)(scene)).any()
    grown = np.asarray(WorldCoverWaterMask(source=coast, buffer_m=200.0)(scene))
    assert grown[:, 0].all()
    assert not grown[:, 10:].any()


def test_unclassified_pixels_and_unpublished_tiles_are_sea(tmp_path: Any) -> None:
    """The product leaves the open sea as 0, and skips tiles that are all sea."""
    source = worldcover_archive(
        tmp_path, {"N36W009": lambda lon, lat: np.where(lon < COAST_LON, 0, CROP)}
    )
    scene = _scene(60.0)
    mask = np.asarray(WorldCoverWaterMask(source=source)(scene))
    north, south = mask[:20], mask[20:]
    np.testing.assert_array_equal(north[0], _coverage(scene) >= 0.5)
    assert south.all()


def test_classes_and_keep(tmp_path: Any) -> None:
    source = worldcover_archive(
        tmp_path,
        {
            name: lambda lon, lat: np.where(lon < COAST_LON, WETLAND, CROP)
            for name in CORNER_TILES
        },
    )
    scene = _scene(60.0)
    assert not np.asarray(WorldCoverWaterMask(source=source)(scene)).any()
    marsh = WorldCoverWaterMask(source=source, classes=(80, 90))(scene)
    np.testing.assert_array_equal(np.asarray(marsh)[0], _coverage(scene) >= 0.5)
    kept = WorldCoverWaterMask(source=source, classes=(80, 90), keep="inside")(scene)
    np.testing.assert_array_equal(np.asarray(kept), ~np.asarray(marsh))


def test_the_mask_carries_the_credit_and_applies_to_the_scene(coast: str) -> None:
    scene = _scene(60.0)
    mask = WorldCoverWaterMask(source=coast)(scene)
    assert (mask.dims, mask.dtype, mask.fill_value) == (("y", "x"), bool, False)
    assert "ESA WorldCover" in mask.attrs["attribution"]
    assert "CC BY 4.0" in mask.attrs["attribution"]
    land = ApplyMask()(scene, mask)
    np.testing.assert_array_equal(np.isnan(np.asarray(land)[0]), np.asarray(mask))


def test_a_scene_across_the_antimeridian(tmp_path: Any) -> None:
    source = worldcover_archive(
        tmp_path,
        {
            "S18E177": lambda lon, lat: np.where(lon < 179.99, CROP, WATER),
            "S18W180": lambda lon, lat: np.where(lon < -179.99, WATER, CROP),
        },
    )
    scene = GeoArray(
        np.zeros((4, 60)), (0.001, 0, 179.97, 0, -0.001, -15.01), 4326, dims=("y", "x")
    )
    mask = np.asarray(WorldCoverWaterMask(source=source)(scene))
    lon = 179.97 + (np.arange(60) + 0.5) * 0.001
    np.testing.assert_array_equal(mask[0], (lon > 179.99) & (lon < 180.01))


def test_bad_arguments_and_scenes_are_refused(coast: str) -> None:
    for fraction in (0.0, 1.5):
        with pytest.raises(ValueError, match="fraction"):
            WorldCoverWaterMask(fraction=fraction)
    with pytest.raises(ValueError, match="buffer_m"):
        WorldCoverWaterMask(buffer_m=-1.0)
    lonlat = GeoArray(
        np.zeros((4, 4)), (0.001, 0, -9.0, 0, -0.001, 36.0), 4326, dims=("y", "x")
    )
    with pytest.raises(ValueError, match="projected CRS"):
        WorldCoverWaterMask(source=coast, buffer_m=100.0)(lonlat)
    with pytest.raises(ValueError, match="needs a CRS"):
        WorldCoverWaterMask(source=coast)(lonlat.replace(crs=None))
    antarctic = lonlat.replace(transform=(0.001, 0, -9.0, 0, -0.001, -70.0))
    with pytest.raises(ValueError, match="60° S"):
        WorldCoverWaterMask(source=coast)(antarctic)
    with pytest.raises(TypeError, match="georeferenced GeoArray"):
        WorldCoverWaterMask(source=coast)(np.zeros((4, 4)))


@pytest.mark.validation
def test_the_public_archive_has_lake_pontchartrain() -> None:
    """A lake that a 1:10m coastline calls land is water in the real product."""
    x, y = Transformer.from_crs(4326, 32615, always_xy=True).transform(-90.1, 30.2)
    lake = GeoArray(np.zeros((10, 10)), (60, 0, x, 0, -60, y), 32615, dims=("y", "x"))
    assert np.asarray(WorldCoverWaterMask()(lake)).all()
