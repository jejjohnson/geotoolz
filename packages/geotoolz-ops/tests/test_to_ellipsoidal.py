"""ToEllipsoidal: orthometric heights to heights above WGS84 (#864).

The expected undulations are PROJ's own test values, not computed here:

- PROJ ``test/gie/epsg_grid.gie`` ("Test EGM2008 grid"): EPSG:4979 (55° N,
  12° E, h = 10 m) goes to EPSG:9518 (WGS 84 + EGM2008) as H = -27.8257 m
  at 0.1 mm tolerance, so N_g = 37.8257 m.
- PROJ ``test/unit/test_network.cpp`` (``curl_vgridshift_egm08``): EPSG:4979
  (30° S, 150° E, h = 0) goes to EPSG:4326+3855 as H = -31.89 m ± 1 cm, so
  N_g = 31.89 m.

The grid is ``tests/data/proj/us_nga_egm08_25.tif``: a 25 x 25 cell
(about 1°) crop of PROJ's ``us_nga_egm08_25.tif`` (cdn.proj.org, derived
from NGA's EGM2008 2.5 arc-minute grid, public domain) around (12° E, 55° N), with its
metadata kept, so PROJ finds it offline. The second point is outside the crop
and is read over PROJ's network in an ``integration`` test.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from geoarray import GeoArray
from geoarray.coords import Vertical
from pyproj import Transformer

import geoops as gz


pyproj_datadir = pytest.importorskip("pyproj.datadir")
pyproj_network = pytest.importorskip("pyproj.network")

GRID_DIR = Path(__file__).parent / "data" / "proj"
EGM2008 = Vertical(kind="height", units="m", positive="up", datum="EGM2008")
#: PROJ test/gie/epsg_grid.gie: N_g at (55° N, 12° E), metres
N_55N_12E = 10.0 - (-27.8257)
#: PROJ test/unit/test_network.cpp: N_g at (30° S, 150° E), metres
N_30S_150E = 0.0 - (-31.89)


@pytest.fixture
def egm2008_grid() -> Iterator[None]:
    """PROJ sees the cropped EGM2008 grid, with its network off."""
    network = pyproj_network.is_network_enabled()
    data_dir = pyproj_datadir.get_data_dir()
    pyproj_network.set_network_enabled(False)
    pyproj_datadir.append_data_dir(str(GRID_DIR))
    yield
    pyproj_datadir.set_data_dir(data_dir)
    pyproj_network.set_network_enabled(network)


def _dem(
    heights: np.ndarray,
    lon: float = 12.0,
    lat: float = 55.0,
    *,
    vertical: Vertical | None = EGM2008,
    fill_value: float | None = -9999.0,
) -> GeoArray:
    """A lon/lat DEM whose pixel (0, 0) is centred on (lon, lat), 0.01° cells."""
    transform = (0.01, 0.0, lon - 0.005, 0.0, -0.01, lat + 0.005)
    attrs = {} if vertical is None else {"vertical": vertical}
    dims = "y x" if heights.ndim == 2 else "band y x"
    return GeoArray(
        heights, transform, "EPSG:4326", dims=dims, fill_value=fill_value, attrs=attrs
    )


def test_the_undulation_matches_proj_egm2008_test_value(egm2008_grid: None) -> None:
    heights = np.array([[120.0, 130.0], [140.0, 150.0]])
    out = gz.geom.ToEllipsoidal()(_dem(heights))
    # pixel (0, 0) is centred on PROJ's test point
    assert float(out.data[0, 0]) - 120.0 == pytest.approx(N_55N_12E, abs=1e-4)
    # the undulation varies smoothly by millimetres to centimetres over 0.01°
    np.testing.assert_allclose(np.asarray(out.data) - heights, N_55N_12E, atol=0.1)


def test_a_projected_dem_reads_the_undulation_at_its_pixel_centres(
    egm2008_grid: None,
) -> None:
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True).transform(
        12.0, 55.0
    )
    transform = (30.0, 0.0, x - 15.0, 0.0, -30.0, y + 15.0)
    dem = GeoArray(
        np.full((2, 2), 50.0, dtype=np.float64),
        transform,
        "EPSG:32633",
        dims="y x",
        attrs={"vertical": EGM2008},
    )
    out = gz.geom.ToEllipsoidal(geoid="egm2008")(dem)
    assert float(out.data[0, 0]) - 50.0 == pytest.approx(N_55N_12E, abs=1e-4)


def test_the_output_is_on_wgs84_and_keeps_its_grid(egm2008_grid: None) -> None:
    heights = np.stack([np.full((2, 3), 10.0), np.full((2, 3), 20.0)])
    dem = _dem(heights).with_attrs(source="copernicus-dem-30")
    out = gz.geom.ToEllipsoidal()(dem)
    assert out.attrs["vertical"] == Vertical(
        kind="height", units="m", positive="up", datum="WGS84"
    )
    assert out.attrs["source"] == "copernicus-dem-30"
    assert out.shape == dem.shape and out.dims == dem.dims
    np.testing.assert_array_equal(np.asarray(out.transform), np.asarray(dem.transform))
    assert out.crs == dem.crs and out.fill_value == dem.fill_value
    # one undulation per pixel, added to every band
    np.testing.assert_allclose(
        np.asarray(out.data[1]) - np.asarray(out.data[0]), 10.0, atol=1e-9
    )
    # already ellipsoidal: returned as it is
    assert gz.geom.ToEllipsoidal()(out) is out


def test_nodata_keeps_the_fill(egm2008_grid: None) -> None:
    heights = np.array([[120.0, -9999.0], [np.nan, 150.0]])
    out = np.asarray(gz.geom.ToEllipsoidal()(_dem(heights)).data)
    assert out[0, 1] == -9999.0 and np.isnan(out[1, 0])
    assert out[0, 0] > 150.0


def test_a_dem_without_a_datum_is_refused() -> None:
    with pytest.raises(ValueError, match="no vertical datum"):
        gz.geom.ToEllipsoidal()(_dem(np.zeros((2, 2)), vertical=None))
    no_datum = Vertical(kind="height", units="m", positive="up")
    with pytest.raises(ValueError, match="no vertical datum"):
        gz.geom.ToEllipsoidal()(_dem(np.zeros((2, 2)), vertical=no_datum))


def test_the_wrong_vertical_or_geoid_is_refused() -> None:
    depth = Vertical(kind="depth", units="m", positive="down", datum="EGM2008")
    with pytest.raises(ValueError, match="positive up"):
        gz.geom.ToEllipsoidal()(_dem(np.zeros((2, 2)), vertical=depth))
    with pytest.raises(ValueError, match="geoid='EGM96'"):
        gz.geom.ToEllipsoidal(geoid="EGM96")(_dem(np.zeros((2, 2))))
    navd = Vertical(kind="height", units="m", positive="up", datum="NAVD88")
    with pytest.raises(ValueError, match="not a geoid"):
        gz.geom.ToEllipsoidal()(_dem(np.zeros((2, 2)), vertical=navd))
    with pytest.raises(TypeError, match="GeoArray"):
        gz.geom.ToEllipsoidal()(np.zeros((2, 2)))


def test_a_missing_geoid_grid_raises_instead_of_returning_the_input() -> None:
    from pyproj.transformer import TransformerGroup

    network = pyproj_network.is_network_enabled()
    pyproj_network.set_network_enabled(False)
    try:
        if TransformerGroup("EPSG:4326+5773", "EPSG:4979").best_available:
            pytest.skip("the EGM96 grid is installed on this machine")
        egm96 = Vertical(kind="height", units="m", positive="up", datum="EGM96")
        with pytest.raises(RuntimeError, match=r"us_nga_egm96_15\.tif"):
            gz.geom.ToEllipsoidal()(_dem(np.zeros((2, 2)), vertical=egm96))
    finally:
        pyproj_network.set_network_enabled(network)


def test_a_pixel_off_the_grid_raises(egm2008_grid: None) -> None:
    # 150° E, 30° S is outside the cropped grid and the network is off
    with pytest.raises(ValueError, match="outside"):
        gz.geom.ToEllipsoidal()(_dem(np.zeros((2, 2)), lon=150.0, lat=-30.0))


def test_a_failed_read_is_tried_again_with_certificates(
    egm2008_grid: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PROJ on Ubuntu finds no certificates once rasterio is imported (#922)."""
    bundles: list[str | bool] = []
    monkeypatch.setattr(pyproj_network, "is_network_enabled", lambda: True)
    monkeypatch.setattr(pyproj_network, "set_ca_bundle_path", bundles.append)
    for name in ("CURL_CA_BUNDLE", "SSL_CERT_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PROJ_CURL_CA_BUNDLE", "/some/bundle.pem")
    dem = _dem(np.zeros((2, 2)), lon=150.0, lat=-30.0)
    with pytest.raises(ValueError, match="could not download"):
        gz.geom.ToEllipsoidal()(dem)
    monkeypatch.delenv("PROJ_CURL_CA_BUNDLE")
    with pytest.raises(ValueError, match="could not download"):
        gz.geom.ToEllipsoidal()(dem)
    # the bundle the environment names, else certifi's
    assert bundles == ["/some/bundle.pem", True]


@pytest.mark.validation
def test_the_undulation_matches_proj_network_test_value() -> None:
    """Over PROJ's network (cdn.proj.org): the full grid, a second PROJ value."""
    network = pyproj_network.is_network_enabled()
    pyproj_network.set_network_enabled(True)
    try:
        out = gz.geom.ToEllipsoidal()(_dem(np.zeros((1, 1)), lon=150.0, lat=-30.0))
    finally:
        pyproj_network.set_network_enabled(network)
    assert float(out.data[0, 0]) == pytest.approx(N_30S_150E, abs=1e-2)
