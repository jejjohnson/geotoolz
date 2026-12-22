"""`mercator_local_grid` and `f_beta_plane` (#733)."""

from __future__ import annotations

import numpy as np
import pytest
from xrproducts.types import BBox

from xrops.geom import mercator_local_grid
from xrops.grad import EARTH_RADIUS, OMEGA
from xrops.ocn import f_beta_plane


MED = BBox(-6.0, 36.5, 30.0, 46.0)


def _mercator(lon, lat, ref_lat, bbox):
    """The formulas of the ticket, by hand."""
    scale = EARTH_RADIUS * np.cos(np.deg2rad(ref_lat))

    def psi(phi):
        return np.log(np.tan(np.pi / 4 + np.deg2rad(phi) / 2))

    x = scale * np.deg2rad(lon - bbox.lon_min)
    return x, scale * (psi(lat) - psi(bbox.lat_min))


def test_f_beta_plane_at_the_equator_the_pole_and_between() -> None:
    f0, beta = f_beta_plane(0.0)
    assert f0 == 0.0 and beta == pytest.approx(2 * OMEGA / EARTH_RADIUS, rel=1e-14)
    f0, beta = f_beta_plane(90.0)
    assert f0 == pytest.approx(2 * OMEGA, rel=1e-14)
    assert beta == pytest.approx(0.0, abs=1e-26)
    # β is the slope of f northward on the same sphere
    step = 1e-3
    north, south = (f_beta_plane(-38.0 + s)[0] for s in (step, -step))
    slope = (north - south) / (EARTH_RADIUS * np.deg2rad(2 * step))
    assert f_beta_plane(-38.0)[1] == pytest.approx(slope, rel=1e-8)


def test_grid_layout() -> None:
    grid = mercator_local_grid(MED, ref_lat=38.0, nx=128, ny=64)
    assert dict(grid.sizes) == {"y": 64, "x": 128} and not grid.data_vars
    assert grid["lon"].dims == grid["lat"].dims == ("y", "x")
    lx, ly = grid.attrs["Lx_m"], grid.attrs["Ly_m"]
    want = EARTH_RADIUS * np.cos(np.deg2rad(38.0)) * np.deg2rad(42.5)
    assert lx == pytest.approx(want, rel=1e-12)
    # centres of equal cells that fill the domain from 0
    np.testing.assert_allclose(grid["x"], (np.arange(128) + 0.5) * lx / 128)
    np.testing.assert_allclose(grid["y"], (np.arange(64) + 0.5) * ly / 64)
    assert grid.attrs["ref_lat_deg"] == 38.0
    assert grid.attrs["projection"] == "mercator"
    assert grid.attrs["lon_bounds"] == [-6.0, 36.5]
    assert grid.attrs["lat_bounds"] == [30.0, 46.0]


@pytest.mark.parametrize("ref_lat", [38.0, 0.0, -20.0])
def test_lon_lat_map_back_to_x_y(ref_lat: float) -> None:
    grid = mercator_local_grid(MED, ref_lat=ref_lat, nx=9, ny=7)
    x, y = _mercator(grid["lon"].values, grid["lat"].values, ref_lat, MED)
    np.testing.assert_allclose(x, np.broadcast_to(grid["x"], x.shape), atol=1e-5)
    np.testing.assert_allclose(y.T, np.broadcast_to(grid["y"], y.T.shape), atol=1e-5)


def test_centre_of_a_symmetric_box_is_the_reference_latitude() -> None:
    # y stretches poleward, so the middle sits just north of 38 (0.17 degrees)
    grid = mercator_local_grid(BBox(0.0, 10.0, 33.0, 43.0), ref_lat=38.0, nx=5, ny=33)
    cell = float(np.diff(grid["lat"][:, 0]).max())
    assert 0.0 < float(grid["lat"][16, 0]) - 38.0 < cell
    np.testing.assert_allclose(grid["lon"][:, 2], 5.0)
    equator = mercator_local_grid(BBox(0.0, 1.0, -9.0, 9.0), ref_lat=0.0, nx=1, ny=3)
    np.testing.assert_allclose(equator["lat"][1], 0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("bbox", "first", "last"),
    [
        (BBox(170.0, -170.0, -10.0, 10.0), 172.5, 187.5),
        (BBox(300.0, 320.0, -10.0, 10.0), 302.5, 317.5),
        (BBox(-180.0, 180.0, -60.0, 60.0), -135.0, 135.0),
    ],
)
def test_longitudes_run_on_from_the_west_side(bbox, first, last) -> None:
    lon = mercator_local_grid(bbox, ref_lat=0.0, nx=4, ny=3)["lon"].values
    np.testing.assert_allclose(lon[0, [0, -1]], [first, last])


@pytest.mark.parametrize(
    ("bbox", "kw", "match"),
    [
        (MED, {"nx": 0}, "positive"),
        (MED, {"ref_lat": 90.0}, "ref_lat"),
        (BBox(0.0, 0.0, 0.0, 1.0), {}, "area"),
        (BBox(0.0, 1.0, 5.0, 5.0), {}, "area"),
        (BBox(0.0, 1.0, 0.0, 90.0), {}, "pole"),
    ],
)
def test_bad_arguments(bbox, kw, match) -> None:
    args = {"ref_lat": 38.0, "nx": 4, "ny": 4, **kw}
    with pytest.raises(ValueError, match=match):
        mercator_local_grid(bbox, **args)
