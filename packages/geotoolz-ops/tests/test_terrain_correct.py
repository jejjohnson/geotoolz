"""`geom.TerrainCorrect`: a GRD scene in radar geometry to γ⁰ on a DEM's grid (#865).

Every scene is synthetic (`_sar_scene`): a straight orbit looking at a
DEM near (0°, 0°) at about 40° of incidence, with β⁰ the same everywhere.
"""

from __future__ import annotations

from types import SimpleNamespace

import _sar_scene as sar
import numpy as np
import pytest
from geophysix.earth import geodetic_to_ecef
from radiomax.sar import (
    dn_to_backscatter,
    local_angles,
    orbit_state,
    radar_coordinates,
)

from geoops._src.geo import pixel_xy
from geoops.geom import TerrainCorrect
from geoops.geom._src.stencil import read_out


def _correct(scene: tuple, **kwargs: object) -> np.ndarray:
    dem, annotation, calibration, swath = scene
    op = TerrainCorrect(
        dem=dem, annotation=annotation, calibration=calibration, **kwargs
    )
    return op(swath)


def _cell_geometry(dem, annotation) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cells' ECEF centres on the ellipsoid, (line, j), and ellipsoid incidence."""
    rows, cols = np.indices(dem.shape)
    lon, lat = pixel_xy(dem.transform, rows, cols)
    target = np.stack(geodetic_to_ecef(lon, lat, 0.0), axis=-1).reshape(-1, 3)
    line, column = radar_coordinates(target, annotation)
    time = annotation.first_line_time + line * annotation.azimuth_interval
    position, velocity, _ = orbit_state(
        time,
        annotation.orbit_time,
        annotation.orbit_position,
        annotation.orbit_velocity,
    )
    lam, phi = np.deg2rad(lon.ravel()), np.deg2rad(lat.ravel())
    up = np.stack(
        [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)], axis=-1
    )
    theta, _ = local_angles(target, position, velocity, up)
    return line, column, theta.reshape(dem.shape)


#: (DEM spacing in degrees, radar spacing in m): about 11 m against 30 m, and
#: about 30 m (a Copernicus DEM) against 10 m, coarser than the radar grid.
FLAT_CASES = [(1e-4, 30.0), (2.7e-4, 10.0)]


@pytest.mark.parametrize(("step", "radar"), FLAT_CASES)
def test_flat_scene_gives_beta0_tan_theta_and_no_mask(
    step: float, radar: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On flat ground gamma0 = beta0 tan(theta), theta_loc = theta, no mask.

    The footprint reference cancels the aliasing of the facets on the radar
    grid and the partial cover at the DEM's edge. Measured on these scenes,
    every cell included: gamma0 within 1.7e-5 (11 m DEM, 30 m radar) and
    1.2e-6 (30 m DEM, 10 m radar, upsampled 4 times) of beta0 tan(theta).
    """
    monkeypatch.setattr(sar, "DEM_STEP", step)
    monkeypatch.setattr(sar, "SPACING", radar)
    scene = sar.scene(sar.dem_heights(round(0.02 / step)))
    out = _correct(scene)
    assert out.attrs["band_names"] == (
        "gamma0",
        "local_incidence",
        "layover_shadow_mask",
    )
    gamma0, incidence, mask = np.asarray(out.data)
    _, _, theta = _cell_geometry(scene[0], scene[1])
    want = sar.BETA0 * np.tan(np.deg2rad(theta))
    np.testing.assert_allclose(gamma0, want, rtol=1e-4)
    np.testing.assert_allclose(incidence, theta, atol=1e-3)
    assert np.all(mask == 0.0)


@pytest.mark.parametrize("scheme", ["cubic", "cubic_spline"])
def test_the_wide_schemes_flatten_too(scheme: str) -> None:
    """Radar pixels no facet reaches cost the cells that read them, not all (#1015).

    Measured on this scene: within 4e-6 of beta0 tan(theta) for both schemes.
    """
    scene = sar.scene(sar.dem_heights(60))
    gamma0 = np.asarray(_correct(scene, scheme=scheme).data)[0]
    _, _, theta = _cell_geometry(scene[0], scene[1])
    want = sar.BETA0 * np.tan(np.deg2rad(theta))
    # 4 taps of 30 m reach at most 2 radar pixels, 6 cells of 11 m, past the edge
    assert np.isfinite(gamma0[6:-6, 6:-6]).all()
    valid = np.isfinite(gamma0)
    np.testing.assert_allclose(gamma0[valid], want[valid], rtol=1e-4)


def test_flatten_false_reads_sigma0_at_the_cells() -> None:
    """``flatten=False``: sigma⁰ from the calibration, read by the geocoding H."""
    scene = sar.scene(sar.dem_heights(60))
    dem, annotation, calibration, swath = scene
    out = _correct(scene, flatten=False, masks=False)
    assert out.attrs["band_names"] == ("sigma0", "local_incidence")
    line, column, _ = _cell_geometry(dem, annotation)
    sigma0 = dn_to_backscatter(np.asarray(swath.data), calibration.sigma0)
    h = read_out(swath.shape, line, column, "bilinear")
    want = h(sigma0).reshape(dem.shape)
    np.testing.assert_allclose(np.asarray(out.data)[0], want, rtol=1e-12)


def _mask_bits(hill: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    out = _correct(sar.scene(sar.dem_heights(200, hill=hill)))
    mask = np.asarray(out.data)[2].astype(int)
    return (mask & 2) > 0, (mask & 1) > 0


def test_steep_hill_has_layover_in_front_and_shadow_behind() -> None:
    """A 600 m hill (sigma 300 m, slopes to 50.5°) seen at about 40.6°.

    Its steepest slopes pass the incidence (layover) and the 49.4° that
    makes the back slope hide from the radar (shadow). The sensor is to the
    west, at lower column numbers: the layover is mostly in front of the
    peak, the shadow behind it, and nothing beyond three sigma is masked.
    """
    layover, shadow = _mask_bits((600.0, 300.0))
    centre = (200 - 1) / 2.0
    cols = np.indices((200, 200))[1]
    assert layover.any() and shadow.any()
    assert np.mean(cols[layover] < centre) > 0.9
    assert np.all(cols[shadow] > centre)
    metres = sar.DEM_STEP * np.pi / 180.0 * 6378137.0
    distance = np.hypot(*(np.indices((200, 200)) - centre)) * metres
    assert not (layover | shadow)[distance > 900.0].any()


def test_gentle_hill_has_no_mask() -> None:
    """A 300 m hill, sigma 300 m (slopes to 31°): no layover and no shadow."""
    layover, shadow = _mask_bits((300.0, 300.0))
    assert not layover.any()
    assert not shadow.any()


def test_refuses_a_plain_raster() -> None:
    dem, annotation, calibration, _ = sar.scene(sar.dem_heights(20))
    op = TerrainCorrect(dem=dem, annotation=annotation, calibration=calibration)
    with pytest.raises(TypeError, match=r"TerrainCorrect expects a geoarray\.GeoSwath"):
        op(dem)


def test_refuses_a_dem_without_datum() -> None:
    dem, annotation, calibration, swath = sar.scene(sar.dem_heights(20))
    bare = dem.with_attrs(vertical=None)
    op = TerrainCorrect(dem=bare, annotation=annotation, calibration=calibration)
    with pytest.raises(ValueError, match="no vertical datum"):
        op(swath)


def test_refuses_a_calibration_of_another_shape() -> None:
    dem, annotation, _, swath = sar.scene(sar.dem_heights(20))
    small = SimpleNamespace(beta0=np.ones((2, 2)), sigma0=np.ones((2, 2)))
    op = TerrainCorrect(dem=dem, annotation=annotation, calibration=small)
    with pytest.raises(ValueError, match=r"calibration\.beta0"):
        op(swath)
