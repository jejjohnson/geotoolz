"""Geometry operator tests.

Three tiers:

- **Tier-A**: pure-numpy primitives in
  :mod:`geoops.geom._src.array` (feather kernel, slicing math,
  validity mask, resampling resolution).
- **Tier-B**: ``GeoArray`` round-trip checks for every Operator,
  with transform + CRS propagation asserted explicitly.
- **Tier-C**: hydra-zen ``builds()`` round-trip for the YAML-safe
  Operators.
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pytest
from _helpers import toy_fill
from affine import Affine
from geoarray import FrozenAttrs, GeoArray
from geopatcher import spatial
from radiomax.geometry import apparent_position, scan_angles
from rasterio.enums import Resampling
from rasterio.windows import WindowError
from shapely.geometry import box

import geoops as gz
from geoops._src.blending import triangular_weights
from geoops._src.geo import affine_of
from geoops.geom._src import array as geom_array


def _gt(values: np.ndarray | None = None) -> GeoArray:
    if values is None:
        values = np.arange(1 * 5 * 7, dtype=np.float32).reshape(1, 5, 7)
    return GeoArray(
        values,
        transform=Affine(1, 0, 10, 0, -1, 20),
        crs="EPSG:4326",
        fill_value=toy_fill(values),
    )


# ----------------------------------------------------------------------------
# Tier-A: pure-numpy primitives
# ----------------------------------------------------------------------------


def test_array_feather_weights_ramps_from_centre_to_edge() -> None:
    weights = geom_array.feather_weights((5, 5), width=2)
    assert weights.dtype == np.float32
    # Centre pixel hits the saturated plateau (>= 1).
    assert weights[2, 2] == pytest.approx(1.0)
    # Corner pixel is ramped down.
    assert weights[0, 0] < weights[2, 2]
    # Symmetry along both axes.
    np.testing.assert_array_equal(weights, weights.T)


def test_array_feather_weights_zero_width_returns_ones() -> None:
    weights = geom_array.feather_weights((3, 4), width=0)
    np.testing.assert_array_equal(weights, np.ones((3, 4), dtype=np.float32))


def test_array_feather_weights_wrap_shared_triangular_kernel() -> None:
    np.testing.assert_array_equal(
        geom_array.feather_weights((5, 7), width=2),
        triangular_weights((5, 7), width=2),
    )


def test_array_resolve_resampling_handles_aliases_and_enum() -> None:
    assert geom_array.resolve_resampling("linear") == Resampling.bilinear
    assert geom_array.resolve_resampling("bicubic") == Resampling.cubic
    assert geom_array.resolve_resampling("nearest") == Resampling.nearest
    # Passthrough for enum members.
    assert geom_array.resolve_resampling(Resampling.mode) == Resampling.mode


def test_array_center_offsets_and_north_up() -> None:
    assert geom_array.center_offsets((10, 10), (4, 4)) == (3, 3)
    assert geom_array.center_offsets((5, 5), (5, 5)) == (0, 0)
    assert geom_array.is_north_up(Affine(1, 0, 0, 0, -1, 0)) is True
    assert geom_array.is_north_up(Affine(1, 0.1, 0, 0, -1, 0)) is False
    # South-up (``e > 0``) and east-to-west (``a < 0``) grids are flipped.
    assert geom_array.is_north_up(Affine(1, 0, 0, 0, 1, 0)) is False
    assert geom_array.is_north_up(Affine(-1, 0, 0, 0, -1, 0)) is False


def test_array_valid_pixel_mask_handles_dtypes_and_collapse() -> None:
    arr = np.array([[1.0, -9999.0], [3.0, 4.0]], dtype=np.float32)
    np.testing.assert_array_equal(
        geom_array.valid_pixel_mask(arr, -9999),
        np.array([[True, False], [True, True]]),
    )
    # NaN sentinel path.
    nan_arr = np.array([[np.nan, 1.0]], dtype=np.float32)
    np.testing.assert_array_equal(
        geom_array.valid_pixel_mask(nan_arr, float("nan")),
        np.array([[False, True]]),
    )
    # None short-circuits to all-True.
    np.testing.assert_array_equal(
        geom_array.valid_pixel_mask(arr, None),
        np.ones_like(arr, dtype=bool),
    )
    # Multi-band collapse along the leading axis.
    multi = np.stack([arr, arr.copy()], axis=0)
    np.testing.assert_array_equal(
        geom_array.valid_pixel_mask(multi, -9999),
        np.array([[True, False], [True, True]]),
    )


def test_array_target_slices_clips_tile_outside_target() -> None:
    target = Affine(1, 0, 0, 0, -1, 0)
    tile = Affine(1, 0, 4, 0, -1, -4)  # tile lower-right corner
    out_slc, tile_slc = geom_array.target_slices(tile, (4, 4), target, (8, 8))
    assert out_slc == (slice(4, 8), slice(4, 8))
    assert tile_slc == (slice(0, 4), slice(0, 4))


def test_array_target_slices_empty_when_tile_fully_past_target() -> None:
    """Tiles fully off the target grid must return empty (non-negative) slices.

    Reproduces the bug where ``target_slices`` could return slices with
    negative starts/stops when a tile lies entirely outside the target
    window (e.g. when ``Stitch`` is given a custom ``target_shape``
    smaller than the union of tile bounds). Downstream blending would
    then write into wrapped-around indices.
    """
    target = Affine(1, 0, 0, 0, -1, 0)
    # Tile fully past the bottom-right of an 8x8 target.
    past_br = Affine(1, 0, 10, 0, -1, -10)
    out_slc, tile_slc = geom_array.target_slices(past_br, (4, 4), target, (8, 8))
    assert out_slc == (slice(0, 0), slice(0, 0))
    assert tile_slc == (slice(0, 0), slice(0, 0))
    # Tile fully past the top-left (negative row/col offset).
    past_tl = Affine(1, 0, -10, 0, -1, 10)
    out_slc, tile_slc = geom_array.target_slices(past_tl, (4, 4), target, (8, 8))
    assert out_slc == (slice(0, 0), slice(0, 0))
    assert tile_slc == (slice(0, 0), slice(0, 0))
    # All four slice bounds must be non-negative.
    for slc in (*out_slc, *tile_slc):
        assert slc.start >= 0 and slc.stop >= 0


# ----------------------------------------------------------------------------
# Tier-B: Operator round-trips
# ----------------------------------------------------------------------------


def test_geom_module_is_public() -> None:
    assert gz.geom.Tile is gz.geom.Tile


def test_pad_to_then_crop_to_recovers_original_values() -> None:
    gt = _gt()

    padded = gz.geom.PadTo(shape=(9, 11), fill_value=-9999)(gt)
    cropped = gz.geom.CropTo(shape=gt.shape[-2:])(padded)

    assert cropped.shape == gt.shape
    np.testing.assert_array_equal(np.asarray(cropped), np.asarray(gt))
    assert cropped.grid == gt.grid


def test_tile_then_stitch_reconstructs_original_with_crs_preserved() -> None:
    gt = _gt()

    tiles = gz.geom.Tile(size=(3, 4))(gt)
    stitched = gz.geom.Stitch(blend="average")(tiles)

    assert stitched.shape == gt.shape
    np.testing.assert_allclose(np.asarray(stitched), np.asarray(gt))
    assert stitched.grid == gt.grid
    # CRS propagation through the round-trip.
    assert str(stitched.crs) == str(gt.crs)
    # Affine origin matches.
    assert affine_of(stitched) == affine_of(gt)


def test_stitch_masks_fill_sentinels_from_padded_tiles() -> None:
    """Stitch must ignore the fill sentinel that boundless reads produce.

    Hand-build two tiles where the right tile has its rightmost column
    padded with the fill value; the blended output must reproduce the
    real values, not average in the sentinel.
    """
    crs = "EPSG:4326"
    fill = -9999.0
    real = np.ones((1, 3, 3), dtype=np.float32)
    left = GeoArray(
        real,
        transform=Affine(1, 0, 0, 0, -1, 3),
        crs=crs,
        fill_value=fill,
    )
    padded = np.array(
        [[[1.0, 1.0, fill], [1.0, 1.0, fill], [1.0, 1.0, fill]]],
        dtype=np.float32,
    )
    right = GeoArray(
        padded,
        transform=Affine(1, 0, 3, 0, -1, 3),
        crs=crs,
        fill_value=fill,
    )
    stitched = gz.geom.Stitch(blend="average")([left, right])
    out = np.asarray(stitched)
    # Sentinel pixels did not bleed, and the trailing all-sentinel column
    # (Tile's edge padding) is cropped off: only genuine values remain.
    assert out.shape == (1, 3, 5)
    np.testing.assert_array_equal(out, np.ones((1, 3, 5)))
    # Pinning the target grid keeps the padded column, filled with the fill.
    pinned = np.asarray(
        gz.geom.Stitch(blend="average", target_shape=(3, 6))([left, right])
    )
    assert pinned.shape == (1, 3, 6)
    np.testing.assert_array_equal(pinned[..., :5], np.ones((1, 3, 5)))
    np.testing.assert_array_equal(pinned[..., 5], np.full((1, 3), fill))


def test_reproject_like_matches_reference_grid_and_propagates_crs() -> None:
    gt = _gt()
    like = GeoArray(
        np.zeros((1, 3, 4), dtype=np.float32),
        transform=Affine(2, 0, 10, 0, -2, 20),
        crs="EPSG:4326",
        fill_value=-9999,
    )

    out = gz.geom.ReprojectLike(like=like, resampling="nearest")(gt)

    assert out.grid == like.grid
    assert str(out.crs) == str(like.crs)
    assert affine_of(out) == affine_of(like)


def test_resize_resample_and_crop_to_bounds() -> None:
    gt = _gt()

    resized = gz.geom.Resize(shape=(10, 14))(gt)
    resampled = gz.geom.Resample(resolution=(2, 2))(gt)
    cropped = gz.geom.CropToBounds(bounds=(12, 16, 15, 19), crs="EPSG:4326")(gt)

    assert resized.shape == (1, 10, 14)
    assert resampled.shape == (1, 2, 4)
    assert cropped.shape == (1, 3, 3)
    assert gz.geom.Resize(shape=(1, 1)).get_config()["shape"] == [1, 1]
    # CRS preserved through every resize / crop path.
    assert str(resized.crs) == str(gt.crs)
    assert str(resampled.crs) == str(gt.crs)
    assert str(cropped.crs) == str(gt.crs)


@pytest.mark.parametrize("crs", [None, "EPSG:4326", "EPSG:3857"])
def test_crop_to_bounds_matches_read_from_bounds(crs: str | None) -> None:
    from geoarray.interop.georeader import from_georeader, to_georeader
    from georeader import read
    from rasterio.warp import transform_bounds

    gt = _gt().with_attrs(band_names=["b1"])
    # Partial-pixel bounds: every pixel they touch is kept (outer
    # rounding), so the crop is 4 x 4 rather than the 3 x 3 that nearest
    # rounding of the window used to give.
    bounds = (12.4, 16.4, 15.6, 19.6)
    if crs == "EPSG:3857":
        bounds = transform_bounds("EPSG:4326", crs, *bounds)

    cropped = gz.geom.CropToBounds(bounds=bounds, crs=crs)(gt)
    # georeader is the oracle here.
    expected = from_georeader(
        read.read_from_bounds(to_georeader(gt), bounds, crs_bounds=crs, boundless=False)
    )

    assert cropped.shape == expected.shape == (1, 4, 4)
    assert affine_of(cropped) == affine_of(expected)
    np.testing.assert_array_equal(np.asarray(cropped), np.asarray(expected))
    np.testing.assert_array_equal(np.asarray(cropped), np.asarray(gt)[:, 0:4, 2:6])
    assert cropped.fill_value == gt.fill_value
    assert cropped.attrs["band_names"] == ("b1",)


def test_crop_to_bounds_clips_to_the_carrier_and_rejects_disjoint_bounds() -> None:
    gt = _gt()
    clipped = gz.geom.CropToBounds(bounds=(8.5, 13.0, 12.5, 30.0))(gt)
    assert clipped.shape == (1, 5, 3)
    assert affine_of(clipped) == affine_of(gt)
    with pytest.raises(WindowError):
        gz.geom.CropToBounds(bounds=(100.0, 50.0, 101.0, 51.0))(gt)


def test_crop_to_validates_target_and_anchor() -> None:
    gt = _gt()

    upper_left = gz.geom.CropTo(shape=(2, 3), anchor="upper_left")(gt)

    np.testing.assert_array_equal(np.asarray(upper_left), np.asarray(gt)[..., :2, :3])
    with pytest.raises(ValueError, match="Cannot crop"):
        gz.geom.CropTo(shape=(6, 7))(gt)
    with pytest.raises(ValueError, match="anchor"):
        gz.geom.CropTo(shape=(2, 2), anchor="lower_right")(gt)


def test_sliding_window_and_tile_validate_stride() -> None:
    gt = _gt()

    tiles = gz.geom.SlidingWindow(size=(3, 3), overlap=1)(gt)

    assert tiles
    assert gz.geom.SlidingWindow(size=(3, 3), overlap=1).get_config() == {
        "size": [3, 3],
        "overlap": 1,
    }
    with pytest.raises(ValueError, match="stride"):
        gz.geom.Tile(size=(3, 3), stride=(4, 3))(gt)


def test_rasterize_and_vectorize_round_trip_geometry() -> None:
    gt = _gt(np.zeros((5, 7), dtype=np.uint8))
    geometry = box(12, 16, 15, 19)

    mask = gz.geom.Rasterize(geometries=[geometry], fill_value=0)(gt)
    polygons = gz.geom.Vectorize(min_area_px=0.5, simplify_tolerance=0.0)(mask)

    assert np.asarray(mask).sum() > 0
    assert polygons
    assert sum(polygon.area for polygon in polygons) == pytest.approx(geometry.area)


def test_rasterize_like_accepts_geodataframe_and_default_column() -> None:
    like = _gt(np.zeros((5, 7), dtype=np.uint8))
    dataframe = gpd.GeoDataFrame(
        {"value": [3]},
        geometry=[box(12, 16, 15, 19)],
        crs="EPSG:4326",
    )

    burned_values = gz.geom.RasterizeLike(
        like=like,
        geometries=dataframe,
        column="value",
    )()
    burned_default = gz.geom.RasterizeLike(like=like, geometries=dataframe)()

    assert np.asarray(burned_values).sum() == 27
    assert np.asarray(burned_default).sum() == 9


def test_stitch_blend_modes_and_errors() -> None:
    gt = _gt()
    tiles = gz.geom.Tile(size=(3, 4))(gt)

    for blend in ("first", "max", "feather"):
        stitched = gz.geom.Stitch(blend=blend, feather_width=1)(tiles)
        np.testing.assert_allclose(np.asarray(stitched), np.asarray(gt))

    with pytest.raises(ValueError, match="at least one"):
        gz.geom.Stitch()([])
    with pytest.raises(ValueError, match="blend"):
        gz.geom.Stitch(blend="unknown")(tiles)
    rotated = GeoArray(
        np.ones((1, 2, 2), dtype=np.float32),
        transform=Affine(1, 0.1, 0, 0, -1, 2),
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="north-up"):
        gz.geom.Stitch()([rotated])


def test_stitch_feather_matches_spatial_overlap_add() -> None:
    pytest.importorskip(
        "geopatcher",
        reason="geoops.patch_ops bridge requires the [patch] extra (geopatcher)",
    )
    from geopatcher import RasterField, SpatialPatcher

    from geoops.patch_ops import TriangularWindow

    gt = _gt()
    tiles = gz.geom.Tile(size=(3, 4), stride=(2, 3))(gt)

    stitched = gz.geom.Stitch(blend="feather", feather_width=2)(tiles)
    field = RasterField(gt)
    patcher = SpatialPatcher(
        geometry=spatial.geometry.Rectangular(size=(3, 4)),
        sampler=spatial.sampler.RegularStride(step=(2, 3)),
        window=TriangularWindow(width=2),
        aggregation=spatial.aggregation.OverlapAdd(),
    )

    patches = list(patcher.split(field))
    patch_stitched = spatial.aggregation.OverlapAdd().merge(patches, field.reader)

    assert patch_stitched.shape == gt.shape
    np.testing.assert_allclose(patch_stitched, np.asarray(gt), rtol=1e-6)
    np.testing.assert_allclose(patch_stitched, np.asarray(stitched), rtol=1e-6)


def test_stitch_feather_clips_valid_mask_for_custom_target_grid() -> None:
    fill = -9999.0
    tile = GeoArray(
        np.array([[[1.0, fill], [fill, 4.0]]], dtype=np.float32),
        transform=Affine(1, 0, 0, 0, -1, 2),
        crs="EPSG:4326",
        fill_value=fill,
    )

    stitched = gz.geom.Stitch(
        blend="feather",
        feather_width=1,
        target_shape=(1, 1),
        target_transform=Affine(1, 0, 1, 0, -1, 1),
    )([tile])

    np.testing.assert_array_equal(
        np.asarray(stitched),
        np.array([[[4.0]]], dtype=np.float32),
    )


def test_stitch_validates_north_up_on_every_tile() -> None:
    """A rotated/sheared tile in any position must raise, not just the first.

    Regression: the north-up check previously only validated
    ``tiles[0]``. A rotated later tile would silently misalign because
    ``target_slices`` assumes axis-aligned transforms for every tile.
    """
    north_up = GeoArray(
        np.ones((1, 2, 2), dtype=np.float32),
        transform=Affine(1, 0, 0, 0, -1, 2),
        crs="EPSG:4326",
    )
    rotated = GeoArray(
        np.ones((1, 2, 2), dtype=np.float32),
        transform=Affine(1, 0.1, 2, 0, -1, 2),
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="tile 1"):
        gz.geom.Stitch()([north_up, rotated])


def test_stitch_handles_target_shape_smaller_than_tile_union() -> None:
    """A custom ``target_shape`` smaller than the tile union must not error.

    Regression: ``target_slices`` produced negative-bound slices for
    tiles fully past the target window, causing the blender to wrap
    around and write into wrong pixels. The fix clamps slices and
    skips empty intersections.
    """
    crs = "EPSG:4326"
    fill = -9999.0
    transform = Affine(1, 0, 0, 0, -1, 4)
    # Four 2x2 tiles tiling a 4x4 grid; we then ask for a 2x2 target.
    tiles = [
        GeoArray(
            np.full((1, 2, 2), 1.0, dtype=np.float32),
            transform=Affine(1, 0, 0, 0, -1, 4),
            crs=crs,
            fill_value=fill,
        ),
        GeoArray(
            np.full((1, 2, 2), 2.0, dtype=np.float32),
            transform=Affine(1, 0, 2, 0, -1, 4),
            crs=crs,
            fill_value=fill,
        ),
        GeoArray(
            np.full((1, 2, 2), 3.0, dtype=np.float32),
            transform=Affine(1, 0, 0, 0, -1, 2),
            crs=crs,
            fill_value=fill,
        ),
        GeoArray(
            np.full((1, 2, 2), 4.0, dtype=np.float32),
            transform=Affine(1, 0, 2, 0, -1, 2),
            crs=crs,
            fill_value=fill,
        ),
    ]
    stitched = gz.geom.Stitch(
        blend="first",
        target_shape=(2, 2),
        target_transform=transform,
    )(tiles)
    # Only the top-left tile (value 1) should contribute to a 2x2 window
    # anchored at (0, 0); the other three are fully outside and must be
    # silently dropped, not wrapped.
    out = np.asarray(stitched)
    assert out.shape == (1, 2, 2)
    np.testing.assert_array_equal(out, np.full((1, 2, 2), 1.0, dtype=np.float32))


# ----------------------------------------------------------------------------
# BowtieCorrection (#160): a brute-force whiskbroom simulator
# ----------------------------------------------------------------------------
#
# The simulator below traces every detector's line of sight exactly (3-D
# ray / sphere intersection, no small-angle approximation) and reads a
# known ground scene at the hit point, producing a bowtied swath whose
# scans overlap along track. It is independent of the operator's
# first-order model, so agreement with the ground truth checks the model.

_R_KM = 6371.0088


def _ray_orbit_angle(
    theta: np.ndarray, phi: np.ndarray, altitude_km: float
) -> np.ndarray:
    """Along-track orbit angle ψ of the ground point seen at (θ, φ).

    Satellite at (0, 0, R + h), cross-track x, along-track y; the line of
    sight ``d = (cos φ sin θ, sin φ, -cos φ cos θ)`` hits the sphere
    ``|P + t·d| = R`` at the nearer root; ψ = atan2(G_y, G_z) is the
    rotation about the cross-track axis, the coordinate in which every
    scan advances by the same amount.
    """
    rh = _R_KM + altitude_km
    c = np.cos(phi) * np.cos(theta)
    t = rh * c - np.sqrt(rh**2 * c**2 - (rh**2 - _R_KM**2))
    g_y = t * np.sin(phi)
    g_z = rh - t * c
    return np.arctan2(g_y, g_z)


def _simulate_swath(
    scene,
    *,
    detectors: int,
    scans: int,
    theta: np.ndarray,
    ifov_rad: float,
    altitude_km: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Bowtied swath ``(H, W)`` and each sample's true row coordinate ``y``.

    ``y`` is along-track orbit angle in units of one nadir detector, with
    scans contiguous at nadir; ``scene(y, col)`` is the ground truth.
    """
    phi = (np.arange(detectors) - (detectors - 1) / 2) * ifov_rad
    half = detectors * ifov_rad / 2
    nadir_row = (
        _ray_orbit_angle(np.array(0.0), np.array(half), altitude_km)
        - _ray_orbit_angle(np.array(0.0), np.array(-half), altitude_km)
    ) / detectors
    offsets = _ray_orbit_angle(theta[None, :], phi[:, None], altitude_km) / nadir_row
    y = np.concatenate(
        [j * detectors + (detectors - 1) / 2 + offsets for j in range(scans)]
    )
    cols = np.broadcast_to(np.arange(theta.size)[None, :], y.shape)
    return scene(y, cols), y


def _smooth_scene(y: np.ndarray, col: np.ndarray) -> np.ndarray:
    return np.sin(2 * np.pi * y / 50.0) + np.cos(2 * np.pi * y / 40.0 + col / 9.0)


# max |∂²f/∂y²| of ``_smooth_scene``.
_SMOOTH_CURVATURE = (2 * np.pi / 50.0) ** 2 + (2 * np.pi / 40.0) ** 2


def _linear_error_bound(g_max: float) -> float:
    """Linear-interpolation error bound between detectors ``g`` rows apart.

    |f - f̂| ≤ g²/8 · max|f''| (plus a small allowance for the operator's
    first-order-in-IFOV detector spacing against the exact ray trace).
    """
    return g_max**2 / 8 * _SMOOTH_CURVATURE + 2e-3


# MODIS 1 km: 10 detectors, ±55°, 705 km, 1 km IFOV; 135 columns (odd, so
# the centre column is exactly nadir) keep the test fast.
_MODIS_N, _MODIS_SCANS, _MODIS_W = 10, 12, 135
_MODIS_THETA = np.deg2rad(55.0) * (2 * np.arange(_MODIS_W) + 1 - _MODIS_W) / _MODIS_W


def _modis_swath(scene) -> tuple[np.ndarray, np.ndarray]:
    return _simulate_swath(
        scene,
        detectors=_MODIS_N,
        scans=_MODIS_SCANS,
        theta=_MODIS_THETA,
        ifov_rad=1.0 / 705.0,
        altitude_km=705.0,
    )


def _modis_op(method: str) -> gz.geom.BowtieCorrection:
    return gz.geom.BowtieCorrection.modis(method=method)


def test_bowtie_synthetic_swath() -> None:
    height = _MODIS_N * _MODIS_SCANS
    rows = np.arange(height, dtype=np.float64)[:, None]

    # (a) Duplicated along-track ground is removed. On a scene whose value
    # is the ground row coordinate, the bowtied swath runs backwards at
    # every scan boundary of the edge columns (overlap: scan j's last
    # detectors see further than scan j+1's first ones)...
    ramp, _ = _modis_swath(lambda y, col: y)
    assert (np.diff(ramp[:, 0]) < 0).any()
    assert np.ptp(ramp[:, 0]) > height  # the bowtie wings extend the scan
    # ...while the corrected swath sees each ground row once, in order, on
    # the uniform nadir grid.
    out = np.asarray(_modis_op("linear")(ramp))
    assert out.shape == ramp.shape
    assert (np.diff(out, axis=0) > 0).all()
    np.testing.assert_allclose(out, np.broadcast_to(rows, out.shape), atol=5e-3)
    # Nearest lands within half an edge-of-scan detector (g/2 ≤ 1.02 rows)
    # of the target ground row.
    nearest = np.asarray(_modis_op("nearest")(ramp))
    assert np.abs(nearest - rows).max() <= 1.03

    # (b) Cross-track extent conserved: the column-index ramp maps to itself.
    cols = np.tile(np.arange(_MODIS_W, dtype=np.float32), (height, 1))
    for method in ("nearest", "linear"):
        np.testing.assert_array_equal(np.asarray(_modis_op(method)(cols)), cols)

    # (c) The de-overlapped swath matches the ground truth on the nadir grid;
    # the raw bowtied swath does not.
    swath, _ = _modis_swath(_smooth_scene)
    truth = _smooth_scene(rows, np.arange(_MODIS_W)[None, :])
    corrected = np.asarray(_modis_op("linear")(swath))
    assert np.abs(corrected - truth).max() < _linear_error_bound(2.04)  # ≈ 0.023
    assert np.abs(swath - truth).max() > 0.5


def test_bowtie_correction_is_near_identity_at_nadir() -> None:
    swath, _ = _modis_swath(_smooth_scene)
    nadir = _MODIS_W // 2
    near_nadir = np.abs(np.rad2deg(_MODIS_THETA)) < 10.0
    for method in ("nearest", "linear"):
        out = np.asarray(_modis_op(method)(swath))
        # g(0) = 1: the nadir column is returned unchanged.
        np.testing.assert_allclose(out[:, nadir], swath[:, nadir], rtol=0, atol=1e-12)
        # Near nadir the scans barely overlap (< 0.2 detector at 10°).
        np.testing.assert_allclose(out[:, near_nadir], swath[:, near_nadir], atol=0.05)


def test_bowtie_correction_is_identity_for_zero_scan_angle() -> None:
    gt = _gt(np.arange(1 * 6 * 7, dtype=np.float32).reshape(1, 6, 7))
    for method in ("nearest", "linear"):
        out = gz.geom.BowtieCorrection(
            detectors_per_scan=3,
            max_scan_angle_deg=0.0,
            altitude_km=705.0,
            method=method,
        )(gt)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(gt))
        assert out.dtype == gt.dtype
        assert affine_of(out) == affine_of(gt)
        assert str(out.crs) == str(gt.crs)


def test_bowtie_viirs_refills_onboard_deleted_rows() -> None:
    # VIIRS M-band: bowtie-deleted rows (1 per scan edge in the 2-sample
    # zone, 2 in the unaggregated zone) arrive as fill; the corrected swath
    # has no gaps and matches the ground truth.
    op = gz.geom.BowtieCorrection.viirs(method="linear")
    theta = np.deg2rad(scan_angles(3200, 56.28, op.aggregation_zones))
    swath, _ = _simulate_swath(
        _smooth_scene,
        detectors=16,
        scans=3,
        theta=theta,
        ifov_rad=11.7 / 16 / 824.0,
        altitude_km=824.0,
    )
    swath = swath.astype(np.float32)
    deg = np.abs(np.rad2deg(theta))
    detector = np.arange(48) % 16
    zone2 = (deg > 31.72) & (deg <= 44.86)
    zone3 = deg > 44.86
    swath[np.ix_(np.isin(detector, [0, 15]), zone2)] = -999.0
    swath[np.ix_(np.isin(detector, [0, 1, 14, 15]), zone3)] = -999.0
    gt = GeoArray(
        swath[None],
        transform=Affine(1, 0, 0, 0, -1, 0),
        crs=None,
        fill_value=-999.0,
    )
    out = np.asarray(op(gt))[0]
    truth = _smooth_scene(np.arange(48.0)[:, None], np.arange(3200)[None, :])
    assert (out != -999.0).all()
    assert np.abs(out - truth).max() < _linear_error_bound(2.26)  # ≈ 0.028


def test_bowtie_uses_overlapping_scan_where_primary_is_nodata() -> None:
    # Ramp scene: each sample's value is its true ground row.
    swath, _ = _modis_swath(lambda y, col: y)
    swath[50:60] = np.nan  # scan 5 lost entirely
    out = np.asarray(_modis_op("linear")(swath))
    rows = np.broadcast_to(np.arange(120.0)[:, None], out.shape)
    lost = out[50:60]
    recovered = np.isfinite(lost)
    # Nadir has no overlap: the lost scan stays nodata there...
    assert not recovered[:, _MODIS_W // 2].any()
    # ...but at the swath edges the neighbouring scans cover its outer rows,
    # and the ground they supply is the right one: within half an edge
    # detector footprint (g/2 ≤ 1.02 rows; exact where the neighbour scan
    # can interpolate, only its outer half-pixel is clamped).
    assert recovered[[0, -1]][:, [0, -1]].all()
    err = np.abs(lost - rows[50:60])[recovered]
    assert err.max() <= 1.03
    assert np.median(err) < 1e-2
    # Scans away from the gap are unaffected.
    np.testing.assert_allclose(out[:40], rows[:40], atol=5e-3)


def test_bowtie_correction_nodata_and_dtype() -> None:
    values = np.full((1, 20, 9), 7, dtype=np.uint16)
    values[0, 4, 4] = 0  # nadir fill pixel: no overlapping scan covers it
    gt = GeoArray(
        values,
        transform=Affine(1, 0, 0, 0, -1, 0),
        crs="EPSG:4326",
        fill_value=0,
    )
    op = gz.geom.BowtieCorrection(
        detectors_per_scan=10, max_scan_angle_deg=55.0, altitude_km=705.0
    )
    out = op(gt)
    assert out.dtype == np.uint16
    assert out.fill_value == 0
    assert np.asarray(out)[0, 4, 4] == 0
    assert (np.asarray(out)[0][np.arange(20) != 4] == 7).all()
    linear = gz.geom.BowtieCorrection(
        detectors_per_scan=10,
        max_scan_angle_deg=55.0,
        altitude_km=705.0,
        method="linear",
    )(gt)
    assert np.issubdtype(linear.dtype, np.floating)
    assert np.isnan(linear.fill_value)
    assert np.isnan(np.asarray(linear)[0, 4, 4])
    np.testing.assert_allclose(np.asarray(linear)[0, 10:], 7.0)


def test_bowtie_correction_validates_inputs() -> None:
    op = gz.geom.BowtieCorrection(
        detectors_per_scan=4, max_scan_angle_deg=55.0, altitude_km=705.0
    )
    with pytest.raises(ValueError, match="whole scans"):
        op(np.zeros((6, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="BowtieCorrection accepts"):
        op(np.zeros(8, dtype=np.float32))
    with pytest.raises(ValueError, match="horizon"):
        gz.geom.BowtieCorrection(
            detectors_per_scan=4, max_scan_angle_deg=70.0, altitude_km=705.0
        )
    with pytest.raises(ValueError, match="method"):
        gz.geom.BowtieCorrection(
            detectors_per_scan=4,
            max_scan_angle_deg=55.0,
            altitude_km=705.0,
            method="bilinear",
        )
    with pytest.raises(ValueError, match="resolution_m"):
        gz.geom.BowtieCorrection.modis(300)
    assert gz.geom.BowtieCorrection.modis(500).detectors_per_scan == 20
    assert gz.geom.BowtieCorrection.viirs("I").detectors_per_scan == 32


def test_antimeridian_split_uses_lon_attrs_and_returns_west_east() -> None:
    values = np.arange(1 * 2 * 4, dtype=np.float32).reshape(1, 2, 4)
    lons = np.array([[170.0, 175.0, -179.0, -170.0]] * 2)
    gt = GeoArray(
        values,
        transform=Affine(1, 0, 170, 0, -1, 10),
        crs="EPSG:4326",
        fill_value=-9999,
        # attrs hold no 2-D arrays: per-pixel longitudes are nested tuples.
        attrs={"lons": lons.tolist()},
    )

    west, east = gz.geom.AntimeridianSplit()(gt)

    np.testing.assert_array_equal(np.asarray(west), values[..., 2:])
    np.testing.assert_array_equal(np.asarray(east), values[..., :2])
    # Per-pixel longitudes in, per-pixel (H, w) longitudes out, sliced.
    np.testing.assert_array_equal(np.asarray(west.attrs["lons"]), lons[:, 2:])
    np.testing.assert_array_equal(np.asarray(east.attrs["lons"]), lons[:, :2])
    assert np.nanmax(west.attrs["lons"]) < 0
    assert np.nanmin(east.attrs["lons"]) > 0
    assert west.grid == gt.isel(x=slice(2, 4)).grid
    assert str(west.crs) == str(gt.crs)


def test_antimeridian_split_identity_when_no_crossing() -> None:
    gt = _gt()

    out = gz.geom.AntimeridianSplit()(gt)

    assert len(out) == 1
    assert out[0] is gt


def test_antimeridian_split_rejects_multiple_jumps() -> None:
    # Polar-pass-like swath that wraps the antimeridian twice in a row.
    values = np.arange(1 * 2 * 6, dtype=np.float32).reshape(1, 2, 6)
    lons = np.array([[170.0, -170.0, 170.0, -170.0, 170.0, -170.0]] * 2)
    gt = GeoArray(
        values,
        transform=Affine(1, 0, 170, 0, -1, 10),
        crs="EPSG:4326",
        fill_value=-9999,
        attrs={"lons": lons.tolist()},
    )

    with pytest.raises(ValueError, match="longitude jumps"):
        gz.geom.AntimeridianSplit()(gt)


def test_geostationary_parallax_zero_height_is_identity() -> None:
    gt = _gt()

    out = gz.geom.GeostationaryParallaxCorrect(
        satellite_lon_deg=affine_of(gt).c,
        target_height_m=0.0,
    )(gt)

    assert out is gt
    np.testing.assert_array_equal(np.asarray(out), np.asarray(gt))
    assert affine_of(out) == affine_of(gt)


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_parallax_near_identity_small_height(method: str) -> None:
    # A 1 mm target height displaces the apparent position by far less than
    # a pixel, so sampling at pixel centres must reproduce the input (#119).
    values = np.arange(6 * 8, dtype=np.float64).reshape(1, 6, 8)
    gt = GeoArray(
        values,
        transform=Affine(0.1, 0, -75.4, 0, -0.1, 0.3),
        crs="EPSG:4326",
        fill_value=np.nan,
    )

    out = gz.geom.GeostationaryParallaxCorrect(
        satellite_lon_deg=-75.0,
        target_height_m=1e-3,
        method=method,
    )(gt)

    arr = np.asarray(out)
    assert not np.isnan(arr).any()
    np.testing.assert_allclose(arr, values, atol=1e-6)


def test_geostationary_parallax_moves_elevated_point_toward_nadir() -> None:
    # Grid centred on (30N, 75W), due north of the GOES-East sub-satellite
    # point. A 40 km target is displaced ~0.25 deg (2 pixels) poleward in
    # the apparent view, so correction moves it 2 rows south, toward nadir.
    values = np.zeros((1, 9, 9), dtype=np.float32)
    values[0, 2, 4] = 1.0
    gt = GeoArray(
        values,
        transform=Affine(0.125, 0, -75.5625, 0, -0.125, 30.5625),
        crs="EPSG:4326",
        fill_value=0.0,
    )

    out = gz.geom.GeostationaryParallaxCorrect(
        satellite_lon_deg=-75.0,
        target_height_m=40_000.0,
        method="nearest",
    )(gt)

    assert np.asarray(out)[0, 4, 4] == 1.0
    assert np.asarray(out)[0, 2, 4] == 0.0
    assert affine_of(out) == affine_of(gt)
    assert str(out.crs) == str(gt.crs)


def test_geostationary_parallax_fills_off_limb_pixels() -> None:
    # Grid that straddles the GOES-East sub-satellite point with pixels near
    # the limb; at a high target height some rays will miss the Earth.
    fill = -1.0
    values = np.ones((1, 5, 5), dtype=np.float32)
    gt = GeoArray(
        values,
        transform=Affine(20.0, 0, -150.0, 0, -20.0, 50.0),
        crs="EPSG:4326",
        fill_value=fill,
    )

    out = gz.geom.GeostationaryParallaxCorrect(
        satellite_lon_deg=-75.0,
        target_height_m=200_000.0,
        method="nearest",
    )(gt)

    arr = np.asarray(out)
    # The corner pixels are far off-limb relative to the sub-satellite point.
    assert (arr == fill).any()
    assert affine_of(out) == affine_of(gt)


def _parallax_row(lat: float, **kwargs: float) -> float:
    """The latitude at which a 12 km target at (lat, 0°E) is read, from 0°E."""
    values = np.zeros((1, 101, 3))
    gt = GeoArray(
        values + (lat + 0.5 - 0.01 * np.arange(101))[None, :, None],
        transform=Affine(0.01, 0, -0.015, 0, -0.01, lat + 0.505),
        crs="EPSG:4326",
        fill_value=np.nan,
    )
    out = gz.geom.GeostationaryParallaxCorrect(
        satellite_lon_deg=0.0, target_height_m=12_000.0, **kwargs
    )(gt)
    return float(np.asarray(out)[0, 50, 1])


def test_geostationary_parallax_is_on_the_ellipsoid() -> None:
    _, lat, _ = apparent_position(0.0, 45.0, 12e3, 42_164_160.0, 0.0, 0.0)
    assert _parallax_row(45.0) == pytest.approx(float(lat), abs=1e-9)
    # on a sphere the same target appears elsewhere: 74 m at 60° (measured)
    on_sphere = _parallax_row(60.0, earth_radius_m=6_378_137.0)
    assert (on_sphere - _parallax_row(60.0)) * 111.2e3 == pytest.approx(74.0, abs=2.0)


def test_geostationary_parallax_fills_pixels_behind_the_limb() -> None:
    # 100° away a target at 10 km is hidden by the Earth; the pixel used to
    # read the near side.
    gt = GeoArray(
        np.ones((1, 3, 3), dtype=np.float32),
        transform=Affine(50.0, 0, -25.0, 0, -1.0, 1.5),
        crs="EPSG:4326",
        fill_value=-1.0,
    )
    out = gz.geom.GeostationaryParallaxCorrect(
        satellite_lon_deg=0.0, target_height_m=10_000.0, method="nearest"
    )(gt)
    assert np.asarray(out)[0, 1].tolist() == [1.0, 1.0, -1.0]


def _parallax_beside_a_gap(method: str, dtype: str, fill: float) -> np.ndarray:
    """A 300 K field with one row of nodata, read about a third of a pixel away."""
    values = np.full((2, 9, 3), 300, dtype=dtype)
    values[:, 4] = fill
    gt = GeoArray(
        values,
        transform=Affine(0.2, 0, -0.3, 0, -0.2, 45.9),
        crs="EPSG:4326",
        fill_value=fill,
    )
    out = gz.geom.GeostationaryParallaxCorrect(
        satellite_lon_deg=0.0, target_height_m=6_000.0, method=method
    )(gt)
    if out.dtype.kind == "f":
        assert out.dtype == (values.dtype if values.dtype.kind == "f" else np.float64)
    return np.where(out.valid_mask(), np.asarray(out), np.nan)


@pytest.mark.parametrize("dtype", ["float32", "int16"])
def test_geostationary_parallax_keeps_the_fill_out_of_bilinear_reads(
    dtype: str,
) -> None:
    """A pixel that reads a nodata one is nodata, whatever the fill (#1019)."""
    values = _parallax_beside_a_gap("bilinear", dtype, -9999)
    valid = np.isfinite(values)
    # the target is seen poleward, so row 4 (the gap) is read by rows 4 and 5;
    # row 0 reads off the grid
    assert [row for row in range(9) if not valid[:, row].any()] == [4, 5]
    np.testing.assert_allclose(values[valid], 300.0, rtol=1e-6)


def test_geostationary_parallax_nearest_copies_the_pixels() -> None:
    values = _parallax_beside_a_gap("nearest", "int16", -9999)
    valid = np.isfinite(values)
    assert [row for row in range(9) if not valid[:, row].any()] == [4]
    assert np.all(values[valid] == 300)


def test_segment_stitch_orders_segments_and_fills_missing_scan() -> None:
    fill = -1.0
    seg0 = GeoArray(
        np.full((1, 2, 3), 1.0, dtype=np.float32),
        transform=Affine(1, 0, 0, 0, -1, 6),
        crs="EPSG:4326",
        fill_value=fill,
        attrs={"__geotoolz_segment_meta__": {"segment_index": 0, "n_segments": 3}},
    )
    seg2 = GeoArray(
        np.full((1, 2, 3), 3.0, dtype=np.float32),
        transform=Affine(1, 0, 0, 0, -1, 2),
        crs="EPSG:4326",
        fill_value=fill,
        attrs={"__geotoolz_segment_meta__": {"segment_index": 2, "n_segments": 3}},
    )

    out = gz.geom.SegmentStitch(direction="scan", fill_value=fill)([seg2, seg0])

    expected = np.concatenate(
        [
            np.full((1, 2, 3), 1.0, dtype=np.float32),
            np.full((1, 2, 3), fill, dtype=np.float32),
            np.full((1, 2, 3), 3.0, dtype=np.float32),
        ],
        axis=-2,
    )
    np.testing.assert_array_equal(np.asarray(out), expected)
    assert affine_of(out) == affine_of(seg0)
    assert str(out.crs) == str(seg0.crs)


def test_segment_stitch_roundtrips_sample_segments() -> None:
    values = np.arange(1 * 3 * 6, dtype=np.float32).reshape(1, 3, 6)
    left = GeoArray(
        values[..., :3],
        transform=Affine(1, 0, 0, 0, -1, 3),
        crs="EPSG:4326",
        attrs={"__geotoolz_segment_meta__": {"segment_index": 0, "n_segments": 2}},
    )
    right = GeoArray(
        values[..., 3:],
        transform=Affine(1, 0, 3, 0, -1, 3),
        crs="EPSG:4326",
        attrs={"__geotoolz_segment_meta__": {"segment_index": 1, "n_segments": 2}},
    )

    out = gz.geom.SegmentStitch(direction="sample")([right, left])

    np.testing.assert_array_equal(np.asarray(out), values)
    assert affine_of(out) == affine_of(left)


def test_segment_stitch_integer_dtype_uses_existing_fill() -> None:
    # Integer sensor counts cannot hold NaN; stitching with the default
    # fill_value=np.nan must fall back to the segment's existing fill (or 0)
    # rather than raising.
    seg0 = GeoArray(
        np.full((1, 2, 3), 1, dtype=np.int16),
        transform=Affine(1, 0, 0, 0, -1, 6),
        crs="EPSG:4326",
        fill_value=-1,
        attrs={"__geotoolz_segment_meta__": {"segment_index": 0, "n_segments": 3}},
    )
    seg2 = GeoArray(
        np.full((1, 2, 3), 3, dtype=np.int16),
        transform=Affine(1, 0, 0, 0, -1, 2),
        crs="EPSG:4326",
        fill_value=-1,
        attrs={"__geotoolz_segment_meta__": {"segment_index": 2, "n_segments": 3}},
    )

    out = gz.geom.SegmentStitch(direction="scan")([seg2, seg0])

    arr = np.asarray(out)
    assert arr.dtype == np.int16
    # Missing middle segment is filled with the segments' existing fill (-1).
    assert (arr[..., 2:4, :] == -1).all()
    assert out.fill_value == -1


def test_segment_stitch_rejects_duplicate_segment_index() -> None:
    seg0 = GeoArray(
        np.zeros((1, 2, 3), dtype=np.float32),
        transform=Affine(1, 0, 0, 0, -1, 4),
        crs="EPSG:4326",
        attrs={"__geotoolz_segment_meta__": {"segment_index": 0, "n_segments": 2}},
    )
    dup = GeoArray(
        np.zeros((1, 2, 3), dtype=np.float32),
        transform=Affine(1, 0, 0, 0, -1, 4),
        crs="EPSG:4326",
        attrs={"__geotoolz_segment_meta__": {"segment_index": 0, "n_segments": 2}},
    )

    with pytest.raises(ValueError, match="Duplicate segment_index"):
        gz.geom.SegmentStitch()([seg0, dup])


def test_segment_stitch_handles_attrs_none_with_clear_error() -> None:
    bad = GeoArray(
        np.zeros((1, 2, 3), dtype=np.float32),
        transform=Affine(1, 0, 0, 0, -1, 4),
        crs="EPSG:4326",
        attrs=None,
    )
    with pytest.raises(ValueError, match="__geotoolz_segment_meta__"):
        gz.geom.SegmentStitch()([bad])


def test_antimeridian_split_rejects_mismatched_lon_shape() -> None:
    values = np.arange(1 * 2 * 4, dtype=np.float32).reshape(1, 2, 4)
    gt = GeoArray(
        values,
        transform=Affine(1, 0, 170, 0, -1, 10),
        crs="EPSG:4326",
        fill_value=-9999,
        attrs={"lons": np.array([170.0, 175.0, -179.0])},  # wrong length
    )
    with pytest.raises(ValueError, match="lons"):
        gz.geom.AntimeridianSplit()(gt)


def test_mosaic_methods_cover_adjacent_tiles() -> None:
    left = GeoArray(
        np.ones((1, 3, 4), dtype=np.float32),
        transform=Affine(1, 0, 10, 0, -1, 20),
        crs="EPSG:4326",
        fill_value=-9999,
    )
    right = GeoArray(
        np.full((1, 3, 4), 2, dtype=np.float32),
        transform=Affine(1, 0, 14, 0, -1, 20),
        crs="EPSG:4326",
        fill_value=-9999,
    )

    for method in ("first", "mean", "median", "max", "min"):
        out = gz.geom.Mosaic(method=method, resampling="nearest")([left, right])
        assert out.shape == (1, 3, 8)
        assert np.asarray(out).min() == 1
        assert np.asarray(out).max() == 2

    with pytest.raises(ValueError, match="method"):
        gz.geom.Mosaic(method="unknown")([left, right])


# ----------------------------------------------------------------------------
# georeader delegation regressions (#129)
# ----------------------------------------------------------------------------


def test_resample_non_square_pixels() -> None:
    """Each axis is scaled by its own resolution ratio (x: 1 -> 2, y: 2 -> 2).

    ``GeoArray.resize(resolution_dst=...)`` scales the height by the x
    ratio, which gave ``(1, 5, 20)`` here.
    """
    gt = GeoArray(
        np.ones((1, 10, 20), dtype=np.float32),
        transform=Affine(1, 0, 0, 0, -2, 0),
        crs="EPSG:32629",
        fill_value=-9999,
    )

    out = gz.geom.Resample(resolution=(2, 2))(gt)

    assert out.shape == (1, 10, 10)
    assert out.res == pytest.approx((2.0, 2.0))
    assert affine_of(out) == Affine(2, 0, 0, 0, -2, 0)
    assert out.bounds == pytest.approx(gt.bounds)
    # Resize with a non-uniform scale shares the per-axis transform fix.
    resized = gz.geom.Resize(shape=(5, 10))(gt)
    assert affine_of(resized) == Affine(2, 0, 0, 0, -4, 0)
    assert resized.bounds == pytest.approx(gt.bounds)


def test_reproject_same_crs_applies_resolution() -> None:
    gt = GeoArray(
        np.arange(10 * 20, dtype=np.float32).reshape(1, 10, 20),
        transform=Affine(10, 0, 500_000, 0, -10, 4_000_000),
        crs="EPSG:32629",
        fill_value=-9999,
    )

    out = gz.geom.Reproject(
        dst_crs="EPSG:32629", resolution=(20.0, 20.0), resampling="average"
    )(gt)

    assert out.shape == (1, 5, 10)
    assert out.res == pytest.approx((20.0, 20.0))
    assert out.bounds == pytest.approx(gt.bounds)
    assert str(out.crs) == str(gt.crs)
    # Without a resolution a same-CRS call is still the identity.
    same = gz.geom.Reproject(dst_crs="EPSG:32629")(gt)
    assert same.shape == gt.shape
    assert affine_of(same) == affine_of(gt)


def test_vectorize_band_axis_input() -> None:
    values = np.zeros((1, 5, 7), dtype=np.uint8)
    values[0, 1:4, 2:5] = 1
    mask = _gt(values)

    polygons = gz.geom.Vectorize(min_area_px=0.5)(mask)

    assert len(polygons) == 1
    assert polygons[0].equals(box(12, 16, 15, 19))
    with pytest.raises(ValueError, match="single-band"):
        gz.geom.Vectorize()(_gt(np.zeros((2, 5, 7), dtype=np.uint8)))


def test_tile_trailing_shapes_documented() -> None:
    """Trailing tiles are emitted at ``size``, padded with the fill sentinel."""
    gt = _gt()  # (1, 5, 7), fill -9999

    tiles = gz.geom.Tile(size=(3, 4))(gt)

    assert [tile.shape for tile in tiles] == [(1, 3, 4)] * 4
    bottom_right = np.asarray(tiles[-1])
    np.testing.assert_array_equal(bottom_right[0, :2, :3], np.asarray(gt)[0, 3:, 4:])
    assert (bottom_right[0, 2, :] == -9999).all()
    assert (bottom_right[0, :, 3] == -9999).all()
    # Stitch masks the sentinel and crops the padding: exact round trip.
    for blend in ("average", "feather", "first", "max"):
        stitched = gz.geom.Stitch(blend=blend, feather_width=1)(tiles)
        assert affine_of(stitched) == affine_of(gt)
        np.testing.assert_allclose(np.asarray(stitched), np.asarray(gt))
    # Overlapping tiles round-trip too.
    overlapping = gz.geom.SlidingWindow(size=(3, 3), overlap=1)(gt)
    assert {tile.shape for tile in overlapping} == {(1, 3, 3)}
    stitched = gz.geom.Stitch()(overlapping)
    np.testing.assert_allclose(np.asarray(stitched), np.asarray(gt))
    # Plain arrays and fill-less GeoArrays are zero-padded to ``size``.
    plain = gz.geom.Tile(size=(3, 4))(np.ones((1, 5, 7), dtype=np.float32))
    assert [tile.shape for tile in plain] == [(1, 3, 4)] * 4
    assert plain[-1][0, 2, :].tolist() == [0.0] * 4
    no_fill = GeoArray(
        np.ones((1, 5, 7), dtype=np.float32),
        transform=gt.transform,
        crs=gt.crs,
        fill_value=None,
    )
    no_fill_tiles = gz.geom.Tile(size=(3, 4))(no_fill)
    assert [tile.shape for tile in no_fill_tiles] == [(1, 3, 4)] * 4
    assert affine_of(no_fill_tiles[-1]) == Affine(1, 0, 14, 0, -1, 17)
    np.testing.assert_array_equal(
        np.asarray(no_fill_tiles[-1]),
        plain[-1],
    )
    # ``include_incomplete=False`` keeps only full tiles.
    full_only = gz.geom.Tile(size=(3, 4), include_incomplete=False)(gt)
    assert [tile.shape for tile in full_only] == [(1, 3, 4)]


def test_pad_to_without_any_fill_falls_back_to_zero() -> None:
    gt = GeoArray(
        np.ones((1, 5, 7), dtype=np.float32),
        transform=Affine(1, 0, 10, 0, -1, 20),
        crs="EPSG:4326",
        fill_value=None,
    )

    padded = gz.geom.PadTo(shape=(7, 9))(gt)

    assert padded.shape == (1, 7, 9)
    assert np.asarray(padded).sum() == 35
    assert np.asarray(padded)[0, 0, 0] == 0
    assert affine_of(padded) == Affine(1, 0, 9, 0, -1, 21)
    # With a carrier fill, ``fill_value=None`` still uses it.
    padded_fill = gz.geom.PadTo(shape=(7, 9))(_gt())
    assert np.asarray(padded_fill)[0, 0, 0] == -9999


def test_rasterize_float_fill() -> None:
    gt = _gt()
    geometry = box(12, 16, 15, 19)

    burned = gz.geom.Rasterize(geometries=[geometry], fill_value=np.nan)(gt)

    values = np.asarray(burned)
    assert values.dtype == np.float32
    assert np.nansum(values) == 9
    assert np.isnan(values).sum() == values.size - 9
    # A negative fill cannot live in the default ``uint8`` either.
    negative = gz.geom.Rasterize(geometries=[geometry], fill_value=-1)(gt)
    assert np.asarray(negative).min() == -1
    # The default integer background keeps the compact ``uint8`` mask.
    assert np.asarray(gz.geom.Rasterize(geometries=[geometry])(gt)).dtype == np.uint8


def test_mosaic_builds_frame_without_spatial_mosaic_and_handles_no_fill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import warnings

    def _fail(*args, **kwargs):
        raise AssertionError("reducer methods must not run spatial_mosaic")

    import georeader.mosaic  # the module the operator imports when it runs

    monkeypatch.setattr(georeader.mosaic, "spatial_mosaic", _fail)

    def _pair(fill):
        left = GeoArray(
            np.ones((1, 3, 4), dtype=np.float32),
            transform=Affine(1, 0, 10, 0, -1, 20),
            crs="EPSG:4326",
            fill_value=fill,
        )
        right = GeoArray(
            np.full((1, 3, 4), 3, dtype=np.float32),
            transform=Affine(1, 0, 12, 0, -1, 18),
            crs="EPSG:4326",
            fill_value=fill,
        )
        return left, right

    pair = _pair(-9999)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = gz.geom.Mosaic(method="mean", resampling="nearest")(pair)
    values = np.asarray(out)[0]
    assert out.shape == (1, 5, 6)
    assert affine_of(out) == Affine(1, 0, 10, 0, -1, 20)
    assert values[2, 2] == 2  # overlap -> mean(1, 3)
    assert values[0, 5] == -9999  # covered by neither input
    assert out.fill_value == -9999

    for method in ("mean", "median", "max", "min", "first"):
        no_fill = gz.geom.Mosaic(method=method, resampling="nearest")(_pair(None))
        values = np.asarray(no_fill)[0]
        assert no_fill.shape == (1, 5, 6)
        assert np.isnan(values[0, 5])
        assert values[0, 0] == 1
        assert values[4, 5] == 3
    first = np.asarray(gz.geom.Mosaic(method="first")(_pair(None)))
    assert first[0, 2, 2] == 1  # first valid input wins on overlap


def test_stitch_rejects_mismatched_resolution() -> None:
    """A 2 m tile on a 1 m grid would be pasted at 1 m; raise instead."""
    fine = GeoArray(
        np.ones((1, 2, 2), dtype=np.float32),
        transform=Affine(1, 0, 0, 0, -1, 2),
        crs="EPSG:4326",
    )
    coarse = GeoArray(
        np.ones((1, 2, 2), dtype=np.float32),
        transform=Affine(2, 0, 2, 0, -2, 2),
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="tile 1"):
        gz.geom.Stitch()([fine, coarse])
    with pytest.raises(ValueError, match="target_transform"):
        gz.geom.Stitch(target_transform=Affine(2, 0, 0, 0, -2, 2))([fine])


def test_stitch_rejects_south_up_tile() -> None:
    south_up = GeoArray(
        np.ones((1, 2, 2), dtype=np.float32),
        transform=Affine(1, 0, 0, 0, 1, 0),
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="north-up"):
        gz.geom.Stitch()([south_up])


def test_carrier_referencing_operators_flagged_forbid_in_yaml() -> None:
    """Operators that hold concrete GeoArray / GeoDataFrame references
    must declare ``forbid_in_yaml = True`` so future YAML dumpers refuse
    to round-trip them silently."""
    like = _gt()
    poly_gdf = gpd.GeoDataFrame({"v": [1]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    assert gz.geom.ReprojectLike(like=like).forbid_in_yaml is True
    assert gz.geom.ResampleLike(like=like).forbid_in_yaml is True
    assert gz.geom.RasterizeLike(like=like, geometries=poly_gdf).forbid_in_yaml is True
    assert gz.geom.Rasterize(geometries=[box(0, 0, 1, 1)]).forbid_in_yaml is True
    assert (
        gz.geom.Georeference(
            glt=GeoArray(
                np.zeros((2, 3, 3), dtype=np.int32),
                transform=Affine(1, 0, 0, 0, -1, 0),
                crs="EPSG:4326",
            )
        ).forbid_in_yaml
        is True
    )
    # YAML-safe ops stay False.
    assert gz.geom.Reproject(dst_crs="EPSG:4326").forbid_in_yaml is False
    assert gz.geom.Tile(size=(2, 2)).forbid_in_yaml is False


# ----------------------------------------------------------------------------
# Tier-C: hydra-zen builds() round-trip for YAML-safe operators
# ----------------------------------------------------------------------------


try:
    import hydra_zen as _hydra_zen  # type: ignore[import-not-found]

    _HAS_HYDRA_ZEN = True
except ImportError:
    _hydra_zen = None  # type: ignore[assignment]
    _HAS_HYDRA_ZEN = False


@pytest.mark.skipif(not _HAS_HYDRA_ZEN, reason="hydra-zen extra not installed")
@pytest.mark.parametrize(
    "operator",
    [
        gz.geom.Reproject(dst_crs="EPSG:4326", resolution=(10.0, 10.0)),
        gz.geom.Resize(shape=(256, 256)),
        gz.geom.Resample(resolution=(20.0, 20.0)),
        gz.geom.PadTo(shape=(512, 512), fill_value=0.0),
        gz.geom.CropTo(shape=(256, 256), anchor="upper_left"),
        gz.geom.CropToBounds(bounds=(0.0, 0.0, 1.0, 1.0), crs="EPSG:4326"),
        gz.geom.Tile(size=(128, 128), stride=(64, 64)),
        gz.geom.SlidingWindow(size=(128, 128), overlap=16),
        gz.geom.Stitch(blend="feather", feather_width=8),
        gz.geom.Mosaic(method="median", resampling="bilinear"),
        gz.geom.Vectorize(min_area_px=10.0, simplify_tolerance=0.5),
    ],
)
def test_yaml_safe_operators_roundtrip_through_hydra_zen(operator) -> None:
    cfg = _hydra_zen.builds(type(operator), **operator.get_config())
    restored = _hydra_zen.instantiate(cfg)
    assert type(restored) is type(operator)
    assert restored.get_config() == operator.get_config()


# ----------------------------------------------------------------------------
# Registration operators (PhaseAlign / OpticalFlow*)
# ----------------------------------------------------------------------------


def _registration_pair() -> tuple[GeoArray, GeoArray, int, int]:
    """Build a reference scene and an integer-pixel-shifted moving scene."""
    rng = np.random.default_rng(0)
    base = rng.uniform(0.0, 1.0, size=(48, 48)).astype(np.float32)
    yy, xx = np.ogrid[:48, :48]
    base += np.exp(-((yy - 24) ** 2 + (xx - 24) ** 2) / 32.0).astype(np.float32)
    reference = GeoArray(
        base[None, ...],
        transform=Affine(1.0, 0.0, 100.0, 0.0, -1.0, 200.0),
        crs="EPSG:32629",
        fill_value=0.0,
    )
    dy, dx = 3, -2
    moving_arr = np.roll(base, shift=(dy, dx), axis=(0, 1))
    moving = GeoArray(
        moving_arr[None, ...],
        transform=Affine(1.0, 0.0, 100.0, 0.0, -1.0, 200.0),
        crs="EPSG:32629",
        fill_value=0.0,
    )
    return reference, moving, dy, dx


def test_phase_align_returns_shift_when_apply_false() -> None:
    reference, moving, dy, dx = _registration_pair()
    result = gz.geom.PhaseAlign(apply=False)(moving, reference)
    assert isinstance(result, tuple)
    shift_y, shift_x, error = result
    # phase_cross_correlation returns the shift needed to align the moving
    # image back onto the reference, i.e. the negative of the applied roll.
    assert shift_y == pytest.approx(-dy, abs=0.5)
    assert shift_x == pytest.approx(-dx, abs=0.5)
    assert error >= 0.0


def test_phase_align_apply_keeps_transform_and_preserves_metadata() -> None:
    reference, moving, _dy, _dx = _registration_pair()
    moving = moving.replace(attrs=FrozenAttrs(sensor="test"))
    aligned = gz.geom.PhaseAlign(apply=True)(moving, reference)
    assert isinstance(aligned, GeoArray)
    assert aligned.shape == moving.shape
    assert str(aligned.crs) == str(moving.crs)
    assert aligned.fill_value == moving.fill_value
    assert aligned.attrs == moving.attrs
    # The array shift carries the alignment; the grid is unchanged (#118).
    assert affine_of(aligned) == affine_of(moving)


def test_phase_align_world_coordinates_match_reference() -> None:
    reference, moving, _dy, _dx = _registration_pair()
    aligned = gz.geom.PhaseAlign(apply=True)(moving, reference)

    def peak_world(gt: GeoArray) -> tuple[float, float]:
        row, col = np.unravel_index(np.argmax(np.asarray(gt)[0]), gt.shape[-2:])
        return affine_of(gt) * (col + 0.5, row + 0.5)

    ref_x, ref_y = peak_world(reference)
    mov_x, mov_y = peak_world(moving)
    out_x, out_y = peak_world(aligned)
    # Sanity: the moving scene's peak is displaced before alignment.
    assert (mov_x, mov_y) != pytest.approx((ref_x, ref_y))
    assert (out_x, out_y) == pytest.approx((ref_x, ref_y))
    # Interior pixels (away from the edge-filled border) match exactly.
    np.testing.assert_allclose(
        np.asarray(aligned)[0, 4:-4, 4:-4],
        np.asarray(reference)[0, 4:-4, 4:-4],
        atol=1e-5,
    )


def test_phase_align_rejects_unsupported_ndim() -> None:
    reference, moving, _dy, _dx = _registration_pair()
    four_d = np.asarray(moving)[None, ...]
    with pytest.raises(
        ValueError,
        match=r"PhaseAlign accepts 2-D \(H, W\) or 3-D \(C, H, W\) input; got a 4-D",
    ):
        gz.geom.PhaseAlign()(four_d, reference)


def test_phase_align_rejects_mismatched_shapes() -> None:
    reference, moving, _dy, _dx = _registration_pair()
    bigger = GeoArray(
        np.zeros((1, 64, 64), dtype=np.float32),
        transform=moving.transform,
        crs=moving.crs,
        fill_value=0.0,
    )
    with pytest.raises(ValueError, match="PhaseAlign: the reference pixel grid"):
        gz.geom.PhaseAlign()(bigger, reference)


def test_optical_flow_tvl1_returns_displacement_field() -> None:
    reference, moving, _dy, _dx = _registration_pair()
    flow = gz.geom.OpticalFlowTVL1()(moving, reference)
    arr = np.asarray(flow)
    assert arr.shape == (2, *reference.shape[-2:])
    assert str(flow.crs) == str(moving.crs)


@pytest.mark.parametrize("name", ["OpticalFlowTVL1", "OpticalFlowILK"])
def test_optical_flow_declares_nan_fill(name: str) -> None:
    """A displacement is a new quantity: NaN nodata, not the scene fill (#146)."""
    reference, moving, _dy, _dx = _registration_pair()
    values = np.asarray(moving).copy()
    values[:, 5, 7] = 0.0  # nodata in the moving scene (fill 0.0)
    moving = GeoArray(
        values, transform=moving.transform, crs=moving.crs, fill_value=0.0
    )
    flow = getattr(gz.geom, name)()(moving, reference)
    assert np.isnan(flow.fill_value)
    arr = np.asarray(flow)
    assert np.isnan(arr[:, 5, 7]).all()
    assert np.isfinite(arr[:, 20, 20]).all()


def test_optical_flow_ilk_returns_displacement_field() -> None:
    reference, moving, _dy, _dx = _registration_pair()
    flow = gz.geom.OpticalFlowILK()(moving, reference)
    arr = np.asarray(flow)
    assert arr.shape == (2, *reference.shape[-2:])
    assert str(flow.crs) == str(moving.crs)


# ----------------------------------------------------------------------------
# numpy-compat: plain ndarray in -> plain ndarray out (or clear TypeError)
# ----------------------------------------------------------------------------


_PLAIN_VALUES = np.arange(1 * 8 * 8, dtype=np.float32).reshape(1, 8, 8)
_PLAIN_REFERENCE = np.ascontiguousarray(_PLAIN_VALUES[:, ::-1, :])


@pytest.mark.parametrize(
    "make_op",
    [
        lambda: gz.geom.PadTo(shape=(10, 10), fill_value=0),
        lambda: gz.geom.CropTo(shape=(2, 3)),
        lambda: gz.geom.CropTo(shape=(2, 3), anchor="upper_left"),
        lambda: gz.geom.BowtieCorrection(
            detectors_per_scan=4,
            max_scan_angle_deg=60.0,
            altitude_km=705.0,
            method="linear",
        ),
        lambda: gz.geom.OpticalFlowTVL1(),
        lambda: gz.geom.OpticalFlowILK(),
        lambda: gz.geom.PhaseAlign(apply=True),
    ],
)
def test_pixel_space_operators_accept_plain_ndarray(make_op) -> None:
    """Plain array in -> plain array out, values equal to the GeoArray path."""
    op = make_op()
    # The registration operators take the reference as a second carrier.
    extra = (
        (_gt(_PLAIN_REFERENCE.copy()),)
        if isinstance(op, gz.geom.OpticalFlowTVL1 | gz.geom.PhaseAlign)
        else ()
    )
    out_arr = op(_PLAIN_VALUES.copy(), *extra)
    out_gt = op(_gt(_PLAIN_VALUES.copy()), *extra)
    assert type(out_arr) is np.ndarray
    assert isinstance(out_gt, GeoArray)
    # A plain array has no fill value, so its nodata (e.g. the edge a
    # PhaseAlign shift uncovers) is NaN where the GeoArray holds its fill.
    got = np.asarray(out_gt, dtype=float).copy()
    plain_nodata = np.isnan(np.asarray(out_arr, dtype=float)) & ~np.isnan(got)
    np.testing.assert_array_equal(got[plain_nodata], out_gt.fill_value)
    got[plain_nodata] = np.nan
    np.testing.assert_allclose(out_arr, got)


def test_tile_accepts_plain_ndarray_and_zero_pads_edges() -> None:
    values = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
    # Exact-fit tiling matches the GeoArray path bit-for-bit.
    tiles_arr = gz.geom.Tile(size=(2, 2))(values.copy())
    tiles_gt = gz.geom.Tile(size=(2, 2))(_gt(values.copy()))
    assert len(tiles_arr) == len(tiles_gt) == 4
    for tile_arr, tile_gt in zip(tiles_arr, tiles_gt, strict=True):
        assert type(tile_arr) is np.ndarray
        np.testing.assert_array_equal(tile_arr, np.asarray(tile_gt))
    # SlidingWindow (Tile subclass) inherits the plain-array support.
    windows = gz.geom.SlidingWindow(size=(3, 3), overlap=1)(np.ones((4, 4)))
    assert all(type(window) is np.ndarray for window in windows)


def test_phase_align_plain_ndarray_returns_shift_tuple_when_apply_false() -> None:
    reference, moving, dy, dx = _registration_pair()
    result = gz.geom.PhaseAlign(apply=False)(np.asarray(moving).copy(), reference)
    assert isinstance(result, tuple)
    assert result[0] == pytest.approx(-dy, abs=0.5)
    assert result[1] == pytest.approx(-dx, abs=0.5)


def test_georeference_accepts_plain_swath_array() -> None:
    # The GLT supplies the output geometry; the swath input itself is
    # sensor-space, so a plain ndarray is a legitimate carrier. The
    # output is always a georeferenced GeoArray derived from the GLT.
    # Identity GLT: glt[0] holds source columns, glt[1] source rows.
    glt = GeoArray(
        np.stack(
            [
                np.tile(np.arange(3, dtype=np.int32), (3, 1)),  # source cols
                np.repeat(np.arange(3, dtype=np.int32), 3).reshape(3, 3),  # rows
            ]
        ),
        transform=Affine(1, 0, 0, 0, -1, 3),
        crs="EPSG:4326",
        fill_value=-1,
    )
    swath = np.arange(9, dtype=np.float32).reshape(3, 3)
    out = gz.geom.Georeference(glt=glt)(swath)
    assert isinstance(out, GeoArray)
    np.testing.assert_array_equal(np.asarray(out), swath)


@pytest.mark.parametrize(
    "make_op",
    [
        lambda: gz.geom.Reproject(dst_crs="EPSG:32629"),
        lambda: gz.geom.ReprojectLike(like=_gt()),
        lambda: gz.geom.ResampleLike(like=_gt()),
        lambda: gz.geom.Resize(shape=(2, 2)),
        lambda: gz.geom.Resample(resolution=(2.0, 2.0)),
        lambda: gz.geom.CropToBounds(bounds=(12, 16, 15, 19), crs="EPSG:4326"),
        lambda: gz.geom.Rasterize(geometries=[box(12, 16, 15, 19)]),
        lambda: gz.geom.Vectorize(),
        lambda: gz.geom.AntimeridianSplit(),
        lambda: gz.geom.GeostationaryParallaxCorrect(
            satellite_lon_deg=0.0, target_height_m=100.0
        ),
    ],
)
def test_geo_dependent_operators_reject_plain_ndarray(make_op) -> None:
    with pytest.raises(TypeError, match="GeoArray"):
        make_op()(np.zeros((1, 4, 4), dtype=np.float32))


def test_geo_dependent_list_operators_reject_plain_ndarray() -> None:
    arr = np.ones((1, 4, 4), dtype=np.float32)
    with pytest.raises(TypeError, match="GeoArray"):
        gz.geom.Stitch()([arr])
    with pytest.raises(TypeError, match="GeoArray"):
        gz.geom.Mosaic()([arr, arr])
    with pytest.raises(TypeError, match="GeoArray"):
        gz.geom.SegmentStitch()([arr])


def test_4d_time_stack() -> None:
    """Registration rejects a stack; grid ops keep it (#147)."""
    from _helpers import time_stack

    stack = time_stack((2, 3, 8, 8))
    reference = stack.isel({"time": 0})
    for cls in (gz.geom.OpticalFlowTVL1, gz.geom.OpticalFlowILK):
        with pytest.raises(ValueError, match=rf"{cls.__name__} accepts 2-D"):
            cls()(stack, reference)
        with pytest.raises(ValueError, match=rf"{cls.__name__} reference accepts"):
            cls()(reference, stack)
    # Registration reads the band along -3 (band 1, not frame 1).
    flow = gz.geom.OpticalFlowILK(band=2)(reference, reference)
    assert flow.shape == (2, 8, 8)
    padded = gz.geom.PadTo(shape=(10, 10))(stack)
    assert padded.shape == (2, 3, 10, 10)


# ---------------------------------------------------------------------------
# Non-default grids (``_helpers.TOY_GRIDS``)
# ---------------------------------------------------------------------------


def _pixel_centres(gt: GeoArray) -> dict[float, tuple[float, float]]:
    """World coordinate of every valid pixel centre, keyed by its unique value."""
    rows, cols = np.mgrid[0 : gt.shape[-2], 0 : gt.shape[-1]]
    xs, ys = affine_of(gt) * (cols + 0.5, rows + 0.5)
    values = np.asarray(gt)[0]
    return {
        float(v): (float(x), float(y))
        for v, x, y in zip(values.ravel(), xs.ravel(), ys.ravel(), strict=True)
        if v != gt.fill_value
    }


def _numbered(grid: str) -> GeoArray:
    from _helpers import toy_geoarray

    values = np.arange(8 * 8, dtype=np.float64).reshape(1, 8, 8) + 1.0
    return toy_geoarray(values, grid=grid)


@pytest.mark.parametrize("grid", ["non_square", "rotated", "sheared", "geographic"])
@pytest.mark.parametrize(
    "op",
    [gz.geom.CropTo(shape=(4, 6)), gz.geom.PadTo(shape=(10, 12))],
    ids=["CropTo", "PadTo"],
)
def test_crop_and_pad_keep_every_pixel_in_place(grid: str, op: gz.Operator) -> None:
    """The re-based origin follows the full affine, not just ``a`` / ``e``."""
    gt = _numbered(grid)
    out = op(gt)
    before = _pixel_centres(gt)
    after = _pixel_centres(out)
    assert after
    for value, xy in after.items():
        np.testing.assert_allclose(xy, before[value], rtol=0, atol=1e-9)


@pytest.mark.parametrize("grid", ["non_square", "geographic"])
def test_tile_then_stitch_round_trips_on_north_up_grids(grid: str) -> None:
    gt = _numbered(grid)
    stitched = gz.geom.Stitch()(gz.geom.Tile(size=(3, 4))(gt))
    np.testing.assert_array_equal(np.asarray(stitched), np.asarray(gt))
    assert affine_of(stitched) == affine_of(gt)
    assert str(stitched.crs) == str(gt.crs)


@pytest.mark.parametrize("grid", ["rotated", "sheared"])
def test_stitch_rejects_rotated_and_sheared_grids(grid: str) -> None:
    tiles = gz.geom.Tile(size=(4, 4))(_numbered(grid))
    with pytest.raises(ValueError, match="rotated/sheared"):
        gz.geom.Stitch()(tiles)


# ---------------------------------------------------------------------------
# Output fill contract (#331)
# ---------------------------------------------------------------------------


def test_phase_align_ignores_and_carries_fill_pixels() -> None:
    """Fill pixels neither drive the registration nor come out valid."""
    reference, _moving, _dy, _dx = _registration_pair()
    values = np.asarray(reference).copy()
    values[0, :2, :2] = -9999.0
    moving = GeoArray(
        values,
        transform=reference.transform,
        crs=reference.crs,
        fill_value=-9999.0,
    )
    shift = gz.geom.PhaseAlign(apply=False)(moving, reference)
    assert shift[:2] == (0.0, 0.0)
    aligned = np.asarray(gz.geom.PhaseAlign()(moving, reference))
    np.testing.assert_array_equal(aligned, values)


def test_phase_align_marks_the_uncovered_edge_as_nodata() -> None:
    reference, moving, dy, dx = _registration_pair()
    aligned = np.asarray(gz.geom.PhaseAlign()(moving, reference))[0]
    # Undoing the (3, -2) roll uncovers the last 3 rows and first 2 columns.
    edge = np.zeros(aligned.shape, dtype=bool)
    edge[-dy:, :] = True
    edge[:, :-dx] = True
    assert np.all(aligned[edge] == moving.fill_value)
    np.testing.assert_allclose(aligned[~edge], np.asarray(reference)[0][~edge])


def test_rasterize_declares_a_dtype_fill_and_carries_input_nodata() -> None:
    values = np.ones((1, 5, 7), dtype=np.float32)
    values[0, 2, 1] = -9999.0
    burned = gz.geom.Rasterize(geometries=[box(10, 15, 17, 20)])(_gt(values))
    assert np.asarray(burned).dtype == np.uint8
    assert type(burned.fill_value) is int
    assert burned.fill_value == 0
    expected = np.ones((5, 7), dtype=np.uint8)
    expected[2, 1] = 0
    np.testing.assert_array_equal(np.asarray(burned), expected)


def test_rasterize_like_carries_input_nodata_and_checks_its_grid() -> None:
    like = _gt(np.zeros((5, 7), dtype=np.float32))
    dataframe = gpd.GeoDataFrame(geometry=[box(10, 15, 17, 20)], crs="EPSG:4326")
    op = gz.geom.RasterizeLike(like=like, geometries=dataframe)
    values = np.ones((5, 7), dtype=np.float32)
    values[0, 0] = -9999.0
    burned = op(_gt(values))
    assert np.asarray(burned).dtype == np.uint8
    assert burned.fill_value == 0
    assert np.asarray(burned)[0, 0] == 0
    assert np.asarray(burned).sum() == 34
    assert np.asarray(op()).all()
    shifted = GeoArray(
        values,
        transform=affine_of(like) * Affine.translation(1, 0),
        crs=like.crs,
        fill_value=-9999,
    )
    with pytest.raises(ValueError, match="RasterizeLike: the input is not on"):
        op(shifted)


# ---------------------------------------------------------------------------
# A source a fraction of a pixel off the destination grid
# ---------------------------------------------------------------------------

_SNAP_CRS = "EPSG:32633"
_SNAP_GRID = Affine(10, 0, 500000, 0, -10, 4000000)
_SNAP_DIMS = ("band", "y", "x")


def _gdal_onto(
    data: np.ndarray,
    src: Affine,
    dst: Affine,
    shape: tuple[int, ...],
    method: str,
    nodata: float,
) -> np.ndarray:
    """GDAL's warp of ``data`` onto ``dst``, the reference."""
    import rasterio.warp

    out = np.full((data.shape[0], *shape), nodata, data.dtype)
    rasterio.warp.reproject(
        data,
        out,
        src_transform=src,
        dst_transform=dst,
        src_crs=_SNAP_CRS,
        dst_crs=_SNAP_CRS,
        resampling=Resampling[method],
        src_nodata=nodata,
        dst_nodata=nodata,
    )
    return out


_OFFSETS_PX = [
    (dx, dy)
    for frac in (0.3, 0.5, 0.7, 0.3333)
    for dx, dy in ((frac, frac), (-frac, -frac), (frac, -frac), (-frac, frac))
]


@pytest.mark.parametrize(("dx", "dy"), _OFFSETS_PX)
def test_mosaic_first_places_a_subpixel_tile_as_gdal(dx: float, dy: float) -> None:
    # Tile 2 sits 4 px (+ dx) right and 2 px (+ dy) down of tile 1.
    base = np.arange(1, 37, dtype=np.uint16).reshape(1, 6, 6)
    tile = base + 100
    shifted = Affine(10, 0, 500040 + 10 * dx, 0, -10, 3999980 - 10 * dy)
    out = gz.geom.Mosaic(method="first", resampling="nearest")(
        [
            GeoArray(base, _SNAP_GRID, _SNAP_CRS, fill_value=0, dims=_SNAP_DIMS),
            GeoArray(tile, shifted, _SNAP_CRS, fill_value=0, dims=_SNAP_DIMS),
        ]
    )
    frame, shape = affine_of(out), out.shape[-2:]
    first = _gdal_onto(base, _SNAP_GRID, frame, shape, "nearest", 0)
    second = _gdal_onto(tile, shifted, frame, shape, "nearest", 0)
    np.testing.assert_array_equal(np.asarray(out), np.where(first > 0, first, second))


@pytest.mark.parametrize("method", ["mean", "median"])
@pytest.mark.parametrize(("dx", "dy"), [(0.3, 0.3), (-0.7, 0.5)])
def test_mosaic_reductions_place_a_subpixel_tile_as_gdal(
    method: str, dx: float, dy: float
) -> None:
    base = np.arange(1, 37, dtype=np.float32).reshape(1, 6, 6)
    tile = base + 100
    shifted = Affine(10, 0, 500020 + 10 * dx, 0, -10, 3999980 - 10 * dy)
    out = gz.geom.Mosaic(method=method, resampling="nearest")(
        [
            GeoArray(base, _SNAP_GRID, _SNAP_CRS, fill_value=np.nan, dims=_SNAP_DIMS),
            GeoArray(tile, shifted, _SNAP_CRS, fill_value=np.nan, dims=_SNAP_DIMS),
        ]
    )
    frame, shape = affine_of(out), out.shape[-2:]
    stack = np.stack(
        [
            _gdal_onto(base, _SNAP_GRID, frame, shape, "nearest", np.nan),
            _gdal_onto(tile, shifted, frame, shape, "nearest", np.nan),
        ]
    )
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        expected = getattr(np, f"nan{method}")(stack, axis=0)
    np.testing.assert_array_equal(np.asarray(out), expected)


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_reproject_onto_a_grid_a_subpixel_step_away_is_gdal(method: str) -> None:
    ramp = np.arange(1, 37, dtype=np.float32).reshape(1, 6, 6)
    moved = Affine(10, 0, 500003, 0, -10, 4000000)  # 0.3 px right of the grid
    scene = GeoArray(ramp, moved, _SNAP_CRS, fill_value=np.nan, dims=_SNAP_DIMS)
    like = GeoArray(
        np.zeros((1, 6, 6), np.float32),
        _SNAP_GRID,
        _SNAP_CRS,
        fill_value=np.nan,
        dims=_SNAP_DIMS,
    )
    expected = _gdal_onto(ramp, moved, _SNAP_GRID, (6, 6), method, np.nan)

    for op in (
        gz.geom.ReprojectLike(like=like, resampling=method),
        gz.geom.ResampleLike(like=like, resampling=method),
        gz.geom.Reproject(target=like.grid, resampling=method),
    ):
        out = op(scene)
        assert affine_of(out) == _SNAP_GRID
        np.testing.assert_array_equal(np.asarray(out), expected)


def test_grid_aligned_source_is_still_a_window_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import georeader.read

    calls: list[str] = []
    original = georeader.read.read_from_window

    def spy(*args: object, **kwargs: object) -> object:
        calls.append("window read")
        return original(*args, **kwargs)

    monkeypatch.setattr(georeader.read, "read_from_window", spy)
    values = np.arange(1, 37, dtype=np.float32).reshape(1, 6, 6)
    scene = GeoArray(values, _SNAP_GRID, _SNAP_CRS, fill_value=np.nan, dims=_SNAP_DIMS)
    # The target is the scene's grid moved 2 px right: a whole-pixel shift.
    target = GeoArray(
        np.zeros((1, 6, 4), np.float32),
        _SNAP_GRID * Affine.translation(2, 0),
        _SNAP_CRS,
        fill_value=np.nan,
        dims=_SNAP_DIMS,
    )
    out = gz.geom.ReprojectLike(like=target, resampling="bilinear")(scene)
    assert calls == ["window read"]
    np.testing.assert_array_equal(np.asarray(out), values[..., 2:])


# ---------------------------------------------------------------------------
# Resample and Resize are GDAL's warp onto the coarser or finer grid
# ---------------------------------------------------------------------------

_SRC_10M = Affine(10.0, 0.0, 500000.0, 0.0, -10.0, 4000000.0)
_DST_20M = Affine(20.0, 0.0, 500000.0, 0.0, -20.0, 4000000.0)


def _gdal_20m(data: np.ndarray, method: str, nodata: float | None) -> np.ndarray:
    """GDAL's same-CRS resample of a 10 m ``(H, W)`` array to 20 m."""
    import rasterio.warp

    out = np.zeros((data.shape[0] // 2, data.shape[1] // 2), data.dtype)
    rasterio.warp.reproject(
        data,
        out,
        src_transform=_SRC_10M,
        dst_transform=_DST_20M,
        src_crs=_SNAP_CRS,
        dst_crs=_SNAP_CRS,
        resampling=Resampling[method],
        src_nodata=nodata,
        dst_nodata=nodata,
    )
    return out


def _resampled(data: np.ndarray, method: str, fill: float | None) -> GeoArray:
    scene = GeoArray(data, _SRC_10M, _SNAP_CRS, fill_value=fill, dims=("y", "x"))
    return gz.geom.Resample(resolution=(20.0, 20.0), resampling=method)(scene)


def _resized(data: np.ndarray, method: str, fill: float | None) -> GeoArray:
    scene = GeoArray(data, _SRC_10M, _SNAP_CRS, fill_value=fill, dims=("y", "x"))
    h, w = data.shape
    return gz.geom.Resize(shape=(h // 2, w // 2), resampling=method)(scene)


_RESAMPLERS = [_resampled, _resized]


@pytest.mark.parametrize("op", _RESAMPLERS)
def test_resample_nearest_returns_input_values_as_gdal(op: Any) -> None:
    board = (np.indices((8, 8)).sum(0) % 2 * 100).astype(np.float32)
    out = np.asarray(op(board, "nearest", np.nan))
    assert set(np.unique(out)) <= {0.0, 100.0}
    np.testing.assert_array_equal(out, _gdal_20m(board, "nearest", np.nan))


@pytest.mark.parametrize("op", _RESAMPLERS)
def test_resample_average_leaves_nodata_out_as_gdal(op: Any) -> None:
    ramp = np.arange(256, dtype=np.float32).reshape(16, 16)
    ramp[6, 6] = np.nan
    out = np.asarray(op(ramp, "average", np.nan))
    assert not np.isnan(out).any()
    assert out[3, 3] == pytest.approx(np.mean([103.0, 118.0, 119.0]))
    np.testing.assert_array_equal(out, _gdal_20m(ramp, "average", np.nan))


@pytest.mark.parametrize("op", _RESAMPLERS)
@pytest.mark.parametrize("method", ["nearest", "bilinear", "cubic", "average"])
@pytest.mark.parametrize("fill", [np.nan, -9999.0, None])
def test_resample_of_a_valid_input_has_no_invalid_edge(
    op: Any, method: str, fill: float | None
) -> None:
    ramp = np.arange(256, dtype=np.float32).reshape(16, 16)
    out = op(ramp, method, fill)
    assert out.fill_value is fill or np.isnan(out.fill_value) == np.isnan(fill)
    assert out.valid_mask().all()
    assert np.isfinite(np.asarray(out)).all()


@pytest.mark.parametrize("op", _RESAMPLERS)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16])
@pytest.mark.parametrize("method", ["nearest", "bilinear", "cubic", "average"])
def test_resample_keeps_integer_bands(op: Any, dtype: Any, method: str) -> None:
    band = np.full((8, 8), 123, dtype)
    out = op(band, method, 0)
    assert out.dtype == dtype
    np.testing.assert_array_equal(np.asarray(out), np.full((4, 4), 123, dtype))


@pytest.mark.parametrize("op", _RESAMPLERS)
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_resample_of_a_fill_less_carrier(op: Any, dtype: Any) -> None:
    band = np.arange(64, dtype=dtype).reshape(8, 8)
    out = op(band, "average", None)
    assert out.fill_value is None
    expected = _gdal_20m(band, "average", None)
    np.testing.assert_array_equal(np.asarray(out), expected)


@pytest.mark.parametrize("method", ["lanczos", "mode", "max", "cubic_spline"])
def test_resample_takes_every_gdal_kernel(method: str) -> None:
    ramp = np.arange(256, dtype=np.float32).reshape(16, 16)
    out = np.asarray(_resampled(ramp, method, np.nan))
    np.testing.assert_array_equal(out, _gdal_20m(ramp, method, np.nan))


@pytest.mark.parametrize("dtype", [np.uint32, np.int32, np.float64])
def test_mosaic_first_keeps_wide_values_of_a_subpixel_tile(
    dtype: type[np.generic],
) -> None:
    # 2**24 + 1 is not a float32: the stacked path must not round it.
    big = 2**24 + 1
    base = np.full((1, 4, 4), big, dtype)
    tile = np.full((1, 4, 4), big + 2, dtype)
    shifted = Affine(10, 0, 500023, 0, -10, 4000000)  # 2.3 px right
    out = gz.geom.Mosaic(method="first", resampling="nearest")(
        [
            GeoArray(base, _SNAP_GRID, _SNAP_CRS, fill_value=0, dims=_SNAP_DIMS),
            GeoArray(tile, shifted, _SNAP_CRS, fill_value=0, dims=_SNAP_DIMS),
        ]
    )
    values = np.asarray(out)
    assert out.dtype == dtype
    # 0 is the fill of the frame column neither tile covers.
    assert set(np.unique(values)) == {0, big, big + 2}
    np.testing.assert_array_equal(values[..., :4], base)


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_reproject_like_warps_a_float16_subpixel_source(method: str) -> None:
    ramp = np.arange(1, 37, dtype=np.float16).reshape(1, 6, 6)
    moved = Affine(10, 0, 500003, 0, -10, 4000000)
    scene = GeoArray(ramp, moved, _SNAP_CRS, fill_value=np.nan, dims=_SNAP_DIMS)
    like = GeoArray(
        np.zeros((1, 6, 6), np.float16),
        _SNAP_GRID,
        _SNAP_CRS,
        fill_value=np.nan,
        dims=_SNAP_DIMS,
    )
    out = gz.geom.ReprojectLike(like=like, resampling=method)(scene)
    expected = _gdal_onto(
        ramp.astype(np.float32), moved, _SNAP_GRID, (6, 6), method, np.nan
    )
    assert out.dtype == np.float16
    np.testing.assert_array_equal(np.asarray(out), expected.astype(np.float16))


@pytest.mark.parametrize("op", _RESAMPLERS)
def test_resample_keeps_a_float16_band(op: Any) -> None:
    ramp = np.arange(256, dtype=np.float16).reshape(16, 16)
    out = op(ramp, "average", np.nan)
    assert out.dtype == np.float16
    expected = _gdal_20m(ramp.astype(np.float32), "average", np.nan)
    np.testing.assert_array_equal(np.asarray(out), expected.astype(np.float16))


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_reproject_like_warps_a_fill_less_subpixel_source(
    dtype: type[np.generic],
) -> None:
    ramp = np.arange(1, 37, dtype=dtype).reshape(1, 6, 6)
    moved = Affine(10, 0, 500003, 0, -10, 4000000)
    scene = GeoArray(ramp, moved, _SNAP_CRS, fill_value=None, dims=_SNAP_DIMS)
    like = GeoArray(np.zeros((1, 6, 6), dtype), _SNAP_GRID, _SNAP_CRS, dims=_SNAP_DIMS)
    out = gz.geom.ReprojectLike(like=like, resampling="nearest")(scene)
    import rasterio.warp

    expected = np.zeros((1, 6, 6), dtype)
    rasterio.warp.reproject(
        ramp,
        expected,
        src_transform=moved,
        dst_transform=_SNAP_GRID,
        src_crs=_SNAP_CRS,
        dst_crs=_SNAP_CRS,
        resampling=Resampling.nearest,
    )
    assert out.dtype == dtype
    np.testing.assert_array_equal(np.asarray(out), expected)


@pytest.mark.parametrize("method", ["bilinear", "cubic"])
def test_mosaic_first_rounds_integer_tiles_as_gdal(method: str) -> None:
    # Interpolated integers are rounded as GDAL writes an integer band
    # (1.6667 becomes 2), not truncated.
    base = np.arange(1, 37, dtype=np.uint16).reshape(1, 6, 6)
    tile = base + 100
    shifted = Affine(10, 0, 500040 + 3.3333, 0, -10, 3999980)
    out = gz.geom.Mosaic(method="first", resampling=method)(
        [
            GeoArray(base, _SNAP_GRID, _SNAP_CRS, fill_value=0, dims=_SNAP_DIMS),
            GeoArray(tile, shifted, _SNAP_CRS, fill_value=0, dims=_SNAP_DIMS),
        ]
    )
    frame, shape = affine_of(out), out.shape[-2:]
    first = _gdal_onto(base, _SNAP_GRID, frame, shape, method, 0)
    second = _gdal_onto(tile, shifted, frame, shape, method, 0)
    assert out.dtype == np.uint16
    np.testing.assert_array_equal(np.asarray(out), np.where(first > 0, first, second))


@pytest.mark.parametrize("make", [_resampled, _resized])
def test_resample_of_a_carrier_without_crs(make: Any) -> None:
    ramp = np.arange(256, dtype=np.float32).reshape(16, 16)
    with_crs = make(ramp, "average", np.nan)
    scene = GeoArray(ramp, _SRC_10M, None, fill_value=np.nan, dims=("y", "x"))
    h, w = ramp.shape
    op = (
        gz.geom.Resample(resolution=(20.0, 20.0), resampling="average")
        if make is _resampled
        else gz.geom.Resize(shape=(h // 2, w // 2), resampling="average")
    )
    out = op(scene)
    assert out.crs is None
    assert affine_of(out) == affine_of(with_crs)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(with_crs))


def test_mosaic_first_keeps_a_covered_pixel_that_interpolates_onto_the_fill() -> None:
    # Halfway between -10000 and -9998 is the fill, -9999: GDAL's integer warp
    # writes -10000 there, so the covered pixel is not read as nodata.
    base = np.full((1, 6, 6), 7, np.int16)
    tile = np.tile(np.array([-10000, -9998] * 3, np.int16), (6, 1))[None]
    shifted = Affine(10, 0, 500065, 0, -10, 4000000)  # 6.5 px right of base
    out = gz.geom.Mosaic(method="first", resampling="bilinear")(
        [
            GeoArray(base, _SNAP_GRID, _SNAP_CRS, fill_value=-9999, dims=_SNAP_DIMS),
            GeoArray(tile, shifted, _SNAP_CRS, fill_value=-9999, dims=_SNAP_DIMS),
        ]
    )
    frame, shape = affine_of(out), out.shape[-2:]
    first = _gdal_onto(base, _SNAP_GRID, frame, shape, "bilinear", -9999)
    second = _gdal_onto(tile, shifted, frame, shape, "bilinear", -9999)
    expected = np.where(first != -9999, first, second)
    assert (second == -10000).sum() > (tile == -10000).sum()  # GDAL moved some
    np.testing.assert_array_equal(np.asarray(out), expected)
