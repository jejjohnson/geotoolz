"""geoproducts.sentinel1.read_grd on a synthetic SAFE product (#862)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import _s1_safe as fx
import numpy as np
import pytest
from geoarray import GeoSwath, Scene

import geoproducts
from geoproducts import sentinel1


@pytest.fixture
def safe(tmp_path: Path) -> fx.Safe:
    return fx.write_safe(tmp_path)


def _seconds(stamp: str) -> float:
    """Seconds of ``stamp`` from the UTC midnight of the first line."""
    midnight = np.datetime64(fx.FIRST_LINE[:10], "ns")
    return float((np.datetime64(stamp, "ns") - midnight).astype(np.int64)) / 1e9


def test_the_package_exports_the_reader() -> None:
    assert geoproducts.sentinel1 is sentinel1
    assert set(sentinel1.__all__) == {
        "CONTRACTS",
        "POLARISATIONS",
        "S1Annotation",
        "S1Calibration",
        "read_grd",
    }


def test_every_annotation_field_equals_the_xml(safe: fx.Safe) -> None:
    annotation, _, _ = sentinel1.read_grd(safe.path, pol="VV")
    assert annotation.reference_time == "2026-03-01T00:00:00"
    np.testing.assert_array_equal(
        annotation.orbit_time, [_seconds(t) for t in fx.ORBIT_TIMES]
    )
    np.testing.assert_array_equal(annotation.orbit_position, fx.ORBIT_POSITION)
    np.testing.assert_array_equal(annotation.orbit_velocity, fx.ORBIT_VELOCITY)
    assert annotation.first_line_time == _seconds(fx.FIRST_LINE)
    assert annotation.last_line_time == _seconds(fx.LAST_LINE)
    assert annotation.azimuth_interval == fx.AZIMUTH_INTERVAL
    assert annotation.slant_range_time == fx.SLANT_RANGE_TIME
    assert annotation.range_sampling_interval == 1.0 / fx.RANGE_SAMPLING_RATE
    assert annotation.ground_spacing == fx.GROUND_SPACING
    np.testing.assert_array_equal(
        annotation.srgr_time, [_seconds(t) for t in fx.SRGR_TIMES]
    )
    np.testing.assert_array_equal(annotation.srgr_origin, fx.SRGR_ORIGIN)
    np.testing.assert_array_equal(annotation.srgr_coefficients, fx.SRGR_COEFFICIENTS)
    tie = annotation.tie_points
    np.testing.assert_array_equal(tie["line"], np.repeat(fx.TIE_LINES, 3))
    np.testing.assert_array_equal(tie["column"], np.tile(fx.TIE_PIXELS, 2))
    np.testing.assert_array_equal(tie["lat"], fx.TIE_LAT.ravel())
    np.testing.assert_array_equal(tie["lon"], fx.TIE_LON.ravel())
    np.testing.assert_array_equal(tie["height"], fx.TIE_HEIGHT.ravel())
    np.testing.assert_array_equal(tie["incidence"], fx.TIE_INCIDENCE.ravel())
    np.testing.assert_array_equal(
        tie["slant_range_time"], np.tile(fx.TIE_SLANT_RANGE, 2)
    )
    np.testing.assert_allclose(
        tie["azimuth_time"],
        _seconds(fx.FIRST_LINE) + fx.AZIMUTH_INTERVAL * tie["line"],
        rtol=0,
        atol=1e-9,
    )
    assert annotation.shape == (fx.LINES, fx.COLUMNS)
    assert all(a.dtype == np.float64 for a in tie.values())


def test_the_last_line_time_follows_from_the_first_to_a_microsecond(
    safe: fx.Safe,
) -> None:
    annotation, _, _ = sentinel1.read_grd(safe.path)
    n_lines = annotation.shape[0]
    t_last = annotation.first_line_time + annotation.azimuth_interval * (n_lines - 1)
    assert abs(t_last - annotation.last_line_time) < 1e-6


def test_the_calibration_is_the_table_at_its_points(safe: fx.Safe) -> None:
    _, _, cal = sentinel1.read_grd(safe.path)
    for table, values in (
        (cal.beta0, fx.BETA),
        (cal.sigma0, fx.SIGMA),
        (cal.gamma0, fx.GAMMA),
    ):
        assert table.shape == (fx.LINES, fx.COLUMNS) and table.dtype == np.float32
        # vectors on lines 0 and 3 are inside the 6-line image
        for k, line in enumerate(fx.CAL_LINES[:2]):
            np.testing.assert_allclose(table[line, fx.CAL_PIXELS], values[k], rtol=1e-6)


def test_the_calibration_is_bilinear_between_its_points(safe: fx.Safe) -> None:
    _, _, cal = sentinel1.read_grd(safe.path)
    beta = fx.BETA
    # along a vector: column 2 is half way between columns 0 and 4
    assert cal.beta0[0, 2] == pytest.approx((beta[0, 0] + beta[0, 1]) / 2, rel=1e-6)
    # across vectors: line 1 is a third of the way from line 0 to line 3
    assert cal.beta0[1, 4] == pytest.approx(
        beta[0, 1] + (beta[1, 1] - beta[0, 1]) / 3, rel=1e-6
    )
    # inside a cell: the bilinear blend of its four corners
    u, v = 2 / 3, 1 / 4  # line 5 of 3…6, column 5 of 4…8
    expected = (
        (1 - u) * (1 - v) * beta[1, 1]
        + (1 - u) * v * beta[1, 2]
        + u * (1 - v) * beta[2, 1]
        + u * v * beta[2, 2]
    )
    assert cal.beta0[5, 5] == pytest.approx(expected, rel=1e-6)


def test_the_noise_is_range_times_azimuth(safe: fx.Safe) -> None:
    _, _, cal = sentinel1.read_grd(safe.path)
    rng = fx.NOISE_RANGE
    # the first block's azimuth LUT goes 1 → 2 over lines 0 … 5
    assert cal.noise[0, 0] == pytest.approx(rng[0, 0] * 1.0, rel=1e-6)
    assert cal.noise[5, 0] == pytest.approx(rng[1, 0] * 2.0, rel=1e-6)
    # the second block halves columns 5 … 8
    assert cal.noise[0, 8] == pytest.approx(rng[0, 1] * 0.5, rel=1e-6)


@pytest.mark.parametrize("legacy", [False, True])
def test_without_azimuth_noise_the_range_noise_is_used_alone(
    tmp_path: Path, legacy: bool
) -> None:
    safe = fx.write_safe(tmp_path, azimuth_noise=False, legacy_noise=legacy)
    _, _, cal = sentinel1.read_grd(safe.path)
    np.testing.assert_allclose(cal.noise[[0, 5]][:, [0, 8]], fx.NOISE_RANGE, rtol=1e-6)


def test_the_swath_holds_the_dn_and_the_tie_points(safe: fx.Safe) -> None:
    _, scene, _ = sentinel1.read_grd(safe.path)
    swath = scene.data
    assert isinstance(swath, GeoSwath)
    assert swath.dims == ("row", "col") and swath.fill_value == 0
    np.testing.assert_array_equal(np.asarray(swath.data), safe.dn)
    assert swath.attrs["polarisation"] == "VV" and swath.attrs["mission"] == "S1C"
    lat, lon = np.asarray(swath.lat), np.asarray(swath.lon)
    for i, line in enumerate(fx.TIE_LINES):
        np.testing.assert_allclose(
            lat[line, fx.TIE_PIXELS], fx.TIE_LAT[i], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            lon[line, fx.TIE_PIXELS], fx.TIE_LON[i], rtol=0, atol=1e-12
        )


def test_the_scene_says_which_product_when_and_which_sensor(safe: fx.Safe) -> None:
    _, scene, _ = sentinel1.read_grd(safe.path)
    assert isinstance(scene, Scene)
    assert scene.scene_id == f"{safe.path.name.removesuffix('.SAFE')}_VV"
    assert scene.time == datetime.fromisoformat(fx.FIRST_LINE).replace(tzinfo=UTC)
    assert (scene.sensor, scene.geometry) == ("S1C SAR", None)
    assert sentinel1.CONTRACTS["read_grd"].check(scene).issues == []


def test_longitudes_across_the_antimeridian_stay_continuous(tmp_path: Path) -> None:
    lon = np.array([[179.9, 179.98, -179.94], [179.92, 180.0, -179.92]])
    safe = fx.write_safe(tmp_path, lon=lon)
    _, scene, _ = sentinel1.read_grd(safe.path)
    swath = scene.data
    out = np.asarray(swath.lon)
    np.testing.assert_allclose(
        out[0, fx.TIE_PIXELS], [179.9, 179.98, -179.94], atol=1e-9
    )
    # half way between 179.98 and -179.94 is 180.02, i.e. -179.98, not 0
    assert out[0, 6] == pytest.approx(-179.98, abs=1e-9)


def test_radiomax_calibrates_the_output(safe: fx.Safe) -> None:
    import radiomax.sar as rmx_sar

    _, scene, cal = sentinel1.read_grd(safe.path)
    swath = scene.data
    beta0 = np.asarray(rmx_sar.dn_to_backscatter(swath.data, cal.beta0))
    assert beta0.shape == safe.dn.shape
    np.testing.assert_allclose(
        beta0, (safe.dn.astype(np.float64) / cal.beta0) ** 2, rtol=1e-5
    )


def test_short_names_and_the_manifest_path_are_read(tmp_path: Path) -> None:
    safe = fx.write_safe(tmp_path, long_names=False)
    annotation, scene, _ = sentinel1.read_grd(safe.path / "manifest.safe", pol="vv")
    swath = scene.data
    assert annotation.shape == swath.shape


def test_bad_inputs_are_refused(tmp_path: Path, safe: fx.Safe) -> None:
    with pytest.raises(ValueError, match="pol is one of"):
        sentinel1.read_grd(safe.path, pol="XX")
    with pytest.raises(FileNotFoundError, match="VH"):
        sentinel1.read_grd(safe.path, pol="VH")
    with pytest.raises(FileNotFoundError, match="not a SAFE folder"):
        sentinel1.read_grd(tmp_path)
    other = fx.write_safe(tmp_path / "bad", measurement_shape=(5, 9))
    with pytest.raises(ValueError, match="the annotation says"):
        sentinel1.read_grd(other.path)


def test_the_noise_follows_the_azimuth_lut_between_its_entries(safe: fx.Safe) -> None:
    _, _, cal = sentinel1.read_grd(safe.path)
    # line 2 of the first block: N_a = 1 + (2 - 1) x 2 / 5 = 1.4, between the
    # LUT's entries on lines 0 and 5; N_r at column 0 = 100 + 20 x 2 / 5 = 108
    assert cal.noise[2, 0] == pytest.approx(108.0 * 1.4, rel=1e-6)
    # column 2 of that block: N_r between pixels 0 and 8 on lines 0 and 5
    n_r = (100.0 + 80.0 * 2 / 8) * 3 / 5 + (120.0 + 80.0 * 2 / 8) * 2 / 5
    assert cal.noise[2, 2] == pytest.approx(n_r * 1.4, rel=1e-6)


def test_blocked_interpolation_is_float32_and_unchanged() -> None:
    from geoproducts.sentinel1._src import calibration

    rng = np.random.default_rng(1)
    shape = (3 * calibration._BLOCK_LINES + 17, 50)  # several blocks and a tail
    lines = np.array([0.0, 100.0, 400.0, 900.0])
    pixels = [np.array([0, 13, 49])] * lines.size
    values = [rng.uniform(400.0, 600.0, 3) for _ in lines]
    out = calibration.interpolate_vectors(lines, pixels, values, shape, np.float32)
    assert out.dtype == np.float32 and out.shape == shape
    # the whole image at once in float64, then cast: the reference
    columns = np.arange(shape[1], dtype=np.float64)
    across = np.stack(
        [np.interp(columns, p, v) for p, v in zip(pixels, values, strict=True)]
    )
    rows = np.clip(np.arange(shape[0], dtype=np.float64), lines[0], lines[-1])
    upper = np.clip(np.searchsorted(lines, rows, side="right"), 1, lines.size - 1)
    lower = upper - 1
    weight = (rows - lines[lower]) / (lines[upper] - lines[lower])
    reference = (
        across[lower] * (1.0 - weight)[:, None] + across[upper] * weight[:, None]
    )
    np.testing.assert_array_equal(out, reference.astype(np.float32))
    as64 = calibration.interpolate_vectors(lines, pixels, values, shape)
    assert as64.dtype == np.float64
    np.testing.assert_array_equal(as64, reference)


def test_the_reader_outputs_are_float32_tables_and_float64_positions(
    safe: fx.Safe,
) -> None:
    _, scene, cal = sentinel1.read_grd(safe.path)
    swath = scene.data
    for table in (cal.sigma0, cal.beta0, cal.gamma0, cal.noise):
        assert table.dtype == np.float32
    assert np.asarray(swath.lat).dtype == np.float64
    assert np.asarray(swath.lon).dtype == np.float64


def test_an_annotation_without_slant_to_ground_polynomials_is_refused(
    tmp_path: Path,
) -> None:
    safe = fx.write_safe(tmp_path, conversion=False)
    with pytest.raises(ValueError, match="no coordinateConversion"):
        sentinel1.read_grd(safe.path)
