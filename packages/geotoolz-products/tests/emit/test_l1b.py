"""geoproducts.emit.read_l1b / open_l1b on a synthetic granule (#874)."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import _emit_granule as fx
import numpy as np
import pyproj
import pytest
from geoarray import GeoArray, GeoSwath, Scene

import geoproducts
from geoproducts import emit


def test_the_package_exports_the_reader() -> None:
    assert geoproducts.emit is emit
    assert set(emit.__all__) == {
        "ANGLES",
        "CONTRACTS",
        "FILL_VALUE",
        "open_l1b",
        "read_l1b",
    }


def test_the_granule_round_trips_exactly(granule: fx.Granule) -> None:
    scene = emit.read_l1b(granule.rad, loc=granule.loc).data
    assert isinstance(scene, GeoSwath)
    assert scene.dims == ("band", "row", "col")
    assert scene.data.dtype == np.float32
    np.testing.assert_array_equal(scene.data, granule.radiance.transpose(2, 0, 1))
    np.testing.assert_array_equal(scene.lat, granule.lat)
    np.testing.assert_array_equal(scene.lon, granule.lon)
    (axis,) = scene.coords
    assert axis.names == ("B001", "B002", "B003")
    assert axis.wavelength_nm == tuple(fx.WAVELENGTHS)
    assert axis.fwhm_nm == tuple(fx.FWHM)
    assert scene.attrs["wavelengths"] == tuple(fx.WAVELENGTHS)
    assert scene.attrs["fwhm"] == tuple(fx.FWHM)
    assert scene.attrs["units"] == "uW cm-2 sr-1 nm-1"
    assert scene.attrs["granule_id"] == granule.rad.stem
    assert scene.attrs["acquired_at"] == datetime(2026, 10, 14, 17, 15, 12, tzinfo=UTC)


def test_the_glt_is_carried_on_its_map_grid(granule: fx.Granule) -> None:
    scene = emit.read_l1b(granule.rad, loc=granule.loc).data
    glt = scene.attrs["glt"]
    assert isinstance(glt, GeoArray)
    assert glt.data.dtype == np.int32
    assert glt.shape == (2, *granule.glt_x.shape)
    np.testing.assert_array_equal(glt.data[0], granule.glt_x)
    np.testing.assert_array_equal(glt.data[1], granule.glt_y)
    c, a, b, f, d, e = fx.GEOTRANSFORM
    assert scene.attrs["glt_transform"] == (a, b, c, d, e, f)
    np.testing.assert_array_equal(glt.transform, (a, b, c, d, e, f))
    assert glt.crs.to_epsg() == 4326
    assert pyproj.CRS.from_wkt(scene.attrs["glt_crs"]) == glt.crs
    assert glt.fill_value == 0
    # a valid map cell names the swath pixel it takes, 1-based
    i, j = 1, 3
    r, s = glt.data[1, i, j] - 1, glt.data[0, i, j] - 1
    assert scene.data[:, r, s].tolist() == granule.radiance[r, s, :].tolist()


def test_without_loc_lat_lon_come_from_the_radiance_file(granule: fx.Granule) -> None:
    scene = emit.read_l1b(granule.rad).data
    np.testing.assert_array_equal(scene.lat, granule.rad_lat)


def test_bad_pixels_are_the_carriers_nodata(granule: fx.Granule) -> None:
    scene = emit.read_l1b(granule.rad, loc=granule.loc).data
    assert scene.fill_value == emit.FILL_VALUE == -9999.0
    # the nodata model: a pixel is invalid where any band is the fill or
    # non-finite (GeoSwath has no valid_mask method of its own)
    data = np.asarray(scene.data)
    valid = ~((data == scene.fill_value) | ~np.isfinite(data)).any(axis=0)
    expected = np.ones((fx.H, fx.W), dtype=bool)
    for r, c in fx.BAD:
        expected[r, c] = False
    np.testing.assert_array_equal(valid, expected)
    assert scene.data[0, 0, 1] == -9999.0  # kept as stored, not NaN


def test_a_wavelength_window_keeps_exactly_its_bands_lazily(
    granule: fx.Granule,
) -> None:
    dask = pytest.importorskip("dask")
    ds = emit.open_l1b(granule.rad, loc=granule.loc, bands=(2100, 2450))
    assert ds["wavelength"].values.tolist() == [2200.0, 2400.0]
    assert ds["band"].values.tolist() == ["B002", "B003"]
    for name in ("radiance", "lat", "lon", "glt_x", "glt_y"):
        assert dask.is_dask_collection(ds[name]), name
    loaded = ds["radiance"].load()
    assert not dask.is_dask_collection(loaded)
    np.testing.assert_array_equal(
        loaded.values, granule.radiance[:, :, 1:].transpose(2, 0, 1)
    )
    scene = emit.read_l1b(granule.rad, loc=granule.loc, bands=(2100, 2450)).data
    assert scene.coords[0].wavelength_nm == (2200.0, 2400.0)
    assert scene.attrs["fwhm"] == (8.5, 8.6)
    assert scene.shape == (2, fx.H, fx.W)


@pytest.mark.parametrize(
    ("bands", "names"),
    [
        (slice(0, 2), ["B001", "B002"]),
        ([2, 0], ["B003", "B001"]),
        ([-1], ["B003"]),
        ((2050.0, 2050.0), ["B001"]),
    ],
)
def test_bands_by_position_or_window(
    granule: fx.Granule, bands: object, names: list[str]
) -> None:
    ds = emit.open_l1b(granule.rad, bands=bands)  # type: ignore[arg-type]
    assert ds["band"].values.tolist() == names


@pytest.mark.parametrize(
    ("bands", "error"),
    [
        ((2500.0, 2600.0), ValueError),
        ((2400.0, 2100.0), ValueError),
        ((1, 2, 3), ValueError),
        ([3], IndexError),
    ],
)
def test_bad_band_selections_are_refused(
    granule: fx.Granule, bands: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match=r"emit\.open_l1b"):
        emit.open_l1b(granule.rad, bands=bands)  # type: ignore[arg-type]


def test_obs_gives_the_viewing_geometry_in_degrees(granule: fx.Granule) -> None:
    scene = emit.read_l1b(granule.rad, loc=granule.loc, obs=granule.obs)
    angles = scene.geometry
    assert isinstance(angles, GeoSwath)
    assert angles.dims == ("angle", "row", "col")
    assert angles.coords[0].labels == ("sza", "saa", "vza", "vaa")
    assert angles.attrs["units"] == "degree"
    assert angles.fill_value == -9999.0
    np.testing.assert_array_equal(
        angles.data, granule.angles[:, :, list(fx.OBS_INDEX)].transpose(2, 0, 1)
    )
    np.testing.assert_array_equal(angles.lat, scene.data.lat)
    assert emit.read_l1b(granule.rad).geometry is None


def test_the_scene_says_which_granule_when_and_which_sensor(
    granule: fx.Granule,
) -> None:
    scene = emit.read_l1b(granule.rad)
    assert isinstance(scene, Scene)
    assert (scene.scene_id, scene.sensor) == (granule.rad.stem, "EMIT")
    assert scene.time == datetime(2026, 10, 14, 17, 15, 12, tzinfo=UTC)


def test_both_forms_meet_their_contracts(granule: fx.Granule) -> None:
    lazy = emit.open_l1b(granule.rad, obs=granule.obs)
    scene = emit.read_l1b(granule.rad, obs=granule.obs)
    assert emit.CONTRACTS["open_l1b"].check(lazy).issues == []
    assert emit.CONTRACTS["read_l1b"].check(scene).issues == []


@pytest.mark.parametrize(
    ("units", "factor"),
    # 1 W m⁻² µm⁻¹ = 100 µW cm⁻² per 1000 nm = 0.1 µW cm⁻² nm⁻¹
    [("uW cm-2 sr-1 nm-1", 1.0), ("W/m^2/sr/um", 0.1), ("mW m**-2 sr**-1 nm**-1", 0.1)],
)
def test_radiance_is_converted_to_the_contracts_units(
    granule: fx.Granule, units: str, factor: float
) -> None:
    h5py = pytest.importorskip("h5py")
    with h5py.File(granule.rad, "r+") as f:
        f["radiance"].attrs["units"] = units
    scene = emit.read_l1b(granule.rad)
    assert emit.CONTRACTS["read_l1b"].check(scene).issues == []
    stored = granule.radiance.transpose(2, 0, 1)
    expected = np.where(stored == -9999.0, stored, stored * np.float32(factor))
    np.testing.assert_allclose(scene.data.data, expected, rtol=1e-6)
    assert scene.data.data.dtype == np.float32


def test_unknown_radiance_units_are_refused(granule: fx.Granule) -> None:
    h5py = pytest.importorskip("h5py")
    with h5py.File(granule.rad, "r+") as f:
        f["radiance"].attrs["units"] = "photons"
    with pytest.raises(ValueError, match="photons"):
        emit.open_l1b(granule.rad)


def test_missing_files_and_variables_are_named(
    granule: fx.Granule, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError, match="radiance"):
        emit.read_l1b(tmp_path / "missing.nc")
    with pytest.raises(FileNotFoundError, match="OBS"):
        emit.read_l1b(granule.rad, obs=tmp_path / "missing_obs.nc")
    with pytest.raises(KeyError, match="no radiance variable"):
        emit.read_l1b(granule.loc)
    with pytest.raises(KeyError, match="no obs variable"):
        emit.read_l1b(granule.rad, obs=granule.loc)


def test_a_loc_file_of_another_swath_is_refused(
    granule: fx.Granule, tmp_path: Path
) -> None:
    other = tmp_path / "other_loc.nc"
    fx._write(other, {"lat": np.zeros((2, 2)), "lon": np.zeros((2, 2))}, {})
    with pytest.raises(ValueError, match="lat/lon are"):
        emit.read_l1b(granule.rad, loc=other)


def test_a_loc_file_without_lat_lon_is_named(
    granule: fx.Granule, tmp_path: Path
) -> None:
    other = tmp_path / "empty_loc.nc"
    fx._write(other, {"elev": np.zeros((fx.H, fx.W))}, {})
    fallback = emit.open_l1b(granule.rad, loc=other)  # the RAD file's lat
    np.testing.assert_array_equal(fallback["lat"].values, granule.rad_lat)
    bare = tmp_path / "bare_rad.nc"
    fx._write(
        bare,
        {
            "radiance": granule.radiance,
            "sensor_band_parameters/wavelengths": fx.WAVELENGTHS,
            "sensor_band_parameters/fwhm": fx.FWHM,
        },
        {"time_coverage_start": fx.START},
    )
    with pytest.raises(KeyError, match="no group holds"):
        emit.open_l1b(bare)


def test_blocks_read_only_the_selected_bands(
    granule: fx.Granule, monkeypatch: pytest.MonkeyPatch
) -> None:
    import geocloud.hdf

    reads: list[str] = []
    opener = geocloud.hdf.open_hdf5

    def counting(source: object, **kwargs: object) -> object:
        reads.append(str(source))
        return opener(source, **kwargs)  # type: ignore[arg-type]

    ds = emit.open_l1b(granule.rad, bands=[2, 0])
    monkeypatch.setattr(geocloud.hdf, "open_hdf5", counting)
    assert reads == []  # opening read metadata only, before the patch
    values = ds["radiance"].values
    assert reads  # computing reads through geocloud.hdf
    np.testing.assert_array_equal(
        values, granule.radiance[:, :, [2, 0]].transpose(2, 0, 1)
    )


def test_without_the_extra_the_error_names_it(
    granule: fx.Granule, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match=r"geotoolz-products\[emit\]"):
        emit.read_l1b(granule.rad)


#: A real L1B RAD granule on disk; the test never downloads one.
REAL_GRANULE = os.environ.get("GEOPRODUCTS_EMIT_L1B_RAD")


@pytest.mark.validation
@pytest.mark.skipif(
    not REAL_GRANULE or not Path(REAL_GRANULE).is_file(),
    reason="set GEOPRODUCTS_EMIT_L1B_RAD to a local EMIT L1B RAD granule",
)
def test_a_real_granule() -> None:
    h5py = pytest.importorskip("h5py")
    assert REAL_GRANULE is not None
    scene = emit.read_l1b(REAL_GRANULE, bands=slice(None)).data
    with h5py.File(REAL_GRANULE, "r") as f:
        rows, cols, n_bands = f["radiance"].shape
        wavelengths = f["sensor_band_parameters/wavelengths"][:]
    assert n_bands == 285
    assert scene.shape == (285, rows, cols)
    np.testing.assert_allclose(scene.coords[0].wavelength_nm, wavelengths, atol=1.0)
