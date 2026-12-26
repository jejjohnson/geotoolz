"""`Scene`: one grid or swath, windows of both carriers, the xarray round trip."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pytest

from geoarray import VIEWING_ANGLES, GeoArray, GeoSwath, GridMismatchError, Scene
from geoarray.coords import LabelAxis, SpectralAxis


TRANSFORM = (60.0, 0.0, 600000.0, 0.0, -60.0, 3550000.0)
ANGLES = (LabelAxis("angle", VIEWING_ANGLES),)
BANDS = (SpectralAxis(("B1", "B2", "B3"), (2200.0, 2300.0, 2400.0), (8.0, 8.0, 9.0)),)
WHEN = datetime(2026, 7, 1, 10, 30, 15, 250000, tzinfo=UTC)


def _values(n: int) -> np.ndarray:
    return np.random.default_rng(n).random((n, 6, 5)).astype(np.float32)


def _grid_scene(**changes: Any) -> Scene:
    fields: dict[str, Any] = {
        "data": GeoArray(
            _values(3),
            TRANSFORM,
            32613,
            np.nan,
            {"units": "uW cm-2 sr-1 nm-1", "wavelengths": (2200.0, 2300.0, 2400.0)},
            dims="band y x",
            coords=BANDS,
        ),
        "geometry": GeoArray(
            _values(4), TRANSFORM, 32613, dims="angle y x", coords=ANGLES
        ),
        "scene_id": "granule-1",
        "time": WHEN,
        "sensor": "toy",
        "snapshot": "abc123",
    }
    return Scene(**{**fields, **changes})


def _swath(n: int, dims: str, coords: Any, *, shift: float = 0.0) -> GeoSwath:
    lat, lon = np.meshgrid(np.linspace(31, 32, 6), np.linspace(-104, -103, 5))
    lat, lon = lat.T.copy(), lon.T + shift
    lat[0, 0] = np.nan  # an unlocated pixel is the same pixel in both carriers
    return GeoSwath(_values(n), lat, lon, dims=dims, coords=coords, fill_value=-9999.0)


def _swath_scene(**changes: Any) -> Scene:
    fields: dict[str, Any] = {
        "data": _swath(3, "band row col", BANDS),
        "geometry": _swath(4, "angle row col", ANGLES),
        "scene_id": "granule-2",
        "time": WHEN,
        "sensor": "toy",
    }
    return Scene(**{**fields, **changes})


@pytest.mark.parametrize("build", [_grid_scene, _swath_scene])
def test_window_cuts_both_carriers_and_keeps_provenance(build: Any) -> None:
    scene = build()
    row, col = scene.data.dims[-2:]
    window = scene.isel({row: slice(1, 5), col: slice(2, 4)})
    assert window.data.identical(scene.data.isel({row: slice(1, 5), col: slice(2, 4)}))
    np.testing.assert_array_equal(
        window.geometry.data, scene.geometry.data[:, 1:5, 2:4]
    )
    assert window.identical(scene[:, 1:5, 2:4])
    assert window.identical(scene[..., 1:5, 2:4])
    provenance = ("scene_id", "time", "sensor", "snapshot")
    assert all(getattr(window, k) == getattr(scene, k) for k in provenance)


def test_band_selection_leaves_the_geometry() -> None:
    scene = _grid_scene()
    picked = scene[[0, 2]]
    assert picked.data.labels("band") == ("B1", "B3")
    assert picked.geometry.identical(scene.geometry)
    assert _grid_scene(geometry=None)[:, :2].geometry is None


@pytest.mark.parametrize("build", [_grid_scene, _swath_scene])
@pytest.mark.parametrize("with_geometry", [True, False])
def test_xarray_round_trip(build: Any, with_geometry: bool) -> None:
    xarray = pytest.importorskip("xarray")
    from geoarray.interop.xarray import from_xarray

    scene = build() if with_geometry else build(geometry=None)
    ds = scene.to_xarray()
    assert isinstance(ds, xarray.Dataset)
    assert Scene.from_xarray(ds).identical(scene)
    assert from_xarray(ds).identical(scene)


def test_xarray_round_trip_of_a_one_pixel_window_and_through_netcdf(
    tmp_path: Any,
) -> None:
    xarray = pytest.importorskip("xarray")
    scene = _grid_scene()[:, 2:3, 1:2]
    assert Scene.from_xarray(scene.to_xarray()).identical(scene)
    pytest.importorskip("netCDF4")
    scene = _swath_scene()
    scene.to_xarray().to_netcdf(tmp_path / "scene.nc")
    with xarray.open_dataset(tmp_path / "scene.nc") as ds:
        back = Scene.from_xarray(ds)
    np.testing.assert_array_equal(back.geometry.data, scene.geometry.data)
    assert back.geometry.labels("angle") == VIEWING_ANGLES
    assert (back.scene_id, back.time) == (scene.scene_id, scene.time)


def test_from_xarray_names_what_is_missing() -> None:
    pytest.importorskip("xarray")
    ds = _grid_scene().to_xarray()
    del ds.attrs["sensor"]
    with pytest.raises(ValueError, match=r"without \['sensor'\]"):
        Scene.from_xarray(ds)


def test_carriers_on_different_pixels_are_refused() -> None:
    moved = (60.0, 0.0, 600060.0, 0.0, -60.0, 3550000.0)
    geometry = _grid_scene().geometry
    assert isinstance(geometry, GeoArray)
    for other in (
        dataclasses.replace(geometry, transform=moved),
        dataclasses.replace(geometry, crs=32614),
        geometry[:, 1:],
        _swath(4, "angle row col", ANGLES),
    ):
        with pytest.raises(GridMismatchError):
            _grid_scene(geometry=other)
    with pytest.raises(GridMismatchError, match="another lon"):
        _swath_scene(geometry=_swath(4, "angle row col", ANGLES, shift=0.1))
    with pytest.raises(GridMismatchError, match="CRS"):
        _swath_scene(
            geometry=dataclasses.replace(
                _swath(4, "angle row col", ANGLES), crs="EPSG:4269"
            )
        )


def test_the_angles_must_be_labelled_in_order() -> None:
    swapped = (LabelAxis("angle", ("sza", "vza", "saa", "vaa")),)
    for dims, coords in (
        ("angle y x", swapped),
        ("angle y x", ()),
        ("band y x", ()),
    ):
        geometry = GeoArray(_values(4), TRANSFORM, 32613, dims=dims, coords=coords)
        with pytest.raises(ValueError, match="labelled"):
            _grid_scene(geometry=geometry)


def test_time_is_utc_and_never_naive() -> None:
    local = WHEN.astimezone(timezone(timedelta(hours=2)))
    scene = _grid_scene(time=local)
    assert scene.time == WHEN and scene.time.tzinfo is UTC
    with pytest.raises(ValueError, match="no time zone"):
        _grid_scene(time=WHEN.replace(tzinfo=None))


def test_data_is_one_acquisition_on_a_carrier() -> None:
    stack = GeoArray(np.zeros((2, 3, 6, 5)), TRANSFORM, 32613, dims="time band y x")
    with pytest.raises(ValueError, match="one acquisition"):
        _grid_scene(data=stack)
    with pytest.raises(TypeError, match="data is a GeoArray"):
        _grid_scene(data=np.zeros((3, 6, 5)))
    with pytest.raises(TypeError, match="geometry is a GeoArray"):
        _grid_scene(geometry=np.zeros((4, 6, 5)))


def test_identical_sees_every_field() -> None:
    scene = _grid_scene()
    assert not scene.identical(_grid_scene(geometry=None))
    assert not scene.identical(_grid_scene(snapshot=None))
    assert not scene.identical(scene.data)


def test_a_scene_can_be_built_under_jit(x64: Any) -> None:
    scene = _swath_scene(geometry=None)
    angles = _swath(4, "angle row col", ANGLES).to_jax()

    @x64.jit
    def f(data: GeoSwath, geometry: GeoSwath) -> Any:
        built = dataclasses.replace(scene, data=data, geometry=geometry)
        return built.geometry.data[0] + built.data.data[0]

    assert f(scene.data.to_jax(), angles).shape == (6, 5)
