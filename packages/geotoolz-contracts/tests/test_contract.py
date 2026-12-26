"""`Contract`: level × variable × shape, checked on carriers and on xarray."""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime

import numpy as np
import pytest
import xarray as xr
from geoarray import GeoArray, GeoPoints, GeoSwath, Scene
from geoarray.coords import SpectralAxis

from geocontracts import (
    L1_RADIANCE_SCENE,
    L2_CH4_ENHANCEMENT_SCENE,
    L4_REANALYSIS_WIND,
    REGISTRY,
    Contract,
    Level,
    Shape,
    Stage,
)


WAVELENGTHS = (2122.0, 2300.0)  # nm
FWHM = (8.0, 8.5)  # nm
ATTRS = {"units": "uW cm-2 sr-1 nm-1", "wavelengths": WAVELENGTHS, "fwhm": FWHM}


def swath(**attrs: object) -> GeoSwath:
    """A (band, row, col) radiance swath with a nodata pixel, as EMIT's reader makes."""
    data = np.full((2, 3, 4), 5.0, dtype=np.float32)
    data[:, 0, 0] = -9999.0
    lat, lon = np.meshgrid(
        np.linspace(40, 41, 3), np.linspace(-4, -3, 4), indexing="ij"
    )
    return GeoSwath(
        data,
        lat,
        lon,
        crs="EPSG:4326",
        dims=("band", "row", "col"),
        coords=(SpectralAxis(names=("B1", "B2"), wavelength_nm=WAVELENGTHS),),
        fill_value=-9999.0,
        attrs={k: v for k, v in {**ATTRS, **attrs}.items() if v is not None},
    )


def codes(contract: Contract, x: object) -> list[str]:
    return [issue.code for issue in contract.check(x).errors()]


@pytest.mark.parametrize("form", [lambda s: s, lambda s: s.to_xarray()])
@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        ({}, []),
        ({"fwhm": None}, ["missing_fwhm"]),
        ({"units": "W m-2 sr-1 um-1"}, ["wrong_units"]),
        ({"units": None}, ["missing_units"]),
        ({"standard_name": "air_temperature"}, ["wrong_standard_name"]),
    ],
)
def test_the_radiance_scene_names_the_field_that_fails(form, attrs, expected) -> None:
    assert codes(L1_RADIANCE_SCENE, form(swath(**attrs))) == expected


def test_a_scene_is_checked_by_its_data() -> None:
    def scene(**attrs: object) -> Scene:
        when = datetime(2026, 12, 26, tzinfo=UTC)
        return Scene(swath(**attrs), None, scene_id="s", time=when, sensor="EMIT")

    assert codes(L1_RADIANCE_SCENE, scene()) == []
    assert codes(L1_RADIANCE_SCENE, scene(units="W m-2 sr-1 um-1")) == ["wrong_units"]


def test_the_spectral_axis_can_give_the_centres_and_widths() -> None:
    bare = swath(wavelengths=None, fwhm=None)
    assert codes(L1_RADIANCE_SCENE, bare) == ["missing_fwhm"]
    axis = SpectralAxis(("B1", "B2"), wavelength_nm=WAVELENGTHS, fwhm_nm=FWHM)
    full = GeoSwath(
        bare.data,
        bare.lat,
        bare.lon,
        dims="band row col",
        coords=(axis,),
        fill_value=-9999.0,
        attrs=bare.attrs,
    )
    assert codes(L1_RADIANCE_SCENE, full) == []


def test_units_may_be_given_once_per_band() -> None:
    units = "uW cm-2 sr-1 nm-1"
    assert codes(L1_RADIANCE_SCENE, swath(units=(units, units))) == []
    assert codes(L1_RADIANCE_SCENE, swath(units=(units, "K"))) == ["wrong_units"]


def test_the_wind_is_a_reanalysis_field_of_two_components() -> None:
    u10, v10 = L4_REANALYSIS_WIND
    assert (u10.variable.name, v10.variable.name) == ("u10", "v10")
    assert {(c.level, c.shape, c.stage) for c in (u10, v10)} == {
        (Level.L4, Shape.FIELD, Stage.REANALYSIS)
    }
    enhancement = L2_CH4_ENHANCEMENT_SCENE
    assert (enhancement.level, enhancement.variable.units) == (Level.L2, "ppm m")


def test_a_required_name_may_be_a_coordinate() -> None:
    contract = Contract("L1", "toa_spectral_radiance", "scene", ("wavelength",))
    assert codes(contract, swath().to_xarray()) == []


@pytest.mark.parametrize("form", [lambda s: s, lambda s: s.to_xarray()])
def test_the_nodata_value_is_not_out_of_range(form) -> None:
    contract = Contract("L2", "ch4_sensitivity", "scene")
    assert contract.variable == REGISTRY["ch4_sensitivity"]
    temperature = Contract("L2", "sst", "scene")
    scene = swath(units="K")
    assert codes(temperature, form(scene)) == ["out_of_range"]  # 5 K
    warm = scene.with_data(np.where(scene.data == 5.0, 290.0, scene.data))
    assert codes(temperature, form(warm)) == []
    empty = scene.with_data(np.full(scene.data.shape, -9999.0))
    assert codes(temperature, form(empty)) == []


def _array(*dims: str, time: int = 2) -> xr.DataArray:
    sizes = {"time": time}
    return xr.DataArray(
        np.zeros([sizes.get(d, 3) for d in dims]), dims=dims, attrs={"units": "m s-1"}
    )


@pytest.mark.parametrize(
    ("x", "allowed"),
    [
        (_array("time", "lat", "lon"), {"field"}),
        (_array("latitude", "longitude"), {"field"}),
        (_array("time", "y", "x"), {"field"}),
        (_array("time", "y", "x", time=1), {"scene", "field"}),
        (_array("row", "col"), {"scene"}),
        (_array("time", "station"), {"collection"}),
        (_array("wavenumber"), set()),
        (
            GeoArray(
                np.zeros((3, 3)),
                (1, 0, 0, 0, -1, 0),
                None,
                attrs={"units": "m s-1"},
                dims="y x",
            ),
            {"scene", "field"},
        ),
        (
            GeoPoints(
                np.zeros(3),
                np.zeros((3, 2)),
                crs="EPSG:4326",
                dims="obs",
                attrs={"units": "m s-1"},
            ),
            {"collection"},
        ),
    ],
)
def test_the_shape_follows_the_dims(x, allowed) -> None:
    for shape in Shape:
        expected = [] if shape in allowed else ["wrong_shape"]
        assert codes(Contract("L3", "u10", shape), x) == expected


def test_a_dataset_is_checked_by_the_variable_name() -> None:
    era5 = Contract("L4", "u10", "field", stage="reanalysis", requires=("source",))
    ds = xr.Dataset({"u10": _array("time", "lat", "lon")}, attrs={"source": "era5"})
    assert era5.check(ds).ok
    assert codes(era5, ds.rename(u10="u")) == ["missing_variable"]


def test_a_missing_standard_name_is_a_warning() -> None:
    report = Contract("L4", "u10", "field").check(_array("lat", "lon"))
    assert report.ok
    assert [i.code for i in report.warnings()] == ["missing_standard_name"]


@pytest.mark.parametrize("level", list(Level))
@pytest.mark.parametrize("stage", list(Stage))
def test_only_l4_and_l5_have_a_stage(level: Level, stage: Stage) -> None:
    if level in ("L4", "L5"):
        assert Contract(level, "u10", "field", stage=stage).stage is stage
    else:
        with pytest.raises(ValueError, match="only L4 and L5"):
            Contract(level, "u10", "field", stage=stage)


def test_unknown_words_are_refused() -> None:
    with pytest.raises(ValueError, match="L6"):
        Contract("L6", "u10", "field")
    with pytest.raises(ValueError, match="cube"):
        Contract("L4", "u10", "cube")
    with pytest.raises(KeyError, match="u_ten"):
        Contract("L4", "u_ten", "field")
    with pytest.raises(TypeError, match="ndarray"):
        L1_RADIANCE_SCENE.check(np.zeros(3))


def test_importing_loads_neither_xarray_nor_geoarray() -> None:
    code = (
        "import sys, geocontracts, geocontracts.cf\n"
        "print(sorted({'xarray', 'geoarray', 'jax'} & set(sys.modules)))"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.stdout.strip() == "[]", run.stderr
