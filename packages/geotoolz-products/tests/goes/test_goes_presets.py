"""``geoproducts.goes.presets`` — geoops operator settings for ABI, as data."""

from __future__ import annotations

import json
from types import MappingProxyType

import numpy as np
import pytest
from affine import Affine
from geoarray import GeoArray

from geoproducts import goes
from geoproducts.goes import constants, recipes


def _stack(values: dict[str, float], *, crs: str = "EPSG:4326") -> GeoArray:
    data = np.stack(
        [np.full((4, 4), v, dtype=np.asarray(v).dtype) for v in values.values()]
    ).astype(np.float32)
    return GeoArray(
        data,
        Affine(0.01, 0.0, -100.0, 0.0, -0.01, 40.0),
        crs,
        fill_value=np.nan,
        attrs={"band_names": tuple(values)},
        dims="band y x",
    )


def test_ndvi_reads_red_c02_and_nir_c03() -> None:
    gz = pytest.importorskip("geoops")
    out = gz.indices.NDVI(**goes.presets.NDVI)(
        _stack({"C01": 0.05, "C02": 0.1, "C03": 0.5})
    )
    np.testing.assert_allclose(np.asarray(out), (0.5 - 0.1) / (0.5 + 0.1), rtol=1e-6)


def test_synthetic_green_is_the_cimss_mix() -> None:
    gz = pytest.importorskip("geoops")
    out = gz.spectral.BandMath(**goes.presets.SYNTHETIC_GREEN)(
        _stack({"C01": 0.2, "C02": 0.4, "C03": 0.6})
    )
    assert np.asarray(out).shape[-2:] == (4, 4)
    np.testing.assert_allclose(
        np.asarray(out), 0.45 * 0.4 + 0.10 * 0.6 + 0.45 * 0.2, rtol=1e-6
    )
    assert sum(constants.SYNTHETIC_GREEN_WEIGHTS.values()) == pytest.approx(1.0)


def test_parallax_correct_binds_the_goes_geometry() -> None:
    gz = pytest.importorskip("geoops")
    op = gz.geom.GeostationaryParallaxCorrect(
        **{
            **goes.presets.PARALLAX,
            "satellite_lon_deg": constants.GOES_WEST_LON_DEG,
        },
        target_height_m=0.0,
    )
    config = op.get_config()
    assert config["satellite_lon_deg"] == constants.GOES_WEST_LON_DEG
    assert config["satellite_height_m"] == constants.SATELLITE_HEIGHT_M
    scene = _stack({"C13": 280.0})
    assert op(scene) is scene  # zero height is an exact identity
    default = gz.geom.GeostationaryParallaxCorrect(**goes.presets.PARALLAX).get_config()
    assert default["satellite_lon_deg"] == constants.GOES_EAST_LON_DEG


def test_mask_clouds_reads_the_clear_sky_mask() -> None:
    gz = pytest.importorskip("geoops")
    stack = _stack({"BCM": 1.0, "ACM": float(constants.ACM_CLOUDY)})
    data = np.asarray(stack).copy()
    data[0, 0, 0] = constants.BCM_CLEAR
    data[1, 0, 0] = constants.ACM_PROBABLY_CLEAR
    stack = stack.with_data(data)
    default = np.asarray(gz.qa.MaskClouds(**goes.presets.MASK_CLOUDS)(stack))
    assert default.dtype == bool
    assert not default[0, 0]
    assert default.sum() == 15
    strict = np.asarray(
        gz.qa.MaskClouds(**goes.presets.MASK_CLOUDS_CONSERVATIVE)(stack)
    )
    assert strict.all()  # probably clear counts as cloudy too


@pytest.mark.parametrize("name", sorted(recipes.RECIPES))
def test_recipe_presets_follow_the_recipe_table(name: str) -> None:
    gz = pytest.importorskip("geoops")
    spec = recipes.RECIPES[name]
    op = gz.viz.RGBRecipe(**spec.kwargs)
    config = op.get_config()
    assert (config["red"], config["green"], config["blue"]) == (
        spec.red,
        spec.green,
        spec.blue,
    )
    assert tuple(config["vmin"]) == spec.vmin
    assert tuple(config["gamma"]) == spec.gamma
    # Every channel a recipe reads is declared in ``channels``.
    names = set(spec.channels)
    stack = _stack({ch: 0.5 for ch in sorted(names)})
    assert op(stack).shape == (3, 4, 4)


def test_true_color_mixes_the_synthetic_green() -> None:
    gz = pytest.importorskip("geoops")
    rgb = np.asarray(
        gz.viz.RGBRecipe(**recipes.TRUE_COLOR.kwargs)(
            _stack({"C01": 0.2, "C02": 0.4, "C03": 0.6})
        )
    )
    green = 0.45 * 0.4 + 0.1 * 0.6 + 0.45 * 0.2
    np.testing.assert_allclose(
        rgb[:, 0, 0], np.array([0.4, green, 0.2]) ** (1 / 2.2), rtol=1e-5
    )


def test_day_cloud_phase_inverts_the_brightness_temperature() -> None:
    gz = pytest.importorskip("geoops")
    cold = gz.viz.RGBRecipe(**recipes.DAY_CLOUD_PHASE.kwargs)(
        _stack({"C02": 0.5, "C05": 0.3, "C13": 219.65})
    )
    warm = gz.viz.RGBRecipe(**recipes.DAY_CLOUD_PHASE.kwargs)(
        _stack({"C02": 0.5, "C05": 0.3, "C13": 280.65})
    )
    assert np.asarray(cold)[0, 0, 0] == pytest.approx(1.0)
    assert np.asarray(warm)[0, 0, 0] == pytest.approx(0.0, abs=1e-6)


def test_presets_are_read_only_json_data() -> None:
    for name in goes.presets.__all__:
        preset = getattr(goes.presets, name)
        if callable(preset):
            continue
        assert isinstance(preset, MappingProxyType), name
        json.dumps(dict(preset))
        with pytest.raises(TypeError):
            preset["extra"] = 1  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize("name", sorted(recipes.RECIPES))
def test_recipe_kwargs_are_the_rgb_fields(name: str) -> None:
    spec = recipes.RECIPES[name]
    assert dict(spec.kwargs) == {
        field: getattr(spec, field)
        for field in ("red", "green", "blue", "vmin", "vmax", "gamma")
    }
    with pytest.raises(TypeError):
        spec.kwargs["red"] = "other"  # ty: ignore[invalid-assignment]


def test_every_preset_configures_its_operator() -> None:
    gz = pytest.importorskip("geoops")
    presets = goes.presets
    operators = {
        "NDVI": gz.indices.NDVI,
        "SYNTHETIC_GREEN": gz.spectral.BandMath,
        "MASK_CLOUDS": gz.qa.MaskClouds,
        "MASK_CLOUDS_CONSERVATIVE": gz.qa.MaskClouds,
        "PARALLAX": gz.geom.GeostationaryParallaxCorrect,
    }
    assert set(operators) == {n for n in presets.__all__ if n.isupper()}
    for name, operator in operators.items():
        kwargs = getattr(presets, name)
        config = operator(**kwargs).get_config()
        # Through JSON, as a saved pipeline stores them: tuples become lists.
        expected = json.loads(json.dumps(dict(kwargs)))
        got = json.loads(json.dumps({key: config[key] for key in kwargs}))
        assert got == expected, name
