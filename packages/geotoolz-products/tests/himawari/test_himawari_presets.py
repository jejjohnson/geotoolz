"""``geoproducts.himawari.presets`` — geoops operator settings for AHI, as data."""

from __future__ import annotations

import json
from types import MappingProxyType

import numpy as np
import pytest
from affine import Affine
from geoarray import GeoArray

from geoproducts import himawari
from geoproducts.himawari import constants, recipes


def _stack(values: dict[str, float]) -> GeoArray:
    data = np.stack([np.full((4, 4), v, dtype=np.float32) for v in values.values()])
    return GeoArray(
        data,
        Affine(0.01, 0.0, 140.0, 0.0, -0.01, 35.0),
        "EPSG:4326",
        fill_value=np.nan,
        attrs={"band_names": tuple(values)},
        dims="band y x",
    )


def test_ndvi_reads_red_b03_and_nir_b04() -> None:
    gz = pytest.importorskip("geoops")
    out = gz.indices.NDVI(**himawari.presets.NDVI)(_stack({"B03": 0.1, "B04": 0.5}))
    np.testing.assert_allclose(np.asarray(out), (0.5 - 0.1) / (0.5 + 0.1), rtol=1e-6)


def test_hybrid_green_mixes_in_the_near_infrared() -> None:
    gz = pytest.importorskip("geoops")
    scene = _stack({"B02": 0.2, "B04": 0.6})
    out = np.asarray(gz.spectral.BandMath(**himawari.presets.HYBRID_GREEN)(scene))
    f = constants.HYBRID_GREEN_NIR_FRACTION
    np.testing.assert_allclose(out, (1 - f) * 0.2 + f * 0.6, rtol=1e-6)
    pure = np.asarray(
        gz.spectral.BandMath(**himawari.presets.hybrid_green(nir_fraction=0.0))(scene)
    )
    np.testing.assert_allclose(pure, 0.2, rtol=1e-6)
    with pytest.raises(ValueError, match="nir_fraction"):
        himawari.presets.hybrid_green(nir_fraction=1.5)
    assert himawari.presets.hybrid_green() == himawari.presets.HYBRID_GREEN
    quarter = himawari.presets.hybrid_green(nir_fraction=0.25)
    assert quarter["expression"] == "0.75 * B02 + 0.25 * B04"


def test_parallax_correct_binds_the_himawari_geometry() -> None:
    gz = pytest.importorskip("geoops")
    op = gz.geom.GeostationaryParallaxCorrect(**himawari.presets.PARALLAX)
    config = op.get_config()
    assert config["satellite_lon_deg"] == constants.HIMAWARI_LON_DEG
    assert config["satellite_height_m"] == constants.SATELLITE_HEIGHT_M
    scene = _stack({"B13": 280.0})
    assert op(scene) is scene  # zero height is an exact identity


def test_mask_clouds_reads_the_cloud_mask() -> None:
    gz = pytest.importorskip("geoops")
    data = np.stack(
        [
            np.full((4, 4), constants.CLOUD_MASK_BINARY_CLOUDY, np.float32),
            np.full((4, 4), constants.CLOUD_MASK_CLOUDY, np.float32),
        ]
    )
    data[0, 0, 0] = constants.CLOUD_MASK_BINARY_CLEAR
    data[1, 0, 0] = constants.CLOUD_MASK_PROBABLY_CLEAR
    scene = GeoArray(
        data,
        Affine(0.01, 0.0, 140.0, 0.0, -0.01, 35.0),
        "EPSG:4326",
        attrs={"band_names": ("CloudMaskBinary", "CloudMask")},
        dims="band y x",
    )
    default = np.asarray(gz.qa.MaskClouds(**himawari.presets.MASK_CLOUDS)(scene))
    assert default.dtype == bool and not default[0, 0] and default.sum() == 15
    assert np.asarray(
        gz.qa.MaskClouds(**himawari.presets.MASK_CLOUDS_CONSERVATIVE)(scene)
    ).all()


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
    # Every band a recipe reads is declared in ``channels`` and is an AHI band.
    assert set(spec.channels) <= set(constants.CHANNELS)
    assert op(_stack({ch: 0.5 for ch in spec.channels})).shape == (3, 4, 4)


def test_true_color_uses_the_hybrid_green() -> None:
    gz = pytest.importorskip("geoops")
    rgb = np.asarray(
        gz.viz.RGBRecipe(**recipes.TRUE_COLOR.kwargs)(
            _stack({"B01": 0.2, "B02": 0.3, "B03": 0.4, "B04": 0.6})
        )
    )
    f = constants.HYBRID_GREEN_NIR_FRACTION
    np.testing.assert_allclose(
        rgb[:, 0, 0],
        np.array([0.4, (1 - f) * 0.3 + f * 0.6, 0.2]) ** (1 / 2.2),
        rtol=1e-5,
    )


def test_band_table() -> None:
    assert [row["name"] for row in himawari.BANDS] == list(constants.CHANNELS)
    resolutions = {row["name"]: float(row["resolution_km"]) for row in himawari.BANDS}
    assert resolutions["B03"] == 0.5 and resolutions["B04"] == 1.0
    assert resolutions["B13"] == 2.0
    with pytest.raises(AttributeError):
        himawari.NOPE  # noqa: B018


def test_presets_are_read_only_json_data() -> None:
    for name in himawari.presets.__all__:
        preset = getattr(himawari.presets, name)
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
    presets = himawari.presets
    operators = {
        "NDVI": gz.indices.NDVI,
        "HYBRID_GREEN": gz.spectral.BandMath,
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
