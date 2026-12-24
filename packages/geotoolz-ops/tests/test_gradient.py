"""`Gradient2D`: geometry from the carrier, ``nan_policy`` and a mask input (#539).

The stencils are gridax's, whose tests check them against finitediffx (#748).
The gates from #539:

- a linear field's gradient is exact, interior and edges, on NumPy and JAX;
- on a geographic grid the metric matches pyproj's geodesic to 1e-6;
- under ``jax.jit`` two same-shape fields with different transforms trace once.
"""

from __future__ import annotations

import numpy as np
import pytest
from geoarray import GeoArray

import geoops as gz
from geoops.geom import Gradient2D


jax = pytest.importorskip("jax")

UTM = (10.0, 0.0, 500_000.0, 0.0, -10.0, 4_000_000.0)


@pytest.fixture(autouse=True)
def _x64():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _centres(transform: tuple[float, ...], shape: tuple[int, int]):
    a, b, c, d, e, f = transform
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]] + 0.5
    return a * cols + b * rows + c, d * cols + e * rows + f


def _linear(transform: tuple[float, ...], crs: str = "EPSG:32613") -> GeoArray:
    x, y = _centres(transform, (7, 9))
    # f = a x + b y with a = 3, b = 2
    return GeoArray(3.0 * x + 2.0 * y, transform, crs, dims=("y", "x"))


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(UTM, id="north-up"),
        pytest.param((10.0, 0.0, 500_000.0, 0.0, 10.0, 3_000_000.0), id="south-up"),
        pytest.param(
            (
                10 * np.cos(0.3),
                -10 * np.sin(0.3),
                500_000.0,
                10 * np.sin(0.3),
                10 * np.cos(0.3),
                4_000_000.0,
            ),
            id="rotated",
        ),
    ],
)
def test_operator_is_exact_in_map_axes(transform: tuple[float, ...]) -> None:
    out = Gradient2D()(_linear(transform))
    assert out.dims == ("component", "y", "x")
    assert np.isnan(out.fill_value)
    d_y, d_x = np.asarray(out)
    np.testing.assert_allclose(d_y, 2.0, rtol=1e-8)
    np.testing.assert_allclose(d_x, 3.0, rtol=1e-8)
    jitted = jax.jit(Gradient2D())(_linear(transform).to_jax())
    np.testing.assert_allclose(np.asarray(jitted), np.asarray(out), rtol=1e-12)


def test_geographic_metric_matches_pyproj_geodesic() -> None:
    """∂f/∂east and ∂f/∂north of f = λ and f = φ (degrees) on WGS 84."""
    from pyproj import Geod

    transform = (0.25, 0.0, -10.0, 0.0, -0.25, 60.0)
    lon, lat = _centres(transform, (40, 8))
    geod = Geod(ellps="WGS84")
    step = 1e-6
    # metres per degree, from the geodesic between two nearby points
    _, _, east = geod.inv(lon, lat, lon + step, lat)
    _, _, north = geod.inv(lon, lat, lon, lat + step)

    d_lon = Gradient2D()(GeoArray(lon, transform, "EPSG:4326", dims=("y", "x")))
    d_lat = Gradient2D()(GeoArray(lat, transform, "EPSG:4326", dims=("y", "x")))
    np.testing.assert_allclose(np.asarray(d_lon)[1], step / east, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(d_lat)[0], step / north, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(d_lon)[0], 0.0, atol=1e-18)


def test_jit_traces_once_across_transforms() -> None:
    traces = []

    @jax.jit
    def step(g: GeoArray) -> GeoArray:
        traces.append(1)
        return Gradient2D()(g)

    first = _linear(UTM).to_jax()
    moved = (20.0, 0.0, 600_000.0, 0.0, -20.0, 4_100_000.0)
    second = _linear(moved).to_jax()
    step(first)
    out = step(second)
    assert len(traces) == 1
    np.testing.assert_allclose(np.asarray(out)[1], 3.0, rtol=1e-8)


def test_nodata_and_stacks() -> None:
    values = np.arange(2 * 3 * 6 * 5, dtype=np.float32).reshape(2, 3, 6, 5)
    values[0, 1, 3, 2] = -9999.0
    stack = GeoArray(
        values, UTM, "EPSG:32613", fill_value=-9999.0, dims=("time", "band", "y", "x")
    )
    out = Gradient2D()(stack)
    assert out.dims == ("time", "band", "component", "y", "x")
    grad = np.asarray(out)
    assert np.isnan(grad[0, 1, 0, [2, 4], 2]).all()  # rows next to the fill
    assert np.isfinite(grad[1]).all()


def test_plain_arrays_are_differentiated_in_pixel_units() -> None:
    rows, cols = np.mgrid[0:4, 0:5].astype(float)
    out = Gradient2D()(rows + 2.0 * cols)
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 4, 5)
    np.testing.assert_allclose(out[0], 1.0)
    np.testing.assert_allclose(out[1], 2.0)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_the_default_stencils_are_numpys_gradient(dtype: str) -> None:
    """An oracle outside gridax: ``numpy.gradient``, edges included."""
    f = np.random.default_rng(0).normal(size=(3, 7, 9)).astype(dtype)
    for policy in ("propagate", "adaptive"):  # the same without a gap
        out = Gradient2D(nan_policy=policy)(f)
        assert out.dtype == f.dtype
        want = np.stack(np.gradient(f, axis=(-2, -1)), axis=-3)
        np.testing.assert_allclose(out, want, rtol=1e-6, atol=1e-6)


def test_a_dataarray_is_refused_with_the_lift_hint() -> None:
    da = _linear(UTM).to_xarray()
    with pytest.raises(TypeError, match=r"xrops\.lift"):
        Gradient2D()(da)


def test_a_geotensor_is_refused_with_the_bridge_named() -> None:
    pytest.importorskip("georeader")
    from geoarray.interop.georeader import to_georeader

    with pytest.raises(TypeError, match="from_georeader"):
        Gradient2D()(to_georeader(_linear(UTM)))


def test_exported_at_the_top_level() -> None:
    assert gz.Gradient2D is Gradient2D
    assert Gradient2D().get_config() == {
        "accuracy": 1,
        "nan_policy": "propagate",
        "periodic_x": False,
    }
    with pytest.raises(ValueError, match="nan_policy"):
        Gradient2D(nan_policy="fill")


# ---------------------------------------------------------------------------
# Gradient's mask input and policy
# ---------------------------------------------------------------------------


def test_gradient_operator_with_a_land_mask() -> None:
    field = _linear(UTM)
    land_values = np.zeros(field.shape, bool)
    land_values[3, 2:5] = True
    land = GeoArray(land_values, UTM, "EPSG:32613", dims=("y", "x"))

    plain = np.asarray(Gradient2D()(field, land))
    adaptive = np.asarray(Gradient2D(nan_policy="adaptive")(field, land))
    assert np.isnan(plain[:, 2:5, 2:5]).any()  # the halo is lost
    assert np.isnan(adaptive[:, land_values]).all()
    np.testing.assert_allclose(adaptive[0][~land_values], 2.0, rtol=1e-8)
    np.testing.assert_allclose(adaptive[1][~land_values], 3.0, rtol=1e-8)

    jitted = jax.jit(lambda f, m: Gradient2D(nan_policy="adaptive")(f, m))(
        field.to_jax(), land.to_jax()
    )
    np.testing.assert_allclose(np.asarray(jitted), adaptive, rtol=1e-12)


def test_gradient_operator_refuses_a_mask_on_another_grid() -> None:
    field = _linear(UTM)
    shifted = (10.0, 0.0, 500_010.0, 0.0, -10.0, 4_000_000.0)
    land = GeoArray(np.zeros(field.shape, bool), shifted, "EPSG:32613", dims=("y", "x"))
    with pytest.raises(ValueError):
        Gradient2D()(field, land)


# ---------------------------------------------------------------------------
# Review fixes (#585)
# ---------------------------------------------------------------------------


def test_an_isolated_nodata_pixel_has_no_derivative() -> None:
    values = np.ones((5, 5))
    values[2, 2] = -9999.0
    field = GeoArray(values, UTM, "EPSG:32613", fill_value=-9999.0, dims=("y", "x"))
    for policy in ("propagate", "adaptive"):
        out = Gradient2D(nan_policy=policy)(field)
        assert np.isnan(np.asarray(out)[:, 2, 2]).all()
        assert not np.asarray(out.valid_mask())[2, 2]


def test_a_plain_jax_array_stays_on_jax() -> None:
    rows, cols = np.mgrid[0:4, 0:5].astype(float)
    f = jax.numpy.asarray(rows + 2.0 * cols)
    eager = Gradient2D()(f)
    jitted = jax.jit(Gradient2D())(f)
    for out in (eager, jitted):
        assert isinstance(out, jax.Array)
        np.testing.assert_allclose(np.asarray(out)[1], 2.0)


def test_a_batched_carrier_is_refused_with_map_over() -> None:
    import geoarray

    a = _linear(UTM)
    b = _linear((10.0, 0.0, 600_000.0, 0.0, -10.0, 4_000_000.0))
    batch = geoarray.stack_items([a, b], dim="patch")
    with pytest.raises(ValueError, match="map_over"):
        Gradient2D()(batch)


def test_a_plain_jax_mask_under_jit() -> None:
    field = _linear(UTM)
    land = np.zeros(field.shape, bool)
    land[3, 2:5] = True
    want = np.asarray(Gradient2D(nan_policy="adaptive")(field, land))
    got = jax.jit(lambda f, m: Gradient2D(nan_policy="adaptive")(f, m))(
        field.to_jax(), jax.numpy.asarray(land)
    )
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-12)


def test_nodata_in_one_band_drops_the_pixel_in_every_band() -> None:
    values = np.ones((2, 5, 5))
    values[0, 2, 2] = -9999.0
    field = GeoArray(
        values, UTM, "EPSG:32613", fill_value=-9999.0, dims=("band", "y", "x")
    )
    for policy in ("propagate", "adaptive"):
        out = np.asarray(Gradient2D(nan_policy=policy)(field))
        assert np.isnan(out[:, :, 2, 2]).all()  # both bands, both components


def test_a_time_mask_is_aligned_by_dim_name() -> None:
    values = np.ones((3, 3, 5, 6))  # T == C, the case positional broadcast gets wrong
    stack = GeoArray(values, UTM, "EPSG:32613", dims=("time", "band", "y", "x"))
    land = np.zeros((3, 5, 6), bool)
    land[1, 2, 3] = True  # one pixel, in frame 1 only
    mask = GeoArray(land, UTM, "EPSG:32613", dims=("time", "y", "x"))
    out = np.asarray(Gradient2D()(stack, mask))  # (time, band, component, y, x)
    assert np.isnan(out[1, :, :, 2, 3]).all()  # every band of frame 1
    assert np.isfinite(out[[0, 2], :, :, 2, 3]).all()  # other frames untouched
    with pytest.raises(ValueError, match="dims"):
        bad = GeoArray(land[None], UTM, "EPSG:32613", dims=("member", "time", "y", "x"))
        Gradient2D()(stack, bad)


def test_a_geographic_crs_in_grads_uses_its_own_unit() -> None:
    """NTF Paris (EPSG:4807, grads) and NTF (EPSG:4275, degrees) share an ellipsoid."""
    deg = (0.25, 0.0, 2.0, 0.0, -0.25, 50.0)
    grad = tuple(v * 400.0 / 360.0 for v in deg)
    _, lat = _centres(deg, (12, 8))
    # the same field, f = latitude in degrees, on the same points in each unit
    in_degrees = Gradient2D()(GeoArray(lat, deg, "EPSG:4275", dims=("y", "x")))
    in_grads = Gradient2D()(GeoArray(lat, grad, "EPSG:4807", dims=("y", "x")))
    np.testing.assert_allclose(np.asarray(in_grads), np.asarray(in_degrees), rtol=1e-9)
