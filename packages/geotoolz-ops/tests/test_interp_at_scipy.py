"""Reading a grid at points agrees with SciPy, whichever function does it (#635).

`scipy.ndimage.map_coordinates` is the reference for bilinear and nearest
sampling (geostack CS-F10). `interp_at` runs on a functax plan and
`raster_to_point_cloud` on ``xarray.DataArray.interp``; holding both to SciPy
holds them to each other. The adjoint's dot-product test is in
``test_interp_at_equivalence.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import ModuleType

import numpy as np
import pytest
from affine import Affine
from geoarray import GeoArray, GeoPoints
from scipy.ndimage import map_coordinates

import geoops as gz
from geoops.geom import interp_at
from geoops.geom._src.coregister.array import raster_to_point_cloud


pytest.importorskip("functax.interp")

CRS = "EPSG:32613"
NORTH_UP = (20.0, 0.0, 600000.0, 0.0, -20.0, 3550000.0)
ROTATED = (20.0, 3.0, 600000.0, -2.0, -20.0, 3550000.0)
ORDERS = {"bilinear": 1, "nearest": 0}


@pytest.fixture
def x64() -> Iterator[ModuleType]:
    """JAX with ``jax_enable_x64`` on for one test, restored afterwards."""
    jax = pytest.importorskip("jax")
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield jax
    jax.config.update("jax_enable_x64", previous)


def _grid(shape: tuple[int, ...], transform: tuple[float, ...]) -> GeoArray:
    data = np.random.default_rng(635).uniform(0.0, 10.0, size=shape)
    dims = ("time", "band", "y", "x")[-len(shape) :]
    return GeoArray(data, transform, CRS, dims=dims)


def _positions(height: int, width: int) -> np.ndarray:
    """Fractional (row, col) over the whole extent, its half-pixel border included."""
    rng = np.random.default_rng(1)
    low, high = [-0.5, -0.5], [height - 0.5, width - 0.5]
    return rng.uniform(low, high, size=(60, 2))


def _points(rc: np.ndarray, transform: tuple[float, ...]) -> GeoPoints:
    x, y = Affine(*transform) * (rc[:, 1] + 0.5, rc[:, 0] + 0.5)
    xy = np.stack([x, y], axis=-1)
    return GeoPoints(np.zeros(len(rc)), xy=xy, dims="obs", crs=CRS)


def _scipy(data: np.ndarray, rc: np.ndarray, method: str) -> np.ndarray:
    """``map_coordinates`` on each leading slice of ``data``, ``(..., obs)``."""
    slices = data.reshape(-1, *data.shape[-2:])
    read = [
        map_coordinates(plane, rc.T, order=ORDERS[method], mode="nearest")
        for plane in slices
    ]
    return np.stack(read).reshape(*data.shape[:-2], len(rc))


@pytest.mark.parametrize("method", ["bilinear", "nearest"])
@pytest.mark.parametrize("transform", [NORTH_UP, ROTATED], ids=["north_up", "rotated"])
@pytest.mark.parametrize("shape", [(7, 6), (3, 2, 7, 6), (1, 6), (7, 1)])
def test_interp_at_equals_map_coordinates_inside_the_grid(
    shape: tuple[int, ...], transform: tuple[float, ...], method: str
) -> None:
    grid = _grid(shape, transform)
    rc = _positions(*shape[-2:])

    out = interp_at(grid, _points(rc, transform), method)

    assert out.valid.all()
    want = _scipy(grid.data, rc, method)
    np.testing.assert_allclose(out.data, want, rtol=0, atol=1e-9)


def test_outside_the_grid_scipy_extends_the_edge_and_interp_at_gives_nan() -> None:
    grid = _grid((7, 6), NORTH_UP)
    rc = np.array([[-0.6, 2.0], [6.6, 2.0], [3.0, -4.0], [3.0, 5.6]])

    out = interp_at(grid, _points(rc, NORTH_UP))

    assert np.isfinite(_scipy(grid.data, rc, "bilinear")).all()
    assert np.isnan(out.data).all()
    assert not out.valid.any()


def test_a_nearest_tie_is_the_one_difference_inside_the_grid() -> None:
    grid = _grid((7, 6), NORTH_UP)
    rc = np.array([[1.5, 2.0], [2.5, 2.0]])

    out = interp_at(grid, _points(rc, NORTH_UP), "nearest")

    np.testing.assert_array_equal(out.data, grid.data[[1, 2], 2])
    np.testing.assert_array_equal(
        _scipy(grid.data, rc, "nearest"), grid.data[[2, 3], 2]
    )


@pytest.mark.parametrize("method", ["bilinear", "nearest"])
def test_interp_at_on_jax_equals_jax_map_coordinates(
    method: str, x64: ModuleType
) -> None:
    from jax.scipy.ndimage import map_coordinates as jax_map_coordinates

    grid = _grid((7, 6), NORTH_UP).to_jax()
    rc = _positions(7, 6)
    points = _points(rc, NORTH_UP).to_jax()

    out = x64.jit(lambda g, p: interp_at(g, p, method))(grid, points)

    want = jax_map_coordinates(grid.data, list(rc.T), ORDERS[method], mode="nearest")
    np.testing.assert_allclose(out.data, want, rtol=0, atol=1e-9)


@pytest.mark.parametrize("method", ["bilinear", "nearest"])
def test_the_weights_of_every_point_inside_sum_to_one(method: str) -> None:
    grid = _grid((7, 6), ROTATED)
    plan = gz.InterpAt(method=method).plan(grid, _points(_positions(7, 6), ROTATED))

    weights = np.asarray(plan.read.weights)

    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("method", ["bilinear", "nearest"])
def test_raster_to_point_cloud_equals_interp_at_between_pixel_centres(
    method: str,
) -> None:
    grid = _grid((2, 7, 6), NORTH_UP)
    # xarray's interp stops at the outer pixel centres, so stay inside them
    rc = np.random.default_rng(2).uniform([0.0, 0.0], [6.0, 5.0], size=(60, 2))
    points = _points(rc, NORTH_UP)

    cloud = raster_to_point_cloud(
        grid.data, Affine(*NORTH_UP), np.asarray(points.xy), method=method
    )

    want = interp_at(grid, points, method).data
    np.testing.assert_allclose(cloud, want, rtol=0, atol=1e-9)
