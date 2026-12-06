"""coordinate_plan: H at given (row, col) on a source grid, and its adjoint (#863)."""

from __future__ import annotations

from collections.abc import Iterator
from types import ModuleType

import numpy as np
import pytest

import geoops as gz


pytest.importorskip("functax.interp")

H, W = 6, 7


@pytest.fixture
def x64() -> Iterator[ModuleType]:
    """JAX with ``jax_enable_x64`` on for one test, restored afterwards."""
    jax = pytest.importorskip("jax")
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield jax
    jax.config.update("jax_enable_x64", previous)


def _positions(n: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """N fractional positions, some of them off the grid."""
    rng = np.random.default_rng(seed)
    row = rng.uniform(-1.5, H + 0.5, n)
    col = rng.uniform(-1.5, W + 0.5, n)
    return row, col


@pytest.mark.parametrize("scheme", ["nearest", "linear", "cubic", "cubic_spline"])
def test_the_adjoint_passes_the_dot_product_test(x64: ModuleType, scheme: str) -> None:
    from pipekit_array.testing import assert_adjoint

    row, col = _positions()
    plan = gz.geom.coordinate_plan((H, W), row, col, scheme=scheme)
    # H as a linear map: the fill written at off-grid points is not part of it
    operator = plan.operator()
    assert_adjoint(
        lambda y: np.asarray(operator.mv(x64.numpy.asarray(y))),
        lambda z: np.asarray(plan.adjoint(z)),
        H * W,
        row.size,
    )


@pytest.mark.parametrize("scheme", ["nearest", "linear", "cubic", "cubic_spline"])
def test_integer_points_read_the_pixel_exactly(x64: ModuleType, scheme: str) -> None:
    image = np.random.default_rng(1).standard_normal((H, W))
    rows, cols = np.mgrid[0:H, 0:W]
    plan = gz.geom.coordinate_plan(
        (H, W), rows.ravel().astype(float), cols.ravel().astype(float), scheme=scheme
    )
    np.testing.assert_allclose(
        np.asarray(plan(image.ravel())), image.ravel(), rtol=0, atol=1e-12
    )


def test_linear_weights_are_bilinear(x64: ModuleType) -> None:
    image = np.arange(H * W, dtype=float).reshape(H, W)
    # a plane in (row, col) is read exactly by bilinear weights
    plan = gz.geom.coordinate_plan((H, W), np.array([1.25, 3.5]), np.array([2.5, 0.75]))
    np.testing.assert_allclose(
        np.asarray(plan(image.ravel())), [1.25 * W + 2.5, 3.5 * W + 0.75], atol=1e-12
    )


def test_an_off_grid_point_is_nan_forward_and_nothing_in_the_adjoint(
    x64: ModuleType,
) -> None:
    row = np.array([2.0, -0.75, 1.0, H - 0.75])
    col = np.array([3.0, 1.0, W + 1.0, 2.0])
    plan = gz.geom.coordinate_plan((H, W), row, col)
    values = np.asarray(plan(np.ones(H * W)))
    assert values[0] == 1.0 and values[3] == 1.0
    assert np.isnan(values[1]) and np.isnan(values[2])
    # each off-grid point carries a huge value; none of it reaches the source
    spread = np.asarray(plan.adjoint(np.array([1.0, 1e9, 1e9, 1.0])))
    assert spread.sum() == pytest.approx(2.0, abs=1e-12)


def test_the_adjoint_of_ones_counts_the_points_inside(x64: ModuleType) -> None:
    row, col = _positions(200, seed=4)
    plan = gz.geom.coordinate_plan((H, W), row, col)
    inside = (row >= -0.5) & (row <= H - 0.5) & (col >= -0.5) & (col <= W - 0.5)
    spread = np.asarray(plan.adjoint(np.ones(row.size)))
    # Hᵀ 1: the weight each pixel receives; a valid row's weights sum to one
    assert (spread >= 0).all()
    assert spread.sum() == pytest.approx(inside.sum(), abs=1e-9)
    assert np.asarray(plan.valid).sum() == inside.sum()


def test_the_plan_traces_under_jit(x64: ModuleType) -> None:
    jax = x64
    row, col = _positions()
    image = np.random.default_rng(2).standard_normal(H * W)

    @jax.jit
    def read(r: object, c: object, y: object) -> object:
        return gz.geom.coordinate_plan((H, W), r, c)(y)

    eager = gz.geom.coordinate_plan((H, W), row, col)(image)
    np.testing.assert_allclose(
        np.asarray(read(row, col, image)), np.asarray(eager), atol=1e-12
    )


def test_the_bad_inputs_are_refused() -> None:
    row = np.zeros(3)
    with pytest.raises(ValueError, match="source_shape"):
        gz.geom.coordinate_plan((H,), row, row)
    with pytest.raises(ValueError, match="row and col"):
        gz.geom.coordinate_plan((H, W), row, np.zeros(4))
    with pytest.raises(ValueError, match="outside"):
        gz.geom.coordinate_plan((H, W), row, row, outside="fill")
    with pytest.raises(ValueError, match="engine='interp'"):
        gz.geom.coordinate_plan((H, W), row, row, scheme="lanczos")


def test_every_outside_policy_of_functax_is_accepted(x64: ModuleType) -> None:
    from functax.exceptions import OutsideDomainError

    image = np.arange(H * W, dtype=float)
    inside = (np.array([1.0, 2.5]), np.array([3.0, 4.5]))
    off = (np.array([2.0, -2.0]), np.array([3.0, 1.0]))  # point 2 is two rows above
    expected_inside = inside[0] * W + inside[1]
    for outside in ("nan", "clamp", "extrapolate", "raise"):
        plan = gz.geom.coordinate_plan((H, W), *inside, outside=outside)
        np.testing.assert_allclose(np.asarray(plan(image)), expected_inside, atol=1e-12)
    nan = np.asarray(gz.geom.coordinate_plan((H, W), *off, outside="nan")(image))
    assert nan[0] == 2 * W + 3 and np.isnan(nan[1])
    # clamp reads the nearest point of the grid's extent: row -0.5, column 1,
    # and the edge boundary gives row 0 there
    clamp = np.asarray(gz.geom.coordinate_plan((H, W), *off, outside="clamp")(image))
    assert clamp[1] == pytest.approx(1.0, abs=1e-12)
    # extrapolate runs the scheme past the edge, so the point is not NaN
    extrapolate = np.asarray(
        gz.geom.coordinate_plan((H, W), *off, outside="extrapolate")(image)
    )
    assert np.isfinite(extrapolate).all()
    with pytest.raises(OutsideDomainError):
        gz.geom.coordinate_plan((H, W), *off, outside="raise")


def test_integer_positions_are_read_as_floats(x64: ModuleType) -> None:
    image = np.arange(H * W, dtype=float)
    row = np.array([0, 2, 5], dtype=np.int64)
    col = np.array([1, 3, 6], dtype=np.int32)
    plan = gz.geom.coordinate_plan((H, W), row, col, scheme="nearest")
    np.testing.assert_array_equal(np.asarray(plan(image)), row * W + col)
