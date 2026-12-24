"""Tests for :mod:`xrops.grad` on rectilinear (non-uniform) grids."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from xrops.grad import gradient, partial


def _stretched_grid(nx: int = 80) -> np.ndarray:
    """Monotonic non-uniform 1-D grid on [0, 1]."""
    s = np.linspace(0.0, 1.0, nx)
    return s + 0.1 * np.sin(np.pi * s)  # smoothly stretched, still monotonic


def _interior(arr: np.ndarray, n: int = 3) -> np.ndarray:
    return arr[(slice(n, -n),) * arr.ndim]


def test_partial_polynomial_on_stretched_grid():
    x = _stretched_grid()
    f = x**3
    da = xr.DataArray(f, dims=("x",), coords={"x": x}, name="f")
    dfdx = partial(da, "x", geometry="rectilinear", accuracy=3)
    np.testing.assert_allclose(_interior(dfdx.values), _interior(3 * x**2), atol=1e-3)


def test_partial_uniform_coord_matches_cartesian():
    x = np.linspace(0.0, 1.0, 40)
    da = xr.DataArray(x**2, dims=("x",), coords={"x": x}, name="f")
    a = partial(da, "x", geometry="cartesian", accuracy=3)
    b = partial(da, "x", geometry="rectilinear", accuracy=3)
    np.testing.assert_allclose(a.values, b.values, atol=1e-12)


def test_partial_2d_rectilinear():
    x = _stretched_grid(60)
    y = _stretched_grid(40)
    grid_x, grid_y = np.meshgrid(x, y, indexing="ij")
    f = grid_x**2 + grid_y**3
    da = xr.DataArray(f, dims=("x", "y"), coords={"x": x, "y": y}, name="f")
    dfdx = partial(da, "x", geometry="rectilinear", accuracy=3)
    dfdy = partial(da, "y", geometry="rectilinear", accuracy=3)
    np.testing.assert_allclose(_interior(dfdx.values), _interior(2 * grid_x), atol=1e-3)
    np.testing.assert_allclose(
        _interior(dfdy.values), _interior(3 * grid_y**2), atol=1e-2
    )


def test_gradient_rectilinear_returns_dataset():
    x = _stretched_grid(40)
    y = _stretched_grid(30)
    grid_x, grid_y = np.meshgrid(x, y, indexing="ij")
    f = grid_x + grid_y
    da = xr.DataArray(f, dims=("x", "y"), coords={"x": x, "y": y}, name="f")
    grad = gradient(da, geometry="rectilinear", accuracy=3)
    assert set(grad.data_vars) == {"df_dx", "df_dy"}
    np.testing.assert_allclose(_interior(grad["df_dx"].values), 1.0, atol=1e-6)
    np.testing.assert_allclose(_interior(grad["df_dy"].values), 1.0, atol=1e-6)


def test_partial_unknown_dim_raises():
    x = _stretched_grid(20)
    da = xr.DataArray(x, dims=("x",), coords={"x": x})
    with pytest.raises(ValueError, match="not present"):
        partial(da, "z", geometry="rectilinear")


def test_partial_single_sample_raises():
    da = xr.DataArray([1.0], dims=("x",), coords={"x": [0.0]}, name="f")
    with pytest.raises(ValueError, match="at least 2"):
        partial(da, "x", geometry="rectilinear")


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("chunks", [None, 5])
def test_partial_is_exact_for_a_quadratic_on_random_levels(
    descending: bool, chunks: int | None
) -> None:
    """#750: the index-space chain rule was up to 1.21 off here."""
    z = np.cumsum(np.random.default_rng(1).uniform(0.5, 2.0, 20))
    if descending:  # a height axis stored from the top
        z = z[::-1]
    da = xr.DataArray(
        np.stack([z**2, 3.0 * z]), dims=("var", "z"), coords={"z": z}, name="f"
    )
    if chunks is not None:
        pytest.importorskip("dask")
        da = da.chunk({"z": chunks})
    second_order = partial(da, "z", geometry="rectilinear", accuracy=2)
    np.testing.assert_allclose(second_order[0].values, 2 * z, rtol=0, atol=1e-11)
    np.testing.assert_allclose(second_order[1].values, 3.0, rtol=0, atol=1e-11)
    # accuracy=1 keeps first-order stencils on the two edges alone
    default = partial(da, "z", geometry="rectilinear")
    np.testing.assert_allclose(default[0].values[1:-1], 2 * z[1:-1], atol=1e-11)


def test_partial_of_two_uneven_samples_is_their_slope() -> None:
    # two samples are always evenly spaced; a masked third leaves two to use
    z = np.array([0.0, 1.0, 4.0])
    da = xr.DataArray([2.0, 5.0, np.nan], dims=("z",), coords={"z": z}, name="f")
    got = partial(da, "z", geometry="rectilinear", nan_policy="adaptive")
    np.testing.assert_allclose(got.values, [3.0, 3.0, np.nan])
