"""`geoops.geom._src.stencil.read_out`: H and Hᵀ on SciPy (#1006)."""

from __future__ import annotations

import numpy as np
import pytest

from geoops.geom._src.stencil import read_out


METHODS = ["nearest", "bilinear", "cubic", "cubic_spline"]


def _positions(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Random positions, some off the raster, plus its corners and a NaN."""
    rng = np.random.default_rng(0)
    height, width = shape
    row = rng.uniform(-1.5, height + 0.5, 60)
    col = rng.uniform(-1.5, width + 0.5, 60)
    row[:3] = [-0.5, height - 0.5, np.nan]
    col[:3] = [-0.5, width - 0.5, 0.0]
    return row, col


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", [(7, 6), (1, 5), (2, 3)])
def test_the_adjoint_is_the_transpose(method: str, shape: tuple[int, int]) -> None:
    """⟨H y, z⟩ = ⟨y, Hᵀ z⟩, a position off the raster adding nothing."""
    rng = np.random.default_rng(1)
    h = read_out(shape, *_positions(shape), method)
    y, z = rng.normal(size=shape), rng.normal(size=60)
    forward = np.sum(h(y)[h.valid] * z[h.valid])
    np.testing.assert_allclose(np.sum(y * h.adjoint(z)), forward, rtol=1e-10)
    assert np.isnan(h(y)[~h.valid]).all()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", [(7, 6), (1, 5), (2, 3)])
def test_the_matrix_is_the_functax_plan(method: str, shape: tuple[int, int]) -> None:
    """The same values both ways as `coordinate_plan`, which JAX callers use."""
    pytest.importorskip("functax.interp")
    from geoops._src.scattered import x64
    from geoops.geom import coordinate_plan

    rng = np.random.default_rng(2)
    row, col = _positions(shape)
    h = read_out(shape, row, col, method)
    y, z = rng.normal(size=shape), rng.normal(size=60)
    with x64("test"):
        plan = coordinate_plan(shape, row, col, scheme=method)
        forward = np.asarray(plan(y.ravel()))
        backward = np.asarray(plan.adjoint(z)).reshape(shape)
    np.testing.assert_allclose(h(y), forward, rtol=0, atol=1e-12)
    np.testing.assert_allclose(h.adjoint(z), backward, rtol=0, atol=1e-12)
