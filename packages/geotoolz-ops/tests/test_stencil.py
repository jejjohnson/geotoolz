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


def test_a_missing_pixel_leaves_the_rest_of_a_spline_read() -> None:
    """The prefilter reads whole lines, but only the taps on a NaN are lost (#1015)."""
    i, j = np.indices((24, 24), dtype=np.float64)
    image = 5.0 + 0.2 * i - 0.1 * j
    gappy = image.copy()
    gappy[12, 12] = np.nan
    rng = np.random.default_rng(3)
    row, col = rng.uniform(4, 19, (2, 400))
    h = read_out(image.shape, row, col, "cubic_spline")
    got = h(gappy)
    # the taps of u run from floor(u) - 1 to floor(u) + 2
    reads_it = (np.abs(np.floor(row) - 11.5) < 2) & (np.abs(np.floor(col) - 11.5) < 2)
    assert 0 < reads_it.sum() < 400
    np.testing.assert_array_equal(np.isnan(got), reads_it)
    np.testing.assert_allclose(got[~reads_it], h(image)[~reads_it], atol=1e-3)
