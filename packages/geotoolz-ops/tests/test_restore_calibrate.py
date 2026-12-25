"""Total-variation denoising, and picking a denoiser's strength from the image."""

from __future__ import annotations

import functools

import numpy as np
import pytest
from _helpers import toy_geoarray
from scipy import ndimage

import geoops as gz
from geoops.restore import (
    calibrate_denoiser,
    gaussian_denoise,
    median_denoise,
    tv_denoise,
)


def _clean(n: int = 64) -> np.ndarray:
    """A sharp-edged block and a smooth plume on a flat background."""
    y, x = np.mgrid[:n, :n]
    image = 2.0 * np.exp(-((y - 46) ** 2 + (x - 14) ** 2) / 50)
    image[18:40, 28:50] = 3.0
    return image


def _noisy(sigma: float = 1.0, seed: int = 0) -> np.ndarray:
    clean = _clean()
    return clean + np.random.default_rng(seed).normal(0, sigma, clean.shape)


def _total_variation(u: np.ndarray) -> float:
    dy = np.diff(u, axis=0, append=u[-1:])
    dx = np.diff(u, axis=1, append=u[:, -1:])
    return float(np.hypot(dy, dx).sum())


def test_tv_falls_as_the_weight_grows_and_zero_is_the_input() -> None:
    x = _noisy()
    np.testing.assert_array_equal(tv_denoise(x, weight=0.0), x)
    variation = [
        _total_variation(tv_denoise(x, weight=w)) for w in (0.0, 0.25, 0.5, 1, 2, 4)
    ]
    assert np.all(np.diff(variation) < 0)


def test_tv_of_a_step_is_the_closed_form() -> None:
    """A two-level strip: each side moves by weight / width towards the other."""
    step = np.zeros((3, 20))
    step[:, 10:] = 5.0
    out = tv_denoise(step, weight=2.0, n_iter=4000)
    np.testing.assert_allclose(out[:, :10], 0.2, atol=1e-3)
    np.testing.assert_allclose(out[:, 10:], 4.8, atol=1e-3)


def test_tv_keeps_the_mean_and_the_edge() -> None:
    x = _noisy()
    out = tv_denoise(x, weight=1.0)
    assert out.mean() == pytest.approx(x.mean())
    smooth = gaussian_denoise(x, sigma=2.0)
    clean = _clean()
    assert np.mean((out - clean) ** 2) < np.mean((smooth - clean) ** 2)


def test_tv_leaves_gaps_out() -> None:
    """The two sides of a gap that spans the image are separate problems."""
    x = _noisy()
    x[:, 30:33] = np.nan
    out = tv_denoise(x, weight=1.0)
    np.testing.assert_array_equal(np.isnan(out), np.isnan(x))
    np.testing.assert_allclose(out[:, :30], tv_denoise(x[:, :30], weight=1.0))
    np.testing.assert_allclose(out[:, 33:], tv_denoise(x[:, 33:], weight=1.0))


def test_tv_operator_holds_nodata_and_works_per_band() -> None:
    values = np.stack([_noisy(seed=0), _noisy(seed=1)]).astype(np.float32)
    values[:, 5, 5] = -9999.0
    scene = toy_geoarray(values)
    out = gz.TVDenoise(weight=1.0)(scene)
    assert (out.crs, out.fill_value) == (scene.crs, scene.fill_value)
    np.testing.assert_array_equal(np.asarray(out)[:, 5, 5], -9999.0)
    assert np.abs(np.delete(np.asarray(out), 5, axis=1)).max() < 20
    one = gz.TVDenoise(weight=1.0)(scene[1:2])
    np.testing.assert_allclose(np.asarray(out)[1], np.asarray(one)[0])
    for bad in ({"weight": -1.0}, {"weight": 1.0, "n_iter": 0}):
        with pytest.raises(ValueError, match="TVDenoise"):
            gz.TVDenoise(**bad)


TV = functools.partial(tv_denoise, n_iter=50)
CASES = {
    "tv": (lambda a, s: TV(a, weight=s), [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]),
    "gaussian": (lambda a, s: gaussian_denoise(a, sigma=s), [0.5, 1, 2, 4, 8]),
    "median": (lambda a, s: median_denoise(a, window=int(s)), [1, 3, 5, 9, 15]),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("sigma", [0.3, 1.0])
def test_the_strength_is_within_one_step_of_the_oracle(name: str, sigma: float) -> None:
    denoise, grid = CASES[name]
    x, clean = _noisy(sigma), _clean()
    best, loss = calibrate_denoiser(x, denoise, grid=grid)
    error = [np.mean((denoise(x, s) - clean) ** 2) for s in grid]
    assert abs(grid.index(best) - int(np.argmin(error))) <= 1
    assert loss.shape == (len(grid),)
    assert best == grid[int(np.argmin(loss))]


def test_the_loss_is_the_true_error_plus_the_noise_variance() -> None:
    """The identity behind the method, for a blur of the held-out image."""
    clean, x = _clean(), _noisy()

    def blur(a: np.ndarray, s: float) -> np.ndarray:
        return gaussian_denoise(a, sigma=s)

    _, (loss,) = calibrate_denoiser(x, blur, grid=[2.0])
    # the same J-invariant function, scored against the clean image
    clean_error = 0.0
    cross = np.array([[0.0, 1, 0], [1, 0, 1], [0, 1, 0]])
    neighbours = ndimage.convolve(x, cross, mode="constant") / ndimage.convolve(
        np.ones_like(x), cross, mode="constant"
    )
    for r, c in np.ndindex(4, 4):
        masked = x.copy()
        masked[r::4, c::4] = neighbours[r::4, c::4]
        out = blur(masked, 2.0)
        clean_error += np.sum((out - clean)[r::4, c::4] ** 2) / x.size
    assert loss == pytest.approx(clean_error + 1.0, abs=0.05)


def test_calibrate_operator_reports_its_choice() -> None:
    values = _noisy()[None].astype(np.float32)
    values[:, :4, :4] = -9999.0
    scene = toy_geoarray(values)
    grid = [0.25, 1.0, 4.0]
    out = gz.CalibrateDenoiser(
        denoiser=lambda s: gz.TVDenoise(weight=s, n_iter=50), grid=grid
    )(scene)
    assert out.attrs["weight"] == 1.0
    assert len(out.attrs["loss"]) == 3
    # nodata stays out of the loss: a fill of -9999 would dwarf the noise
    assert max(out.attrs["loss"]) < 3
    once = gz.TVDenoise(weight=1.0, n_iter=50)(scene)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(once))
    plain = gz.CalibrateDenoiser(
        denoiser=lambda s: gz.GaussianDenoise(sigma=s), grid=[1.0]
    )(_noisy())
    assert isinstance(plain, np.ndarray)


def test_calibrate_refuses_what_it_cannot_score() -> None:
    def gaussian(s: float) -> gz.Operator:
        return gz.GaussianDenoise(sigma=s)

    with pytest.raises(ValueError, match="grid"):
        gz.CalibrateDenoiser(denoiser=gaussian, grid=[])
    with pytest.raises(ValueError, match="stride"):
        gz.CalibrateDenoiser(denoiser=gaussian, grid=[1.0], stride=1)
    with pytest.raises(ValueError, match="CalibrateDenoiser"):
        gz.CalibrateDenoiser(denoiser=gaussian, grid=[1.0])(np.zeros((2, 1, 8, 8)))
    with pytest.raises(ValueError, match="finite loss"):
        calibrate_denoiser(np.full((8, 8), np.nan), lambda a, s: a, grid=[1.0])
