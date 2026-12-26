"""``gaussian_map_scores``: are the error bars of a map honest?"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from xrops.metrics import gaussian_map_scores


N = 40_000
NOISE = 0.03


@pytest.fixture(scope="module")
def honest() -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """A map, its error map, and a track drawn from both plus noise."""
    rng = np.random.default_rng(7)
    mean = xr.DataArray(rng.normal(0.0, 0.2, N), dims="points", attrs={"units": "m"})
    std = xr.DataArray(rng.uniform(0.02, 0.08, N), dims="points", attrs={"units": "m"})
    truth = mean + std * rng.normal(size=N)
    return mean, std, truth + NOISE * rng.normal(size=N)


def test_honest_error_bars(honest) -> None:
    mean, std, ref = honest
    out = gaussian_map_scores(mean, std, ref, noise_std=NOISE)
    # 4 standard errors of a share of 40 000 independent points: 0.01
    np.testing.assert_allclose(out["coverage"], [0.5, 0.9], atol=0.01)
    np.testing.assert_allclose(out["coverage"]["level"], [0.5, 0.9])
    assert float(out["spread_ratio"]) == pytest.approx(1.0, abs=0.02)
    np.testing.assert_allclose(out["pit_histogram"], 0.1, atol=0.006)
    np.testing.assert_allclose(out["pit_bin"], np.arange(0.05, 1.0, 0.1))
    # the CRPS of an honest Gaussian forecast is σ/√π on average
    sigma = np.sqrt(std**2 + NOISE**2)
    expected = float(sigma.mean()) / np.sqrt(np.pi)
    assert float(out["crps"]) == pytest.approx(expected, rel=0.02)
    assert out["crps"].attrs["units"] == "m"
    assert int(out["count"]) == N


def test_leaving_the_noise_out_makes_an_honest_map_look_overconfident(honest) -> None:
    out = gaussian_map_scores(*honest, noise_std=0.0)
    assert float(out["coverage"].sel(level=0.9)) < 0.87
    assert float(out["spread_ratio"]) < 0.9
    ends = out["pit_histogram"].isel(pit_bin=[0, -1])
    assert (ends > 0.11).all()


def test_known_scores_of_a_biased_map() -> None:
    ref = xr.DataArray([1.0, 1.0, 50.0], dims="points")
    mean, std = xr.zeros_like(ref), xr.DataArray([1.0, 3.0, 1.0], dims="points")
    out = gaussian_map_scores(mean, std, ref, noise_std=0.0, pit_bins=2)
    # RMS(1, 3, 1) / RMS(1, 1, 50), which is not the ratio of the means
    expected = np.sqrt(11.0 / 2502.0)
    assert float(out["spread_ratio"]) == pytest.approx(expected)
    # y is above the map: p is in the upper half, and 1 for the last point
    np.testing.assert_allclose(out["pit_histogram"], [0.0, 1.0])


def test_integers_give_the_scores_of_floats() -> None:
    # in cm: 20² and 10 - 30 do not fit in uint8
    columns = ([30, 10, 50], [20, 20, 40], [10, 30, 45])
    whole = [xr.DataArray(np.array(c, "uint8"), dims="points") for c in columns]
    xr.testing.assert_allclose(
        gaussian_map_scores(*whole, noise_std=np.uint8(20)),
        gaussian_map_scores(*(x.astype(float) for x in whole), noise_std=20.0),
        rtol=1e-6,
    )


def test_noise_can_differ_from_point_to_point(honest) -> None:
    mean, std, ref = honest
    each = xr.full_like(std, NOISE)
    xr.testing.assert_allclose(
        gaussian_map_scores(mean, std, ref, noise_std=each),
        gaussian_map_scores(mean, std, ref, noise_std=NOISE),
    )


def test_dim_gives_one_row_per_method(honest) -> None:
    mean, std, ref = honest
    method = xr.DataArray(["honest", "overconfident"], dims="method", name="method")
    stds = xr.concat([std, 0.1 * std], dim=method)
    out = gaussian_map_scores(mean, stds, ref, noise_std=NOISE, dim="points")
    assert out["crps"].dims == ("method",)
    assert out["coverage"].dims == ("method", "level")
    assert out["pit_histogram"].dims == ("method", "pit_bin")
    for name, one in (("honest", std), ("overconfident", 0.1 * std)):
        xr.testing.assert_allclose(
            out.sel({"method": name}, drop=True),
            gaussian_map_scores(mean, one, ref, noise_std=NOISE),
        )


def test_a_pooled_dim_can_have_the_name_of_a_score_dim(honest) -> None:
    one = gaussian_map_scores(*honest, noise_std=NOISE)
    for name in ("level", "pit_bin"):
        three = [x.expand_dims({name: [850.0, 500.0, 250.0]}) for x in honest]
        out = gaussian_map_scores(*three, noise_std=NOISE)
        assert int(out["count"]) == 3 * N
        xr.testing.assert_allclose(out.drop_vars("count"), one.drop_vars("count"))
        chosen = [x.isel({name: 0}) for x in three]  # keeps a scalar coordinate
        xr.testing.assert_allclose(gaussian_map_scores(*chosen, noise_std=NOISE), one)


def test_a_nan_in_any_input_drops_that_point_from_every_score(honest) -> None:
    mean, std, ref = (x.isel(points=slice(0, 100)).copy() for x in honest)
    noise = xr.full_like(std, NOISE)
    kept = [x.isel(points=slice(4, None)) for x in (mean, std, ref, noise)]
    for i, x in enumerate((mean, std, ref, noise)):
        x[i] = np.nan
    out = gaussian_map_scores(mean, std, ref, noise_std=noise)
    assert int(out["count"]) == 96
    xr.testing.assert_allclose(out, gaussian_map_scores(*kept[:3], noise_std=kept[3]))


def test_chunked_maps_give_the_same_scores(honest) -> None:
    pytest.importorskip("dask")
    chunked = [x.chunk(points=10_000) for x in honest]
    xr.testing.assert_allclose(
        gaussian_map_scores(*chunked, noise_std=NOISE),
        gaussian_map_scores(*honest, noise_std=NOISE),
    )


def test_no_points_to_score_is_nan(honest) -> None:
    mean, std, ref = (x.isel(points=slice(0, 10)) for x in honest)
    out = gaussian_map_scores(mean, std, ref * np.nan, noise_std=NOISE)
    assert int(out["count"]) == 0
    assert all(out[name].isnull().all() for name in out if name != "count")


@pytest.mark.parametrize("units", ["m2", "m^2", "cm**2", "m²", "(m)^2", "metre2"])
def test_a_variance_raises(honest, units: str) -> None:
    mean, std, ref = honest
    with pytest.raises(ValueError, match="a variance"):
        gaussian_map_scores(mean, std.assign_attrs(units=units), ref, noise_std=NOISE)


def test_bad_arguments_raise(honest) -> None:
    mean, std, ref = honest
    with pytest.raises(ValueError, match="negative"):
        gaussian_map_scores(mean, -std, ref, noise_std=NOISE)
    with pytest.raises(ValueError, match="negative"):
        gaussian_map_scores(mean, std, ref, noise_std=-NOISE)
    with pytest.raises(ValueError, match="without those of 'ref'"):
        gaussian_map_scores(mean, std, ref.rename(points="time"), noise_std=NOISE)
    with pytest.raises(ValueError, match="that no map has"):
        noise = xr.DataArray([NOISE], dims="time")
        gaussian_map_scores(mean, std, ref, noise_std=noise)
    pressures = [x.expand_dims(level=[850.0, 500.0, 250.0]) for x in (mean, std, ref)]
    with pytest.raises(ValueError, match="rename it"):
        gaussian_map_scores(*pressures, noise_std=NOISE, dim="points")
    here = mean.assign_coords(points=np.arange(N))
    with pytest.raises(ValueError):
        shifted = ref.assign_coords(points=np.arange(N) + 1)
        gaussian_map_scores(here, std, shifted, noise_std=NOISE)
    with pytest.raises(ValueError, match="not in the inputs"):
        gaussian_map_scores(mean, std, ref, noise_std=NOISE, dim="time")
    with pytest.raises(ValueError, match="level"):
        gaussian_map_scores(mean, std, ref, noise_std=NOISE, levels=[90])
    with pytest.raises(ValueError, match="pit_bins"):
        gaussian_map_scores(mean, std, ref, noise_std=NOISE, pit_bins=0)
