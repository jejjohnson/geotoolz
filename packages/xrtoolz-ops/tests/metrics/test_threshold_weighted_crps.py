"""The threshold-weighted CRPS over diagnostix's ``threshold_weighted_crps``."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from diagnostix import skill

from xrops.metrics import (
    CRPS,
    ThresholdWeightedCRPS,
    crps_ensemble,
    threshold_weighted_crps_ensemble,
)


@pytest.fixture
def fields() -> tuple[xr.DataArray, xr.DataArray]:
    rng = np.random.default_rng(0)
    ens = xr.DataArray(rng.gamma(2.0, 2.0, (6, 4, 5)), dims=("member", "y", "x"))
    ref = xr.DataArray(rng.gamma(2.0, 2.0, (4, 5)), dims=("y", "x"))
    return ens, ref


def test_equals_diagnostix_on_the_raw_arrays(fields) -> None:
    ens, ref = fields
    out = threshold_weighted_crps_ensemble(ens, ref, 3.0)
    expected = skill.threshold_weighted_crps(ens.values, ref.values, 3.0, member_axis=0)
    np.testing.assert_allclose(out.values, expected, rtol=0, atol=1e-12)


def test_the_member_dim_may_sit_anywhere(fields) -> None:
    ens, ref = fields
    out = threshold_weighted_crps_ensemble(ens.transpose("y", "member", "x"), ref, 3.0)
    expected = threshold_weighted_crps_ensemble(ens, ref, 3.0)
    np.testing.assert_allclose(out.transpose("y", "x").values, expected.values)


def test_a_threshold_below_every_value_is_the_crps(fields) -> None:
    ens, ref = fields
    out = threshold_weighted_crps_ensemble(ens, ref, -1e9, fair=False)
    np.testing.assert_array_equal(out.values, crps_ensemble(ens, ref).values)
    fair = threshold_weighted_crps_ensemble(ens, ref, -1e9)
    np.testing.assert_array_equal(
        fair.values, crps_ensemble(ens, ref, fair=True).values
    )


def test_a_threshold_field_broadcasts(fields) -> None:
    ens, ref = fields
    rng = np.random.default_rng(1)
    t = xr.DataArray(rng.uniform(1.0, 5.0, (4, 5)), dims=("y", "x"))
    out = threshold_weighted_crps_ensemble(ens, ref, t)
    expected = skill.threshold_weighted_crps(ens.values, ref.values, t.values)
    np.testing.assert_allclose(out.values, expected, rtol=0, atol=1e-12)
    # a threshold that varies along one dim only broadcasts along the other
    ty = t.isel(x=0, drop=True)
    out_y = threshold_weighted_crps_ensemble(ens, ref, ty)
    assert out_y.dims == ("y", "x")


def test_dims_average(fields) -> None:
    ens, ref = fields
    full = threshold_weighted_crps_ensemble(ens, ref, 3.0)
    out = threshold_weighted_crps_ensemble(ens, ref, 3.0, dims=("y", "x"))
    assert out.dims == ()
    np.testing.assert_allclose(float(out), float(full.mean()))


def test_the_operator_matches_the_function(fields) -> None:
    ens, ref = fields
    ds_e, ds_r = ens.to_dataset(name="p"), ref.to_dataset(name="p")
    op = ThresholdWeightedCRPS("p", 3.0, dims=("y", "x"))
    np.testing.assert_array_equal(
        op(ds_e, ds_r).values,
        threshold_weighted_crps_ensemble(ens, ref, 3.0, dims=("y", "x")).values,
    )
    assert op.get_config() == {
        "variable": "p",
        "ensemble_dim": "member",
        "dims": ["y", "x"],
        "threshold": 3.0,
        "fair": True,
    }
    assert CRPS.lens == ThresholdWeightedCRPS.lens


def test_a_single_member_needs_fair_off(fields) -> None:
    ens, ref = fields
    one = ens.isel(member=[0])
    with pytest.raises(ValueError):
        threshold_weighted_crps_ensemble(one, ref, 3.0)
    out = threshold_weighted_crps_ensemble(one, ref, 3.0, fair=False)
    assert out.shape == ref.shape
