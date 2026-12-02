"""The object scores on diagnostix's contingency table (#832).

The events are built by hand, so each score is known: diagnostix's own tests
cover the formulas, and these check that xrops builds the events, pools the
right dims and reads a matcher's result.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from xrops.metrics import InstanceMatcher
from xrops.metrics.object import (
    CriticalSuccessIndex,
    FalseAlarmRatio,
    IntersectionOverUnion,
    ProbabilityOfDetection,
)


# forecast and observed events: a = 2 hits, b = 1 false alarm, c = 1 miss,
# d = 2 correct negatives
FORECAST = [True, True, True, False, False, False]
OBSERVED = [True, True, False, True, False, False]


def _pair() -> tuple[xr.DataArray, xr.DataArray]:
    pred = xr.DataArray(np.array(FORECAST), dims="x")
    ref = xr.DataArray(np.array(OBSERVED), dims="x")
    return pred, ref


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        (ProbabilityOfDetection(), 2 / 3),  # a / (a + c)
        (FalseAlarmRatio(), 1 / 3),  # b / (a + b)
        (CriticalSuccessIndex(), 2 / 4),  # a / (a + b + c)
        (IntersectionOverUnion(), 2 / 4),  # |F ∩ O| / |F ∪ O|
    ],
)
def test_masks_give_the_known_scores(op, expected) -> None:
    out = op(*_pair())
    assert isinstance(out, xr.DataArray) and out.dims == ()
    np.testing.assert_allclose(float(out), expected, rtol=1e-12)


def test_threshold_makes_the_events_and_nan_is_left_out() -> None:
    # ≥ 1 is the event; the NaN case would be a miss, and is dropped
    pred = xr.DataArray([2.0, 1.0, 1.5, 0.0, 0.2, 0.0, 0.0], dims="x")
    ref = xr.DataArray([3.0, 1.0, 0.0, 5.0, 0.0, 0.1, np.nan], dims="x")
    pod = ProbabilityOfDetection(threshold=1.0)(pred, ref)
    np.testing.assert_allclose(float(pod), 2 / 3, rtol=1e-12)


def test_dim_pools_only_the_named_dims() -> None:
    pred, ref = _pair()
    pred = xr.concat([pred, ~pred], dim="time")
    ref = xr.concat([ref, ref], dim="time")
    out = CriticalSuccessIndex(dim="x")(pred, ref)
    assert out.dims == ("time",)
    # the second forecast is the complement: a = 1, b = 2, c = 2
    np.testing.assert_allclose(out.values, [2 / 4, 1 / 5], rtol=1e-12)


def test_no_event_gives_nan() -> None:
    blank = xr.DataArray(np.zeros(4, dtype=bool), dims="x")
    assert np.isnan(float(ProbabilityOfDetection()(blank, blank)))


def test_values_that_are_not_events_need_a_threshold() -> None:
    field = xr.DataArray([0.0, 2.5], dims="x")
    with pytest.raises(ValueError, match="threshold"):
        ProbabilityOfDetection()(field, field)


def test_datasets_read_the_variable() -> None:
    pred, ref = _pair()
    ds_pred, ds_ref = pred.to_dataset(name="plume"), ref.to_dataset(name="plume")
    out = FalseAlarmRatio(variable="plume")(ds_pred, ds_ref)
    np.testing.assert_allclose(float(out), 1 / 3, rtol=1e-12)


def _masks() -> tuple[np.ndarray, np.ndarray]:
    """Two predicted objects and two reference ones; one pair overlaps."""
    pred = np.zeros((2, 8, 8), dtype=bool)
    ref = np.zeros((2, 8, 8), dtype=bool)
    pred[0, :4, :4] = True  # matches ref 0
    ref[0, :4, :4] = True
    pred[1, 6:, 6:] = True  # a false alarm
    ref[1, 4:6, 0:2] = True  # a miss
    return pred, ref


def test_matcher_result_scores_the_objects() -> None:
    match = InstanceMatcher(iou_threshold=0.5)(*_masks())
    assert (match["tp"], match["fp"], match["fn"]) == (1, 1, 1)
    np.testing.assert_allclose(ProbabilityOfDetection()(match), 1 / 2)
    np.testing.assert_allclose(FalseAlarmRatio()(match), 1 / 2)
    np.testing.assert_allclose(CriticalSuccessIndex()(match), 1 / 3)


def test_iou_refuses_a_matcher_result() -> None:
    match = InstanceMatcher()(*_masks())
    with pytest.raises(TypeError, match="masks"):
        IntersectionOverUnion()(match)


def test_config_round_trips() -> None:
    op = CriticalSuccessIndex(threshold=0.5, dim=["y", "x"], variable="v")
    assert op.get_config() == {"threshold": 0.5, "dim": ["y", "x"], "variable": "v"}
