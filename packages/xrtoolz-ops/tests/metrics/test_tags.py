"""Every metric operator says what it scores and what failure it can see.

The ``unit`` and ``lens`` of an operator are plain strings in the vocabulary
of pipekit-evaluate's ``Unit x Lens`` tags, read by ``pipekit_evaluate.tags_of``.
xrops does not import pipekit-evaluate, so the vocabulary is written out here,
as of pipekit-evaluate 0.3.1 (``scoring/_taxonomy.py``).
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import xarray as xr

from xrops.metrics import MaskedMetric, operators
from xrops.metrics._src import object as object_stubs
from xrops.metrics._src.multiscale import EvaluateByRegion
from xrops.metrics._src.pixel import RMSE
from xrops.metrics._src.residuals import RegionScores


UNITS = {"field", "statistic", "trajectory", "event", "budget"}
LENSES = {
    "pointwise",
    "probabilistic",
    "spectral",
    "structural",
    "detection",
    "physical",
}

#: Not one score: a test of two forecasts, and tables per lead time or region.
UNTAGGED = {
    "DieboldMariano",
    "SkillByLeadTime",
    "BinnedResiduals2D",
    "RegionScores",
    "EndpointErrorMap",
}
#: Tagged as the metric they wrap.
WRAPPERS = {"MaskedMetric", "EvaluateByRegion"}


def _classes() -> list[type]:
    exported = [getattr(operators, name) for name in operators.__all__]
    stubs = [
        getattr(object_stubs, name)
        for name in object_stubs.__all__
        if inspect.isclass(getattr(object_stubs, name))
    ]
    return [c for c in exported + stubs if inspect.isclass(c)]


@pytest.mark.parametrize("cls", _classes(), ids=lambda c: c.__name__)
def test_every_operator_is_tagged_or_chooses_not_to_be(cls: type) -> None:
    if cls.__name__ in WRAPPERS:
        return
    if cls.__name__ in UNTAGGED:
        assert not hasattr(cls, "unit")
        assert not hasattr(cls, "lens")
        return
    assert cls.unit in UNITS, cls.__name__
    assert cls.lens in LENSES, cls.__name__


def test_the_families() -> None:
    assert (operators.RMSE.unit, operators.RMSE.lens) == ("field", "pointwise")
    assert operators.CRPS.lens == "probabilistic"
    assert (
        operators.ThresholdWeightedCRPS.unit,
        operators.ThresholdWeightedCRPS.lens,
    ) == (
        "field",
        "probabilistic",
    )
    assert operators.EnergyDistance.unit == "statistic"
    assert operators.BandLimitedRMSE.lens == "spectral"
    assert operators.SSIM.lens == "structural"
    assert operators.GeostrophicImbalance.lens == "physical"
    assert (operators.EndpointError.unit, operators.EndpointError.lens) == (
        "trajectory",
        "pointwise",
    )
    assert operators.DispersionError.lens == "physical"
    assert (operators.MaskIoU.unit, operators.MaskIoU.lens) == ("event", "detection")


def test_a_wrapper_is_tagged_as_what_it_wraps() -> None:
    mask = xr.DataArray(np.ones(3, dtype=bool), dims="x")
    masked = MaskedMetric(RMSE("t", "x"), mask=mask)
    assert (masked.unit, masked.lens) == ("field", "pointwise")
    by_region = EvaluateByRegion(operators.CRPS("t"), regions={"all": mask})
    assert by_region.lens == "probabilistic"


def test_a_wrapper_of_an_untagged_metric_has_no_tag() -> None:
    # so that getattr(wrapper, "lens", default) falls back, as tags_of does
    inner = RegionScores.__new__(RegionScores)
    masked = MaskedMetric(inner)
    assert getattr(masked, "lens", "default") == "default"
    assert not hasattr(masked, "unit")
