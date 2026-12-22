"""The request payload the archive readers take."""

from __future__ import annotations

import pytest
from geocontracts import BBox, DepthRange, PressureLevels, TimeRange

from geoproducts import Request


def test_request_stores_all_fields_and_is_frozen():
    r = Request(
        variables=("sst", "ssh"),
        bbox=BBox(-10.0, 40.0, 30.0, 60.0),
        time=TimeRange.parse("2020-01-01", "2020-01-31"),
        depth=DepthRange(0.0, 100.0),
        levels=PressureLevels((500, 1000)),
        extras={"grid": "0.25"},
    )
    assert r.variables == ("sst", "ssh")
    assert r.depth is not None
    assert r.depth.max == 100.0
    assert r.extras == {"grid": "0.25"}
    # Frozen (immutable).
    with pytest.raises(Exception):  # noqa: B017
        r.variables = ("foo",)  # type: ignore[misc]


def test_request_defaults_are_none():
    r = Request(variables=("sst",))
    assert r.bbox is None
    assert r.time is None
    assert r.depth is None
    assert r.levels is None
    assert r.extras is None
