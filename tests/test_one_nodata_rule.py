"""geoarray, geoops and geopatcher agree on which pixels are nodata (#634).

`GeoArray.valid_mask` defines the rule; the other two call it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from geoarray import GeoArray
from geoops.carrier import valid_pixels
from geopatcher._src.matched.patcher import _compute_valid_mask


def _stack(values: np.ndarray, fill: Any) -> GeoArray:
    dims = ("time", "band", "y", "x")[-values.ndim :]
    return GeoArray(values, (10, 0, 0, 0, -10, 0), "EPSG:32613", fill, dims=dims)


def _floats(shape: tuple[int, ...], bad: float) -> np.ndarray:
    values = np.ones(shape, dtype=np.float32)
    values[..., 0, 1, 2] = bad
    values[..., 1, 3, 0] = np.inf
    return values


def _integers(shape: tuple[int, ...]) -> np.ndarray:
    values = np.ones(shape, dtype=np.int16)
    values[..., 0, 1, 2] = -9999
    return values


CASES = {
    "nan_fill": _stack(_floats((2, 4, 5), np.nan), np.nan),
    "nan_beside_a_number_fill": _stack(_floats((2, 4, 5), np.nan), -9999.0),
    "number_fill": _stack(_floats((2, 4, 5), -9999.0), -9999.0),
    "no_fill": _stack(_floats((2, 4, 5), np.nan), None),
    "integer_fill": _stack(_integers((2, 4, 5)), -9999),
    "one_frame_bad": _stack(
        np.stack([np.ones((2, 4, 5)), _floats((2, 4, 5), np.nan)]), np.nan
    ),
    "integer_stack": _stack(_integers((3, 2, 4, 5)), -9999),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_three_packages_mark_the_same_pixels(name: str) -> None:
    g = CASES[name]
    want = np.asarray(g.valid_mask(keep_time=True))

    np.testing.assert_array_equal(valid_pixels(g, keep_time=True), want)
    np.testing.assert_array_equal(_compute_valid_mask(g), want)


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_plain_array_with_the_same_fill_gives_the_same_mask(name: str) -> None:
    g = CASES[name]

    got = valid_pixels(np.asarray(g.data), fill_value=g.fill_value)

    np.testing.assert_array_equal(got, g.valid_mask())
