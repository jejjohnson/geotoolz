"""`compositing.SelectReferenceScene` on scenes with a known surface change."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from geoarray import GeoArray
from geoarray.coords import SpectralAxis, TimeAxis

from geoops import Sequential
from geoops.compositing import SelectReferenceScene, scene_distance


NAMES = ("B02", "B04", "B11", "B12")
GRID = (20.0, 0.0, 600_000.0, 0.0, -20.0, 3_550_000.0)
N = 32


def _surface(seed: int = 0) -> np.ndarray:
    """``(4, N, N)`` reflectance: each band its own level and texture."""
    texture = np.random.default_rng(seed).uniform(-0.05, 0.05, (4, N, N))
    return np.array([0.1, 0.2, 0.4, 0.3])[:, None, None] + texture


def _stack(scenes: list[np.ndarray], times: list[str]) -> GeoArray:
    return GeoArray(
        np.stack(scenes),
        GRID,
        32613,
        fill_value=np.nan,
        dims=("time", "band", "y", "x"),
        coords=(TimeAxis(times), SpectralAxis(names=NAMES)),
        attrs={"band_names": NAMES},
    )


TARGET = _stack([_surface()], ["2026-06-30"])
TIMES = ["2026-06-10", "2026-06-15", "2026-06-20", "2026-06-25"]


def _changed(amounts: list[float]) -> list[np.ndarray]:
    """The target's surface with ``amount`` of another one mixed in."""
    return [(1 - a) * _surface() + a * _surface(seed=9) for a in amounts]


def _clear(n: int = 4) -> np.ndarray:
    return np.zeros((n, N, N), dtype=bool)


def _select(**kwargs: Any) -> SelectReferenceScene:
    defaults = {
        "window_days": 30,
        "min_clear_fraction": 0.6,
        "bands": ["B02", "B04", "B11"],
    }
    return SelectReferenceScene(**{**defaults, **kwargs})


@pytest.mark.parametrize("metric", ["correlation", "nrmse"])
def test_the_least_changed_scene_is_chosen(metric: str) -> None:
    candidates = _stack(_changed([0.6, 0.1, 0.4, 0.2]), TIMES)
    reference, ranking = _select(metric=metric)(TARGET, candidates, _clear())
    assert ranking["candidate"].tolist() == [1, 3, 2, 0]
    assert ranking["distance"].is_monotonic_increasing
    np.testing.assert_array_equal(np.asarray(reference)[0], np.asarray(candidates)[1])
    assert reference.dims == ("time", "band", "y", "x")
    assert reference.coords[0].labels == (np.datetime64("2026-06-15", "ns"),)
    assert ranking["days_before"].tolist() == [15, 5, 10, 20]
    assert ranking.attrs["metric"] == metric


@pytest.mark.parametrize("metric", ["correlation", "nrmse"])
def test_a_plume_in_swir2_is_not_penalised(metric: str) -> None:
    scenes = _changed([0.1, 0.1, 0.3, 0.3])
    scenes[0][3, 10:20, 10:20] *= 0.5  # methane absorbs in B12 only
    candidates = _stack(scenes, TIMES)
    _, ranking = _select(metric=metric)(TARGET, candidates, _clear())
    distance = ranking.set_index("candidate")["distance"]
    assert distance[0] == distance[1]
    # with SWIR2 in the comparison the plume does count
    bands = [*_select().bands, "B12"]
    _, ranking = _select(metric=metric, bands=bands)(TARGET, candidates, _clear())
    distance = ranking.set_index("candidate")["distance"]
    assert distance[0] > distance[1]


def test_window_clouds_and_later_passes_rule_candidates_out() -> None:
    # the most similar are too old, too cloudy, and after the target
    candidates = _stack(
        _changed([0.0, 0.05, 0.0, 0.5]),
        ["2026-05-01", "2026-06-20", "2026-07-05", "2026-06-25"],
    )
    clouds = _clear()
    clouds[1, : N // 2] = True
    reference, ranking = _select()(TARGET, candidates, clouds)
    assert ranking["candidate"][0] == 3
    assert ranking["eligible"].tolist() == [True, False, False, False]
    assert ranking.set_index("candidate")["clear_fraction"][1] == 0.5
    assert reference.coords[0].labels == (np.datetime64("2026-06-25", "ns"),)


def test_clouds_and_nodata_stay_out_of_the_distance() -> None:
    scenes = _changed([0.0, 0.2, 0.2, 0.2])
    scenes[0][:, :4] = 5.0  # a bright cloud, flagged
    scenes[0][:, 4:6] = np.nan
    clouds = _clear()
    clouds[0, :4] = True
    _, ranking = _select()(TARGET, _stack(scenes, TIMES), clouds[:, None])
    assert ranking["candidate"][0] == 0
    assert ranking["distance"][0] == pytest.approx(0.0, abs=1e-12)
    assert ranking["clear_fraction"][0] == pytest.approx((N - 6) / N)


def test_the_targets_own_clouds_count() -> None:
    target_clouds = np.zeros((N, N), dtype=bool)
    target_clouds[: N // 4] = True
    candidates = _stack(_changed([0.1] * 4), TIMES)
    _, ranking = _select()(TARGET, candidates, _clear(), target_clouds)
    assert set(ranking["clear_fraction"]) == {0.75}


def test_distances_ignore_what_the_retrieval_removes() -> None:
    scene, clear = _surface()[:3], np.ones((N, N), dtype=bool)
    brighter, offset = 1.3 * scene, scene + 0.02
    for changed in (brighter, offset):
        assert scene_distance(changed, scene, clear) == pytest.approx(0, abs=1e-12)
    misfit = scene_distance(brighter, scene, clear, metric="nrmse")
    assert misfit == pytest.approx(0, abs=1e-12)
    assert scene_distance(offset, scene, clear, metric="nrmse") > 1e-3
    assert np.isnan(scene_distance(scene, scene, ~clear))
    assert np.isnan(scene_distance(np.ones_like(scene), scene, clear))


def test_no_eligible_candidate_raises_with_the_ranking() -> None:
    candidates = _stack(_changed([0.1] * 4), TIMES)
    with pytest.raises(ValueError, match=r"none of the 4 candidates.*(?s:.*)distance"):
        _select(window_days=2)(TARGET, candidates, _clear())


def test_bad_settings_and_inputs_are_refused() -> None:
    for bad in (
        {"window_days": 0},
        {"min_clear_fraction": 1.5},
        {"bands": []},
        {"metric": "ssim"},
    ):
        with pytest.raises(ValueError, match=next(iter(bad))):
            _select(**bad)
    candidates = _stack(_changed([0.1] * 4), TIMES)
    with pytest.raises(ValueError, match="time coordinate"):
        _select()(TARGET.isel(time=0), candidates, _clear())
    with pytest.raises(ValueError, match="one scene"):
        _select()(candidates, candidates, _clear())
    with pytest.raises(ValueError, match="each of the 4 scenes"):
        _select()(TARGET, candidates, _clear(3))
    moved = candidates.replace(transform=(20.0, 0, 600_020.0, 0, -20.0, 3_550_000.0))
    with pytest.raises(ValueError, match="candidates pixel grid"):
        _select()(TARGET, moved, _clear())
    with pytest.raises(TypeError, match="georeferenced GeoArray target"):
        _select()(np.asarray(TARGET), candidates, _clear())


def test_it_only_ends_a_sequential() -> None:
    with pytest.raises(TypeError):
        Sequential([_select(), _select()])
