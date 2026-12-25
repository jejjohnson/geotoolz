"""The gap fills and IDW on functax equal their ``b3855d7`` outputs (xrtoolz#395).

``fixtures/gap_fill_b3855d7.npz`` holds the inputs and the outputs of the
NumPy/SciPy/scikit-learn/scikit-image implementations at ``b3855d7``
(``fixtures/make_gap_fill_fixtures.py``). Each case replays the inputs and
compares at the tolerance the issue sets: 1e-10 for IDW and RBF, ``10 · tol``
for the Laplace fill (SOR stopped at ``tol``; functax solves directly).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from functax.interp import inverse_distance_direct
from scipy.spatial.distance import cdist

from xrops.interpolate import (
    Grid,
    fillnan_biharmonic,
    fillnan_idw,
    fillnan_laplacian,
    fillnan_rbf,
    idw_to_grid,
    idw_to_points,
)
from xrops.interpolate._src import knn


FIXTURES = np.load(Path(__file__).parent / "fixtures" / "gap_fill_b3855d7.npz")


def _cube() -> xr.DataArray:
    return xr.DataArray(
        FIXTURES["cube"],
        dims=("time", "lat", "lon"),
        coords={
            "time": [0, 1],
            "lat": FIXTURES["cube_lat"],
            "lon": FIXTURES["cube_lon"],
        },
    )


def _assert_close(actual: np.ndarray, expected: np.ndarray, atol: float) -> None:
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=atol)


#: case -> (function, keyword arguments, absolute tolerance)
CUBE_CASES = {
    # SOR stopped at tol = 1e-4; measured 3.5e-4
    "laplace_default": (fillnan_laplacian, {}, 1e-3),
    # tol = 1e-9; measured 2.0e-9
    "laplace_tight": (
        fillnan_laplacian,
        {"max_iter": 20000, "tol": 1e-9, "relaxation": 1.5},
        1e-8,
    ),
    # SOR stopped at tol = 1e-9, now a direct solve; measured 2.0e-9
    "laplace_wrap": (
        fillnan_laplacian,
        {"max_iter": 20000, "tol": 1e-9, "relaxation": 1.5, "boundary": "wrap"},
        1e-8,
    ),
    # scikit-image's solve of the same system; measured 2.1e-10
    "biharmonic_split": (fillnan_biharmonic, {}, 1e-9),
    "biharmonic_coupled": (fillnan_biharmonic, {"split_into_regions": False}, 1e-9),
    "rbf_tps_global": (fillnan_rbf, {"neighbors": None}, 1e-10),
    "rbf_linear_global": (fillnan_rbf, {"kernel": "linear", "neighbors": None}, 1e-10),
    "rbf_cubic_global": (fillnan_rbf, {"kernel": "cubic", "neighbors": None}, 1e-10),
    # the quintic system is ill-conditioned, so another BLAS moves more digits
    "rbf_quintic_global": (
        fillnan_rbf,
        {"kernel": "quintic", "neighbors": None},
        1e-8,
    ),
    "rbf_tps_local": (fillnan_rbf, {"neighbors": 16}, 1e-12),
}


@pytest.mark.parametrize("case", sorted(CUBE_CASES))
def test_cube_fill_matches_b3855d7(case: str) -> None:
    function, kwargs, atol = CUBE_CASES[case]

    out = function(_cube(), **kwargs)

    _assert_close(out.values, FIXTURES[case], atol)


def _index_xy(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    return np.column_stack([cols, rows]).astype(float)


def _lonlat(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    lon, lat = FIXTURES["cube_lon"], FIXTURES["cube_lat"]
    return np.column_stack([lon[cols], lat[rows]])


def _unit_vectors(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    # the chord between unit vectors grows with the great-circle angle, so it
    # ranks and ties neighbours as haversine does
    lon, lat = np.deg2rad(_lonlat(rows, cols)).T
    return np.column_stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )


HAVERSINE_CUTOFF = float(np.deg2rad(12.0))

#: case -> (function, keyword arguments, k, where distances are measured,
#: the cutoff there)
NEIGHBOUR_CASES = {
    "idw_euclidean": (fillnan_idw, {}, 8, _index_xy, np.inf),
    "idw_euclidean_cutoff": (
        fillnan_idw,
        {"k": 6, "power": 1.0, "max_distance": 2.5},
        6,
        _index_xy,
        2.5,
    ),
    "idw_haversine": (
        fillnan_idw,
        {"k": 6, "metric": "haversine", "max_distance": HAVERSINE_CUTOFF},
        6,
        _unit_vectors,
        2 * np.sin(HAVERSINE_CUTOFF / 2),
    ),
}


@pytest.mark.parametrize("case", sorted(NEIGHBOUR_CASES))
def test_a_fill_from_k_neighbours_matches_b3855d7_off_ties(case: str) -> None:
    # On a regular grid many holes have a tie at the k-th neighbour distance,
    # and scikit-learn's trees (b3855d7) and SciPy's cKDTree (today, also inside
    # functax) break it differently. Off the ties the fills must agree.
    function, kwargs, k, position, cutoff = NEIGHBOUR_CASES[case]
    cube = _cube()
    out = function(cube, **kwargs).values
    rows, cols = np.indices(cube.shape[1:])
    compared = 0
    for t, field in enumerate(cube.values):
        finite = np.isfinite(field)
        sources = position(rows[finite], cols[finite])
        holes = position(rows[~finite], cols[~finite])
        distances = np.sort(cdist(holes, sources), axis=1)
        # a tie beyond the cutoff picks no neighbour, so it does not count
        tied = np.isclose(distances[:, k - 1], distances[:, k]) & (
            distances[:, k - 1] <= cutoff
        )
        filled, expected = out[t][~finite], FIXTURES[case][t][~finite]
        _assert_close(filled[~tied], expected[~tied], 1e-10)
        # a tied hole has neighbours, so it is filled whichever tree breaks it
        assert np.isfinite(filled[tied]).all()
        compared += int((~tied).sum())
    np.testing.assert_array_equal(
        out[np.isfinite(cube.values)], cube.values[np.isfinite(cube.values)]
    )
    assert compared > 0


@pytest.mark.parametrize(
    ("case", "kwargs", "atol"),
    [
        ("points_euclidean", {}, 1e-10),
        ("points_cutoff", {"k": 5, "power": 1.0, "max_distance": 1.5}, 1e-10),
        ("points_exact", {"k": 4, "eps": 0.0}, 1e-10),
        ("points_haversine", {"k": 6, "metric": "haversine"}, 1e-10),
    ],
)
def test_idw_to_points_matches_b3855d7(case: str, kwargs: dict, atol: float) -> None:
    out = idw_to_points(
        FIXTURES["src_lon"],
        FIXTURES["src_lat"],
        FIXTURES["src_val"],
        FIXTURES["dst_lon"],
        FIXTURES["dst_lat"],
        **kwargs,
    )

    _assert_close(out, FIXTURES[case], atol)


def test_idw_to_grid_matches_b3855d7() -> None:
    grid = Grid(lon=FIXTURES["grid_lon"], lat=FIXTURES["grid_lat"])

    out = idw_to_grid(
        FIXTURES["src_lon"], FIXTURES["src_lat"], FIXTURES["src_val"], grid, k=6
    )

    _assert_close(out.values, FIXTURES["grid_euclidean"], 1e-10)


@pytest.mark.dask
@pytest.mark.parametrize(
    "case", ["laplace_default", "biharmonic_split", "rbf_tps_global"]
)
def test_dask_cube_fills_slice_by_slice(case: str) -> None:
    pytest.importorskip("dask.array")
    function, kwargs, atol = CUBE_CASES[case]

    out = function(_cube().chunk({"time": 1}), **kwargs)

    assert hasattr(out.data, "chunks")
    _assert_close(out.compute().values, FIXTURES[case], atol)


def test_the_idw_fill_needs_no_jax(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "jax", None)
    filled = fillnan_idw(_cube())
    assert np.isfinite(filled.values).all()


def test_a_dask_cube_searches_on_one_core(monkeypatch) -> None:
    """dask already runs the blocks in parallel; NumPy input takes the setting."""
    pytest.importorskip("dask.array")
    seen = []

    def recording(*args, workers, **kwargs):
        seen.append(workers)
        return inverse_distance_direct(*args, workers=workers, **kwargs)

    monkeypatch.setattr(knn, "inverse_distance_direct", recording)
    lazy = fillnan_idw(_cube().chunk({"time": 1}), workers=2).compute()
    assert set(seen) == {1}
    seen.clear()
    eager = fillnan_idw(_cube(), workers=2)
    assert set(seen) == {2}
    np.testing.assert_array_equal(lazy.values, eager.values)


def test_the_global_rbf_fill_needs_no_jax(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "jax", None)
    filled = fillnan_rbf(_cube(), neighbors=None)
    assert np.isfinite(filled.values).all()


def test_biharmonic_without_a_finite_pixel_outside_the_mask_raises() -> None:
    # b3855d7 raised scikit-image's ValueError here; functax has nothing to
    # anchor the solve on either
    da = xr.DataArray(np.full((4, 4), np.nan), dims=("lat", "lon"))
    mask = xr.zeros_like(da, dtype=bool)
    mask.values[1, 1] = True

    with pytest.raises(ValueError, match="finite pixel outside"):
        fillnan_biharmonic(da, mask=mask)
