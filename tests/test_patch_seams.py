"""The seams of a map that is joined from patches: geopatcher cuts, xrops scores."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import xarray as xr

from geopatcher import SpatialPatcher, spatial
from geopatcher.fields import XarrayField
from xrops.interpolate import along_track
from xrops.metrics import seam_scores


SIZE, OVERLAP = 1500.0, 400.0
NOISE = 0.01


def _field() -> XarrayField:
    lat, lon = np.arange(-29.0, 30.0, 2.0), np.arange(-179.0, 180.0, 2.0)
    wave = 0.2 * np.cos(np.deg2rad(lat))[:, None] * np.sin(np.deg2rad(4 * lon))
    return XarrayField(
        xr.DataArray(wave, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    )


def _track(field: XarrayField) -> xr.Dataset:
    """Points all over the grid that see the truth with 1 cm of noise."""
    rng = np.random.default_rng(3)
    where = {
        "lat": ("points", rng.uniform(-28.0, 28.0, 40_000)),
        "lon": ("points", rng.uniform(-180.0, 180.0, 40_000)),
    }
    track = xr.Dataset(coords=where).reset_coords()
    truth = along_track(field.da, track, coords=("lat", "lon"), wrap_lon="lon")
    return track.assign(ssh=truth.variable + NOISE * rng.choice([-1.0, 1.0], 40_000))


def _seams(change) -> tuple[xr.Dataset, list[np.ndarray]]:
    """Join patches that hold the truth plus ``change(patch, whether it is the one)``.

    Also returns each patch on the whole grid, NaN outside it.
    """
    field = _field()
    patcher = SpatialPatcher(
        geometry=spatial.geometry.GeodesicBox(size_km=SIZE),
        sampler=spatial.sampler.GeodesicStride(overlap_km=OVERLAP),
        window=spatial.window.LinearEdge(width_km=OVERLAP),
        aggregation=spatial.aggregation.OverlapAdd(),
    )
    # the wrong one lies over the date line
    wrong = min(patcher.anchors(field), key=lambda at: abs(at[0]) - abs(at[1]))
    patches = [
        patch.with_data(patch.data.values + change(patch, patch.anchor == wrong))
        for patch in patcher.split(field)
    ]
    joined = field.da.copy(data=patcher.merge(patches, field.domain))
    spread = spatial.aggregation.Variance().merge(patches, field.domain)
    track = _track(field)
    seams = seam_scores(
        field.da.copy(data=spread),
        along_track(joined, track, coords=("lat", "lon"), wrap_lon="lon"),
        track["ssh"],
    )
    placed = []
    for patch in patches:
        whole = np.full(field.da.shape, np.nan)
        lon = np.arange(180)[patch.indices["lon"]]
        whole[patch.indices["lat"], lon] = patch.data
        placed.append(whole)
    return seams, placed


def _offset(patch, is_wrong: bool) -> float:
    return 0.02 if is_wrong else 0.0


def test_neighbours_that_agree_leave_no_seam():
    seams, _ = _seams(lambda patch, is_wrong: 0.0)
    np.testing.assert_allclose(seams["neighbour_rms"], 0.0, atol=1e-9)
    np.testing.assert_allclose(seams["excess"], 0.0, atol=1e-6)
    np.testing.assert_allclose(seams["rmse"], NOISE, rtol=1e-6)


def test_the_neighbours_show_an_offset_of_2_cm_in_one_patch():
    """The number is the mean over cells of the mean over pairs, pair by pair."""
    seams, placed = _seams(_offset)
    squares, pairs = np.zeros(placed[0].shape), np.zeros(placed[0].shape)
    for one, other in combinations(placed, 2):
        gap = (one - other) ** 2
        squares += np.nan_to_num(gap)
        pairs += np.isfinite(gap)
    area = np.cos(np.deg2rad(_field().da["lat"].values))[:, None] * (pairs > 0)
    expected = np.sqrt(np.sum(area * squares / np.maximum(pairs, 1)) / np.sum(area))
    assert expected > 1e-3
    np.testing.assert_allclose(seams["neighbour_rms"], expected, rtol=1e-6)


def test_the_track_shows_an_offset_of_2_cm_as_a_strip_better_than_the_inside():
    """The join averages the offset down in the strip, so ``excess`` is negative."""
    seams, _ = _seams(_offset)
    rmse = seams["rmse"]
    assert float(rmse.sel(part="inside")) > float(rmse.sel(part="strip")) > NOISE
    assert float(seams["excess"]) < -1e-3


def test_the_track_shows_patches_that_are_2_cm_off_at_their_edges():
    def at_the_edge(patch, is_wrong: bool) -> np.ndarray:
        edge = patch.indices.edge_km
        near = np.minimum(edge["lat"][:, None], edge["lon"][None, :]) < OVERLAP
        return 0.02 * near

    seams, _ = _seams(at_the_edge)
    rmse = seams["rmse"]
    # a cell of 2° at the border of the strip leaks a little into the inside
    assert NOISE < float(rmse.sel(part="inside")) < 0.014
    assert float(rmse.sel(part="strip")) > 0.018
    assert float(seams["excess"]) > 0.3
