"""The scores of a global sea-level map: by regime, by box, and at its seams."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import xarray as xr
from diagnostix import skill

from xrops._src.spacing import median_spacing_km
from xrops.interpolate import along_track
from xrops.metrics._src.along_track import track_values
from xrops.metrics._src.residuals import _score_region
from xrops.metrics._src.segmented_psd import along_track_psd_score, psd_score_by_region


#: The longest step within one pass in the code of the 2023a challenge.
_MAX_GAP = pd.to_timedelta("2s")


def regime_scores(
    pred: xr.DataArray,
    ref: xr.DataArray,
    regimes: xr.DataArray,
    *,
    ref_variance: xr.DataArray | None = None,
    lon: str = "lon",
    lat: str = "lat",
    dim: str = "points",
) -> xr.Dataset:
    """Score a map along a track in regimes that may overlap, as the 2023a challenge.

    With ŷ the map at the points, y the satellite and Ω_j a regime::

        μ_j     = 1 − var(ŷ − y) / var(y)     over the points in Ω_j
        μ_rms,j = 1 − RMS(ŷ − y) / RMS(y)

    Each is one ratio over all points of the regime. The μ of
    :func:`along_track_scores` is a mean over days of 1 − RMS / RMS, so the two do
    not share a column.

    **The challenge publishes the two side by side.** Its global score (0.684 for
    DUACS) is μ_rms of all points, and its scores by regime (−0.415 for DUACS in the
    Antarctic) are μ. A μ of 0.9 and a μ_rms of 0.68 can be the same error.

    **Its two variances are not of the same signal.** The error is against
    ``sla_unfiltered − lwe``, but the variance by regime is that of
    ``sla_unfiltered``. Give the first as ``ref`` and the second as
    ``ref_variance``, and ``mu_challenge`` is its number, next to the consistent
    ``mu``.

    **Leave out the points that lack any field of the track's file,** as the
    challenge does. In the Caspian Sea the 2019 file has no tide, and there y is about
    1 m from zero: with those 0.14 % of the points DUACS gets 0.694, not 0.684.

    An offset of the map does not change μ, since a variance does not see it, but
    it does change μ_rms and the RMS error.

    Args:
        pred: The map sampled at the track, as by
            :func:`xrops.interpolate.along_track` (``wrap_lon="lon"`` for a global
            one). NaN outside the map.
        ref: The satellite's y, of the same points in the same order.
        regimes: True inside, over ``regime`` and either ``dim`` or a grid of
            ``lat`` and ``lon``, of which a point takes the nearest cell. As by
            :func:`xrops.mask.challenge_regimes`. A point beyond the outer cell
            centres is in no regime.
        ref_variance: The signal whose variance the challenge divides by.
        lon: Name of the longitudes of the points [degrees], on ``ref`` or
            ``pred``. Needed for regimes on a grid.
        lat: Name of their latitudes [degrees].
        dim: The dim of the points.

    Returns:
        Dataset over ``regime``, the regimes and then ``"all"``: ``mu``,
        ``mu_rms``, ``rmse``, ``bias`` (ŷ − y), ``count``, and ``mu_challenge`` if
        ``ref_variance`` is given. Scores are NaN where a regime has no point. A
        point that one of the fields lacks is left out of all.

    Raises:
        ValueError: If the fields are not 1-D on ``dim`` with the same points, or
            ``regimes`` is on other dims.

    Examples:
        The published numbers of the challenge:

        ```pycon
        >>> track = track.dropna("points")
        >>> sampled = along_track(maps, track, wrap_lon="lon")
        >>> sla = track["sla_unfiltered"] - track["lwe"]
        >>> row = regime_scores(
        ...     sampled, sla, regimes, ref_variance=track["sla_unfiltered"]
        ... )
        >>> row["mu_rms"].sel(regime="all")
        >>> row["mu_challenge"].sel(regime="antarctic")
        ```
    """
    fields = [pred, ref] if ref_variance is None else [pred, ref, ref_variance]
    if any(field.dims != (dim,) for field in fields):
        raise ValueError(
            f"expected fields on ({dim!r},), got {[field.dims for field in fields]}."
        )
    if len({field.sizes[dim] for field in fields}) > 1:
        raise ValueError("the fields have other numbers of points.")
    inside = _inside(regimes, fields, lon=lon, lat=lat, dim=dim)
    values = [np.asarray(field.values, dtype=float) for field in fields]
    known = np.logical_and.reduce([np.isfinite(v) for v in values])

    rows = []
    for held in [*inside, np.ones(known.size, dtype=bool)]:
        p, r, *signal = (v[known & held] for v in values)
        row = {
            "mu": _score_region(r, p, "explained_variance"),
            "mu_rms": _rms_score(p, r),
            "rmse": _score_region(r, p, "rmse"),
            "bias": _score_region(r, p, "bias"),
            "count": p.size,
        }
        if signal:
            total = signal[0].var() if p.size else np.nan
            row["mu_challenge"] = 1.0 - (p - r).var() / total if total > 0 else np.nan
        rows.append(row)
    names = [*(str(name) for name in regimes["regime"].values), "all"]
    table = pd.DataFrame(rows, index=pd.Index(names, name="regime"))
    out = xr.Dataset.from_dataframe(table)
    out.attrs = dict(regimes.attrs)
    for name in out.data_vars:
        out[name].attrs = {"units": str(ref.attrs.get("units", "m"))}
        if name in ("mu", "mu_rms", "mu_challenge", "count"):
            out[name].attrs = {"units": "1"}
    return out


def effective_resolution(
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    time: str = "time",
    lon: str = "lon",
    lat: str = "lat",
    dim: str = "points",
    segment_km: float = 1000.0,
    spacing_km: float | None = None,
    overlap: float = 0.75,
    max_gap: pd.Timedelta = _MAX_GAP,
    box_deg: float = 10.0,
    lat_centers: Sequence[float] | np.ndarray | None = None,
    lon_centers: Sequence[float] | np.ndarray | None = None,
    min_segments: int = 3,
    level: float = 0.5,
) -> xr.Dataset:
    """The resolved wavelength in each box, and its mean, as the 2023a challenge.

    The track is cut into segments, and with ⟨·⟩ the mean over those whose middle
    is in a box, κ the wavenumber and λ = 1/κ::

        ratio(κ) = ⟨PSD(ŷ − y)⟩ / ⟨PSD(y)⟩
        λ_x      = 1/κ where the ratio crosses ``level``, linear in log κ

    **The last crossing counts,** at the shortest wavelength, as in the challenge's
    ``mod_spectral.py``. :func:`resolved_scale` takes the first one from the long
    side. Boxes are ``box_deg`` wide and overlap their neighbours.

    Args:
        pred: The map sampled at the track, as by
            :func:`xrops.interpolate.along_track`.
        ref: The satellite, of the same points in the same order.
        time: Name of the ``datetime64`` coordinate of the points.
        lon: Name of their longitudes [degrees].
        lat: Name of their latitudes [degrees].
        dim: The dim of the points.
        segment_km: Length of the segments.
        spacing_km: Along-track spacing, the median one if not given.
        overlap: Share of its length that a segment has in common with the next:
            0.75 for the ``segment_overlapping = 0.25`` of the challenge, which is a
            step.
        max_gap: A track is cut where two samples are further apart in time. With
            the default of 2 s a single missing sample at 1 Hz is closed up, as in
            the challenge. Give less, such as 1.5 s, to cut there too.
        box_deg: Width of a box in latitude and in longitude [degrees].
        lat_centers: Latitudes of the middles of the boxes [degrees], every degree
            from −80° to 90° if not given.
        lon_centers: Longitudes of the middles [degrees], every degree if not given.
        min_segments: A box with fewer segments has no value.
        level: The ratio of error to signal that is still resolved.

    Returns:
        Dataset with ``lambda_x`` [km] and ``n_segments`` over ``lat`` and ``lon``,
        ``lambda_x_mean`` [km], the plain mean over the boxes that the challenge
        publishes (218 km for DUACS), and ``lambda_x_mean_area``, weighted by
        cos(latitude), without which the high latitudes count too much. NaN where
        nothing crosses.

    Raises:
        ValueError: If the two are not 1-D on ``dim`` with the same points, a
            coordinate is missing, or they have no point in common.
    """
    (p, r), (times, lons, lats) = track_values(
        pred, ref, dim=dim, coords=(time, lon, lat)
    )
    # a point that one lacks is left out of both, and leaves a gap in time
    known = np.isfinite(p) & np.isfinite(r)
    if not known.any():
        raise ValueError("the map and the track have no point in common.")
    p_da, r_da, time_da, lon_da, lat_da = (
        xr.DataArray(v[known], dims=dim) for v in (p, r, times, lons, lats)
    )
    if spacing_km is None:
        spacing_km = median_spacing_km(lon_da.values, lat_da.values)
    segments = along_track_psd_score(
        p_da,
        r_da,
        lon=lon_da,
        lat=lat_da,
        time=time_da,
        dim=dim,
        npt=int(segment_km / spacing_km),
        overlap=overlap,
        max_gap=pd.to_timedelta(max_gap).to_timedelta64(),
        spacing_km=spacing_km,
    )
    boxes = psd_score_by_region(
        segments[["psd_ref", "psd_err", "segment_lat", "segment_lon"]],
        lat_centers=np.arange(-80.0, 91.0) if lat_centers is None else lat_centers,
        lon_centers=np.arange(0.0, 360.0) if lon_centers is None else lon_centers,
        delta_lat=box_deg,
        delta_lon=box_deg,
        min_segments=min_segments,
    ).isel(wavenumber=slice(1, None))
    lambda_x = xr.apply_ufunc(
        _last_crossing,
        boxes["psd_err"] / boxes["psd_ref"],
        boxes["wavenumber"],
        input_core_dims=[["wavenumber"], ["wavenumber"]],
        kwargs={"level": level},
    )
    out = xr.Dataset(
        {
            "lambda_x": lambda_x,
            "lambda_x_mean": lambda_x.mean(),
            "lambda_x_mean_area": _area_mean(lambda_x),
            "n_segments": boxes["n_segments"],
        },
        attrs={"spacing_km": float(spacing_km), "level": level},
    )
    for name in ("lambda_x", "lambda_x_mean", "lambda_x_mean_area"):
        out[name].attrs = {"units": "km"}
    return out


def seam_scores(
    patch_variance: xr.DataArray,
    pred: xr.DataArray | None = None,
    ref: xr.DataArray | None = None,
    *,
    lon: str = "lon",
    lat: str = "lat",
    dim: str = "points",
) -> xr.Dataset:
    """Whether a map joined from patches shows where they meet.

    The strip Ω_strip is where two patches or more have a value. Two questions, with
    x̂_r the map of patch r, x̂ the joined one and y a satellite left out:

    1. Do neighbours agree? ``neighbour_rms`` = RMS of x̂_r − x̂_r' over the pairs of
       patches of each cell of Ω_strip, weighted by area.
    2. Is the join visible? ``excess`` = RMS(x̂ − y) in Ω_strip over that inside,
       minus 1.

    The variance s² of n values is half the mean square difference of their pairs,
    s² = Σ_{r<r'} (x̂_r − x̂_r')² / (n (n − 1)), so ``neighbour_rms`` is the root of
    the mean of 2 s², and a run needs the variance only, one patch at a time.

    **They see different faults.** The first sees a whole patch that is off by a
    constant. The second does not: the join averages the offset down in the strip and
    leaves it whole inside, so ``excess`` falls below 0. It sees patches that get worse
    towards their edges, also where neighbours are wrong alike and the first is small.

    One bad patch among hundreds hardly moves a mean over the globe: map
    √(2 ``patch_variance``) to see where it is.

    As a rule of thumb the neighbours agree when ``neighbour_rms`` is below half of
    the error of the map, and the join is not visible when ``excess`` is below 0.03.

    Args:
        patch_variance: s² of the maps of the patches in each cell, with n − 1 below
            the line, on ``(lat, lon)`` and any other dims, NaN where fewer than two
            have a value. ``geopatcher.spatial.aggregation.Variance`` over the same
            patches as the join gives it.
        pred: The joined map at the points of a track, as by
            :func:`xrops.interpolate.along_track`. Without it the second question is
            left out.
        ref: The satellite, of the same points in the same order.
        lon: Name of the longitudes of the points [degrees].
        lat: Name of their latitudes [degrees].
        dim: The dim of the points.

    Returns:
        Dataset with ``neighbour_rms`` in the units of the map. With a track also
        ``excess``, and ``rmse`` and ``count`` over ``part``, ``"strip"`` and
        ``"inside"``.

    Raises:
        ValueError: If only one of ``pred`` and ``ref`` is given.
    """
    if (pred is None) != (ref is None):
        raise ValueError("pred and ref go together: give both or neither.")
    out = xr.Dataset(
        {"neighbour_rms": np.sqrt(_area_mean(2.0 * patch_variance))},
    )
    if pred is None or ref is None:
        return out
    others = [d for d in patch_variance.dims if d not in ("lat", "lon")]
    strip = patch_variance.notnull().any(others)
    parts = xr.concat([strip, ~strip], dim=pd.Index(["strip", "inside"], name="regime"))
    scores = regime_scores(pred, ref, parts, lon=lon, lat=lat, dim=dim)
    scores = scores[["rmse", "count"]].sel(regime=["strip", "inside"])
    rmse = scores["rmse"]
    excess = rmse.sel(regime="strip", drop=True) / rmse.sel(regime="inside", drop=True)
    out["excess"] = excess - 1.0
    return out.merge(scores.rename(regime="part"))


def _rms_score(pred: np.ndarray, ref: np.ndarray) -> float:
    """1 − RMS(ŷ − y) / RMS(y), NaN without a point or a signal."""
    if not np.any(ref):
        return np.nan
    return float(skill.nrmse_score(pred, ref, normalise="rms"))


def _area_mean(field: xr.DataArray) -> xr.DataArray:
    """The mean over cells of even longitude and latitude, by area."""
    return field.weighted(np.cos(np.deg2rad(field["lat"]))).mean()


def _inside(
    regimes: xr.DataArray, fields: list[xr.DataArray], *, lon: str, lat: str, dim: str
) -> np.ndarray:
    """Whether each point is in each regime: (regime, point)."""
    if set(regimes.dims) == {"regime", dim}:
        if regimes.sizes[dim] != fields[0].sizes[dim]:
            raise ValueError("the regimes are of another number of points.")
        return regimes.transpose("regime", dim).values.astype(float) > 0.5
    if set(regimes.dims) != {"regime", "lat", "lon"}:
        raise ValueError(
            f"regimes must be on ('regime', {dim!r}) or ('regime', 'lat', 'lon'), "
            f"got {regimes.dims}."
        )
    points = {}
    for name, given in (("lat", lat), ("lon", lon)):
        holders = [field for field in fields if given in field.coords]
        if not holders:
            raise ValueError(f"no field has the coordinate {given!r} of its points.")
        points[name] = (dim, holders[0][given].values)
    held = along_track(
        regimes.astype(float),
        xr.Dataset(points),
        coords=("lat", "lon"),
        method="nearest",
        fill_value=0.0,
        point_dim=dim,
        wrap_lon="lon",
    )
    return held.transpose("regime", dim).values > 0.5


def _last_crossing(
    ratio: np.ndarray, wavenumber: np.ndarray, *, level: float
) -> np.ndarray:
    """1/κ where the ratio last crosses a level along its last axis, or NaN."""
    above = ratio - level
    crosses = np.sign(above[..., 1:]) != np.sign(above[..., :-1])
    crosses &= np.isfinite(above[..., 1:]) & np.isfinite(above[..., :-1])
    last = crosses.shape[-1] - 1 - np.argmax(crosses[..., ::-1], axis=-1)
    before = np.take_along_axis(above, last[..., None], axis=-1)[..., 0]
    after = np.take_along_axis(above, last[..., None] + 1, axis=-1)[..., 0]
    log_k = np.log(wavenumber)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = before / (before - after)
    share = np.where(crosses.any(axis=-1), share, np.nan)
    return np.exp(-(log_k[last] + share * (log_k[last + 1] - log_k[last])))


__all__ = ["effective_resolution", "regime_scores", "seam_scores"]
