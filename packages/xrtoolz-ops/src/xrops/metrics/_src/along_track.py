"""The score row of a sea-level map along a satellite track that it did not use."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from diagnostix import skill

from xrops._src.spacing import median_spacing_km
from xrops.metrics._src.segmented_psd import along_track_psd_score
from xrops.metrics._src.spectral import resolved_scale


#: The longest step within one pass: a satellite samples about once a second.
MAX_GAP = pd.to_timedelta("4s")


def track_values(
    *fields: xr.DataArray, dim: str, coords: tuple[str, ...]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The values and the coordinates of fields along one track, in time order.

    Args:
        *fields: The fields on ``dim``, of the same points in the same order.
        dim: The dim of the points.
        coords: The names of the coordinates, the time first. Each comes from
            the last field that has it.

    Returns:
        The values of each field, as floats, and of each coordinate.

    Raises:
        ValueError: If a field is not 1-D on ``dim``, they differ in length, a
            coordinate is missing, the time is not ``datetime64``, or two fields
            have other times.
    """
    sizes = set()
    for field in fields:
        if field.dims != (dim,):
            raise ValueError(f"expected fields on ({dim!r},), got {field.dims}.")
        sizes.add(field.sizes[dim])
    if len(sizes) > 1:
        raise ValueError(f"the fields have other numbers of points: {sorted(sizes)}.")
    found = []
    for name in coords:
        holders = [field for field in fields if name in field.coords]
        if not holders:
            raise ValueError(f"no field has the coordinate {name!r} of its points.")
        found.append(holders[-1][name].values)
    times = found[0]
    if not np.issubdtype(times.dtype, np.datetime64):
        raise ValueError(f"{coords[0]!r} must be datetime64, got {times.dtype}.")
    for field in fields:
        if coords[0] in field.coords and not np.array_equal(
            field[coords[0]].values, times
        ):
            raise ValueError(
                f"the fields have other {coords[0]!r}: not the same points."
            )
    order = np.argsort(times, kind="stable")
    values = [np.asarray(field.values, dtype=float)[order] for field in fields]
    return values, [found[0][order], *(c.astype(float)[order] for c in found[1:])]


def along_track_scores(
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    time: str = "time",
    lon: str = "lon",
    lat: str = "lat",
    dim: str = "points",
    min_points_per_day: int = 10,
    segment_km: float = 1000.0,
    spacing_km: float | None = None,
    overlap: float = 0.75,
    max_gap: pd.Timedelta = MAX_GAP,
) -> xr.Dataset:
    """Score a map against a satellite track as the 2021a mapping challenge does.

    With y the satellite's sea level and ŷ the map sampled at its points::

        μ_d = 1 − RMS(ŷ − y) / RMS(y)   over the points of day d
        μ   = mean_d(μ_d),  σ = std_d(μ_d)   over the days with enough points
        S(κ) = 1 − ⟨PSD(ŷ − y)⟩ / ⟨PSD(y)⟩   with ⟨·⟩ the mean over segments

    This μ is a **mean of daily ratios**; the one of :func:`map_scores` is one
    ratio over all points. λₓ = 1/κ is where S falls to 0.5, interpolated in the
    logarithm of κ (the challenge interpolates in the wavelength).

    Args:
        pred: The map sampled at the track [m], as by
            :func:`xrops.interpolate.along_track`. NaN outside the map.
        ref: The satellite [m], of the same points in the same order.
        time: Name of the ``datetime64`` coordinate of the points, on ``pred`` or
            ``ref``.
        lon: Name of their longitudes [degrees].
        lat: Name of their latitudes [degrees].
        dim: The dim of the points.
        min_points_per_day: A day with fewer points has no score.
        segment_km: Length of the segments of the spectra.
        spacing_km: Along-track spacing, the median one if not given. A segment
            holds the integer part of ``segment_km / spacing_km`` samples.
        overlap: Share of its length that a segment has in common with the next.
            The challenge's ``segment_overlapping = 0.25`` is the step between
            them, so it is 0.75 here.
        max_gap: A track is cut where two samples are further apart in time.

    Returns:
        Dataset with ``mu``, ``sigma`` and ``lambda_x`` [km], ``score_t`` (NaN
        with too few points) and ``n_points`` over ``day``, ``psd_score`` over
        ``wavenumber`` [cycles per km], and the attributes ``n_segments`` and
        ``spacing_km``. ``lambda_x`` is NaN where S does not fall to 0.5 or no
        stretch of track is as long as a segment.

    Raises:
        ValueError: If the two are not 1-D on ``dim`` with the same points, or a
            coordinate is missing.

    Examples:
        ```pycon
        >>> sampled = xrops.interpolate.along_track(ssh_map, track)
        >>> along_track_scores(sampled, track["ssh"])
        ```
    """
    (p, r), (times, lons, lats) = track_values(
        pred, ref, dim=dim, coords=(time, lon, lat)
    )
    # a point that one lacks is left out of both, and leaves a gap in time
    known = np.isfinite(p) & np.isfinite(r)
    p, r, times, lons, lats = (v[known] for v in (p, r, times, lons, lats))
    if not p.size:
        raise ValueError("the map and the track have no point in common.")

    # --- daily scores ---
    days, of_day, n_points = np.unique(
        times.astype("datetime64[D]"), return_inverse=True, return_counts=True
    )
    score_t = np.full(days.size, np.nan)
    for day in np.flatnonzero(n_points >= min_points_per_day):
        points = of_day == day
        score_t[day] = skill.nrmse_score(p[points], r[points], normalise="rms")
    scored = score_t[np.isfinite(score_t)]
    mu, sigma = (scored.mean(), scored.std()) if scored.size else (np.nan, np.nan)

    # --- resolved wavelength ---
    spacing = median_spacing_km(lons, lats) if spacing_km is None else spacing_km
    p_da, r_da, time_da, lon_da, lat_da = (
        xr.DataArray(v, dims=dim) for v in (p, r, times, lons, lats)
    )
    segments = along_track_psd_score(
        p_da,
        r_da,
        lon=lon_da,
        lat=lat_da,
        time=time_da,
        dim=dim,
        npt=int(segment_km / spacing),
        overlap=overlap,
        max_gap=pd.to_timedelta(max_gap).to_timedelta64(),
        spacing_km=spacing,
    ).isel(wavenumber=slice(1, None))
    # the mean over segments first, then the ratio
    psd_score = 1.0 - segments["psd_err"].mean("segment") / segments["psd_ref"].mean(
        "segment"
    )

    out = xr.Dataset(
        {
            "mu": ((), mu, {"units": "1"}),
            "sigma": ((), sigma, {"units": "1"}),
            "lambda_x": resolved_scale(psd_score, "wavenumber"),
            "score_t": ("day", score_t, {"units": "1"}),
            "n_points": ("day", n_points),
            "psd_score": psd_score,
        },
        coords={"day": days.astype("datetime64[ns]")},
        attrs={"n_segments": segments.sizes["segment"], "spacing_km": float(spacing)},
    )
    out["lambda_x"].attrs = {"units": "km"}
    out["psd_score"].attrs = {"units": "1"}
    return out


__all__ = ["along_track_scores"]
