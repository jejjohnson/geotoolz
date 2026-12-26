"""The currents of a sea-level map against real buoys: their speed, and their drift."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import batched, groupby

import numpy as np
import pandas as pd
import xarray as xr
from diagnostix import skill, trajectories

from xrops._src.collocated import whole_circle
from xrops.interpolate import along_track
from xrops.lagrangian import advect_releases, make_trajectory, validate_trajectory
from xrops.metrics._src.regimes import regime_scores
from xrops.metrics._src.residuals import bin_of, bin_residuals_2d
from xrops.ocn import geostrophic_velocities


#: Latitudes nearer to the equator [degrees], where geostrophy fails.
_EQUATOR = 5.0

#: The longest time step of the particles.
_MAX_STEP = pd.to_timedelta("1h")

#: Releases in one run, which holds every step of every buoy in memory.
_AT_ONCE = 32


def drifter_current_scores(
    ssh: xr.DataArray,
    drifters: xr.Dataset,
    regimes: xr.DataArray,
    *,
    u: str = "u",
    v: str = "v",
    extra_current: xr.Dataset | None = None,
    valid: xr.DataArray | None = None,
) -> xr.Dataset:
    """Score the geostrophic current of maps against that of drifters, by regime.

    For each component, with û the current of the map at the drifter and u the
    drifter's own, over all its reports in the regime Ω_j::

        û = −(g/f) ∂η/∂y,  v̂ = (g/f) ∂η/∂x
        μ_u,j = 1 − var(û − u) / var(u)

    **Geostrophy fails at the equator, so |latitude| < 5° is left out** of the maps
    and thus of the scores. The challenge keeps it, as DUACS has a current of its
    own there. A regime of 10° around the equator holds only the rest of it.

    **Compare maps with each other, on the same points.** A drifter also feels the
    wind and the tide, so the score is not the error of one map. Maps with other
    gaps are scored on other points, unless each gets the ``scored`` of the others
    as ``valid``.

    Args:
        ssh: The maps on ``(time, lat, lon)`` [m], with ``datetime64`` times. Give
            the absolute sea level, not the anomaly: a drifter also moves with the
            mean current.
        drifters: The drifters' ``u`` and ``v`` [m s⁻¹] with ``time``, ``lat`` and
            ``lon``. Either a trajectory Dataset (see :mod:`xrops.lagrangian`), or
            reports one after the other on a dim of any name.
        regimes: True inside, over ``regime``, ``lat`` and ``lon``, as by
            :func:`xrops.mask.challenge_regimes`.
        u: Name of the eastward velocity of the drifters: ``"ve"`` from GDP,
            ``"EWCT"`` from Copernicus.
        v: Name of the northward one: ``"vn"``, ``"NSCT"``.
        extra_current: ``u`` and ``v`` [m s⁻¹] on the days and grid of ``ssh``,
            added to its current, such as an Ekman one.
        valid: Reports to score, True on the dims of the drifters. All by default.

    Returns:
        Dataset with the variables of :func:`regime_scores` over ``component``
        (``"u"``, ``"v"``) and ``regime``, and ``scored``, the reports that both
        have, on the dims of the drifters. The attribute ``min_abs_lat`` is the
        latitude below which there is no current.

    Raises:
        ValueError: If ``drifters`` lacks a variable, ``extra_current`` is on
            another grid, or ``valid`` is not boolean or is of other reports.

    Examples:
        Two maps on the same points:

        ```pycon
        >>> first, second = (
        ...     drifter_current_scores(ssh, drifters, regimes)["scored"]
        ...     for ssh in (duacs, miost)
        ... )
        >>> both = first & second
        >>> drifter_current_scores(duacs, drifters, regimes, valid=both)["mu"]
        ```
    """
    names = ("time", "lat", "lon", u, v)
    missing = [name for name in names if name not in drifters.variables]
    if missing:
        raise ValueError(f"drifters is missing {missing}.")
    # every report on the same dims, whichever layout they come in
    given = [drifters[name].reset_coords(drop=True) for name in names]
    if valid is None:
        valid = xr.ones_like(given[3], dtype=bool)
    if valid.dtype != bool:
        raise ValueError(f"valid must be boolean, got {valid.dtype}.")
    # an outer join would fill the reports that `valid` lacks, and score them
    xr.align(*given, valid, join="exact")
    *reports, chosen = xr.broadcast(*given, valid)
    times, lats, lons, east, north = (field.values.ravel() for field in reports)
    track = xr.Dataset(
        {"time": ("points", times), "lat": ("points", lats), "lon": ("points", lons)}
    )
    current = _current(ssh, extra_current)
    sampled = [along_track(current[name], track, wrap_lon="lon") for name in ("u", "v")]
    scored = chosen.values.ravel().astype(bool)
    for values in (*sampled, east, north):
        scored = scored & np.isfinite(np.asarray(values))
    where = {name: ("points", track[name].values) for name in ("lat", "lon")}
    scores = [
        regime_scores(
            of_map.where(xr.DataArray(scored, dims="points")),
            xr.DataArray(
                seen.astype(float), dims="points", coords=where, attrs={"units": "m/s"}
            ),
            regimes,
        )
        for of_map, seen in zip(sampled, (east, north), strict=True)
    ]
    out = xr.concat(scores, dim=pd.Index(["u", "v"], name="component"))
    out["scored"] = chosen.copy(data=scored.reshape(chosen.shape))
    out.attrs["min_abs_lat"] = _EQUATOR
    return out


def drifter_separation(
    ssh: xr.DataArray,
    drifters: xr.Dataset,
    *,
    leads: Sequence[pd.Timedelta],
    release_every: pd.Timedelta | None = None,
    extra_current: xr.Dataset | None = None,
    box_deg: float = 1.0,
) -> xr.Dataset:
    """How far particles in the currents of a map are from the buoys they start on.

    A particle is released on each buoy p at time t₀ and moves with the
    geostrophic current û of the map, by fourth-order Runge–Kutta on the sphere
    (:func:`xrops.lagrangian.advect_releases`)::

        ds_p/dt = û(s_p, t),  s_p(t₀) = s_p_obs(t₀)
        d_p(t₀, τ) = great-circle distance of s_p and s_p_obs at t₀ + τ

    The score is the root mean square of d over buoys and releases.

    **The distance is not the error of the map alone.** Sea level gives only the
    geostrophic current, and a buoy also feels the wind-driven one, even with its
    drogue at 15 m. Either give that current as ``extra_current``, or compare two
    maps with each other. Use buoys that still have their drogue: one that lost it
    slips with the wind.

    Args:
        ssh: The maps on ``(time, lat, lon)`` [m], with ``datetime64`` times.
        drifters: The buoys, a trajectory Dataset (see :mod:`xrops.lagrangian`)
            on evenly spaced times, NaN where a buoy does not report.
        leads: The times after a release at which the distance is measured, whole
            numbers of steps of ``drifters``.
        release_every: Time between releases, the longest lead by default:
            releases that overlap follow the same buoy through the same eddy, so
            they are not independent. All buoys are released together, first at the
            first time of ``drifters`` within the maps.
        extra_current: ``u`` and ``v`` [m s⁻¹] on the days and grid of ``ssh``,
            added to its current.
        box_deg: Size of the boxes of the release points [degrees].

    Returns:
        Dataset with, over ``lead``, ``separation_rmse`` and ``baseline_rmse``
        [km], the score of the particles and of ones that stay put, both over the
        ``n_pairs`` that last that long; ``n_particle_left``, the pairs that ended
        because the particle left the currents (the edge, land, or within 5° of
        the equator), and ``n_buoy_stopped``, because the buoy missed a report. Over
        ``(lead, lat_bin, lon_bin)``, ``separation_map`` [km] by release point,
        and over the boxes ``n_drifters`` and ``n_releases``.

    Raises:
        ImportError: Without the ``[lagrangian]`` extra.
        ValueError: If ``drifters`` does not follow the schema, its times are not
            evenly spaced, a lead or ``release_every`` is not a whole number of
            them, ``extra_current`` is on another grid, or no buoy can be
            released.

    Examples:
        ```pycon
        >>> days = [pd.Timedelta(days=d) for d in range(1, 11)]
        >>> drifter_separation(ssh_map, buoys, leads=days)["separation_rmse"]
        ```
    """
    validate_trajectory(drifters)
    times = drifters["time"].values
    step = _even_step(times)
    ahead = np.array([_whole_steps(lead, step, "a lead") for lead in leads], dtype=int)
    if not ahead.size:
        raise ValueError("leads is empty.")
    every = (
        int(ahead.max())
        if release_every is None
        else _whole_steps(release_every, step, "release_every")
    )
    current = _current(ssh, extra_current)
    x, y = current["lon"].values.astype(float), current["lat"].values.astype(float)
    buoys = np.stack(
        [
            drifters[name].transpose("particle", "time").values.astype(float)
            for name in ("lon", "lat")
        ],
        axis=-1,
    )
    # in the longitudes of the map, so that a buoy at −65° is found at 295°
    buoys[..., 0] = (buoys[..., 0] - x[0]) % 360.0 + x[0]
    seen: np.ndarray = np.isfinite(buoys[..., 0]) & np.isfinite(buoys[..., 1])
    lon, lat = buoys[..., 0], buoys[..., 1]
    can_start = seen & (lat >= y[0]) & (lat <= y[-1]) & (np.abs(lat) >= _EQUATOR)
    if not whole_circle(x, "spherical"):
        can_start &= lon <= x[-1]

    # --- the releases, together where they last equally long ---
    n_sub = int(np.ceil(step / _MAX_STEP))
    during = np.flatnonzero(
        (times >= current["time"].values[0]) & (times <= current["time"].values[-1])
    )
    lasting = [
        (first, int(ahead[first + ahead <= during[-1]].max()))
        for first in during[::every]
        if first + ahead.min() <= during[-1] and can_start[:, first].any()
    ]
    # every buoy, NaN where it is not released
    seeds = make_trajectory(
        np.where(can_start, lon, np.nan), np.where(can_start, lat, np.nan), time=times
    )
    paths = [
        path
        for reach, alike in groupby(lasting, key=lambda release: release[1])
        for some in batched(alike, _AT_ONCE)
        for path in advect_releases(
            current,
            seeds.isel(time=[first for first, _ in some]),
            dt=step / n_sub,
            steps=reach * n_sub,
        )
    ]

    # --- the distances of each release: (buoy, lead) ---
    released, starts, separation, baseline, stopped = [], [], [], [], []
    for (first, reach), track in zip(lasting, paths, strict=True):
        within = ahead <= reach
        here = np.flatnonzero(can_start[:, first])
        path = track.isel(particle=here, time=ahead[within] * n_sub)
        moved = np.stack([path["lon"].values, path["lat"].values], axis=-1)
        observed = buoys[here][:, first + ahead[within]]
        start = np.broadcast_to(buoys[here, first][:, None], observed.shape)
        # a buoy is followed up to its first missing report
        reports = np.logical_and.accumulate(seen[here, first:], axis=1)
        ended = ~reports[:, ahead[within]]
        blank = np.full((here.size, ahead.size), np.nan)
        for found, values in (
            (separation, trajectories.separation(moved, observed, distance="sphere")),
            (baseline, trajectories.separation(start, observed, distance="sphere")),
        ):
            of_release = blank.copy()
            of_release[:, within] = np.where(ended, np.nan, values / 1e3)
            found.append(of_release)
        buoy_ended = np.zeros(blank.shape, dtype=bool)
        buoy_ended[:, within] = ended
        stopped.append(buoy_ended)
        released.append(here)
        starts.append(start[:, 0])
    if not released:
        raise ValueError(
            "no buoy can be released: none is inside the maps, at more than "
            f"{_EQUATOR:g}° from the equator, with a lead left before the end."
        )

    # --- scores over the pairs: (release, lead) ---
    distance, still = np.concatenate(separation), np.concatenate(baseline)
    gone = np.concatenate(stopped)
    left = np.isfinite(still) & ~np.isfinite(distance)
    # the same pairs for both
    still = np.where(left, np.nan, still)
    out = xr.Dataset(
        {
            "separation_rmse": ("lead", _rms(distance), {"units": "km"}),
            "baseline_rmse": ("lead", _rms(still), {"units": "km"}),
            "n_pairs": ("lead", np.isfinite(distance).sum(axis=0)),
            "n_particle_left": ("lead", left.sum(axis=0)),
            "n_buoy_stopped": ("lead", gone.sum(axis=0)),
        },
        coords={"lead": np.array([pd.to_timedelta(v).to_timedelta64() for v in leads])},
        attrs={"min_abs_lat": _EQUATOR},
    )
    edges = {
        "lat_bins": _box_edges(y[0], y[-1], box_deg),
        "lon_bins": _box_edges(x[0], x[-1], box_deg),
    }
    start = np.concatenate(starts)
    if whole_circle(x, "spherical"):
        west = edges["lon_bins"][0]
        edges["lon_bins"] = _box_edges(west, west + 360.0, box_deg)
        start[:, 0] = (start[:, 0] - west) % 360.0 + west
    return out.merge(_by_box(start, distance, np.concatenate(released), edges))


def _by_box(
    start: np.ndarray,
    distance: np.ndarray,
    buoy: np.ndarray,
    edges: dict[str, np.ndarray],
) -> xr.Dataset:
    """The scores and the counts by the box of the release point."""
    points = xr.Dataset(
        {
            "separation": (("lead", "release"), distance.T),
            "none": ("release", np.zeros(buoy.size)),
            "lon": ("release", start[:, 0]),
            "lat": ("release", start[:, 1]),
        }
    )
    maps = [
        bin_residuals_2d(
            points.isel(lead=i),
            var_ref="none",
            var_pred="separation",
            statistics=("rmse",),
            **edges,
        )["rmse"]
        for i in range(distance.shape[1])
    ]
    releases = bin_residuals_2d(
        points, var_ref="none", var_pred="none", statistics=("count",), **edges
    )["count"]
    row = bin_of(start[:, 1], edges["lat_bins"])
    column = bin_of(start[:, 0], edges["lon_bins"])
    once = np.unique(np.stack([row, column, buoy]), axis=1)
    drifters = np.zeros(releases.shape, dtype=int)
    np.add.at(drifters, (once[0], once[1]), 1)
    separation = xr.concat(maps, dim="lead").assign_attrs(units="km")
    return xr.Dataset(
        {
            "separation_map": separation,
            "n_drifters": releases.copy(data=drifters),
            "n_releases": releases.astype(int),
        }
    )


def _current(ssh: xr.DataArray, extra: xr.Dataset | None) -> xr.Dataset:
    """u and v of the maps [m s⁻¹], NaN near the equator, on increasing axes.

    Raises:
        ValueError: If ``extra`` is on other days or another grid.
    """
    away = ssh.where(np.abs(ssh["lat"]) >= _EQUATOR)
    current = geostrophic_velocities(away.to_dataset(name="ssh"))
    if extra is not None:
        try:
            current, wind = xr.align(current, extra[["u", "v"]], join="exact")
        except ValueError as err:
            raise ValueError(
                "extra_current is not on the days and grid of ssh."
            ) from err
        current = current + wind
    return current.sortby(["time", "lat", "lon"])


def _even_step(times: np.ndarray) -> pd.Timedelta:
    """The step of evenly spaced times.

    Raises:
        ValueError: If there is none.
    """
    steps = np.unique(np.diff(times))
    if steps.size != 1 or steps[0] <= np.timedelta64(0):
        raise ValueError(
            "the times of drifters must be evenly spaced: interpolate the buoys "
            "to regular times first."
        )
    return pd.to_timedelta(steps[0])


def _whole_steps(duration: pd.Timedelta, step: pd.Timedelta, what: str) -> int:
    """How many steps a duration is.

    Raises:
        ValueError: If it is not a whole number of them, at least one.
    """
    count, rest = divmod(pd.to_timedelta(duration), step)
    if rest or count < 1:
        raise ValueError(
            f"{what} must be a whole number of steps of drifters ({step}), "
            f"got {duration}."
        )
    return int(count)


def _box_edges(first: float, last: float, size: float) -> np.ndarray:
    """The edges of boxes at multiples of ``size`` that hold an axis."""
    low, high = np.floor(first / size), np.ceil(last / size)
    return size * np.arange(low, max(high, low + 1) + 1)


def _rms(values: np.ndarray) -> np.ndarray:
    """The root mean square over the pairs of each lead, NaN without any."""
    return skill.rmse(values, np.zeros_like(values), axis=0, valid=np.isfinite(values))


__all__ = ["drifter_current_scores", "drifter_separation"]
