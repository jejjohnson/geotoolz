"""Thin composition helpers built on existing metric primitives."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import xarray as xr
from diagnostix import skill

from xrops.metrics._src.spectral import psd_score, resolved_scale_2d
from xrops.ocn import (
    coriolis_parameter,
    geostrophic_velocities,
    relative_vorticity,
    velocity_magnitude,
)


#: The published numbers of the 2020a mapping challenge.
_ROW = ("mu", "sigma", "lambda_x", "lambda_t")


def rmse_skill_scores(
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    space_dims: Sequence[str] = ("lat", "lon"),
    time_dim: str = "time",
) -> xr.Dataset:
    """Bundle the canonical RMSE-based skill diagnostics.

    Args:
        pred: Prediction DataArray.
        ref: Reference DataArray (same shape and coords as ``pred``).
        space_dims: Spatial dimensions reduced for the per-time skill.
        time_dim: Temporal dimension reduced for the per-cell RMSE map.

    Returns:
        Dataset with ``rmse_t`` over ``time_dim``, ``rmse_xy`` over
        ``space_dims``, plus scalar ``leaderboard_rmse`` and
        ``error_stability``.

    Examples:
        ```pycon
        >>> rmse_skill_scores(pred_da, ref_da)
        ```

    The four are ``diagnostix.skill.rmse_skill``'s; ``error_stability`` is
    the standard deviation over time with ddof 0, as in the upstream OSSE
    report.
    """
    space_dims_t = tuple(space_dims)
    if time_dim in space_dims_t:
        raise ValueError(
            f"time_dim={time_dim!r} must not appear in space_dims={space_dims_t!r};"
            " duplicate core dims are rejected by xr.apply_ufunc."
        )
    dtype = np.result_type(pred.dtype, ref.dtype, np.float32)

    def kernel(p: Any, r: Any) -> tuple[Any, ...]:
        # ``p`` and ``r`` end in (time, *space); a cell either lacks is left out
        n_space = len(space_dims_t)
        out = skill.rmse_skill(
            p,
            r,
            space_axes=tuple(range(-n_space, 0)),
            time_axis=-n_space - 1,
            valid=(p == p) & (r == r),
        )
        return tuple(
            np.asarray(value).astype(dtype)
            for value in (
                out.score_per_time,
                out.rmse_per_cell,
                out.score,
                out.stability,
            )
        )

    core = [time_dim, *space_dims_t]
    rmse_t, rmse_xy, leaderboard_rmse, error_stability = xr.apply_ufunc(
        kernel,
        pred,
        ref,
        input_core_dims=[core, core],
        output_core_dims=[[time_dim], list(space_dims_t), [], []],
        dask="parallelized",
        output_dtypes=[dtype] * 4,
        dask_gufunc_kwargs={"allow_rechunk": True},
    )
    return xr.Dataset(
        {
            "rmse_t": rmse_t.rename("rmse_t"),
            "rmse_xy": rmse_xy.rename("rmse_xy"),
            "leaderboard_rmse": leaderboard_rmse.rename("leaderboard_rmse"),
            "error_stability": error_stability.rename("error_stability"),
        }
    )


def psd_score_spacetime(
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    space_dim: str = "lon",
    time_dim: str = "time",
    avg_dims: Sequence[str] | None = ("lat",),
    level: float = 0.5,
    **kwargs: Any,
) -> tuple[xr.Dataset, dict[str, float]]:
    """Compute a 2-D space-time PSD score and resolved-scale summary.

    Args:
        pred: Prediction DataArray.
        ref: Reference DataArray (same shape and coords as ``pred``).
        space_dim: Spatial dimension used in the PSD.
        time_dim: Temporal dimension used in the PSD.
        avg_dims: Optional dimensions averaged out after the PSD.
        level: Threshold used by :func:`resolved_scale_2d`.
        **kwargs: ``window`` and ``detrend``, forwarded to
            :func:`psd_score`.

    Returns:
        Tuple ``(score, summary)`` where ``score`` is a Dataset with a
        ``"score"`` variable on ``(freq_<space_dim>, freq_<time_dim>)``
        and ``summary`` contains the min/max resolved wavelengths.

    Examples:
        ```pycon
        >>> score, summary = psd_score_spacetime(pred_da, ref_da)
        ```
    """
    if kwargs.get("isotropic"):
        # Isotropic mode collapses the two spatial axes into a single
        # radial frequency, so the freq_<space_dim>/freq_<time_dim>
        # plane this function indexes into below would not exist.
        raise ValueError(
            "psd_score_spacetime requires the 2-D (space, time) PSD; "
            "isotropic=True is not supported here. Use psd_score "
            "directly for isotropic spectra."
        )
    freq_space_dim = f"freq_{space_dim}"
    freq_time_dim = f"freq_{time_dim}"
    score = psd_score(
        pred,
        ref,
        psd_dims=(space_dim, time_dim),
        avg_dims=avg_dims,
        **kwargs,
    )
    positive = (score[freq_space_dim] > 0.0) & (score[freq_time_dim] > 0.0)
    score = score.where(positive, drop=True).transpose(freq_space_dim, freq_time_dim)
    summary = resolved_scale_2d(
        score,
        level=level,
        space_dim=freq_space_dim,
        time_dim=freq_time_dim,
    )
    return score, summary


def map_scores(
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    level: float = 0.5,
) -> xr.Dataset:
    """Score sea-level maps against the truth as the 2020a mapping challenge does.

    With η the truth and η̂ the map, on the same days and grid points::

        μₜ = 1 − RMSₛ(η̂ − η) / RMSₛ(η)
        μ  = 1 − RMSₛₜ(η̂ − η) / RMSₛₜ(η)
        σ  = stdₜ(μₜ)
        S(κ, ω) = 1 − PSD(η̂ − η) / PSD(η)

    μ is one ratio over all days and points, not the mean of μₜ. The spectra are
    over longitude and time, with the mean taken away, a Hann window and an
    average over latitude. λₓ and λₜ are the shortest wavelength and the
    shortest period on the contour S = ``level``.

    Args:
        pred: The maps on ``(time, lat, lon)`` [m].
        ref: The truth on the same days and grid [m].
        level: The score at which a scale stops being resolved.

    Returns:
        Dataset with ``mu``, ``sigma``, ``lambda_x`` [degrees] and ``lambda_t``
        [days], the maps behind them, ``score_t`` over ``time``, ``rmse_xy``
        over ``(lat, lon)`` [m] and ``psd_score`` over ``(freq_lon, freq_time)``
        [cycles per degree, cycles per day], and the range of the last,
        ``psd_score_min`` and ``psd_score_max``. ``lambda_x`` and ``lambda_t``
        are NaN where S does not cross ``level``: every scale is resolved if
        ``psd_score_min`` is above it, and none if ``psd_score_max`` is below.

    Raises:
        ImportError: Without the ``[image]`` extra, which draws the contour.
        ValueError: If the maps are not on the truth's days and grid, a value is
            missing (a Fourier transform cannot leave it out: choose a box
            without land), or ``time`` is neither ``datetime64`` nor numeric.
            Numeric times are taken as days.

    Examples:
        ```pycon
        >>> scores = map_scores(ssh_map, ssh_truth)
        >>> scores["mu"], scores["lambda_x"], scores["lambda_t"]
        ```
    """
    pred, ref = _on_the_same_grid(pred, ref)
    if bool(pred.isnull().any()) or bool(ref.isnull().any()):
        raise ValueError(
            "the maps or the truth have missing values, and a Fourier transform "
            "cannot leave them out: choose a box and days without any."
        )
    rmse = rmse_skill_scores(pred, ref)
    score, scales = psd_score_spacetime(
        _in_days(pred), _in_days(ref), level=level, detrend="constant"
    )
    psd = score["score"]
    out = xr.Dataset(
        {
            "mu": rmse["leaderboard_rmse"],
            "sigma": rmse["error_stability"],
            "lambda_x": scales["lambda_space_min"],
            "lambda_t": scales["lambda_time_min"],
            "score_t": rmse["rmse_t"],
            "rmse_xy": rmse["rmse_xy"],
            "psd_score": psd,
            "psd_score_min": psd.min(),
            "psd_score_max": psd.max(),
        },
        attrs={"level": level},
    )
    units = {"lambda_x": "degrees", "lambda_t": "days", "rmse_xy": "m"}
    for name in out.data_vars:
        out[name].attrs = {"units": units.get(str(name), "1")}
    out["freq_lon"].attrs = {"units": "cycles/degree"}
    out["freq_time"].attrs = {"units": "cycles/day"}
    return out


def map_score_row(pred: xr.DataArray, ref: xr.DataArray) -> dict[str, float]:
    """The four numbers that the 2020a mapping challenge publishes for a method.

    The scalars of :func:`map_scores` as plain floats, for a scorer that takes
    no arrays, such as ``pipekit_evaluate.MetricScorer(map_score_row)``.

    Args:
        pred: The maps on ``(time, lat, lon)`` [m].
        ref: The truth on the same days and grid [m].

    Returns:
        ``mu``, ``sigma``, ``lambda_x`` [degrees] and ``lambda_t`` [days].
    """
    scores = map_scores(pred, ref)
    return {name: float(scores[name]) for name in _ROW}


def current_scores(
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    min_abs_lat: float = 5.0,
) -> xr.Dataset:
    """Score the geostrophic currents of sea-level maps against those of the truth.

    The currents are the slope of the sea level η and the vorticity its
    curvature, so they weigh small scales more than a score of the height::

        u = −(g/f) ∂η/∂y,  v = (g/f) ∂η/∂x
        speed = √(u² + v²),  ζ/f = (∂v/∂x − ∂u/∂y) / f

    Each score is 1 − RMS(q̂ − q) / RMS(q) over all days and points. The map and
    the truth go through the same differences on the same grid, so the error of
    the differences is common to both. f is that of each latitude.

    Args:
        pred: The maps on ``(time, lat, lon)`` [m].
        ref: The truth on the same days and grid [m].
        min_abs_lat: Sea level nearer to the equator than this [degrees] is left
            out, since geostrophy fails there.

    Returns:
        Dataset with ``speed_score`` and ``vorticity_score``, 1 for perfect, and
        ``speed_rmse`` over ``(lat, lon)`` [m s⁻¹], NaN where there is no
        current to compare: the outermost rows and columns, whose differences
        are one-sided, and next to land and the left-out latitudes. The
        vorticity loses one cell more.

    Raises:
        ValueError: If the maps are not on the truth's days and grid.

    Examples:
        ```pycon
        >>> current_scores(ssh_map, ssh_truth)["vorticity_score"]
        ```
    """
    pred, ref = _on_the_same_grid(pred, ref)
    speed, vorticity = (
        rmse_skill_scores(of_map, of_truth)
        for of_map, of_truth in zip(
            _speed_and_vorticity(pred, min_abs_lat),
            _speed_and_vorticity(ref, min_abs_lat),
            strict=True,
        )
    )
    out = xr.Dataset(
        {
            "speed_score": speed["leaderboard_rmse"],
            "vorticity_score": vorticity["leaderboard_rmse"],
            "speed_rmse": speed["rmse_xy"],
        },
        attrs={"min_abs_lat": min_abs_lat},
    )
    out["speed_score"].attrs = {"units": "1"}
    out["vorticity_score"].attrs = {"units": "1"}
    out["speed_rmse"].attrs = {"units": "m s-1"}
    return out


def _speed_and_vorticity(
    ssh: xr.DataArray, min_abs_lat: float
) -> tuple[xr.DataArray, xr.DataArray]:
    """The geostrophic speed [m s⁻¹] and ζ/f of sea level away from the equator."""
    # the sea level, not the current: a difference reaches over the limit
    away = ssh.where(np.abs(ssh["lat"]) >= min_abs_lat)
    current = geostrophic_velocities(away.to_dataset(name="ssh"))
    speed = velocity_magnitude(current)["speed"]
    vorticity = relative_vorticity(current)["vort_r"] / coriolis_parameter(ssh["lat"])
    return _without_edge(speed, 1), _without_edge(vorticity, 2)


def _without_edge(field: xr.DataArray, width: int) -> xr.DataArray:
    """NaN in the outer ``width`` rows and columns, where differences are one-sided."""
    inner = {dim: slice(width, -width) for dim in ("lat", "lon")}
    return field.isel(inner).reindex_like(field)


def _on_the_same_grid(
    pred: xr.DataArray, ref: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray]:
    """Both fields, with the dims of ``ref``.

    Raises:
        ValueError: If they have other dims, days or grid points.
    """
    if set(pred.dims) != set(ref.dims):
        raise ValueError(
            f"the maps have the dims {pred.dims} and the truth {ref.dims}."
        )
    try:
        pred, ref = xr.align(pred, ref, join="exact")
    except ValueError as err:
        raise ValueError(
            "the maps are not on the days and grid of the truth: interpolate "
            "them first (xrops.interpolate)."
        ) from err
    return pred.transpose(*ref.dims), ref


def _in_days(da: xr.DataArray) -> xr.DataArray:
    """The field with its times in days: since the first for dates, else as given.

    Raises:
        ValueError: If the times are neither ``datetime64`` nor numeric.
    """
    time = da["time"]
    if np.issubdtype(time.dtype, np.datetime64):
        return da.assign_coords(time=(time - time[0]) / np.timedelta64(1, "D"))
    if not np.issubdtype(time.dtype, np.number) or time.dtype.kind == "m":
        raise ValueError(
            f"'time' must be datetime64, or numbers of days, got {time.dtype}."
        )
    return da
