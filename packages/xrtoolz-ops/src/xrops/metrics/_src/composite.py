"""Thin composition helpers built on existing metric primitives."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import xarray as xr
from diagnostix import skill

from xrops.metrics._src.spectral import psd_score, resolved_scale_2d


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
