"""Extreme-value analysis primitives.

Covers the standard trio:
- block maxima / minima (Generalised Extreme Value framework)
- peaks over threshold (Generalised Pareto framework)
- point-process statistics over time blocks

The extraction is `pyrox_xtreme.extraction`'s. This module keeps xrops's
signatures and its labels: a block of time steps is labelled by the mean of its
times (pyrox-xtreme labels it by its first time), and ``boundary`` and ``side``
trim or pad the series before the blocks are cut. pyrox-xtreme needs JAX and
NumPyro, so it is the ``extremes`` extra of ``xrtoolz-ops`` and is imported when
a function is called.
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType

import numpy as np
import xarray as xr


def _extraction() -> ModuleType:
    """Import `pyrox_xtreme.extraction`, naming the extra when it is missing.

    Raises:
        ImportError: If pyrox-xtreme is not installed.
    """
    try:
        from pyrox_xtreme import extraction
    except ImportError as err:
        raise ImportError(
            "xrops.extremes needs pyrox-xtreme (JAX and NumPyro). Install the "
            "extra: pip install 'xrtoolz-ops[extremes]', plus 'pyrox-xtreme @ "
            "git+https://github.com/jejjohnson/pyrox.git@pyrox-xtreme-v0.0.2"
            "#subdirectory=packages/pyrox-xtreme' since pyrox-xtreme is not on PyPI."
        ) from err
    return extraction


def _blocks(
    da: xr.DataArray, block_size: int, time: str, boundary: str, side: str
) -> tuple[xr.DataArray, xr.DataArray | None]:
    """Cut ``da`` to whole blocks as ``coarsen`` does, and label them.

    Returns:
        The series with a whole number of blocks (trimmed, or padded with NaN
        at the end of ``side``), and the mean time of each block (``None``
        without a time coordinate).
    """
    if block_size < 1:
        raise ValueError(f"block_size must be at least 1; got {block_size}")
    if boundary not in ("trim", "pad", "exact"):
        raise ValueError(f"boundary must be 'trim', 'pad' or 'exact'; got {boundary!r}")
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right'; got {side!r}")
    labels = (
        da[time].coarsen({time: block_size}, boundary=boundary, side=side).mean()
        if time in da.coords
        else None
    )
    rest = da.sizes[time] % block_size
    if rest == 0:
        return da, labels
    if boundary == "pad":
        width = (0, block_size - rest) if side == "left" else (block_size - rest, 0)
        return da.pad({time: width}), labels
    keep = slice(None, -rest) if side == "left" else slice(rest, None)
    return da.isel({time: keep}), labels


def _relabel(out: xr.DataArray, labels: xr.DataArray | None, time: str) -> xr.DataArray:
    """Put the block-mean times on ``out``."""
    if labels is None:
        return out.drop_vars(time, errors="ignore")
    return out.assign_coords({time: labels.values})


def _with_quantile(out: xr.DataArray, quantile: float) -> xr.DataArray:
    """Carry the scalar ``quantile`` coordinate ``DataArray.quantile`` attaches."""
    return out.assign_coords(quantile=quantile)


def block_maxima(
    da: xr.DataArray,
    block_size: int = 365,
    time: str = "time",
    boundary: str = "trim",
    side: str = "left",
) -> xr.DataArray:
    """Coarsen along ``time`` and take the maximum per block.

    Args:
        da: Input DataArray with a ``time`` dimension.
        block_size: Number of time steps per block.
        time: Name of the time dimension.
        boundary: ``"trim"`` drops the partial block, ``"pad"`` fills it with
            NaN, ``"exact"`` raises if there is one.
        side: Which end of the series the partial block is on (``"left"``
            or ``"right"``).

    Returns:
        DataArray of block maxima, each block labelled by its mean time.

    Raises:
        ImportError: If the ``extremes`` extra (pyrox-xtreme) is not installed.
    """
    ex = _extraction()
    whole, labels = _blocks(da, block_size, time, boundary, side)
    out = ex.temporal_block_maxima(whole, block_size, time_dim=time)
    return _relabel(out, labels, time)


def block_minima(
    da: xr.DataArray,
    block_size: int = 365,
    time: str = "time",
    boundary: str = "trim",
    side: str = "left",
) -> xr.DataArray:
    """Coarsen along ``time`` and take the minimum per block.

    Takes the arguments of `block_maxima`.

    Raises:
        ImportError: If the ``extremes`` extra (pyrox-xtreme) is not installed.
    """
    ex = _extraction()
    whole, labels = _blocks(da, block_size, time, boundary, side)
    out = ex.temporal_block_minima(whole, block_size, time_dim=time)
    return _relabel(out, labels, time)


def pot_threshold(
    da: xr.DataArray,
    quantile: float = 0.98,
    time: str = "time",
) -> xr.DataArray:
    """Threshold for peaks-over-threshold: the ``quantile`` of ``da``.

    Raises:
        ImportError: If the ``extremes`` extra (pyrox-xtreme) is not installed.
    """
    ex = _extraction()
    threshold = ex.quantile_threshold(da, quantile, dim=time)
    return _with_quantile(xr.DataArray(threshold), quantile)


def pot_exceedances(
    da: xr.DataArray,
    quantile: float = 0.98,
    decluster_freq: int | None = None,
    time: str = "time",
) -> xr.DataArray:
    """Return values above the ``quantile`` threshold, optionally declustered.

    When ``decluster_freq`` is set, values are declustered by taking the
    block maximum over that many steps; this converts the peaks series
    into independent exceedances (standard POT practice).

    Args:
        da: Input DataArray.
        quantile: Quantile (in [0, 1]) used to compute the threshold.
        decluster_freq: If given, apply a block-maximum declustering
            filter with this block size and drop resulting NaNs.
        time: Name of the time dimension.

    Returns:
        DataArray of exceedances. If ``decluster_freq is None`` the
        returned array has the same shape as ``da`` with sub-threshold
        points replaced by NaN.

    Raises:
        ImportError: If the ``extremes`` extra (pyrox-xtreme) is not installed.
    """
    threshold = pot_threshold(da, quantile=quantile, time=time)
    above = da.where(da >= threshold)
    if decluster_freq is None:
        return above
    return block_maxima(above, block_size=decluster_freq, time=time).dropna(time)


def pp_counts(
    da: xr.DataArray,
    quantile: float = 0.98,
    block_size: int = 5,
    time: str = "time",
    boundary: str = "trim",
    side: str = "left",
) -> xr.DataArray:
    """Count exceedances of a high quantile within each time block.

    Args:
        da: Input DataArray.
        quantile: Quantile used to build the threshold.
        block_size: Size of the time block in which to count.
        time: Name of the time dimension.
        boundary, side: As in `block_maxima`.

    Returns:
        DataArray with one count per block along the (coarsened) time
        dimension, each block labelled by its mean time.

    Raises:
        ImportError: If the ``extremes`` extra (pyrox-xtreme) is not installed.
    """
    ex = _extraction()
    threshold = ex.quantile_threshold(da, quantile, dim=time)
    whole, labels = _blocks(da, block_size, time, boundary, side)
    out = ex.exceedance_counts(whole, threshold, block_size, time_dim=time)
    return _with_quantile(_relabel(out, labels, time), quantile)


def pp_stats(
    da: xr.DataArray,
    quantile: float = 0.98,
    block_size: int = 5,
    statistic: Callable[[np.ndarray], float] = np.mean,
    time: str = "time",
    boundary: str = "trim",
    side: str = "left",
) -> xr.DataArray:
    """Summarize exceedances within each time block.

    Applies ``statistic`` to the subset of values in each block that
    exceed the ``quantile`` threshold.

    Args:
        da: Input DataArray.
        quantile: Quantile used to build the threshold.
        block_size: Size of the time block.
        statistic: Reduction to apply to the exceedances (default
            ``numpy.mean``).
        time: Name of the time dimension.
        boundary, side: As in `block_maxima`.

    Returns:
        DataArray of per-block summary statistics, each block labelled by its
        mean time; NaN where a block has no exceedance.

    Raises:
        ImportError: If the ``extremes`` extra (pyrox-xtreme) is not installed.
    """
    ex = _extraction()
    threshold = ex.quantile_threshold(da, quantile, dim=time)
    whole, labels = _blocks(da, block_size, time, boundary, side)
    out = ex.exceedance_statistic(
        whole, threshold, block_size, statistic=statistic, time_dim=time
    )
    return _with_quantile(_relabel(out, labels, time), quantile)
