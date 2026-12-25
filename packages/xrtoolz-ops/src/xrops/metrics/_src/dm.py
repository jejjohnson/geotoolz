"""Diebold–Mariano predictive-accuracy test."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr
from diagnostix import skill
from jaxtyping import Float
from numpy.typing import ArrayLike
from scipy import stats

from xrops._src.operator import Operator
from xrops.metrics._src.along_track import MAX_GAP, track_values
from xrops.metrics._src.residuals import bin_of
from xrops.metrics._src.segmented_psd import gap_indices


_ALTERNATIVES = {"two-sided", "less", "greater"}


def dm_test(
    errors_a: xr.DataArray,
    errors_b: xr.DataArray,
    *,
    dim: str | Sequence[str] | None = None,
    h: int = 1,
    alternative: str = "two-sided",
    power: float = 2.0,
    hln_correction: bool = True,
) -> xr.Dataset:
    """Test equal predictive accuracy for two paired *error* sequences.

    The inputs are raw forecast errors (residuals); the loss function
    is ``|e|**power`` (defaults to squared error). Pass raw errors —
    do not pre-square or pre-abs them, or the transform will be
    applied twice.

    Args:
        errors_a: Forecast errors of method A.
        errors_b: Forecast errors of method B, paired with ``errors_a``.
        dim: Dimension(s) over which to compute the test. When ``None``
            (default), the full array is flattened and a single scalar
            statistic / p-value pair is returned. When given, the test
            is computed independently along ``dim`` and broadcast over
            the remaining dimensions.
        h: Forecast horizon: the errors of an ``h``-step forecast are
            correlated up to lag ``h - 1``, and their autocovariances up to it
            are summed with a weight of one (``diagnostix.skill``). A missing
            pair is dropped for ``h = 1``, and makes the result NaN otherwise.
        alternative: ``"two-sided"``, ``"less"``, or ``"greater"``.
        power: Loss exponent applied to ``|e|``.
        hln_correction: Apply the Harvey–Leybourne–Newbold small-sample
            correction and use the Student-t reference distribution.

    Returns:
        Dataset with ``statistic`` and ``p_value`` variables. Both are
        scalars when ``dim`` is ``None``, otherwise DataArrays over the
        non-reduced dimensions. NaN where the loss differences are all the same,
        or their long-run variance is estimated as negative.
    """
    if h < 1:
        raise ValueError("h must be at least 1.")
    if alternative not in _ALTERNATIVES:
        raise ValueError("alternative must be 'two-sided', 'less', or 'greater'.")

    if dim is None:
        # Flatten everything to a single paired sequence. Align first so
        # mismatched coordinate labels or dimension orders are caught (or
        # reconciled) by xarray rather than silently paired positionally.
        aligned_a, aligned_b = xr.align(errors_a, errors_b, join="exact")
        aligned_b = aligned_b.transpose(*aligned_a.dims)
        stat, p_value = _dm_stat_pvalue(
            aligned_a.values,
            aligned_b.values,
            h=h,
            alternative=alternative,
            power=power,
            hln_correction=hln_correction,
        )
        return xr.Dataset({"statistic": stat, "p_value": p_value})

    core = [dim] if isinstance(dim, str) else list(dim)
    stat, p_value = xr.apply_ufunc(
        _dm_stat_pvalue,
        errors_a,
        errors_b,
        input_core_dims=[core, core],
        output_core_dims=[[], []],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float, float],
        dask_gufunc_kwargs={"allow_rechunk": True},
        kwargs={
            "h": h,
            "alternative": alternative,
            "power": power,
            "hln_correction": hln_correction,
        },
    )
    return xr.Dataset({"statistic": stat, "p_value": p_value})


def compare_methods_by_box(
    errors_a: xr.DataArray,
    errors_b: xr.DataArray,
    *,
    lon_bins: ArrayLike,
    lat_bins: ArrayLike,
    max_gap: pd.Timedelta = MAX_GAP,
    min_points: int = 3,
    min_passes: int = 10,
    h: int = 1,
    correction: Literal["bonferroni", "holm", "fdr_bh"] | None = "fdr_bh",
    time: str = "time",
    lon: str = "lon",
    lat: str = "lat",
    dim: str = "points",
) -> xr.Dataset:
    """Where one map is better than another along a track, box by box.

    A satellite samples every 7 km and the errors of a map stay alike over 50 to
    100 km, so the points of one pass are not independent: a test that counts
    each of them calls two equal methods different in about half of the boxes. Here
    each pass k through a box gives one number, the difference of the mean squared
    errors of its points::

        δₖ = ⟨e_A²⟩ₖ − ⟨e_B²⟩ₖ

    and :func:`dm_test` asks whether their mean is zero. Every pass counts the
    same, however many points it has in the box.

    Args:
        errors_a: Errors of method A at the points of the track [m], not squared.
        errors_b: Errors of method B at the same points [m].
        lon_bins: Edges of the boxes, in the convention of the longitudes
            [degrees].
        lat_bins: Edges of the boxes [degrees].
        max_gap: A pass is a run of samples no further apart in time. One that
            crosses several boxes gives a number to each.
        min_points: A pass with fewer points in a box is left out of it.
        min_passes: A box with fewer passes is not tested.
        h: How many passes in a row can be alike: autocovariances up to ``h − 1``
            passes are summed. 1 takes the passes as independent, though those of
            a few days apart can still see the same eddy.
        correction: How the p-values are adjusted for the number of boxes tested
            (:func:`diagnostix.skill.adjust_pvalues`), or ``None``. By default the
            false discovery rate is bounded.
        time: Name of the ``datetime64`` coordinate of the points.
        lon: Name of their longitudes.
        lat: Name of their latitudes.
        dim: The dim of the points.

    Returns:
        Dataset over ``(lat_bin, lon_bin)``, the centres of the boxes:
        ``loss_difference`` (the mean of δₖ [m²], negative where A is better),
        ``statistic``, ``p_value`` (two-sided), ``p_adjusted`` and ``n_passes``.
        All but the last are NaN in a box that is not tested.

    Raises:
        ValueError: If the two are not 1-D on ``dim`` with the same points, or a
            coordinate is missing.

    References:
        Diebold and Mariano (1995), Comparing predictive accuracy, Journal of
        Business & Economic Statistics 13, 253–263.

    Examples:
        ```pycon
        >>> compare_methods_by_box(
        ...     map_a - track,
        ...     map_b - track,
        ...     lon_bins=np.arange(295, 306),
        ...     lat_bins=np.arange(33, 44),
        ... )
        ```
    """
    (a, b), (times, lons, lats) = track_values(
        errors_a, errors_b, dim=dim, coords=(time, lon, lat)
    )
    # a point without an error still belongs to its pass
    gaps = gap_indices(times, pd.to_timedelta(max_gap).to_timedelta64())
    of_pass = np.searchsorted(gaps, np.arange(times.size))
    edges = [np.asarray(bins, dtype=float) for bins in (lat_bins, lon_bins)]
    row, column = (
        bin_of(values, bins) for values, bins in zip((lats, lons), edges, strict=True)
    )
    shape = (edges[0].size - 1, edges[1].size - 1)
    known = np.isfinite(a) & np.isfinite(b) & (row >= 0) & (column >= 0)
    of_box = row * shape[1] + column

    # --- one loss per method, pass and box ---
    (boxes, _), group, count = np.unique(
        np.stack([of_box[known], of_pass[known]]),
        axis=1,
        return_inverse=True,
        return_counts=True,
    )
    loss_a, loss_b = (
        np.bincount(group.ravel(), weights=e[known] ** 2, minlength=count.size) / count
        for e in (a, b)
    )
    enough = count >= min_points
    boxes, loss_a, loss_b = boxes[enough], loss_a[enough], loss_b[enough]

    # --- one test per box ---
    n_passes = np.bincount(boxes, minlength=shape[0] * shape[1])
    difference, statistic, p_value = np.full((3, n_passes.size), np.nan)
    for box in np.flatnonzero(n_passes >= max(min_passes, h + 1)):
        # the passes of a box are in time order, as np.unique sorts them
        inside = boxes == box
        difference[box] = np.mean(loss_a[inside] - loss_b[inside])
        # dm_test squares: it takes the root mean square error of each pass
        statistic[box], p_value[box] = _dm_stat_pvalue(
            np.sqrt(loss_a[inside]),
            np.sqrt(loss_b[inside]),
            h=h,
            alternative="two-sided",
            power=2.0,
            hln_correction=True,
        )
    p_adjusted = p_value.copy()
    tested = np.isfinite(p_value)
    if correction is not None and tested.any():
        p_adjusted[tested] = skill.adjust_pvalues(p_value[tested], method=correction)

    dims = ("lat_bin", "lon_bin")
    units = {"loss_difference": "m2"}
    fields = {
        "loss_difference": difference,
        "statistic": statistic,
        "p_value": p_value,
        "p_adjusted": p_adjusted,
        "n_passes": n_passes,
    }
    return xr.Dataset(
        {
            name: (dims, values.reshape(shape), {"units": units.get(name, "1")})
            for name, values in fields.items()
        },
        coords={
            name: 0.5 * (bins[:-1] + bins[1:])
            for name, bins in zip(dims, edges, strict=True)
        },
    )


def _dm_stat_pvalue(
    errors_a: Float[np.ndarray, "*shape"],
    errors_b: Float[np.ndarray, "*shape"],
    *,
    h: int,
    alternative: str,
    power: float,
    hln_correction: bool,
) -> tuple[float, float]:
    """Diebold–Mariano statistic / p-value for one paired error vector."""
    a = np.asarray(errors_a, dtype=float)
    b = np.asarray(errors_b, dtype=float)

    a, b = a.ravel(), b.ravel()
    if h == 1:
        # only a forecast of one step has errors that are not h apart
        paired = np.isfinite(a) & np.isfinite(b)
        a, b = a[paired], b[paired]
    if a.size <= h:
        raise ValueError("dm_test requires more finite paired samples than h.")
    out = skill.diebold_mariano(a, b, horizon=h, power=power, correction=hln_correction)
    distribution = stats.t(df=out.degrees_of_freedom) if hln_correction else stats.norm
    statistic = float(out.statistic)
    return statistic, _p_value(statistic, alternative, distribution=distribution)


def _p_value(stat: float, alternative: str, *, distribution) -> float:
    if alternative == "two-sided":
        return float(2.0 * distribution.sf(abs(stat)))
    if alternative == "greater":
        return float(distribution.sf(stat))
    return float(distribution.cdf(stat))


class DieboldMariano(Operator):
    """Layer-1 Diebold–Mariano test on a forecast-error variable.

    Selects ``variable`` from two input Datasets of forecast *errors*
    (residuals) and runs :func:`dm_test`, returning a Dataset with
    ``statistic`` and ``p_value``.

    Args:
        variable: Error variable to select from each input Dataset.
        dim: Dimension(s) to reduce. ``None`` flattens the full array.
        h: Forecast horizon.
        alternative: ``"two-sided"``, ``"less"``, or ``"greater"``.
        power: Loss exponent applied to ``|e|``.
        hln_correction: Apply the Harvey–Leybourne–Newbold correction.

    Example:
        ```pycon
        >>> op = DieboldMariano("error", dim="time")
        >>> result = op(ds_errors_a, ds_errors_b)
        >>> result["statistic"], result["p_value"]
        ```
    """

    def __init__(
        self,
        variable: str,
        *,
        dim: str | Sequence[str] | None = None,
        h: int = 1,
        alternative: str = "two-sided",
        power: float = 2.0,
        hln_correction: bool = True,
    ) -> None:
        self.variable = variable
        self.dim = dim
        self.h = h
        self.alternative = alternative
        self.power = power
        self.hln_correction = hln_correction

    def _apply(self, ds_a: xr.Dataset, ds_b: xr.Dataset) -> xr.Dataset:
        return dm_test(
            ds_a[self.variable],
            ds_b[self.variable],
            dim=self.dim,
            h=self.h,
            alternative=self.alternative,
            power=self.power,
            hln_correction=self.hln_correction,
        )

    def get_config(self) -> dict[str, Any]:
        if self.dim is None or isinstance(self.dim, str):
            dim = self.dim
        else:
            dim = list(self.dim)
        return {
            "variable": self.variable,
            "dim": dim,
            "h": self.h,
            "alternative": self.alternative,
            "power": self.power,
            "hln_correction": self.hln_correction,
        }


__all__ = ["DieboldMariano", "compare_methods_by_box", "dm_test"]
