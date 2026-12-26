"""Probabilistic / ensemble metrics.

V2.2. Member-dimension convention: by default the ensemble axis is
named ``"member"`` and is settable per call via ``ensemble_dim=``.
The scores are ``diagnostix.skill``'s, and a reliable ensemble of any size has
the value that is said of it. A case where a member or the reference is missing
is left out.

Operators:

- :class:`SpreadSkillRatio` — ``ensemble-std / RMSE(ensemble-mean, ref)``
- :class:`RankHistogram` — Talagrand rank histogram
- :class:`EnsembleCoverage` — fraction of references inside the central
  interval of the ensemble
- :class:`ReliabilityCurve` — observed event frequency vs forecast
  probability bin

:func:`gaussian_map_scores` scores a map with its error map, a Gaussian forecast,
in place of an ensemble.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import numpy as np
import xarray as xr
from diagnostix import skill
from jaxtyping import Float

from xrops._src.operator import Operator
from xrops.metrics._src.pixel import _normalize_dim


def _check_ensemble_dim(da: xr.DataArray, dim: str) -> None:
    if dim not in da.dims:
        raise ValueError(
            f"Variable is missing ensemble dim {dim!r}; got dims={tuple(da.dims)}."
        )
    if da.sizes[dim] < 2:
        raise ValueError(
            f"Ensemble dim {dim!r} has size {da.sizes[dim]}; need at least 2."
        )


# ---------- Layer-0 -------------------------------------------------------


def _pooled(
    function: Callable[..., Any],
    ensemble: xr.DataArray,
    ref: xr.DataArray,
    ensemble_dim: str,
    dims: Sequence[str] | None,
    weights: xr.DataArray | None,
) -> xr.DataArray:
    """A number from the complete cases of each ensemble, pooled over ``dims``."""
    _check_ensemble_dim(ensemble, ensemble_dim)
    pooled = [d for d in ensemble.dims if d != ensemble_dim]
    if dims is not None:
        pooled = list(dims)
    case = ensemble.isel({ensemble_dim: 0}, drop=True)
    cases = [ref.broadcast_like(case)]
    if weights is not None:
        cases.append(weights.broadcast_like(case))
    dtype = np.result_type(ensemble.dtype, ref.dtype, np.float32)

    def kernel(x: Any, y: Any, w: Any = None) -> Any:
        complete = (x == x).all(-1) & (y == y)
        axis = tuple(range(-len(pooled), 0))
        out = function(x, y, member_axis=-1, weights=w, valid=complete, axis=axis)
        return out.astype(dtype)

    return xr.apply_ufunc(
        kernel,
        ensemble,
        *cases,
        input_core_dims=[[*pooled, ensemble_dim], *([pooled] * len(cases))],
        dask="parallelized",
        output_dtypes=[dtype],
        dask_gufunc_kwargs={"allow_rechunk": True},
    )


def spread_skill_ratio(
    ensemble: xr.DataArray,
    ref: xr.DataArray,
    *,
    ensemble_dim: str = "member",
    dims: Sequence[str] | None = None,
    weights: xr.DataArray | None = None,
) -> xr.DataArray:
    """``ensemble-std / RMSE(ensemble-mean, reference)``, 1 for a reliable ensemble.

    The mean of E members has an error of its own, so the ratio is multiplied by
    ``sqrt((E + 1) / E)``: it is 1 for a reliable ensemble of any size. Values
    < 1 indicate under-dispersion, > 1 over-dispersion.

    Args:
        ensemble: Ensemble DataArray with an ``ensemble_dim`` axis.
        ref: Deterministic reference DataArray.
        ensemble_dim: Member dim.
        dims: Dims to reduce over (e.g. ``("time", "lat", "lon")``).
            ``None`` reduces over every non-ensemble dim.
        weights: Weight of each case, 0 or more, such as the cell areas.
    """
    return _pooled(
        lambda *args, **kw: skill.spread_skill(*args, **kw).ratio,
        ensemble,
        ref,
        ensemble_dim,
        dims,
        weights,
    )


def rank_histogram(
    ensemble: xr.DataArray,
    ref: xr.DataArray,
    *,
    ensemble_dim: str = "member",
) -> xr.Dataset:
    """Talagrand rank histogram.

    For each forecast/observation pair, the number of ensemble members below
    the observation, in ``[0, n_members]``. An observation that equals members
    is shared evenly over the ranks around them, so the counts are floats. A
    perfectly calibrated ensemble produces a flat histogram.

    Args:
        ensemble: Ensemble forecast DataArray with an ``ensemble_dim`` axis.
        ref: Reference DataArray.
        ensemble_dim: Member dim.

    Returns:
        Dataset with a ``"rank_count"`` variable indexed by ``"rank"``
        (size ``n_members + 1``), over the cases without a missing value.
    """
    _check_ensemble_dim(ensemble, ensemble_dim)
    members = ensemble.transpose(..., ensemble_dim)
    case = members.isel({ensemble_dim: 0}, drop=True)
    x, y = members.values, ref.broadcast_like(case).transpose(*case.dims).values
    complete = np.isfinite(x).all(axis=-1) & np.isfinite(y)
    counts = skill.rank_histogram(x, y, member_axis=-1, valid=complete)
    return xr.Dataset(
        {"rank_count": (("rank",), counts)},
        coords={"rank": np.arange(ensemble.sizes[ensemble_dim] + 1)},
    )


def ensemble_coverage(
    ensemble: xr.DataArray,
    ref: xr.DataArray,
    *,
    level: float = 0.9,
    ensemble_dim: str = "member",
    dims: Sequence[str] | None = None,
    weights: xr.DataArray | None = None,
) -> xr.DataArray:
    """Fraction of reference values inside the central interval of the ensemble.

    The members cut the line into slots of equal probability, and a reference
    counts by the share of its slot in the interval. So a reliable ensemble of
    any size covers ``level`` (``diagnostix.skill.coverage``); the fraction
    between interpolated quantiles is 0.62 at 0.9 for five members.

    Args:
        ensemble: Ensemble forecast DataArray with an ``ensemble_dim`` axis.
        ref: Reference DataArray.
        level: Probability of the interval, in ``(0, 1]``.
        ensemble_dim: Member dim.
        dims: Dims to reduce over. ``None`` reduces over every non-ensemble dim.
        weights: Weight of each case, 0 or more, such as the cell areas.

    Returns:
        The fraction (0..1), without the reduced dims.
    """
    return _pooled(
        lambda *args, **kw: skill.coverage(*args, level=level, **kw),
        ensemble,
        ref,
        ensemble_dim,
        dims,
        weights,
    )


def reliability_curve(
    probability: xr.DataArray,
    event: xr.DataArray,
    *,
    probability_bins: Float[np.ndarray, "edges"] | None = None,
) -> xr.Dataset:
    """Reliability diagram coordinates.

    Bins the forecast probability of an event and reports the
    observed frequency of the event within each bin. A perfectly
    calibrated forecast lies on the identity line.

    Args:
        probability: DataArray of forecast probabilities in ``[0, 1]``.
        event: DataArray of 0/1 event indicators on the same grid.
        probability_bins: Bin edges in ``[0, 1]``, ascending. Defaults to
            ``np.linspace(0, 1, 11)`` (10 bins). A probability outside them is
            in no bin.

    Returns:
        Dataset with ``forecast_probability``, ``observed_frequency``,
        and ``count`` variables indexed by ``probability_bin``.
    """
    bins = (
        np.linspace(0.0, 1.0, 11)
        if probability_bins is None
        else np.asarray(probability_bins)
    )
    p = np.asarray(probability.values, dtype=float)
    o = np.asarray(event.values, dtype=float)
    valid = np.isfinite(p) & np.isfinite(o)
    out = skill.reliability(p, o, edges=bins, valid=valid)
    centers = 0.5 * (bins[:-1] + bins[1:])
    return xr.Dataset(
        {
            "forecast_probability": (("probability_bin",), out.mean_probability),
            "observed_frequency": (("probability_bin",), out.observed_frequency),
            "count": (("probability_bin",), np.rint(out.weight).astype(np.int64)),
        },
        coords={"probability_bin": centers},
    )


#: A squared unit: ``m2``, ``cm^2``, ``m**2``, ``m²``, ``(m)^2``, ``metre2``.
_SQUARED_UNIT = re.compile(r"\s*\(?[a-z]+\)?\s*((\^|\*\*)?\s*2|²)\s*", re.IGNORECASE)


def _check_std(std: xr.DataArray, name: str) -> None:
    units = str(std.attrs.get("units", ""))
    if _SQUARED_UNIT.fullmatch(units):
        raise ValueError(
            f"{name!r} has units {units!r}, a variance; pass its square root."
        )
    if bool((std < 0.0).any()):
        raise ValueError(f"{name!r} has negative values; pass standard deviations.")


def gaussian_map_scores(
    mean: xr.DataArray,
    std: xr.DataArray,
    ref: xr.DataArray,
    *,
    noise_std: float | xr.DataArray,
    levels: Sequence[float] = (0.5, 0.9),
    dim: str | Sequence[str] | None = None,
    pit_bins: int = 10,
) -> xr.Dataset:
    """Whether the error bars of a map are honest, against observations of it.

    Optimal interpolation, a Gaussian process or a Kalman filter gives a map μ and
    a map of its standard deviation σ_map. Its forecast of an observation y with
    noise σ_noise is Gaussian, with mean μ and spread

        σ = √(σ_map² + σ_noise²)

    and the scores compare y with that forecast
    (``diagnostix.skill.crps_gaussian``, ``coverage_gaussian``, ``pit_gaussian``).

    Points along a satellite pass are not independent, so a coverage is less
    certain than its ``count`` suggests, and none comes with an error bar.

    Args:
        mean: The map μ at the observations, for example from
            :func:`xrops.interpolate.along_track`.
        std: The standard deviation σ_map of the map, in the unit of ``mean``. Some
            products hold the variance: take its square root first.
        ref: The observations y, in the unit of ``mean``. The maps have its dims, and
            can have more, such as one row per method.
        noise_std: The standard deviation σ_noise of the observations, in the unit
            of ``mean``. It has no default, because an honest map looks
            overconfident against a noisy track whose noise is left out. It is 0
            against a simulated truth.
        levels: The probabilities of the central intervals, each in ``(0, 1]``.
        dim: Dims to pool over. ``None`` pools over every dim.
        pit_bins: Number of equal bins of the histogram over ``[0, 1]``.

    Returns:
        Dataset, without the pooled dims, with:

        - ``crps``: the mean continuous ranked probability score, in the unit of
          ``mean``, 0 for a perfect forecast. It rewards accuracy and honesty.
        - ``coverage`` (level): the share of y inside the central interval of each
          level. It is the level for honest error bars and less for ones that are
          too small.
        - ``spread_ratio``: ``RMS(σ) / RMS(y - μ)``, 1 for honest error bars and
          less than 1 for ones that are too small.
        - ``pit_histogram`` (pit_bin): the share of p = Φ((y - μ) / σ) in each bin,
          on the bin centres. It is flat for honest error bars and U-shaped for
          ones that are too small.
        - ``count``: how many observations were scored.

        A point where any input is NaN or infinite is left out of every score. The
        scores of no points are NaN. Dask arrays are computed.

    Raises:
        ValueError: If a standard deviation is negative or has the unit of a variance
            (``m2``, ``m^2``), if the coordinates differ, if a map lacks a dim of
            ``ref``, if ``dim`` is not a dim of the inputs, if a dim that is left is
            named ``level`` or ``pit_bin``, if a level is not in ``(0, 1]``, or if
            ``pit_bins`` is less than 1.

    References:
        Gneiting and Raftery (2007), Strictly proper scoring rules, prediction, and
        estimation, Journal of the American Statistical Association 102, 359-378.
        https://doi.org/10.1198/016214506000001437

    Examples:
        >>> import numpy as np
        >>> import xarray as xr
        >>> rng = np.random.default_rng(0)
        >>> truth = xr.DataArray(rng.normal(size=20_000), dims="points")
        >>> error = xr.DataArray(rng.normal(0.0, 0.1, size=20_000), dims="points")
        >>> std = xr.full_like(truth, 0.05)  # half the size of the errors
        >>> out = gaussian_map_scores(truth + error, std, truth, noise_std=0.0)
        >>> round(float(out["spread_ratio"]), 1)
        0.5
        >>> round(float(out["coverage"].sel(level=0.9)), 1)  # not 0.9
        0.6
    """
    if pit_bins < 1:
        raise ValueError(f"'pit_bins' must be at least 1, got {pit_bins}.")
    inputs = (mean, std, ref, xr.DataArray(noise_std))
    fields = xr.align(*(field.compute() for field in inputs), join="exact")
    for name, field in (("mean", fields[0]), ("std", fields[1])):
        if not set(fields[2].dims) <= set(field.dims):
            raise ValueError(
                f"{name!r} has dims {field.dims}, without those of 'ref', "
                f"{fields[2].dims}."
            )
    if not set(fields[3].dims) <= {*fields[0].dims, *fields[1].dims}:
        raise ValueError(f"'noise_std' has dims {fields[3].dims} that no map has.")
    # small integers would wrap when squared or subtracted
    mu, sigma_map, y, sigma_noise = xr.broadcast(
        *(field.astype(np.result_type(field.dtype, np.float32)) for field in fields)
    )
    _check_std(sigma_map, "std")
    _check_std(sigma_noise, "noise_std")
    dims = list(mu.dims) if dim is None else _normalize_dim(dim)
    if missing := [d for d in dims if d not in mu.dims]:
        raise ValueError(f"'dim' {missing} not in the inputs' dims {tuple(mu.dims)}.")

    if taken := {"level", "pit_bin"} & (set(mu.dims) - set(dims)):
        raise ValueError(
            f"the inputs have a dim {sorted(taken)} that the scores use: rename it, "
            "for example to 'pressure'."
        )

    # nor can a coordinate have those names, such as the pressure of one map
    mu, sigma_map, y, sigma_noise = (
        field.drop_vars(["level", "pit_bin"], errors="ignore")
        for field in (mu, sigma_map, y, sigma_noise)
    )

    error = y - mu
    spread = (sigma_map**2 + sigma_noise**2) ** 0.5
    valid = np.isfinite(error) & np.isfinite(spread)
    count = valid.sum(dims)

    def pooled(kernel: Callable[..., Any], *names: str) -> xr.DataArray:
        return xr.apply_ufunc(
            kernel,
            mu.where(valid, 0.0),
            spread.where(valid, 1.0),
            y.where(valid, 0.0),
            valid,
            input_core_dims=[dims] * 4,
            output_core_dims=[names],
            # a pooled dim can have the name of a new one, at another size
            exclude_dims=set(dims),
        )

    axis = tuple(range(-len(dims), 0))

    def coverage(m: Any, s: Any, o: Any, ok: Any) -> Any:
        return np.stack(
            [
                skill.coverage_gaussian(m, s, o, level=p, valid=ok, axis=axis)
                for p in levels
            ],
            axis=-1,
        )

    def histogram(m: Any, s: Any, o: Any, ok: Any) -> Any:
        pit = skill.pit_gaussian(m, s, o)
        # p = 1 belongs to the last bin
        bins = np.minimum((pit * pit_bins).astype(int), pit_bins - 1)
        return np.stack(
            [((bins == b) & ok).sum(axis=axis) for b in range(pit_bins)], axis=-1
        )

    crps = pooled(
        lambda m, s, o, ok: np.where(ok, skill.crps_gaussian(m, s, o), 0.0).sum(axis)
    )
    n = count.where(count > 0)
    out = xr.Dataset(
        {
            "crps": crps / n,
            "coverage": pooled(coverage, "level"),
            "spread_ratio": np.sqrt(
                (spread**2).where(valid).mean(dims) / (error**2).where(valid).mean(dims)
            ),
            "pit_histogram": pooled(histogram, "pit_bin") / n,
            "count": count,
        },
        coords={
            "level": np.asarray(levels, dtype=float),
            "pit_bin": (np.arange(pit_bins) + 0.5) / pit_bins,
        },
    )
    if "units" in mean.attrs:
        out["crps"].attrs["units"] = mean.attrs["units"]
    return out


# ---------- Layer-1 -------------------------------------------------------


class _ProbabilisticOp(Operator):
    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "field"
    lens: ClassVar[str] = "probabilistic"

    def __init__(
        self,
        variable: str,
        *,
        ensemble_dim: str = "member",
    ) -> None:
        self.variable = variable
        self.ensemble_dim = ensemble_dim

    def get_config(self) -> dict[str, Any]:
        return {"variable": self.variable, "ensemble_dim": self.ensemble_dim}


class SpreadSkillRatio(_ProbabilisticOp):
    """``SpreadSkillRatio(variable, ensemble_dim, dims)``."""

    def __init__(
        self,
        variable: str,
        *,
        ensemble_dim: str = "member",
        dims: Sequence[str] | None = None,
    ) -> None:
        super().__init__(variable, ensemble_dim=ensemble_dim)
        self.dims = None if dims is None else list(dims)

    def _apply(self, ds_ensemble: xr.Dataset, ds_ref: xr.Dataset) -> xr.DataArray:
        return spread_skill_ratio(
            ds_ensemble[self.variable],
            ds_ref[self.variable],
            ensemble_dim=self.ensemble_dim,
            dims=self.dims,
        )

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg["dims"] = None if self.dims is None else list(self.dims)
        return cfg


class RankHistogram(_ProbabilisticOp):
    """Talagrand rank histogram."""

    def _apply(self, ds_ensemble: xr.Dataset, ds_ref: xr.Dataset) -> xr.Dataset:
        return rank_histogram(
            ds_ensemble[self.variable],
            ds_ref[self.variable],
            ensemble_dim=self.ensemble_dim,
        )


class EnsembleCoverage(_ProbabilisticOp):
    """Fraction of references inside the central ``level`` of the ensemble."""

    def __init__(
        self,
        variable: str,
        *,
        level: float = 0.9,
        ensemble_dim: str = "member",
        dims: Sequence[str] | None = None,
    ) -> None:
        super().__init__(variable, ensemble_dim=ensemble_dim)
        self.level = float(level)
        self.dims = None if dims is None else list(dims)

    def _apply(self, ds_ensemble: xr.Dataset, ds_ref: xr.Dataset) -> xr.DataArray:
        return ensemble_coverage(
            ds_ensemble[self.variable],
            ds_ref[self.variable],
            level=self.level,
            ensemble_dim=self.ensemble_dim,
            dims=self.dims,
        )

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg["level"] = self.level
        cfg["dims"] = None if self.dims is None else list(self.dims)
        return cfg


class ReliabilityCurve(Operator):
    """Reliability-diagram operator (probability vs event)."""

    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "field"
    lens: ClassVar[str] = "probabilistic"

    def __init__(
        self,
        variable: str,
        *,
        probability_bins: Float[np.ndarray, "edges"] | None = None,
    ) -> None:
        self.variable = variable
        self.probability_bins = (
            None if probability_bins is None else np.asarray(probability_bins)
        )

    def _apply(self, ds_probability: xr.Dataset, ds_event: xr.Dataset) -> xr.Dataset:
        return reliability_curve(
            ds_probability[self.variable],
            ds_event[self.variable],
            probability_bins=self.probability_bins,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "probability_bins": (
                None
                if self.probability_bins is None
                else self.probability_bins.tolist()
            ),
        }


__all__ = [
    "EnsembleCoverage",
    "RankHistogram",
    "ReliabilityCurve",
    "SpreadSkillRatio",
    "ensemble_coverage",
    "gaussian_map_scores",
    "rank_histogram",
    "reliability_curve",
    "spread_skill_ratio",
]
