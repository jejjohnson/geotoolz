"""Distributional metrics — CRPS, energy distance, Wasserstein-1.

V2.3. These metrics compare full distributions rather than point
estimates:

- :func:`crps_ensemble` for ensemble-vs-deterministic-truth
  (``diagnostix.skill.crps``; a one-member ensemble scores as the absolute
  error).
- :func:`energy_distance` for two-sample distribution comparison
  (pure :mod:`numpy`).
- :func:`wasserstein_1` for 1-D distribution comparison via
  :func:`scipy.stats.wasserstein_distance`.

Member dimension convention follows V2.2: ``ensemble_dim="member"``
(or ``sample_dim_a`` / ``sample_dim_b`` for two-sample metrics).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import xarray as xr
from diagnostix import skill
from scipy.stats import energy_distance as _scipy_energy_distance, wasserstein_distance

from xrops._src.operator import Operator


def _check_member_dim(da: xr.DataArray, dim: str, *, min_size: int = 2) -> None:
    """Require ``dim`` on ``da`` with at least ``min_size`` entries.

    The two-sample distances need two samples per side; CRPS is defined
    for a single member, so it passes ``min_size=1``.
    """
    if dim not in da.dims:
        raise ValueError(
            f"Variable is missing ensemble/sample dim {dim!r}; "
            f"got dims={tuple(da.dims)}."
        )
    if da.sizes[dim] < min_size:
        raise ValueError(
            f"Ensemble/sample dim {dim!r} has size {da.sizes[dim]}; "
            f"need at least {min_size}."
        )


# ---------- CRPS ----------------------------------------------------------


def crps_ensemble(
    ensemble: xr.DataArray,
    ref: xr.DataArray,
    *,
    ensemble_dim: str = "member",
    dims: Sequence[str] | None = None,
    fair: bool = False,
    weights: xr.DataArray | None = None,
) -> xr.DataArray:
    """Continuous Ranked Probability Score (ensemble vs deterministic truth).

    The ensemble estimator of the CRPS of members ``x_1 … x_M`` against a
    reference ``y`` is::

        CRPS = (1/M) Σ_i |x_i - y| - (1/(2 M²)) Σ_i Σ_j |x_i - x_j|

    (``diagnostix.skill.crps``). A single member (``M = 1``) is a point
    forecast: the spread term vanishes and the score is exactly the absolute
    error. A NaN reference or member gives a NaN score.

    Args:
        ensemble: Ensemble forecast DataArray with an ``ensemble_dim`` axis
            of size ≥ 1.
        ref: Deterministic reference DataArray.
        ensemble_dim: Name of the ensemble member dimension. Default
            ``"member"``.
        dims: Optional dims to average over after the per-pixel CRPS
            (e.g. ``("time", "lat", "lon")``), without the missing ones;
            ``None`` keeps full shape.
        fair: Whether to divide by ``M (M − 1)`` in place of ``M²``, so that the
            score does not depend on the number of members (two at least).
        weights: Weight of each pixel in that average, 0 or more.

    Returns:
        The per-pixel CRPS (float64, attrs dropped), averaged over
        ``dims`` when given.

    Raises:
        ValueError: If ``ensemble`` has no ``ensemble_dim`` or it is empty.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> ens = xr.DataArray([[1.0, 4.0]], dims=("member", "x"))
        >>> ref = xr.DataArray([3.0, 2.0], dims=("x",))
        >>> crps_ensemble(ens, ref).values  # one member: |x - y|
        array([2., 2.])
    """
    _check_member_dim(ensemble, ensemble_dim, min_size=2 if fair else 1)
    crps = xr.apply_ufunc(
        lambda x, y: skill.crps(x, y, member_axis=-1, fair=fair),
        ensemble.astype(np.float64),
        ref.astype(np.float64),
        input_core_dims=[[ensemble_dim], []],
        dask="parallelized",
        keep_attrs=False,
        output_dtypes=[np.float64],
        dask_gufunc_kwargs={"allow_rechunk": True},
    )
    if not dims:
        return crps
    if weights is not None:
        return crps.weighted(weights.fillna(0.0)).mean(dim=list(dims))
    return crps.mean(dim=list(dims))


# ---------- Threshold-weighted CRPS ---------------------------------------


def threshold_weighted_crps_ensemble(
    ensemble: xr.DataArray,
    ref: xr.DataArray,
    threshold: float | xr.DataArray,
    *,
    ensemble_dim: str = "member",
    dims: Sequence[str] | None = None,
    fair: bool = True,
) -> xr.DataArray:
    """Threshold-weighted CRPS: the CRPS of the values above a threshold.

    With the weight ``w(z) = 1`` for ``z ≥ t`` and 0 below, the score is
    ``∫ (F(z) − 1[y ≤ z])² w(z) dz``, which equals the CRPS of
    ``max(x, t)`` against ``max(y, t)`` (Gneiting and Ranjan 2011,
    doi:10.1198/jbes.2010.08110). The formula is
    ``diagnostix.skill.threshold_weighted_crps``; this function moves
    ``ensemble_dim`` to the member axis, broadcasts the threshold and
    averages over ``dims``. A threshold below every value gives
    :func:`crps_ensemble`; a case where every member and the reference
    are at or below the threshold scores 0.

    Args:
        ensemble: Ensemble forecast DataArray with an ``ensemble_dim`` axis.
        ref: Deterministic reference DataArray.
        threshold: The threshold ``t``, a number or a DataArray that
            broadcasts against ``ref`` (e.g. one per grid cell).
        ensemble_dim: Name of the ensemble member dimension. Default
            ``"member"``.
        dims: Optional dims to average over after the per-pixel score;
            ``None`` keeps full shape.
        fair: Whether to divide by ``M (M − 1)`` in place of ``M²`` (two
            members at least). Unlike :func:`crps_ensemble`, the default is
            ``True``, as in diagnostix.

    Returns:
        The per-pixel score (float64, attrs dropped), averaged over
        ``dims`` when given.

    Raises:
        ValueError: If ``ensemble`` has no ``ensemble_dim`` or it is too small.

    Example:
        >>> import xarray as xr
        >>> ens = xr.DataArray([[1.0, 4.0], [3.0, 2.0]], dims=("member", "x"))
        >>> ref = xr.DataArray([2.0, 5.0], dims=("x",))
        >>> threshold_weighted_crps_ensemble(ens, ref, 2.5).values
        array([0., 1.])
    """
    _check_member_dim(ensemble, ensemble_dim, min_size=2 if fair else 1)
    if isinstance(threshold, xr.DataArray):
        threshold = threshold.astype(np.float64)
    else:
        threshold = float(threshold)
    score = xr.apply_ufunc(
        lambda x, y, t: skill.threshold_weighted_crps(
            x, y, t, member_axis=-1, fair=fair
        ),
        ensemble.astype(np.float64),
        ref.astype(np.float64),
        threshold,
        input_core_dims=[[ensemble_dim], [], []],
        dask="parallelized",
        keep_attrs=False,
        output_dtypes=[np.float64],
        dask_gufunc_kwargs={"allow_rechunk": True},
    )
    if not dims:
        return score
    return score.mean(dim=list(dims))


# ---------- Two-sample distances ------------------------------------------


def _paired_samples(
    a: xr.DataArray, b: xr.DataArray, sample_dim_a: str, sample_dim_b: str
) -> tuple[np.ndarray, np.ndarray]:
    """``(n, *rest)`` and ``(m, *rest)``, with ``rest`` in the order of ``a``."""
    rest = [d for d in a.dims if d != sample_dim_a]
    if set(rest) != {d for d in b.dims if d != sample_dim_b}:
        raise ValueError(
            "a and b must share their non-sample dims; "
            f"got dims={tuple(a.dims)} and dims={tuple(b.dims)}."
        )
    return (
        a.transpose(sample_dim_a, *rest).values,
        b.transpose(sample_dim_b, *rest).values,
    )


# ---------- Energy distance ----------------------------------------------


def energy_distance(
    a: xr.DataArray,
    b: xr.DataArray,
    *,
    sample_dim_a: str = "member",
    sample_dim_b: str = "member",
    dims: Sequence[str] | None = None,
) -> xr.DataArray:
    """Two-sample energy distance.

    For 1-D samples ``a ∈ R^n`` and ``b ∈ R^m``::

        E(a, b) = 2 * E|A - B| - E|A - A'| - E|B - B'|

    where ``A, A'`` are i.i.d. draws from ``a`` and ``B, B'`` from ``b``.
    The implementation uses pairwise absolute differences along the
    sample dimensions and is **not** vectorised over additional dims.

    This is xrops's NumPy copy, so that xrops runs without JAX; the stack's
    home for the energy distance is ``kernellib.energy_distance``.

    Args:
        a: Sample DataArray with samples along ``sample_dim_a``.
        b: Sample DataArray with samples along ``sample_dim_b``.
        sample_dim_a: Sample dim in ``a``.
        sample_dim_b: Sample dim in ``b``.
        dims: Optional non-sample dims to average over. ``None`` keeps
            the result un-reduced (per-pixel energy distance).
    """
    da_a = a
    da_b = b
    _check_member_dim(da_a, sample_dim_a)
    _check_member_dim(da_b, sample_dim_b)

    arr_a, arr_b = _paired_samples(da_a, da_b, sample_dim_a, sample_dim_b)
    rest_shape = arr_a.shape[1:]

    a_flat = arr_a.reshape(arr_a.shape[0], -1)  # (n, K)
    b_flat = arr_b.reshape(arr_b.shape[0], -1)  # (m, K)

    # Per-pixel via scipy: O((n+m) log(n+m)) per pixel rather than O((n+m)^2).
    # scipy returns the root of E(a, b); its self-distances include the pairs
    # i == j, so E is never negative and is 0 for equal samples.
    energy_flat = np.array(
        [
            _scipy_energy_distance(a_flat[:, k], b_flat[:, k]) ** 2
            for k in range(a_flat.shape[1])
        ]
    )
    energy = energy_flat.reshape(rest_shape) if rest_shape else energy_flat.item()

    rest_dims = tuple(d for d in da_a.dims if d != sample_dim_a)
    coords = {
        name: coord
        for name, coord in da_a.coords.items()
        if set(coord.dims).issubset(set(rest_dims))
    }
    out = xr.DataArray(np.asarray(energy), dims=rest_dims, coords=coords)
    if dims:
        out = out.mean(dim=list(dims))
    return out


# ---------- Wasserstein-1 ------------------------------------------------


def wasserstein_1(
    a: xr.DataArray,
    b: xr.DataArray,
    *,
    sample_dim_a: str = "member",
    sample_dim_b: str = "member",
    dims: Sequence[str] | None = None,
) -> xr.DataArray:
    """1-D Wasserstein (earth-mover's) distance between two sample sets.

    Uses :func:`scipy.stats.wasserstein_distance` along the sample
    dims, at each point of the remaining dims, which both must have.

    Args:
        a: Sample DataArray with samples along ``sample_dim_a``.
        b: Sample DataArray with samples along ``sample_dim_b``.
        sample_dim_a, sample_dim_b: Names of the sample dims.
        dims: Optional non-sample dims to average over.
    """
    da_a = a
    da_b = b
    _check_member_dim(da_a, sample_dim_a)
    _check_member_dim(da_b, sample_dim_b)

    arr_a, arr_b = _paired_samples(da_a, da_b, sample_dim_a, sample_dim_b)
    rest_shape = arr_a.shape[1:]
    a_flat = arr_a.reshape(arr_a.shape[0], -1)
    b_flat = arr_b.reshape(arr_b.shape[0], -1)

    out_flat = np.array(
        [
            wasserstein_distance(a_flat[:, k], b_flat[:, k])
            for k in range(a_flat.shape[1])
        ]
    )
    out_arr = out_flat.reshape(rest_shape) if rest_shape else out_flat.item()

    rest_dims = tuple(d for d in da_a.dims if d != sample_dim_a)
    coords = {
        name: coord
        for name, coord in da_a.coords.items()
        if set(coord.dims).issubset(set(rest_dims))
    }
    out = xr.DataArray(np.asarray(out_arr), dims=rest_dims, coords=coords)
    if dims:
        out = out.mean(dim=list(dims))
    return out


# ---------- Layer-1 -------------------------------------------------------


class _DistributionalOp(Operator):
    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "field"
    lens: ClassVar[str] = "probabilistic"
    _fn: Any = None

    def __init__(
        self,
        variable: str,
        *,
        ensemble_dim: str = "member",
        dims: Sequence[str] | None = None,
    ) -> None:
        self.variable = variable
        self.ensemble_dim = ensemble_dim
        self.dims = None if dims is None else list(dims)

    def get_config(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "ensemble_dim": self.ensemble_dim,
            "dims": None if self.dims is None else list(self.dims),
        }


class CRPS(_DistributionalOp):
    """Two-input CRPS operator.

    Inputs: ``(ds_ensemble, ds_reference)`` where ``ds_ensemble`` has
    an ``ensemble_dim`` axis (one or more members) and ``ds_reference``
    is deterministic. A one-member ensemble scores as the absolute error
    ``|x - y|``; see :func:`crps_ensemble`.
    """

    def _apply(self, ds_ensemble: xr.Dataset, ds_ref: xr.Dataset) -> xr.DataArray:
        return crps_ensemble(
            ds_ensemble[self.variable],
            ds_ref[self.variable],
            ensemble_dim=self.ensemble_dim,
            dims=self.dims,
        )


class ThresholdWeightedCRPS(_DistributionalOp):
    """Two-input threshold-weighted CRPS operator.

    Inputs: ``(ds_ensemble, ds_reference)`` as for :class:`CRPS`. The score
    is that of the values above ``threshold``; see
    :func:`threshold_weighted_crps_ensemble`.

    Args:
        variable: Variable to score.
        threshold: A number, or a DataArray that broadcasts against the
            reference (e.g. one threshold per grid cell).
        ensemble_dim: Name of the ensemble member dimension.
        dims: Optional dims to average over.
        fair: Whether to use the fair (``M (M − 1)``) estimator.
    """

    def __init__(
        self,
        variable: str,
        threshold: float | xr.DataArray,
        *,
        ensemble_dim: str = "member",
        dims: Sequence[str] | None = None,
        fair: bool = True,
    ) -> None:
        super().__init__(variable, ensemble_dim=ensemble_dim, dims=dims)
        self.threshold = threshold
        self.fair = fair

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "threshold": self.threshold,
            "fair": self.fair,
        }

    def _apply(self, ds_ensemble: xr.Dataset, ds_ref: xr.Dataset) -> xr.DataArray:
        return threshold_weighted_crps_ensemble(
            ds_ensemble[self.variable],
            ds_ref[self.variable],
            self.threshold,
            ensemble_dim=self.ensemble_dim,
            dims=self.dims,
            fair=self.fair,
        )


class _TwoSampleOp(Operator):
    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "statistic"
    lens: ClassVar[str] = "probabilistic"
    _fn: Any = None

    def __init__(
        self,
        variable: str,
        *,
        sample_dim_a: str = "member",
        sample_dim_b: str = "member",
        dims: Sequence[str] | None = None,
    ) -> None:
        self.variable = variable
        self.sample_dim_a = sample_dim_a
        self.sample_dim_b = sample_dim_b
        self.dims = None if dims is None else list(dims)

    def get_config(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "sample_dim_a": self.sample_dim_a,
            "sample_dim_b": self.sample_dim_b,
            "dims": None if self.dims is None else list(self.dims),
        }


class EnergyDistance(_TwoSampleOp):
    """Two-sample energy-distance operator."""

    def _apply(self, ds_a: xr.Dataset, ds_b: xr.Dataset) -> xr.DataArray:
        return energy_distance(
            ds_a[self.variable],
            ds_b[self.variable],
            sample_dim_a=self.sample_dim_a,
            sample_dim_b=self.sample_dim_b,
            dims=self.dims,
        )


class Wasserstein1(_TwoSampleOp):
    """1-D Wasserstein-distance operator."""

    def _apply(self, ds_a: xr.Dataset, ds_b: xr.Dataset) -> xr.DataArray:
        return wasserstein_1(
            ds_a[self.variable],
            ds_b[self.variable],
            sample_dim_a=self.sample_dim_a,
            sample_dim_b=self.sample_dim_b,
            dims=self.dims,
        )


__all__ = [
    "CRPS",
    "EnergyDistance",
    "ThresholdWeightedCRPS",
    "Wasserstein1",
    "crps_ensemble",
    "energy_distance",
    "threshold_weighted_crps_ensemble",
    "wasserstein_1",
]
