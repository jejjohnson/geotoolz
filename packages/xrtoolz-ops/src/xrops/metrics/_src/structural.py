"""Structural metrics — SSIM, gradient/phase displacement.

V2.1. Diagnose geometry, gradient, and phase rather than pointwise
differences. Intended for cases where features are roughly correct
but slightly displaced — e.g. an SSH eddy 20 km off the reference
location.

Operators:

- :class:`SSIM` — structural similarity index via :mod:`scikit-image`.
- :class:`GradientDifference` — RMS difference of finite-difference
  gradients along ``dims``.
- :class:`PhaseShiftError` — best-aligned shift between prediction
  and reference via cross-correlation; supports periodic wrap.
- :class:`CentroidDisplacement` — distance between matched object
  centroids in two labelled object datasets.

The gradient difference and the phase shift are ``diagnostix.skill``'s
(``gradient_difference``, ``phase_shift_error``); this module keeps the dims,
the coordinates and the NaN-skipping of xrops.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import xarray as xr
from diagnostix import skill
from jaxtyping import Float, Int
from numpy.typing import NDArray

from xrops._src.operator import Operator
from xrops.utils._src.optional_imports import _require_optional


def _require_structural_similarity():
    metrics_mod = _require_optional(
        "skimage.metrics",
        extra="image",
        feature="ssim",
        package="scikit-image",
    )
    return metrics_mod.structural_similarity


def _normalize_dims(dims: str | Sequence[str]) -> list[str]:
    return [dims] if isinstance(dims, str) else list(dims)


# ---------- SSIM ----------------------------------------------------------


def ssim(
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    dims: str | Sequence[str],
    window: int | None = None,
) -> xr.DataArray:
    """Structural similarity index over ``dims`` per leading-dim slice.

    Args:
        pred: Prediction DataArray.
        ref: Reference DataArray.
        dims: One or two image dims (e.g. ``("lat", "lon")``).
        window: Optional :func:`skimage.metrics.structural_similarity`
            ``win_size`` override.

    Returns:
        Per-non-image-slice SSIM as a :class:`xr.DataArray` reduced
        over ``dims``.
    """
    core = _normalize_dims(dims)
    rest = [d for d in pred.dims if d not in core]

    p = pred.transpose(*rest, *core).values
    r = ref.transpose(*rest, *core).values
    rest_shape = p.shape[: len(rest)]
    img_shape = p.shape[len(rest) :]
    p_flat = p.reshape(-1, *img_shape)
    r_flat = r.reshape(-1, *img_shape)
    structural_similarity = _require_structural_similarity()

    base_kw: dict[str, Any] = {}
    if window is not None:
        base_kw["win_size"] = window

    def _ssim_slice(
        p_slc: Float[np.ndarray, "*image"],
        r_slc: Float[np.ndarray, "*image"],
    ) -> float:
        # Compute data_range per-slice; if the reference is constant or
        # all-NaN the standard formula collapses to 1.0 (perfect match
        # iff the prediction matches; otherwise no meaningful structural
        # comparison and we fall back to the equality test).
        ref_max = np.nanmax(r_slc)
        ref_min = np.nanmin(r_slc)
        rng = float(ref_max - ref_min) if np.isfinite(ref_max - ref_min) else 0.0
        if rng <= 0.0:
            return 1.0 if np.allclose(p_slc, r_slc, equal_nan=True) else 0.0
        return float(structural_similarity(p_slc, r_slc, data_range=rng, **base_kw))

    out = np.array([_ssim_slice(p_flat[i], r_flat[i]) for i in range(p_flat.shape[0])])
    out = out.reshape(rest_shape) if rest_shape else float(out.item())
    coords = {
        name: coord
        for name, coord in pred.coords.items()
        if set(coord.dims).issubset(set(rest))
    }
    return xr.DataArray(np.asarray(out), dims=tuple(rest), coords=coords)


# ---------- Gradient difference ------------------------------------------


def _positions(da: xr.DataArray, dim: str) -> NDArray[np.floating] | float:
    """The positions along ``dim`` that ``DataArray.differentiate`` uses."""
    if dim not in da.coords:
        return 1.0
    values = np.asarray(da[dim].values)
    if values.dtype.kind in "mM":
        # As xarray: the offset from the earliest value, in the dtype's unit.
        return (values - values.min()).astype(np.float64)
    return values.astype(np.float64)


def gradient_difference(
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    dims: str | Sequence[str],
) -> xr.DataArray:
    """RMS of the finite-difference gradient discrepancy.

    Computed as ``sqrt(<sum_d (∂_d pred - ∂_d ref)^2>)`` averaged
    over ``dims``. Constant offsets cancel; pure shifts contribute
    only at the boundary of the field of view.

    The score is ``diagnostix.skill.gradient_difference`` on the coordinates
    of ``dims``. A NaN is skipped in the mean, so a field with a NaN takes
    the xarray path that skips it (diagnostix gives NaN).
    """
    core = _normalize_dims(dims)
    pred, ref = xr.align(pred, ref, join="inner")
    if bool(pred.isnull().any()) or bool(ref.isnull().any()):
        sq = xr.zeros_like(pred, dtype=np.float64)
        for d in core:
            sq = sq + (pred.differentiate(d) - ref.differentiate(d)) ** 2
        return sq.mean(dim=core) ** 0.5
    spacing = [_positions(pred, d) for d in core]
    axes = tuple(range(-len(core), 0))
    score = xr.apply_ufunc(
        lambda p, r: skill.gradient_difference(p, r, axes=axes, spacing=spacing),
        pred.astype(np.float64),
        ref.astype(np.float64),
        input_core_dims=[core, core],
        join="inner",
        dask="allowed",
    )
    # As xarray's arithmetic: the name survives only if both share it.
    return score.rename(pred.name if pred.name == ref.name else None)


# ---------- Phase shift error --------------------------------------------


def phase_shift_error(
    pred: xr.DataArray,
    ref: xr.DataArray,
    *,
    dims: str | Sequence[str],
    periodic: bool = False,
) -> xr.Dataset:
    """Estimate the integer-pixel shift that best aligns pred with ref.

    Uses the FFT-based cross-correlation peak
    (``diagnostix.skill.phase_shift_error``). Returns one shift per
    image dim plus the residual RMSE after applying that shift; a NaN is
    skipped in the residual.

    Args:
        pred: Prediction DataArray.
        ref: Reference DataArray.
        dims: Image dims (1-D or 2-D supported).
        periodic: When True, treat ``dims`` as periodic (longitude
            wrap). When False the search is still circular but the
            shift is reported in ``[-N/2, N/2)``; large shifts in
            non-periodic data should be interpreted with care.

    Returns:
        Dataset with one ``"shift_<dim>"`` variable per image dim and
        a ``"residual_rmse"`` variable.
    """
    core = _normalize_dims(dims)
    if len(core) not in (1, 2):
        raise ValueError("phase_shift_error supports 1-D or 2-D image dims only.")
    rest = [d for d in pred.dims if d not in core]
    p = np.asarray(pred.transpose(*rest, *core).values, dtype=np.float64)
    r = np.asarray(ref.transpose(*rest, *core).values, dtype=np.float64)
    axes = tuple(range(-len(core), 0))
    result = skill.phase_shift_error(p, r, axes=axes, periodic=periodic)
    shifts = np.asarray(result.shift)
    residual = np.asarray(result.residual_rmse)
    if np.isnan(p).any() or np.isnan(r).any():
        # diagnostix gives NaN; xrops skips the NaN in the residual.
        residual = _nan_skipping_residual(p, r, shifts, len(core))

    rest_dims = tuple(rest)
    coords = {
        name: coord
        for name, coord in pred.coords.items()
        if set(coord.dims).issubset(set(rest_dims))
    }
    out = xr.Dataset(coords=coords)
    for ax, d in enumerate(core):
        out[f"shift_{d}"] = xr.DataArray(shifts[..., ax], dims=rest_dims)
    out["residual_rmse"] = xr.DataArray(residual, dims=rest_dims)
    return out


def _nan_skipping_residual(
    p: Float[np.ndarray, "*rest *image"],
    r: Float[np.ndarray, "*rest *image"],
    shifts: Int[np.ndarray, "*rest axis"],
    k: int,
) -> Float[np.ndarray, "*rest"]:
    """The RMSE of pred moved back by its shift, NaN skipped, per slice."""
    rest_shape = p.shape[: p.ndim - k]
    p_flat = p.reshape(-1, *p.shape[p.ndim - k :])
    r_flat = r.reshape(p_flat.shape)
    s_flat = shifts.reshape(-1, k)
    residual = np.empty(p_flat.shape[0])
    for i in range(p_flat.shape[0]):
        aligned = np.roll(
            p_flat[i], shift=tuple(-int(s) for s in s_flat[i]), axis=tuple(range(k))
        )
        residual[i] = np.sqrt(np.nanmean((aligned - r_flat[i]) ** 2))
    return residual.reshape(rest_shape)


# ---------- Centroid displacement ----------------------------------------


def centroid_displacement(
    objects_pred: xr.Dataset,
    objects_ref: xr.Dataset,
    *,
    dims: tuple[str, str] = ("lat", "lon"),
) -> xr.Dataset:
    """Distance between paired object centroids.

    Inputs are labelled-object datasets each carrying a single
    integer-labelled :class:`xr.DataArray` (one variable, ``label``
    field; 0 = background). Pairing is done by label id: label
    ``k > 0`` in ``objects_pred`` is paired with label ``k`` in
    ``objects_ref`` if both exist.

    Args:
        objects_pred: Dataset with a ``"label"`` variable (integer).
        objects_ref: Same shape & dims, ``"label"`` variable.
        dims: Pair of physical dims used to compute centroids
            (default ``("lat", "lon")``).

    Returns:
        Dataset indexed by ``"object"`` with
        ``("displacement_lat", "displacement_lon", "distance",
        "object_id")``. Pairs missing in one side are dropped.
    """
    if len(dims) != 2:
        raise ValueError("centroid_displacement requires two physical dims.")
    if "label" not in objects_pred.data_vars or "label" not in objects_ref.data_vars:
        raise ValueError(
            "Inputs must each carry a 'label' integer DataArray; got "
            f"pred={list(objects_pred.data_vars)}, ref={list(objects_ref.data_vars)}."
        )
    for d in dims:
        if d not in objects_pred["label"].dims or d not in objects_ref["label"].dims:
            raise ValueError(
                f"label DataArrays must carry both dims {dims!r}; got "
                f"pred dims={objects_pred['label'].dims}, "
                f"ref dims={objects_ref['label'].dims}."
            )

    # Force axis order (dims[0], dims[1]) so np.where indexing matches
    # the coord lookups below regardless of how the input was authored.
    lab_p = objects_pred["label"].transpose(*dims).values
    lab_r = objects_ref["label"].transpose(*dims).values
    coord_a = objects_pred.coords[dims[0]].values
    coord_b = objects_pred.coords[dims[1]].values

    def _centroids(lab: Int[np.ndarray, "a b"]) -> dict[int, tuple[float, float]]:
        out: dict[int, tuple[float, float]] = {}
        ids = np.unique(lab)
        ids = ids[ids > 0]
        for i in ids:
            sel = lab == i
            # Average coord values within the labelled region.
            idx_a, idx_b = np.where(sel)
            out[int(i)] = (float(coord_a[idx_a].mean()), float(coord_b[idx_b].mean()))
        return out

    cp = _centroids(lab_p)
    cr = _centroids(lab_r)
    common = sorted(set(cp) & set(cr))

    if not common:
        return xr.Dataset(
            {
                f"displacement_{dims[0]}": (("object",), np.array([], dtype=float)),
                f"displacement_{dims[1]}": (("object",), np.array([], dtype=float)),
                "distance": (("object",), np.array([], dtype=float)),
                "object_id": (("object",), np.array([], dtype=np.int64)),
            }
        )

    da_a = np.array([cp[i][0] - cr[i][0] for i in common])
    db_a = np.array([cp[i][1] - cr[i][1] for i in common])
    dist = np.sqrt(da_a**2 + db_a**2)
    return xr.Dataset(
        {
            f"displacement_{dims[0]}": (("object",), da_a),
            f"displacement_{dims[1]}": (("object",), db_a),
            "distance": (("object",), dist),
            "object_id": (("object",), np.array(common, dtype=np.int64)),
        }
    )


# ---------- Layer-1 -------------------------------------------------------


class SSIM(Operator):
    """Structural-similarity-index operator (scikit-image)."""

    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "field"
    lens: ClassVar[str] = "structural"

    def __init__(
        self,
        variable: str,
        dims: str | Sequence[str],
        *,
        window: int | None = None,
    ) -> None:
        self.variable = variable
        self.dims = list(_normalize_dims(dims))
        self.window = window

    def _apply(self, ds_pred: xr.Dataset, ds_ref: xr.Dataset) -> xr.DataArray:
        return ssim(
            ds_pred[self.variable],
            ds_ref[self.variable],
            dims=self.dims,
            window=self.window,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "dims": list(self.dims),
            "window": self.window,
        }


class GradientDifference(Operator):
    """RMS gradient-difference operator."""

    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "field"
    lens: ClassVar[str] = "structural"

    def __init__(self, variable: str, dims: str | Sequence[str]) -> None:
        self.variable = variable
        self.dims = list(_normalize_dims(dims))

    def _apply(self, ds_pred: xr.Dataset, ds_ref: xr.Dataset) -> xr.DataArray:
        return gradient_difference(
            ds_pred[self.variable], ds_ref[self.variable], dims=self.dims
        )

    def get_config(self) -> dict[str, Any]:
        return {"variable": self.variable, "dims": list(self.dims)}


class PhaseShiftError(Operator):
    """FFT cross-correlation phase-shift operator."""

    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "field"
    lens: ClassVar[str] = "structural"

    def __init__(
        self,
        variable: str,
        dims: str | Sequence[str],
        *,
        periodic: bool = False,
    ) -> None:
        self.variable = variable
        self.dims = list(_normalize_dims(dims))
        self.periodic = periodic

    def _apply(self, ds_pred: xr.Dataset, ds_ref: xr.Dataset) -> xr.Dataset:
        return phase_shift_error(
            ds_pred[self.variable],
            ds_ref[self.variable],
            dims=self.dims,
            periodic=self.periodic,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "dims": list(self.dims),
            "periodic": self.periodic,
        }


class CentroidDisplacement(Operator):
    """Centroid-displacement operator on labelled-object datasets."""

    #: What it scores and what failure it can see, in pipekit-evaluate's
    #: ``Unit x Lens`` vocabulary; ``pipekit_evaluate.tags_of`` reads them.
    unit: ClassVar[str] = "field"
    lens: ClassVar[str] = "structural"

    def __init__(self, dims: tuple[str, str] = ("lat", "lon")) -> None:
        self.dims = tuple(dims)

    def _apply(self, objects_pred: xr.Dataset, objects_ref: xr.Dataset) -> xr.Dataset:
        return centroid_displacement(objects_pred, objects_ref, dims=self.dims)

    def get_config(self) -> dict[str, Any]:
        return {"dims": list(self.dims)}


__all__ = [
    "SSIM",
    "CentroidDisplacement",
    "GradientDifference",
    "PhaseShiftError",
    "centroid_displacement",
    "gradient_difference",
    "phase_shift_error",
    "ssim",
]
