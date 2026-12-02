"""Private kernels for value-preserving smoothers, on ``functax.filter``.

Implementation detail — no stability guarantees. These kernels operate
on raw :class:`numpy.ndarray` inputs with an explicit ``axis``, returning
an array of the same shape (no reduction). Used internally by the
Layer 0 xarray wrappers in :mod:`xrops.interpolate._src.smooth`.

The filters are functax's (``correlate1d``, ``gaussian_filter``,
``fir_taps`` / ``fir_filtfilt``, ``butterworth_sos`` / ``sos_filtfilt``);
this module keeps xrops's argument checks, its NaN rules (a window that
holds a NaN gives NaN, except in the normalised Gaussian) and complex
inputs, which functax filters as their real and imaginary parts.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from functax import filter as ffilter
from jaxtyping import Bool, Float, Inexact


_BUTTER_BTYPES: frozenset[str] = frozenset(
    {"low", "high", "lowpass", "highpass", "bandpass", "bandstop"}
)
_FIR_BTYPES: frozenset[str] = frozenset(
    {"low", "high", "lowpass", "highpass", "bandpass", "bandstop"}
)
_FIR_METHODS: frozenset[str] = frozenset({"lanczos", "kaiser"})


def _as_floating(
    arr: Inexact[np.ndarray, "*shape"],
) -> Inexact[np.ndarray, "*shape"]:
    """Cast ``arr`` to a floating dtype while preserving complex inputs."""
    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.complexfloating):
        return a if a.dtype == np.complex128 else a.astype(np.complex128)
    if np.issubdtype(a.dtype, np.floating):
        return a
    return a.astype(np.float64)


def _by_parts(
    function: Callable[[np.ndarray], np.ndarray], a: np.ndarray
) -> np.ndarray:
    """``function`` of a real array, or of the real and imaginary parts."""
    if np.iscomplexobj(a):
        return function(a.real) + 1j * function(a.imag)
    return function(a)


def _propagate_nan(
    out: np.ndarray, a: np.ndarray, spread: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """NaN wherever the window of a cell holds a NaN of ``a``.

    ``spread`` is the filter with positive weights: it is above 0 exactly
    where a NaN is inside the window.
    """
    missing = np.isnan(a)
    if not missing.any():
        return out
    reached = spread(missing.astype(float)) > 0.0
    return np.where(reached, np.nan, out)


def _validate_num_taps(num_taps: int) -> int:
    if not isinstance(num_taps, (int, np.integer)) or isinstance(num_taps, bool):
        raise TypeError(f"num_taps must be an integer, got {type(num_taps).__name__}")
    if num_taps < 3:
        raise ValueError(f"num_taps must be >= 3, got {num_taps}")
    if num_taps % 2 == 0:
        raise ValueError(f"num_taps must be odd, got {num_taps}")
    return int(num_taps)


def _normalize_fir_cutoff(
    cutoff: float | Sequence[float],
    btype: str,
) -> float | tuple[float, float]:
    is_band = btype in {"bandpass", "bandstop"}
    if is_band:
        if np.isscalar(cutoff):
            raise ValueError(
                f"btype={btype!r} requires a length-2 cutoff (low, high); "
                f"got scalar {cutoff}"
            )
        cutoff_arr = np.asarray(cutoff, dtype=float)
        if cutoff_arr.shape != (2,):
            raise ValueError(
                f"btype={btype!r} requires a length-2 cutoff; "
                f"got shape {cutoff_arr.shape}"
            )
        if not np.all((cutoff_arr > 0.0) & (cutoff_arr < 1.0)):
            raise ValueError(
                f"cutoff entries must lie in (0, 1); got {cutoff_arr.tolist()}"
            )
        if cutoff_arr[0] >= cutoff_arr[1]:
            raise ValueError(
                f"cutoff[0] must be < cutoff[1]; got {cutoff_arr.tolist()}"
            )
        return (float(cutoff_arr[0]), float(cutoff_arr[1]))

    if not np.isscalar(cutoff):
        raise ValueError(f"btype={btype!r} requires a scalar cutoff; got {cutoff!r}")
    c = float(np.asarray(cutoff, dtype=float).item())
    if not (0.0 < c < 1.0):
        raise ValueError(f"cutoff must lie in (0, 1); got {c}")
    return c


def _fir_taps(
    *,
    cutoff: float | Sequence[float],
    method: str,
    btype: str,
    num_taps: int | None = None,
    attenuation_db: float | None = None,
) -> Float[np.ndarray, "taps"]:
    """Design odd-length FIR taps with normalized Nyquist cutoffs."""
    if method not in _FIR_METHODS:
        raise ValueError(
            f"method must be one of {sorted(_FIR_METHODS)}, got {method!r}"
        )
    if btype not in _FIR_BTYPES:
        raise ValueError(f"btype must be one of {sorted(_FIR_BTYPES)}, got {btype!r}")
    btype = {"lowpass": "low", "highpass": "high"}.get(btype, btype)
    normalized_cutoff = _normalize_fir_cutoff(cutoff, btype)

    if method == "kaiser":
        if attenuation_db is None:
            attenuation_db = 60.0
        if attenuation_db <= 0:
            raise ValueError(f"attenuation_db must be > 0, got {attenuation_db}")
    if num_taps is not None:
        num_taps = _validate_num_taps(num_taps)
    return ffilter.fir_taps(
        normalized_cutoff,
        num_taps,
        window=method,
        btype=btype,
        attenuation_db=60.0 if attenuation_db is None else float(attenuation_db),
    )


def moving_average(
    arr: Float[np.ndarray, "*shape"],
    *,
    axis: int = -1,
    window: int,
    center: bool = True,
    min_periods: int | None = None,
) -> Float[np.ndarray, "*shape"]:
    """Sliding-window mean along ``axis``. NaN-skipping.

    Parameters
    ----------
    arr
        Input array (any shape). Complex inputs are smoothed component-wise.
    axis
        Axis to smooth along.
    window
        Window length (number of samples). Must be a positive integer.
    center
        If True, the window is centered on the output sample; otherwise
        trailing.
    min_periods
        Minimum number of non-NaN samples required inside the window
        for the output to be non-NaN. Defaults to ``window``.

    Returns
    -------
    NDArray
        Smoothed array, same shape as the input.
    """
    if not isinstance(window, (int, np.integer)) or isinstance(window, bool):
        raise TypeError(f"window must be an integer, got {type(window).__name__}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if min_periods is not None and min_periods < 0:
        raise ValueError(f"min_periods must be >= 0, got {min_periods}")
    if min_periods is None:
        min_periods = window

    a = _as_floating(arr)
    if center:
        pad_left = (window - 1) // 2
        pad_right = window - 1 - pad_left
    else:
        pad_left = window - 1
        pad_right = 0
    # a box over [−pad_left, pad_right], centred in 2r + 1 weights
    reach = max(pad_left, pad_right)
    weights = np.zeros(2 * reach + 1)
    weights[reach - pad_left : reach + pad_right + 1] = 1.0 / window
    # NaN beyond the series, so a window there counts only its samples
    moved = np.moveaxis(a, axis, -1)
    pad_widths = [(0, 0)] * moved.ndim
    pad_widths[-1] = (reach, reach)
    padded = np.pad(moved, pad_widths, mode="constant", constant_values=np.nan)
    valid = ~np.isnan(padded)
    inner = slice(reach, reach + moved.shape[-1])

    def mean(part: np.ndarray) -> np.ndarray:
        # the mean of the valid samples of each window, NaN where it has none
        return ffilter.correlate1d(part, weights, mask=valid, min_weight=0.5 / window)[
            ..., inner
        ]

    means = _by_parts(mean, padded)
    count = np.rint(
        ffilter.correlate1d(valid.astype(float), weights)[..., inner] * window
    )
    out = np.where(count >= max(min_periods, 1), means, np.nan)
    return np.moveaxis(out, -1, axis)


def gaussian_smooth(
    arr: Inexact[np.ndarray, "*shape"],
    *,
    axis: int = -1,
    sigma: float,
    truncate: float = 4.0,
) -> Inexact[np.ndarray, "*shape"]:
    """Gaussian convolution along ``axis`` with standard deviation ``sigma``.

    ``functax.filter.gaussian_filter`` along ``axis``, which equals
    :func:`scipy.ndimage.gaussian_filter1d` tap for tap. NaN inputs
    propagate. Complex inputs are filtered component-wise.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    if truncate <= 0:
        raise ValueError(f"truncate must be > 0, got {truncate}")
    a = _as_floating(arr)

    def smooth(part: np.ndarray) -> np.ndarray:
        return ffilter.gaussian_filter(part, sigma, truncate=truncate, axes=axis)

    return _propagate_nan(_by_parts(smooth, a), a, smooth)


def gaussian_smooth_nd(
    arr: Inexact[np.ndarray, "*shape"],
    *,
    sigma: float | Sequence[float],
    truncate: float = 4.0,
    mode: Literal["reflect", "constant", "nearest", "mirror", "wrap"] = "reflect",
    cval: float = 0.0,
    nan_aware: bool = True,
    min_weight: float = 1e-6,
    mask: Bool[np.ndarray, "*shape"] | None = None,
) -> Inexact[np.ndarray, "*shape"]:
    """N-D Gaussian convolution with optional NaN-aware normalization.

    With ``nan_aware=True`` (default), implements normalized convolution:
    NaN or masked pixels are excluded from the weighted sum, and pixels whose
    Gaussian-weighted support falls below ``min_weight`` are returned as NaN.
    Original invalid or masked pixels remain NaN in the output.
    """
    if truncate <= 0:
        raise ValueError(f"truncate must be > 0, got {truncate}")
    if min_weight < 0:
        raise ValueError(f"min_weight must be >= 0, got {min_weight}")

    arr_ndim = np.asarray(arr).ndim
    sigma_arr = np.asarray(sigma, dtype=float)
    if sigma_arr.ndim == 0:
        if float(sigma_arr) <= 0:
            raise ValueError(f"sigma must be > 0, got {float(sigma_arr)}")
    elif sigma_arr.shape != (arr_ndim,):
        raise ValueError(
            f"sigma must be scalar or length arr.ndim={arr_ndim}; got shape "
            f"{sigma_arr.shape}"
        )
    elif np.any(sigma_arr <= 0):
        raise ValueError(f"all sigma entries must be > 0, got {sigma_arr.tolist()}")

    a = _as_floating(arr)
    boundary: str = mode
    if not nan_aware:

        def plain(part: np.ndarray) -> np.ndarray:
            return ffilter.gaussian_filter(
                part, sigma, truncate=truncate, boundary=boundary, cval=cval
            )

        return _propagate_nan(_by_parts(plain, a), a, plain)

    if mask is None:
        valid_mask = np.isfinite(a)
    else:
        valid_mask = np.asarray(mask, dtype=bool)
        if valid_mask.shape != a.shape:
            raise ValueError(f"mask shape {valid_mask.shape} != arr shape {a.shape}")
        valid_mask &= np.isfinite(a)

    filled = np.where(valid_mask, a, 0.0)
    radius = np.ceil(truncate * np.broadcast_to(sigma_arr, (a.ndim,))).astype(int)
    if mode == "constant":
        # beyond the grid is left out of the mean, as invalid cells
        widths = [(int(r), int(r)) for r in radius]
        filled = np.pad(filled, widths)
        valid_mask = np.pad(valid_mask, widths)
        boundary = "nearest"

    def normalised(part: np.ndarray) -> np.ndarray:
        # y = k ⋆ (m x) / (k ⋆ m), NaN where k ⋆ m is below min_weight
        return ffilter.gaussian_filter(
            part,
            sigma,
            truncate=truncate,
            boundary=boundary,
            cval=cval,
            mask=valid_mask,
            min_weight=min_weight,
        )

    out = _by_parts(normalised, filled)
    if mode == "constant":
        inside = tuple(
            slice(int(r), int(r) + n) for r, n in zip(radius, a.shape, strict=True)
        )
        out, valid_mask = out[inside], valid_mask[inside]
    out[~valid_mask] = np.nan
    return out


def lowpass_filter(
    arr: Float[np.ndarray, "*shape"],
    *,
    axis: int = -1,
    cutoff: float | Sequence[float],
    order: int = 4,
    btype: str = "low",
) -> Float[np.ndarray, "*shape"]:
    """Zero-phase Butterworth filter along ``axis``.

    Parameters
    ----------
    cutoff
        Normalized critical frequency (fraction of the Nyquist rate). For
        ``btype`` in ``{"low", "high"}`` (or aliases), ``cutoff`` is a
        scalar in ``(0, 1)``. For ``btype`` in ``{"bandpass", "bandstop"}``,
        ``cutoff`` is a length-2 sequence ``(low, high)`` with both
        entries in ``(0, 1)``.
    order
        Filter order (positive integer).
    btype
        Filter type — one of ``{"low", "high", "lowpass", "highpass",
        "bandpass", "bandstop"}``, forwarded to :func:`scipy.signal.butter`.

    Notes
    -----
    The sections are ``functax.filter.butterworth_sos`` (SciPy's
    ``butter``) and are applied with ``functax.filter.sos_filtfilt`` for zero
    phase, as :func:`scipy.signal.sosfiltfilt`. Complex inputs are filtered
    component-wise.
    """
    if btype not in _BUTTER_BTYPES:
        raise ValueError(
            f"btype must be one of {sorted(_BUTTER_BTYPES)}, got {btype!r}"
        )
    if not isinstance(order, (int, np.integer)) or isinstance(order, bool):
        raise TypeError(f"order must be an integer, got {type(order).__name__}")
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")

    is_band = btype in {"bandpass", "bandstop"}
    if is_band:
        if np.isscalar(cutoff):
            raise ValueError(
                f"btype={btype!r} requires a length-2 cutoff (low, high); "
                f"got scalar {cutoff}"
            )
        cutoff_arr = np.asarray(cutoff, dtype=float)
        if cutoff_arr.shape != (2,):
            raise ValueError(
                f"btype={btype!r} requires a length-2 cutoff; "
                f"got shape {cutoff_arr.shape}"
            )
        if not np.all((cutoff_arr > 0.0) & (cutoff_arr < 1.0)):
            raise ValueError(
                f"cutoff entries must lie in (0, 1); got {cutoff_arr.tolist()}"
            )
        if cutoff_arr[0] >= cutoff_arr[1]:
            raise ValueError(
                f"cutoff[0] must be < cutoff[1]; got {cutoff_arr.tolist()}"
            )
        sos_cutoff: float | tuple[float, float] = (
            float(cutoff_arr[0]),
            float(cutoff_arr[1]),
        )
    else:
        if not np.isscalar(cutoff):
            raise ValueError(
                f"btype={btype!r} requires a scalar cutoff; got {cutoff!r}"
            )
        c = float(cutoff)  # type: ignore[arg-type]
        if not (0.0 < c < 1.0):
            raise ValueError(f"cutoff must lie in (0, 1); got {c}")
        sos_cutoff = c

    a = _as_floating(arr)
    kind = {"lowpass": "low", "highpass": "high"}.get(btype, btype)
    sos = ffilter.butterworth_sos(sos_cutoff, int(order), btype=kind)
    return _by_parts(lambda part: ffilter.sos_filtfilt(part, sos, axis=axis), a)


def fir_filter(
    arr: Float[np.ndarray, "*shape"],
    *,
    axis: int = -1,
    cutoff: float | Sequence[float],
    method: str = "lanczos",
    btype: str = "low",
    num_taps: int | None = None,
    attenuation_db: float | None = None,
) -> Float[np.ndarray, "*shape"]:
    """Zero-phase FIR filter along ``axis``.

    Args:
        arr: Input array. Complex inputs are filtered component-wise.
        axis: Axis to filter along.
        cutoff: Normalized cutoff frequency (fraction of Nyquist). For
            ``btype`` in ``{"bandpass", "bandstop"}``, pass a length-2
            ``(low, high)`` sequence.
        method: Window family: ``"lanczos"`` or ``"kaiser"``.
        btype: Filter type: ``"low"``, ``"high"``, ``"bandpass"``, or
            ``"bandstop"`` (plus ``"lowpass"``/``"highpass"`` aliases).
        num_taps: Odd FIR tap count. Defaults to a conservative value for
            Lanczos, or is estimated from ``attenuation_db`` for Kaiser.
        attenuation_db: Kaiser stop-band attenuation target in decibels.

    Returns:
        Filtered array with the same shape as ``arr``.
    """
    taps = _fir_taps(
        cutoff=cutoff,
        method=method,
        btype=btype,
        num_taps=num_taps,
        attenuation_db=attenuation_db,
    )
    a = _as_floating(arr)
    return _by_parts(lambda part: ffilter.fir_filtfilt(part, taps, axis=axis), a)


__all__ = [
    "fir_filter",
    "gaussian_smooth",
    "gaussian_smooth_nd",
    "lowpass_filter",
    "moving_average",
]
