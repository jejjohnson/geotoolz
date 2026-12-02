"""Helpers for 2-D Morlet wavelet spectra."""

from __future__ import annotations

import numpy as np
import xarray as xr
from functax import transform

from xrops.utils._src.spacing import coord_spacing
from xrops.utils._src.validation import _require_dims


def geometric_scales(
    s0: float,
    *,
    octaves: float,
    voices_per_octave: int = 8,
    name: str = "scale",
) -> xr.DataArray:
    """Return a geometric wavelet scale grid.

    Args:
        s0: Smallest positive scale.
        octaves: Number of octaves to span from ``s0``.
        voices_per_octave: Number of samples per octave.
        name: Scale dimension and DataArray name.

    Returns:
        DataArray with one dimension named ``name``.
    """
    if s0 <= 0:
        raise ValueError("s0 must be strictly positive")
    if octaves < 0:
        raise ValueError("octaves must be non-negative")
    if voices_per_octave <= 0:
        raise ValueError("voices_per_octave must be positive")
    # s₀ 2^{j δj} with δj = 1 / voices; the spacing and length do not matter
    # once the largest index is given
    values = transform.wavelet_scales(
        1.0,
        1,
        s0=s0,
        dj=1.0 / voices_per_octave,
        j_max=int(np.floor(octaves * voices_per_octave)),
    )
    return xr.DataArray(values, dims=(name,), coords={name: values}, name=name)


def scale_to_wavenumber(
    scales: xr.DataArray | np.ndarray,
    *,
    x0: float,
    k0: float = 1.0,
) -> xr.DataArray | np.ndarray:
    """Convert Morlet scales to central wavenumber ``k = k0 / (s x0)``.

    ``functax.transform.scale_to_wavenumber`` of the length ``s x0``.
    """
    if x0 <= 0:
        raise ValueError("x0 must be strictly positive")
    if k0 <= 0:
        raise ValueError("k0 must be strictly positive")
    return transform.scale_to_wavenumber(scales * x0, k0=k0)


def wavenumber_to_scale(
    wavenumber: xr.DataArray | np.ndarray,
    *,
    x0: float,
    k0: float = 1.0,
) -> xr.DataArray | np.ndarray:
    """Convert central wavenumber to Morlet scale.

    ``functax.transform.wavenumber_to_scale``, in units of ``x0``.
    """
    if x0 <= 0:
        raise ValueError("x0 must be strictly positive")
    if k0 <= 0:
        raise ValueError("k0 must be strictly positive")
    return transform.wavenumber_to_scale(wavenumber, k0=k0) / x0


def build_coi_mask(
    da: xr.DataArray,
    scales: xr.DataArray,
    *,
    dim: tuple[str, str] = ("y", "x"),
    x0: float,
) -> xr.DataArray:
    """Build a cone-of-influence mask for boundaries and NaN land cells.

    A sample is trustworthy when its distance to the nearest boundary or
    invalid cell is at least ``scale * x0`` in coordinate units
    (``functax.transform.cone_of_influence_2d`` with ``reach=1.0``).
    """
    ydim, xdim = dim
    _require_dims(da, *dim)
    dy = coord_spacing(da, ydim)
    dx = coord_spacing(da, xdim)
    arr = np.asarray(da.transpose(ydim, xdim).values, dtype=float)
    mask = transform.cone_of_influence_2d(
        np.isfinite(arr), (dy, dx), _scale_values(scales) * x0, reach=1.0
    )
    scale_dim = scales.dims[0]
    return xr.DataArray(
        mask,
        dims=(scale_dim, ydim, xdim),
        coords={
            scale_dim: scales,
            ydim: da[ydim],
            xdim: da[xdim],
        },
        name="coi_mask",
    )


def _scale_values(scales: xr.DataArray) -> np.ndarray:
    """Return scale values as a one-dimensional positive float array.

    Downstream code uses ``np.log(scales)`` and ``np.gradient`` over
    the scale axis, so non-finite or non-monotone scales would
    silently produce invalid weights / interpolations — refuse them
    here with a clear error.
    """
    values = np.asarray(scales.values, dtype=float)
    if values.ndim != 1:
        raise ValueError("scales must be one-dimensional")
    if not np.all(np.isfinite(values)):
        raise ValueError("scales must be finite (no NaN or inf).")
    if np.any(values <= 0):
        raise ValueError("scales must be strictly positive")
    if values.size > 1 and not np.all(np.diff(values) > 0):
        raise ValueError("scales must be strictly increasing.")
    return values
