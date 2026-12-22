"""What a carrier shows in pipekit's display: its `Signature` with geo fields.

The adapters' ``signature`` builds it, so ``op.summary(scene)``, ``op.card()``,
``inspect`` and ``plot`` read the carrier, the grid and the band labels of a
`GeoArray`, `GeoSwath` or `GeoPoints` without touching a pixel:

- ``dims`` and ``dtype``, as every adapter gives them;
- ``labels`` — the labels of each non-spatial dim with a coordinate (band
  names, level values, time stamps);
- ``extras`` — ``crs`` (``"EPSG:32613"``) and ``res`` (``"20 m"``) on a
  `GeoArray`, ``grid`` (``"swath"``, ``"points"``) on the others, ``units``
  from ``attrs["units"]`` and ``wavelengths`` (``"381–2493 nm"``) from a
  `SpectralAxis`.

The carrier kind is filled in by pipekit from the class name. Everything
read is metadata, so it works on a traced carrier too; the resolution of a
traced or batched `GeoArray` is left out.
"""

from __future__ import annotations

from typing import Any

from pipekit_ops import Signature, is_traced

from geoarray._src.array import GeoArray
from geoarray._src.grid import crs_label, res_label


__all__ = ["carrier_signature"]


def carrier_signature(x: Any) -> Signature:
    """``x``'s `Signature`, with its labels and geo display fields.

    Args:
        x: A `GeoArray`, `GeoSwath` or `GeoPoints`.

    Returns:
        A `Signature` whose ``labels`` hold the labels of the non-spatial
        dims and whose ``extras`` hold the grid, units and wavelengths.

    Example:
        >>> import numpy as np
        >>> from geoarray import GeoArray
        >>> scene = GeoArray(np.zeros((2, 4, 4), np.float32),
        ...                  (20.0, 0.0, 6e5, 0.0, -20.0, 3.5e6), "EPSG:32613",
        ...                  dims="band y x", attrs={"band_names": ("B11", "B12")})
        >>> sig = carrier_signature(scene)
        >>> sig.extras["crs"], sig.extras["res"], sig.labels["band"]
        ('EPSG:32613', '20 m', ('B11', 'B12'))
    """
    spatial = getattr(x, "spatial_dims", ("y", "x"))
    labels: dict[str, tuple[Any, ...]] = {}
    for dim in x.dims:
        if dim in spatial:
            continue
        found = x.labels(dim)
        if found is not None:
            labels[dim] = tuple(found)
    extras: dict[str, Any] = {}
    if isinstance(x, GeoArray):
        crs = crs_label(x.crs)
        if crs is not None:
            extras["crs"] = crs
        res = _res_label(x)
        if res is not None:
            extras["res"] = res
    else:
        kind = "swath" if "row" in spatial else "points"
        crs = crs_label(x.crs)
        extras["grid"] = kind if crs is None else f"{kind} {crs}"
    units = x.attrs.get("units")
    if isinstance(units, str):
        extras["units"] = units
    wavelengths = _wavelengths(x)
    if wavelengths is not None:
        extras["wavelengths"] = wavelengths
    return Signature(
        dims=tuple(zip(x.dims, x.shape, strict=True)),
        dtype=str(x.dtype),
        extras=extras,
        labels=labels,
    )


def _res_label(x: GeoArray) -> str | None:
    """``"20 m"`` (`res_label`); ``None`` when traced or batched."""
    if x.batch_shape or is_traced(x.transform):
        return None
    return res_label(x.res, x.crs)


def _wavelengths(x: Any) -> str | None:
    """``"381–2493 nm"`` from the band coordinate's wavelengths, if it has some."""
    if "band" not in x.dims:
        return None
    coord = x.coord("band")
    values = getattr(coord, "wavelength_nm", None)
    if not values:
        return None
    lo, hi = min(values), max(values)
    return f"{lo:g} nm" if lo == hi else f"{lo:g}–{hi:g} nm"
