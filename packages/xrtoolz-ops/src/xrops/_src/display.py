"""What an ``xarray.Dataset`` shows in pipekit's display.

Registered with `pipekit_ops.register_signature_reader` when xrops is
imported, so ``op.summary(ds)``, ``op.card()``, ``inspect`` and ``plot`` read
a Dataset's dims, dtype, variables, grid and units without loading a value:

- ``dims`` from ``ds.sizes``; ``dtype`` when every variable shares one;
- ``extras["variables"]`` — the data variables, ``"sst, ssh"``;
- ``extras["grid"]`` — ``"lat-lon 0.25°"`` when ``lat`` / ``lon`` (or
  ``latitude`` / ``longitude``) are evenly spaced 1-D coordinates;
- ``extras["units"]`` — the units every variable shares, if they agree;
- ``labels`` — the values of each 1-D non-numeric coordinate on its dim
  (a ``variable`` or ``band`` axis of names).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr
from geoarray import res_label
from pipekit_ops import Signature, register_signature_reader


__all__ = ["dataset_signature"]

_LAT = ("lat", "latitude")
_LON = ("lon", "longitude")


def dataset_signature(ds: xr.Dataset) -> Signature:
    """``ds``'s `Signature`, with its variables, grid and units.

    Args:
        ds: Any Dataset; only its metadata and 1-D coordinates are read.

    Returns:
        A `Signature` with carrier ``"Dataset"``.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> ds = xr.Dataset(
        ...     {"sst": (("lat", "lon"), np.zeros((3, 4), "f4"), {"units": "K"})},
        ...     coords={"lat": [0.0, 0.25, 0.5], "lon": [0.0, 0.25, 0.5, 0.75]},
        ... )
        >>> sig = dataset_signature(ds)
        >>> sig.dtype, sig.extras["grid"], sig.extras["units"]
        ('float32', 'lat-lon 0.25°', 'K')
    """
    variables = list(ds.data_vars.values())
    dtypes = {np.dtype(v.dtype).name for v in variables}
    extras: dict[str, Any] = {}
    if variables:
        extras["variables"] = ", ".join(str(name) for name in ds.data_vars)
    grid = _grid(ds)
    if grid is not None:
        extras["grid"] = grid
    units = {v.attrs.get("units") for v in variables}
    if len(units) == 1 and isinstance(next(iter(units)), str):
        extras["units"] = units.pop()
    labels: dict[str, tuple[Any, ...]] = {}
    for dim in ds.dims:
        coord = ds.coords.get(dim)
        if coord is not None and coord.ndim == 1 and coord.dtype.kind in "OUS":
            labels[str(dim)] = tuple(str(v) for v in coord.values)
    return Signature(
        dims=tuple((str(dim), int(size)) for dim, size in ds.sizes.items()),
        dtype=dtypes.pop() if len(dtypes) == 1 else None,
        carrier="Dataset",
        extras=extras,
        labels=labels,
    )


def _grid(ds: xr.Dataset) -> str | None:
    """``"lat-lon 0.25°"`` for evenly spaced 1-D lat/lon, else ``None``."""
    lat = next((n for n in _LAT if n in ds.coords), None)
    lon = next((n for n in _LON if n in ds.coords), None)
    if lat is None or lon is None or ds[lat].ndim != 1 or ds[lon].ndim != 1:
        return None
    # imported here: xrops.utils imports the operators, which register this module
    from xrops.utils._src.spacing import coord_spacing

    try:
        dy = coord_spacing(ds[lat], lat)
        dx = coord_spacing(ds[lon], lon)
    except (ValueError, TypeError):
        return "lat-lon"
    return f"lat-lon {res_label((dx, dy), '°')}"


register_signature_reader(xr.Dataset, dataset_signature)
