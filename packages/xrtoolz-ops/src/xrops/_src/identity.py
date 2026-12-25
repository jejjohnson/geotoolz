"""Digests of the coordinates an operator holds but its config leaves out."""

from __future__ import annotations

import numpy as np
import xarray as xr
from pipekit_ops.saving import array_digest, sha256_hex, stable_json


def _values_digest(variable: xr.Variable) -> str:
    """The digest of a variable's dims, dtype, shape and values."""
    values = np.asarray(variable.values)
    if values.dtype.hasobject:  # cftime dates, labels: their bytes are pointers
        values = np.array([repr(v) for v in values.ravel()]).reshape(values.shape)
    return sha256_hex(
        stable_json([str(d) for d in variable.dims]), array_digest(values)
    )


def coordinate_digests(
    held: xr.Dataset | xr.DataArray, names: tuple[str, ...]
) -> dict[str, str]:
    """Digests of the variables ``names`` of ``held`` and of their coordinates.

    What an operator that samples onto the places of ``held`` returns from
    `pipekit_ops.Operator.fingerprint`: the result depends on ``names`` and
    carries the coordinates attached to them, and on nothing else ``held``
    contains, so data variables are left out. Each digest covers the dims,
    dtype, shape and values. Lazy coordinates are loaded in place, so they are
    read once.

    Args:
        held: The dataset or data array whose places an operator samples.
        names: The variables of ``held`` it uses. One that is missing is
            skipped: the operator raises when it is called.

    Returns:
        A mapping from variable name to its 64-character hex digest.

    Example:
        >>> import xarray as xr
        >>> track = xr.Dataset({"lat": ("points", [40.0, 41.0])})
        >>> moved = xr.Dataset({"lat": ("points", [40.0, 41.5])})
        >>> coordinate_digests(track, ("lat",)) == coordinate_digests(moved, ("lat",))
        False
    """
    present = held.variables if isinstance(held, xr.Dataset) else held.coords
    used: dict[str, xr.Variable] = {}
    for name in names:
        if name in present:
            array = held[name]
            used[name] = array.variable
            for other, coord in array.coords.items():
                used.setdefault(str(other), coord.variable)
    return {name: _values_digest(variable.load()) for name, variable in used.items()}
