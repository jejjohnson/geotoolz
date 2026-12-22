"""The georeference of an xarray Dataset, without reading its pixels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from geoarray.types import kind_of


if TYPE_CHECKING:
    import xarray as xr


def horizontal_plane(dataset: xr.Dataset, kind: str = "grid") -> xr.DataArray | None:
    """Zeros on the horizontal dims of the first variable of ``kind``.

    The plane has that variable's horizontal coordinates and CRS, so geoarray
    reads the same georeference from it as from the variable, which would have
    to be loaded first.

    Args:
        dataset: Any Dataset; its variables can be lazy or virtual.
        kind: ``"grid"`` or ``"swath"``.

    Returns:
        The plane, or ``None`` if no variable is of that kind.
    """
    import xarray as xr

    for da in dataset.data_vars.values():
        found = kind_of(da)
        if found is None or found.kind != kind:
            continue
        horizontal = found.horizontal
        plane = xr.DataArray(
            np.broadcast_to(np.zeros((), "int8"), [da.sizes[d] for d in horizontal]),
            dims=horizontal,
            coords={
                name: coord
                for name, coord in da.coords.items()
                if set(coord.dims) <= set(horizontal)
            },
            attrs={k: v for k, v in da.attrs.items() if k == "grid_mapping"},
        )
        plane.encoding = {k: v for k, v in da.encoding.items() if k == "grid_mapping"}
        return plane
    return None


__all__ = ["horizontal_plane"]
