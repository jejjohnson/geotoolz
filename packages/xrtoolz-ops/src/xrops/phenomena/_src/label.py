"""Connected cells of a mask, in space and through time."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import xarray as xr
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from xrops.phenomena._src.schema import HORIZONTAL, LonLatGrid, build_objects, planes


def label_objects(
    mask: xr.DataArray,
    *,
    dims: Sequence[str] = HORIZONTAL,
    connectivity: int = 8,
) -> xr.Dataset:
    """The connected objects of a mask, as an objects Dataset.

    Cells that touch are one object, across the dateline too where the
    longitudes go once around. With ``"time"`` among ``dims`` a cell also touches
    itself one step earlier and later, so an object lasts as long as its
    footprints overlap; without it, each map has its own objects.

    Args:
        mask: Boolean, on ``lat``, ``lon`` and optionally ``time``.
        dims: The dims to connect over: ``("lat", "lon")``, or
            ``("time", "lat", "lon")``.
        connectivity: 4 for cells that share an edge, 8 for a corner too.

    Returns:
        The objects Dataset (see `xrops.phenomena`), without intensities.

    Raises:
        ValueError: If ``mask`` is not boolean or not on such dims, or
            ``connectivity`` is not 4 or 8.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> wet = np.asarray([[1, 1, 0, 0], [0, 0, 0, 1]]) > 0
        >>> mask = xr.DataArray(
        ...     wet, coords={"lat": [0.0, 1.0], "lon": [0.0, 1.0, 2.0, 3.0]},
        ...     dims=("lat", "lon"),
        ... )
        >>> label_objects(mask)["label"].values.tolist()
        [[1, 1, 0, 0], [0, 0, 0, 2]]
    """
    if set(dims) not in ({*HORIZONTAL}, {"time", *HORIZONTAL}):
        raise ValueError(
            f"dims must be ('lat', 'lon') or ('time', 'lat', 'lon'); got {tuple(dims)}"
        )
    if missing := set(dims) - set(mask.dims):
        raise ValueError(f"the mask has no dim {sorted(missing)}")
    if mask.dtype != bool:
        raise ValueError(f"the mask must be boolean, got {mask.dtype}")
    cube = planes(mask)
    labels = label_cells(
        cube.values,
        through_time="time" in dims,
        connectivity=connectivity,
        periodic=LonLatGrid.of(cube).periodic,
    )
    return build_objects(labels, cube, timeless="time" not in mask.dims)


def label_cells(
    mask: np.ndarray, *, through_time: bool, connectivity: int, periodic: bool
) -> np.ndarray:
    """The connected parts of a mask on (time, y, x), numbered 1 … N.

    Args:
        mask: The mask.
        through_time: Whether a cell touches itself one step earlier and later.
        connectivity: 4 or 8, within a map.
        periodic: Whether the last column touches the first.
    """
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    touching = np.zeros((3, 3, 3), dtype=bool)
    touching[1] = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    touching[:, 1, 1] |= through_time
    labels, n_labels = ndimage.label(mask, structure=touching)
    if not periodic or n_labels < 2:
        return labels.astype(np.int32, copy=False)
    # the parts on both sides of the seam are one
    first, last = labels[..., 0], labels[..., -1]
    pairs = [(first, last)]
    if connectivity == 8:
        pairs += [(first[:, 1:], last[:, :-1]), (first[:, :-1], last[:, 1:])]
    west, east = (np.concatenate([p[i].ravel() for p in pairs]) for i in (0, 1))
    both = (west > 0) & (east > 0)
    links = coo_matrix(
        (np.ones(np.count_nonzero(both)), (west[both] - 1, east[both] - 1)),
        shape=(n_labels, n_labels),
    )
    _, part = connected_components(links, directed=False)
    # numbered by the first cell of each, as without a seam
    _, order, inverse = np.unique(part, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(order))
    lookup = np.concatenate([[0], rank[inverse] + 1]).astype(np.int32)
    return lookup[labels]
