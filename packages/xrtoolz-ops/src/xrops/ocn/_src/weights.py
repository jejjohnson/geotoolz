"""Relaxation weights: where a model is pulled towards a reference, and how much."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import gridax
import numpy as np
import xarray as xr

from xrops._src.collocated import Geometry, Grid as Grid2D, on_grid
from xrops.grad._src.constants import EARTH_RADIUS
from xrops.interpolate import Grid, kde_to_grid
from xrops.ocn._src.basin import grid_axes


type WeightKind = Literal["distance_to_coast", "open_boundary", "observation_density"]
type Profile = Literal["linear", "cosine", "tanh"]
type Side = Literal["south", "north", "west", "east"]

_SIDES = ("south", "north", "west", "east")


def compute_weight_map(
    ds: xr.Dataset,
    kind: WeightKind,
    *,
    mask: str = "mask",
    width_km: float | None = None,
    width_cells: int | None = None,
    sides: Sequence[Side] = _SIDES,
    radius_km: float | None = None,
    grid: xr.Dataset | None = None,
    profile: Profile = "cosine",
    dims: tuple[str, str] = ("lon", "lat"),
    geometry: Geometry = "spherical",
) -> xr.DataArray:
    """A map of weights from 0 to 1, for nudging a model or damping its edges.

    A model relaxes a field ``q`` to a reference at the rate ``w / τ``, so 1 is
    the full pull and 0 leaves the model free. With ``s`` a distance over a width,
    a ramp is ``w = 1 - gridax.ramp(s, profile)``: 1 at distance 0, and 0 from
    ``s = 1`` on. The kinds:

    - ``"distance_to_coast"``: a ramp over ``width_km`` from the nearest land cell
      (`gridax.distance_to_coast`). Land has 1. Without land all is 0.
    - ``"open_boundary"``: a ramp over ``width_cells`` from each of ``sides``
      (``1 - gridax.make_sponge``). Where two meet, the larger pull or more wins:
      ``1 - (1 - w₁)(1 - w₂)``.
    - ``"observation_density"``: how densely the points of ``ds`` lie round each
      cell of ``grid``, smoothed with a Gaussian of standard deviation
      ``radius_km`` and divided by its largest value
      (`xrops.interpolate.kde_to_grid`, the ``[sklearn]`` extra).

    Args:
        ds: The model grid with ``mask`` (1 in the ocean), or for
            ``"observation_density"`` the observations, with ``lon`` and ``lat``.
        kind: Which map.
        mask: Name of the ocean mask.
        width_km: Width of the ramp from the coast, in the kilometres of the grid.
        width_cells: Width of the ramp from the open sides, in cells.
        sides: The open sides.
        radius_km: Smoothing radius of the observations.
        grid: The model grid of the observations: a basin bundle, or 1-D ``lon``
            and ``lat``.
        profile: Shape of the ramps: ``"linear"``, ``"cosine"`` (flat at both
            ends) or ``"tanh"`` (steepest at distance 0).
        dims: The (x, y) dims of ``mask``; ``("x", "y")`` for a basin bundle.
        geometry: ``"spherical"`` for degrees, ``"cartesian"`` for metres.

    Returns:
        The weights, named ``"weight"``, on the dims of ``mask`` or of ``grid``.

    Raises:
        ValueError: An unknown ``kind`` or side, or a missing or non-positive
            width or radius.

    Example:
        >>> wet = np.ones((3, 5), dtype="int8")
        >>> wet[:, 0] = 0  # land in the west
        >>> ds = xr.Dataset(
        ...     {"mask": (("y", "x"), wet)},
        ...     coords={"x": 10e3 * np.arange(5.0), "y": 10e3 * np.arange(3.0)},
        ... )
        >>> w = compute_weight_map(
        ...     ds,
        ...     "distance_to_coast",
        ...     width_km=40.0,
        ...     profile="linear",
        ...     dims=("x", "y"),
        ...     geometry="cartesian",
        ... )
        >>> w.values[1].tolist()
        [1.0, 0.75, 0.5, 0.25, 0.0]
    """
    if kind == "distance_to_coast":
        width = 1e3 * _positive(width_km, "width_km", kind)
        weight = _coast(ds[mask], width, profile, dims, geometry)
        method = f"{width_km=}, {profile=}"
    elif kind == "open_boundary":
        cells = _positive(width_cells, "width_cells", kind)
        weight = _open_boundary(ds[mask], int(cells), sides, profile, dims)
        method = f"{width_cells=}, sides={tuple(sides)}, {profile=}"
    elif kind == "observation_density":
        radius = 1e3 * _positive(radius_km, "radius_km", kind)
        if grid is None:
            raise ValueError("kind='observation_density' needs grid=, the model grid")
        weight = _density(ds, grid, radius)
        method = f"{radius_km=}"
    else:
        raise ValueError(
            "kind must be 'distance_to_coast', 'open_boundary' or "
            f"'observation_density'; got {kind!r}"
        )
    weight.attrs = {
        "long_name": f"relaxation weight ({kind.replace('_', ' ')})",
        "units": "1",
        "valid_range": [0.0, 1.0],
        "history": f"compute_weight_map({kind!r}, {method})",
    }
    return weight.rename("weight")


def _positive(value: float | None, name: str, kind: str) -> float:
    if value is None or not value > 0:
        raise ValueError(f"kind={kind!r} needs a positive {name}; got {value}")
    return value


def _coast(
    mask: xr.DataArray,
    width: float,
    profile: Profile,
    dims: tuple[str, str],
    geometry: Geometry,
) -> xr.DataArray:
    def kernel(wet: np.ndarray, grid: Grid2D) -> np.ndarray:
        return 1.0 - gridax.ramp(gridax.distance_to_coast(wet, grid) / width, profile)

    # in memory: the nearest land can be in any chunk
    return on_grid(
        kernel, (mask > 0).compute(), dims=dims, geometry=geometry, wrap=True
    )


def _open_boundary(
    mask: xr.DataArray,
    width: int,
    sides: Sequence[Side],
    profile: Profile,
    dims: tuple[str, str],
) -> xr.DataArray:
    if unknown := [side for side in sides if side not in _SIDES]:
        raise ValueError(f"sides must be among {_SIDES}; got {unknown}")
    xdim, ydim = dims
    walls = []
    for dim, first, last in ((ydim, "south", "north"), (xdim, "west", "east")):
        pair = (first in sides, last in sides)
        falls = dim in mask.coords and bool(mask[dim][0] > mask[dim][-1])
        walls.append(pair[::-1] if falls else pair)
    plane = mask.isel({d: 0 for d in mask.dims if d not in dims}, drop=True)
    plane = plane.transpose(ydim, xdim)
    return plane.copy(data=1.0 - gridax.make_sponge(plane.shape, width, profile, walls))


def _density(ds: xr.Dataset, grid: xr.Dataset, radius: float) -> xr.DataArray:
    axes, _ = grid_axes(grid)
    density = kde_to_grid(
        ds["lon"].values,
        ds["lat"].values,
        Grid(lon=axes["lon"], lat=axes["lat"]),
        bandwidth=radius / EARTH_RADIUS,
        metric="haversine",
    )
    weight = density.transpose("lat", "lon").values
    # observations far from the grid give it no weight, not 0 / 0
    weight = weight / (weight.max() or 1.0)
    template = xr.zeros_like(grid["lat"] * grid["lon"])
    return template.copy(data=weight)
