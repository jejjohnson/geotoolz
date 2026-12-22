"""Where particles start: on a grid, in a region or at given points."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import xarray as xr

from xrops.lagrangian._src.schema import make_trajectory


Strategy = Literal["grid", "region", "explicit"]
STRATEGIES: tuple[str, ...] = ("grid", "region", "explicit")


def check_seed_arguments(
    strategy: str, spacing: Any, region: Any, lon: Any, lat: Any
) -> None:
    """Raise unless the arguments are those of the strategy.

    Raises:
        ValueError: If the strategy is unknown, needs an argument that is not
            given, or is given one that it does not use.
        TypeError: If ``region`` is not a boolean DataArray.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
    if (strategy == "explicit") != (lon is not None and lat is not None) or (
        (lon is None) != (lat is None)
    ):
        raise ValueError(
            "strategy='explicit' needs both lon= and lat=, and the others neither"
        )
    if (strategy == "region") != (region is not None):
        raise ValueError("strategy='region' needs region=, and the others do not")
    if spacing is not None:
        if strategy == "explicit":
            raise ValueError("strategy='explicit' takes no spacing=")
        if not spacing > 0:
            raise ValueError(f"spacing must be positive degrees, got {spacing}")
    if region is not None and (
        not isinstance(region, xr.DataArray) or region.dtype != bool
    ):
        raise TypeError("region must be a boolean xr.DataArray on (lat, lon)")


def _nodes(coord: xr.DataArray, spacing: float | None) -> np.ndarray:
    """The coordinate's own values, or points every ``spacing`` over its range."""
    values = coord.values.astype(float)
    if spacing is None:
        return values
    low, high = values.min(), values.max()
    # the tolerance keeps the last point when the spacing divides the range
    return low + spacing * np.arange(int((high - low) / spacing + 1e-9) + 1)


def seed_particles(
    ds: xr.Dataset,
    *,
    lon: Sequence[float] | xr.DataArray | None = None,
    lat: Sequence[float] | xr.DataArray | None = None,
    strategy: Strategy = "grid",
    spacing: float | None = None,
    region: xr.DataArray | None = None,
    time: Any | None = None,
) -> xr.Dataset:
    """Particles at rest at one time, as a trajectory Dataset of length one.

    Args:
        ds: The velocity Dataset the particles are for, with 1-D ``lon`` and
            ``lat`` coordinates and, unless ``time`` is given, a ``time`` one.
        lon: Longitudes of the particles, for ``strategy="explicit"``.
        lat: Latitudes of the particles, one per longitude.
        strategy: ``"grid"`` covers the range of ``ds``, ``"region"`` the True
            cells of ``region``, and ``"explicit"`` takes ``lon`` and ``lat``.
        spacing: The distance between seeds [degrees] along each axis, or
            ``None`` for one seed per node of ``ds`` (or of ``region``).
        region: A boolean mask on ``(lat, lon)``, such as "wet and inside the
            Alboran Sea". With ``spacing``, a seed is kept when the nearest cell
            is True.
        time: The release time, or ``None`` for the first time of ``ds``.

    Returns:
        A Dataset that follows the schema of :mod:`xrops.lagrangian`, with one
        time. Seeds of a grid are ordered by latitude, then longitude.

    Raises:
        ValueError: If the arguments do not fit the strategy, ``lon`` and
            ``lat`` differ in length, there is no release time, or no seed is
            left.
        TypeError: If ``region`` is not a boolean DataArray.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> ds = xr.Dataset(coords={
        ...     "time": np.array(["2020-01-01"], dtype="datetime64[ns]"),
        ...     "lat": [36.0, 37.0], "lon": [-5.0, -4.0, -3.0]})
        >>> seeds = seed_particles(ds, spacing=0.5)
        >>> dict(seeds.sizes)
        {'particle': 15, 'time': 1}
        >>> seeds["lon"].values[:3, 0]
        array([-5. , -4.5, -4. ])
    """
    check_seed_arguments(strategy, spacing, region, lon, lat)
    if time is None:
        if "time" not in ds.coords:
            raise ValueError("ds has no 'time' coordinate: give the release time=")
        time = np.atleast_1d(ds["time"].values)[0]
    if strategy == "explicit":
        x = np.atleast_1d(np.asarray(lon, dtype=float))
        y = np.atleast_1d(np.asarray(lat, dtype=float))
        if x.shape != y.shape or x.ndim != 1:
            raise ValueError(
                f"lon and lat must be 1-D of one length, got {x.shape} and {y.shape}"
            )
    else:
        frame = ds if region is None else region
        lons, lats = _nodes(frame["lon"], spacing), _nodes(frame["lat"], spacing)
        y, x = (axis.ravel() for axis in np.meshgrid(lats, lons, indexing="ij"))
        if region is not None:
            # the nearest lookup needs monotonic axes, which a wrapped longitude is not
            keep = (
                region.sortby(["lat", "lon"])
                .sel(
                    lon=xr.DataArray(x, dims="particle"),
                    lat=xr.DataArray(y, dims="particle"),
                    method="nearest",
                )
                .values
            )
            x, y = x[keep], y[keep]
    if x.size == 0:
        raise ValueError("no particle to seed: the region has no True cell at a seed")
    release = np.asarray([time], dtype="datetime64[ns]")
    return make_trajectory(x[:, None], y[:, None], time=release)


__all__ = ["Strategy", "check_seed_arguments", "seed_particles"]
