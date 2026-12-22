"""Layer-1 operators of :mod:`xrops.lagrangian`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import xarray as xr

from xrops._src.operator import Operator
from xrops.lagrangian._src.advect import Method, advect_particles
from xrops.lagrangian._src.diagnostics import (
    connectivity_matrix,
    ftle,
    pair_dispersion,
    residence_time,
)
from xrops.lagrangian._src.seed import (
    Strategy,
    check_seed_arguments,
    seed_particles,
)


def _floats(values: Sequence[float] | xr.DataArray | None) -> list[float] | None:
    return None if values is None else np.atleast_1d(np.asarray(values, float)).tolist()


class SeedParticles(Operator):
    """Release particles on the domain of a Dataset.

    Wraps :func:`seed_particles`; the arguments are its own.

    Args:
        strategy: ``"grid"``, ``"region"`` or ``"explicit"``.
        spacing: The distance between seeds [degrees], or ``None`` for one per
            node.
        region: A boolean mask on ``(lat, lon)``, for ``"region"``.
        lon: Longitudes, for ``"explicit"``.
        lat: Latitudes, for ``"explicit"``.
        time: The release time, or ``None`` for the Dataset's first.
    """

    def __init__(
        self,
        *,
        strategy: Strategy = "grid",
        spacing: float | None = None,
        region: xr.DataArray | None = None,
        lon: Sequence[float] | xr.DataArray | None = None,
        lat: Sequence[float] | xr.DataArray | None = None,
        time: Any | None = None,
    ) -> None:
        check_seed_arguments(strategy, spacing, region, lon, lat)
        self.strategy = strategy
        self.spacing = spacing
        self.region = region
        self.lon = _floats(lon)
        self.lat = _floats(lat)
        self.time = time

    def _apply(self, ds: xr.Dataset) -> xr.Dataset:
        return seed_particles(
            ds,
            strategy=self.strategy,
            spacing=self.spacing,
            region=self.region,
            lon=self.lon,
            lat=self.lat,
            time=self.time,
        )

    def get_config(self) -> dict[str, Any]:
        # A mask is not JSON-safe: the config says what it was, as that of
        # RegionScores does, and a caller gives it again.
        region = self.region
        return {
            "strategy": self.strategy,
            "spacing": self.spacing,
            "region": None
            if region is None
            else {"kind": "DataArray", "name": region.name, "dims": list(region.dims)},
            "lon": self.lon,
            "lat": self.lat,
            "time": None if self.time is None else str(np.datetime64(self.time, "ns")),
        }


class AdvectParticles(Operator):
    """Carry particles along a gridded velocity: ``op(ds, particles)``.

    Wraps :func:`advect_particles`; the arguments are its own.

    Args:
        u_var: The eastward velocity [m s⁻¹].
        v_var: The northward velocity [m s⁻¹].
        dt: The time step, negative to run backward.
        steps: The number of steps, or ``None`` for as many as fit.
        method: ``"rk4"`` or ``"rk2"``.
    """

    def __init__(
        self,
        *,
        u_var: str = "u",
        v_var: str = "v",
        dt: str | pd.Timedelta = "1h",
        steps: int | None = None,
        method: Method = "rk4",
    ) -> None:
        self.u_var = u_var
        self.v_var = v_var
        self.dt = str(dt)
        self.steps = steps
        self.method = method

    def _apply(self, ds: xr.Dataset, particles: xr.Dataset) -> xr.Dataset:
        return advect_particles(ds, particles, **self.get_config())

    def get_config(self) -> dict[str, Any]:
        return {
            "u_var": self.u_var,
            "v_var": self.v_var,
            "dt": self.dt,
            "steps": self.steps,
            "method": self.method,
        }


class PairDispersion(Operator):
    """The mean squared separation of pairs of particles, over time.

    Args:
        pairs: Integers of shape (pair, 2), or ``None`` for every pair.
    """

    def __init__(self, *, pairs: Any = None) -> None:
        self.pairs = None if pairs is None else np.asarray(pairs).tolist()

    def _apply(self, trajectories: xr.Dataset) -> xr.DataArray:
        return pair_dispersion(trajectories, pairs=self.pairs)

    def get_config(self) -> dict[str, Any]:
        return {"pairs": self.pairs}


class _RegionOperator(Operator):
    """An operator that holds regions, which a config can only name."""

    #: The regions and the grid are live data that a config cannot carry.
    forbid_in_yaml: ClassVar[bool] = True

    regions: Any
    grid: xr.Dataset | None

    def get_config(self) -> dict[str, Any]:
        # The regions are not JSON-safe: a caller gives them again.
        return {
            "regions": {"kind": type(self.regions).__name__},
            "grid": None if self.grid is None else {"kind": "Dataset"},
        }


class ResidenceTime(_RegionOperator):
    """How long each particle spends in each region.

    Args:
        regions: An integer mask, a dict of boolean masks or
            ``regionmask.Regions``.
        grid: The cells of ``regionmask.Regions``.
    """

    def __init__(self, *, regions: Any, grid: xr.Dataset | None = None) -> None:
        self.regions = regions
        self.grid = grid

    def _apply(self, trajectories: xr.Dataset) -> xr.DataArray:
        return residence_time(trajectories, regions=self.regions, grid=self.grid)


class ConnectivityMatrix(_RegionOperator):
    """The fraction of the particles of each region that reach each region.

    Args:
        regions: An integer mask, a dict of boolean masks or
            ``regionmask.Regions``.
        grid: The cells of ``regionmask.Regions``.
        visited: Count a visit at any time rather than the end.
    """

    def __init__(
        self,
        *,
        regions: Any,
        grid: xr.Dataset | None = None,
        visited: bool = False,
    ) -> None:
        self.regions = regions
        self.grid = grid
        self.visited = visited

    def _apply(self, trajectories: xr.Dataset) -> xr.DataArray:
        return connectivity_matrix(
            trajectories, regions=self.regions, grid=self.grid, visited=self.visited
        )

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "visited": self.visited}


class FTLE(Operator):
    """The finite-time Lyapunov exponent at each particle: ``op(ds, particles)``.

    Wraps :func:`ftle`; the arguments are its own.

    Args:
        integration_time: The length of the flow map, negative for a backward one.
        u_var: The eastward velocity [m s⁻¹].
        v_var: The northward velocity [m s⁻¹].
        dt: The length of a step.
        method: ``"rk4"`` or ``"rk2"``.
    """

    def __init__(
        self,
        *,
        integration_time: str | pd.Timedelta,
        u_var: str = "u",
        v_var: str = "v",
        dt: str | pd.Timedelta = "1h",
        method: Method = "rk4",
    ) -> None:
        self.integration_time = str(integration_time)
        self.u_var = u_var
        self.v_var = v_var
        self.dt = str(dt)
        self.method = method

    def _apply(self, ds: xr.Dataset, particles: xr.Dataset) -> xr.DataArray:
        return ftle(ds, particles, **self.get_config())

    def get_config(self) -> dict[str, Any]:
        return {
            "integration_time": self.integration_time,
            "u_var": self.u_var,
            "v_var": self.v_var,
            "dt": self.dt,
            "method": self.method,
        }


__all__ = [
    "FTLE",
    "AdvectParticles",
    "ConnectivityMatrix",
    "PairDispersion",
    "ResidenceTime",
    "SeedParticles",
]
