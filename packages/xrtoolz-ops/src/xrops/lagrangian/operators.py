"""Layer-1 operators of :mod:`xrops.lagrangian`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import xarray as xr

from xrops._src.operator import Operator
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


__all__ = ["SeedParticles"]
