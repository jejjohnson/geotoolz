"""`geopatcher.spatial.sampler` — Where patch anchors go.

`RegularStride` (a grid), `GeodesicStride` (boxes in km over the sphere),
`JitteredStride`, `Random`, `PoissonDisk`, `Explicit` anchors,
`ExplicitCoords` (CRS coordinates), `AlongTrack` (a swath track);
`Sampler` is the base. `IncompleteScanConfiguration` is
raised by ``check_full_scan=True`` when a stride would drop pixels.
"""

from __future__ import annotations

from geopatcher._src.exceptions import (
    IncompleteScanConfiguration,
)
from geopatcher._src.spatial.sampler import (
    AlongTrack,
    Explicit,
    ExplicitCoords,
    GeodesicStride,
    JitteredStride,
    PoissonDisk,
    Random,
    RegularStride,
    Sampler,
)


__all__ = [
    "AlongTrack",
    "Explicit",
    "ExplicitCoords",
    "GeodesicStride",
    "IncompleteScanConfiguration",
    "JitteredStride",
    "PoissonDisk",
    "Random",
    "RegularStride",
    "Sampler",
]
