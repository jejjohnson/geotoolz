"""`Scene`: one acquisition's data, viewing geometry and provenance together.

Not a carrier of its own: the georeference stays on the `GeoArray` or the
`GeoSwath` it holds. Per-pixel angles need a carrier beside the data because
attrs hold metadata only and refuse 2-D arrays.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from typing import Any

from geoarray._src.array import GeoArray, _expand_key
from geoarray._src.backend import xarray_module
from geoarray._src.carriers import GeoSwath
from geoarray._src.errors import GridMismatchError
from geoarray._src.geometry import _require_same_grid, require_equal_leaves


__all__ = ["VIEWING_ANGLES", "Scene"]

#: The labels of `Scene.geometry`'s ``angle`` dim, in order: solar zenith,
#: solar azimuth, view zenith and view azimuth.
VIEWING_ANGLES: tuple[str, ...] = ("sza", "saa", "vza", "vaa")


def _require_same_pixels(data: Any, geometry: Any) -> Any:
    """``geometry``, checked to lie on ``data``'s grid or swath."""
    if type(data) is not type(geometry):
        raise GridMismatchError(
            f"Scene: data is a {type(data).__name__} and geometry a "
            f"{type(geometry).__name__}; both lie on one grid or one swath"
        )
    if isinstance(data, GeoArray):
        return _require_same_grid([data, geometry], "Scene")[1]
    if geometry.crs != data.crs:
        raise GridMismatchError(
            f"Scene: geometry has CRS {geometry.crs}, not {data.crs}"
        )
    for name in ("lat", "lon"):
        require_equal_leaves(
            getattr(geometry, name),
            getattr(data, name),
            f"Scene: geometry has another {name} than data",
        )
    return geometry


@dataclasses.dataclass(frozen=True, eq=False)
class Scene:
    """One acquisition: its data, its viewing geometry and its provenance.

    It knows no sensor: the units and the bands are described by the data
    carrier, and what they must be is a contract's business
    (``geocontracts``).

    A `Scene` is not a JAX pytree, since its id and time would recompile a
    jitted function for every scene: pass ``scene.data`` instead.

    Args:
        data: ``(band, y, x)`` or ``(band, row, col)``, with the band
            description in its coordinates and attrs. No ``time`` dim.
        geometry: ``(4, y, x)`` or ``(4, row, col)`` angles in degrees on the
            data's pixels, with an ``angle`` dim labelled `VIEWING_ANGLES`
            (``LabelAxis("angle", VIEWING_ANGLES)``); ``None`` when the
            product has none.
        scene_id: The provider's name of the acquisition.
        time: When it was acquired, with a time zone; stored in UTC.
        sensor: The instrument (``"EMIT"``).
        snapshot: The pinned version of the archive it was read from.

    Raises:
        TypeError: ``data`` or ``geometry`` is not a `GeoArray` or `GeoSwath`.
        ValueError: ``data`` has a ``time`` dim, ``geometry`` is not labelled
            as above, or ``time`` has no time zone.
        GridMismatchError: ``data`` and ``geometry`` are on different pixels.

    Example:
        >>> import numpy as np
        >>> from datetime import UTC, datetime
        >>> from geoarray import GeoArray
        >>> from geoarray.coords import LabelAxis
        >>> t = (60, 0, 600000, 0, -60, 3550000)
        >>> scene = Scene(
        ...     data=GeoArray(np.zeros((2, 8, 8)), t, 32613, dims="band y x"),
        ...     geometry=GeoArray(np.zeros((4, 8, 8)), t, 32613, dims="angle y x",
        ...                       coords=(LabelAxis("angle", VIEWING_ANGLES),)),
        ...     scene_id="granule-1",
        ...     time=datetime(2026, 7, 1, 10, 30, tzinfo=UTC),
        ...     sensor="toy",
        ... )
        >>> window = scene[:, 2:6, :4]
        >>> window.data.shape, window.geometry.shape, window.scene_id
        ((2, 4, 4), (4, 4, 4), 'granule-1')
        >>> scene.geometry.sel(angle="sza").shape
        (8, 8)
    """

    data: GeoArray | GeoSwath
    geometry: GeoArray | GeoSwath | None
    scene_id: str
    time: datetime
    sensor: str
    snapshot: str | None = None

    def __post_init__(self) -> None:
        for name in ("data", "geometry"):
            value = getattr(self, name)
            if name == "geometry" and value is None:
                continue
            if not isinstance(value, GeoArray | GeoSwath):
                raise TypeError(
                    f"Scene: {name} is a GeoArray or a GeoSwath, got "
                    f"{type(value).__name__}"
                )
        if "time" in self.data.dims:
            raise ValueError(
                f"Scene holds one acquisition, but data has dims {self.data.dims}: "
                "select one time first"
            )
        if self.time.utcoffset() is None:
            raise ValueError(
                f"Scene: time {self.time.isoformat()} has no time zone; UTC is "
                "time.replace(tzinfo=UTC)"
            )
        object.__setattr__(self, "time", self.time.astimezone(UTC))
        if self.geometry is not None:
            self._check_geometry()

    def _check_geometry(self) -> None:
        geometry = self.geometry
        assert geometry is not None
        dims = ("angle", *self.data.dims[-2:])
        checked = _require_same_pixels(self.data, geometry)
        if geometry.dims != dims or geometry.labels("angle") != VIEWING_ANGLES:
            raise ValueError(
                f"Scene: geometry has dims {dims} with the angles labelled "
                f"{VIEWING_ANGLES}, got dims {geometry.dims}"
                + (
                    f" labelled {geometry.labels('angle')}"
                    if "angle" in geometry.dims
                    else ""
                )
            )
        object.__setattr__(self, "geometry", checked)

    def isel(self, selection: dict[str, Any] | None = None, **by_dim: Any) -> Scene:
        """Select by position: a window cuts both carriers, a band the data only.

        Example:
            ``scene.isel(row=slice(0, 256), col=slice(0, 256))``
        """
        wanted = {**(selection or {}), **by_dim}
        spatial = {d: k for d, k in wanted.items() if d in self.data.dims[-2:]}
        geometry = self.geometry
        if geometry is not None and spatial:
            geometry = geometry.isel(spatial)
        return dataclasses.replace(self, data=self.data.isel(wanted), geometry=geometry)

    def __getitem__(self, key: Any) -> Scene:
        """`isel` by axis of ``data``: ``scene[:, 0:256, 0:256]``."""
        key = _expand_key(key, self.data.ndim)
        return self.isel(dict(zip(self.data.dims, key, strict=True)))

    def to_xarray(self) -> Any:
        """The scene as a ``Dataset`` of ``data`` and ``geometry`` (``[xarray]``).

        The provenance is in the ``Dataset``'s attrs, with ``time`` in ISO
        8601.
        """
        return xarray_module().scene_to_xarray(self)

    @classmethod
    def from_xarray(cls, obj: Any) -> Scene:
        """A ``Dataset`` that `to_xarray` wrote, as a `Scene`."""
        return xarray_module().scene_from_xarray(obj)

    def identical(self, other: object) -> bool:
        """Equal provenance and `identical` carriers."""
        if not isinstance(other, Scene):
            return False
        if self.geometry is None or other.geometry is None:
            same_geometry = self.geometry is other.geometry
        else:
            same_geometry = self.geometry.identical(other.geometry)
        return (
            same_geometry
            and self.data.identical(other.data)
            and (self.scene_id, self.time, self.sensor, self.snapshot)
            == (other.scene_id, other.time, other.sensor, other.snapshot)
        )
