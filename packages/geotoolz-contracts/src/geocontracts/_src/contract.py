"""Data contracts: level × variable × shape, with the metadata a user needs.

Levels and L4's stages follow jejjohnson/geostack#486, shapes
jejjohnson/geostack#487.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from geocontracts._src.validation import (
    Issue,
    Severity,
    ValidationReport,
    validate_variable,
)
from geocontracts._src.variable import (
    CH4_ENHANCEMENT,
    TOA_SPECTRAL_RADIANCE,
    U10,
    V10,
    Variable,
    resolve,
)


class Level(StrEnum):
    """What information the data holds, not which tool made it."""

    L0 = "L0"  # raw instrument output: counts, packets
    L1 = "L1"  # calibrated, georeferenced measurements
    L2 = "L2"  # a geophysical variable per measurement, gaps where retrieval fails
    L3 = "L3"  # L2 on a common grid or as objects, nothing where nothing was observed
    L4 = "L4"  # any value supplied by a model or a prior
    L5 = "L5"  # custom products built across scenes or time


class Stage(StrEnum):
    """Which observations an L4 estimate uses, relative to its valid time.

    An L5 product inherits the stage of the L4 it is built on. A product that
    mixes stages takes the weakest: forecast, then analysis, then reanalysis.
    """

    FORECAST = "forecast"  # observations before the valid time
    ANALYSIS = "analysis"  # observations up to the valid time
    REANALYSIS = "reanalysis"  # observations after it too, one fixed system


class Shape(StrEnum):
    """The shape of the data, which picks its carrier."""

    SCENE = "scene"  # one acquisition on its own geometry: GeoArray, GeoSwath
    FIELD = "field"  # a shared grid with named coordinates, usually time: xarray
    COLLECTION = "collection"  # discrete things: GeoPoints, tables


_LAT_DIMS = frozenset({"lat", "latitude"})
_COLLECTION_DIMS = frozenset({"obs", "station", "plume"})
#: a swath's dims: a carrier's, and TROPOMI's
_SWATH_DIMS = ({"row", "col"}, {"scanline", "ground_pixel"})
#: `geoarray.coords.SpectralAxis` field -> the name a contract requires
_SPECTRAL_FIELDS = {"wavelength_nm": "wavelengths", "fwhm_nm": "fwhm"}


def _shapes(x: Any) -> tuple[Shape, ...]:
    """The shapes the dims of ``x`` allow.

    ========================================  =================
    Dims                                      Shapes
    ========================================  =================
    ``obs``, ``station`` or ``plume``         collection
    ``row col``, ``scanline ground_pixel``    scene
    ``lat lon``                               field
    ``y x`` with more than one ``time``       field
    ``y x``                                   scene or field
    ========================================  =================
    """
    dims = tuple(x.dims)
    if _COLLECTION_DIMS.intersection(dims):
        return (Shape.COLLECTION,)
    if any(swath.issubset(dims) for swath in _SWATH_DIMS):
        return (Shape.SCENE,)
    if _LAT_DIMS.intersection(dims):
        return (Shape.FIELD,)
    if {"y", "x"}.issubset(dims):
        if "time" in dims and x.shape[dims.index("time")] > 1:
            return (Shape.FIELD,)
        return (Shape.SCENE, Shape.FIELD)
    return ()


def _coordinate_metadata(coords: Any) -> dict[str, Any]:
    """What the coordinates of a carrier or an xarray object say, by name."""
    if isinstance(coords, Mapping):  # xarray
        named = dict(coords)
        if "wavelength" in named:
            named.setdefault("wavelengths", named["wavelength"])
        return named
    return {
        name: getattr(axis, field)
        for axis in coords
        for field, name in _SPECTRAL_FIELDS.items()
        if getattr(axis, field, None) is not None
    }


@dataclass(frozen=True)
class Contract:
    """What the data on one edge must be.

    Args:
        level: The data level, ``"L0"`` to ``"L5"``.
        variable: The quantity: a `Variable`, or its name in `REGISTRY`.
        shape: ``"scene"``, ``"field"`` or ``"collection"``.
        requires: Metadata that must be present, as an attr or a coordinate.
        stage: ``"forecast"``, ``"analysis"`` or ``"reanalysis"``; L4 and L5
            only.

    Raises:
        ValueError: An unknown level, shape or stage, or a stage on L0 to L3.
        KeyError: A variable name that is not in `REGISTRY`.

    Example:
        >>> import numpy as np
        >>> import xarray as xr
        >>> wind = Contract("L4", "u10", "field", stage="reanalysis")
        >>> dims = ("time", "lat", "lon")
        >>> u10 = xr.DataArray(np.zeros((2, 3, 4)), dims=dims, attrs={"units": "knots"})
        >>> [issue.code for issue in wind.check(u10).errors()]
        ['wrong_units']
        >>> wind.check(u10.assign_attrs(units="m s-1")).ok
        True
    """

    level: Level | str
    variable: Variable | str
    shape: Shape | str
    requires: tuple[str, ...] = ()
    stage: Stage | str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "level", Level(self.level))
        object.__setattr__(self, "variable", resolve(self.variable))
        object.__setattr__(self, "shape", Shape(self.shape))
        object.__setattr__(self, "requires", tuple(self.requires))
        if self.stage is not None:
            object.__setattr__(self, "stage", Stage(self.stage))
            if self.level not in (Level.L4, Level.L5):
                raise ValueError(
                    f"only L4 and L5 have a stage, got {self.level} · {self.stage}"
                )

    def check(self, x: Any) -> ValidationReport:
        """Check ``x`` against the contract.

        The units, the standard name, the value range, the shape and the
        required metadata are checked. The level and the stage are what the
        producer states: no array can prove them.

        Args:
            x: A geoarray carrier, a `geoarray.Scene` (its data is checked),
                an :class:`xarray.DataArray`, or an :class:`xarray.Dataset`
                that holds the variable by its name.

        Returns:
            A report whose issue codes name the field that fails:
            ``"missing_units"``, ``"wrong_shape"``, ``"missing_fwhm"``. A
            missing standard name is a warning, so ``ok`` stays true.

        Raises:
            TypeError: ``x`` has no dims and attrs.
        """
        variable = resolve(self.variable)
        report = ValidationReport()

        def fail(code: str, message: str) -> None:
            report.add(Issue(variable.name, Severity.ERROR, code, message))

        if hasattr(x, "scene_id") and hasattr(x, "geometry"):  # a Scene
            x = x.data
        if hasattr(x, "data_vars"):  # a Dataset
            if variable.name not in x.data_vars:
                fail("missing_variable", f"not in {sorted(map(str, x.data_vars))}")
                return report
            metadata = {
                **_coordinate_metadata(x.coords),
                **x.attrs,
                **x[variable.name].attrs,
            }
            x = x[variable.name]
        elif isinstance(getattr(x, "attrs", None), Mapping) and hasattr(x, "dims"):
            metadata = {**_coordinate_metadata(x.coords), **x.attrs}
        else:
            raise TypeError(
                "Contract.check takes a geoarray carrier, a DataArray or a "
                f"Dataset, got {type(x).__name__}"
            )

        for issue in validate_variable(x, variable).issues:
            if issue.code == "missing_units":
                issue = replace(issue, severity=Severity.ERROR)
            report.add(issue)
        if self.shape not in _shapes(x):
            fail("wrong_shape", f"dims {tuple(x.dims)} are not a {self.shape}")
        for name in self.requires:
            if metadata.get(name) is None:
                fail(f"missing_{name}", f"no {name!r} in the attrs or coordinates")
        return report


#: an optical radiance scene: band centres and widths in nm beside the data
L1_RADIANCE_SCENE = Contract(
    level="L1",
    variable=TOA_SPECTRAL_RADIANCE,
    shape="scene",
    requires=("wavelengths", "fwhm"),
)

#: a methane enhancement raster of one acquisition, as a matched filter gives
L2_CH4_ENHANCEMENT_SCENE = Contract(level="L2", variable=CH4_ENHANCEMENT, shape="scene")

#: ERA5's 10 m wind: one contract for each component
L4_REANALYSIS_WIND: tuple[Contract, Contract] = (
    Contract("L4", U10, "field", stage="reanalysis"),
    Contract("L4", V10, "field", stage="reanalysis"),
)
