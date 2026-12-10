"""Reader and writer operators for geospatial rasters."""

from __future__ import annotations

from geoops.io._src.errors import GeoToolzIOError
from geoops.io._src.operators import (
    IcechunkWrite,
    LoadFromEE,
    LoadFromSTAC,
    ReadBounds,
    ReadCenterCoords,
    ReadHDF,
    ReadNetCDF,
    ReadPolygon,
    ReadReprojectLike,
    ReadTile,
    ReadToCRS,
    ReadWindow,
    SinkOperator,
    SourceOperator,
    WriteCOG,
    WriteGeoTIFF,
    WriteIcechunk,
    WriteZarr,
)


__all__ = [
    "GeoToolzIOError",
    "IcechunkWrite",
    "LoadFromEE",
    "LoadFromSTAC",
    "ReadBounds",
    "ReadCenterCoords",
    "ReadHDF",
    "ReadNetCDF",
    "ReadPolygon",
    "ReadReprojectLike",
    "ReadTile",
    "ReadToCRS",
    "ReadWindow",
    "SinkOperator",
    "SourceOperator",
    "WriteCOG",
    "WriteGeoTIFF",
    "WriteIcechunk",
    "WriteZarr",
]
