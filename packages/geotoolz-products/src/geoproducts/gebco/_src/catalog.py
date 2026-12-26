"""Curated catalog of global bathymetry grids.

``extras["url"]`` is the OPeNDAP address of the grid. Both servers were read
without a login in December 2026.
"""

from __future__ import annotations

from typing import Any

from geocontracts import (
    BATHYMETRY,
    ELEVATION,
    LAND_MASK,
    BBox,
    Level,
)

from geoproducts._src.archive import DatasetInfo


_CEDA = "https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global"
_VARIABLES = (BATHYMETRY, LAND_MASK, ELEVATION)

_GEBCO_2026: dict[str, Any] = {
    "source": "gebco",
    "variables": _VARIABLES,
    "spatial_coverage": BBox.global_(),
    "doi": "10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa",
    "license": "Public domain; not for navigation",
}


GEBCO_DATASETS: dict[str, DatasetInfo] = {
    "gebco_2026": DatasetInfo(
        dataset_id="gebco_2026",
        title="GEBCO_2026 Grid (15 arc-seconds, ice surface)",
        level=Level.L4,
        notes=(
            "Elevation in whole metres above mean sea level, cell-centred. Over "
            "Greenland and Antarctica it is the top of the ice."
        ),
        extras={
            "url": f"{_CEDA}/gebco_2026/ice_surface_elevation/netcdf/GEBCO_2026.nc"
        },
        **_GEBCO_2026,
    ),
    "gebco_2026_sub_ice": DatasetInfo(
        dataset_id="gebco_2026_sub_ice",
        title="GEBCO_2026 Grid (15 arc-seconds, under the ice)",
        level=Level.L4,
        notes=(
            "As gebco_2026, with the bedrock under the ice sheets, so the "
            "cavities under the ice shelves are sea."
        ),
        extras={
            "url": f"{_CEDA}/gebco_2026/sub_ice_topography_bathymetry/netcdf/"
            "GEBCO_2026_sub_ice.nc"
        },
        **_GEBCO_2026,
    ),
    "etopo_2022_15s": DatasetInfo(
        dataset_id="etopo_2022_15s",
        source="gebco",
        title="ETOPO 2022 v1 (15 arc-seconds)",
        level=Level.L4,
        variables=_VARIABLES,
        spatial_coverage=BBox.global_(),
        doi="10.25921/fd45-gt74",
        license="Free to use and redistribute; not for legal use",
        notes="NOAA's global relief model, on the same cells as the GEBCO grids.",
        extras={
            "url": "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s"
        },
    ),
}
