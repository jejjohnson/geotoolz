"""CMEMS biogeochemistry reanalysis presets (global PISCES-based)."""

from __future__ import annotations

from dataclasses import replace

from geocontracts import (
    CHL,
    NO3,
    O2,
    PH,
    PHYC,
    PO4,
    SI,
    SPCO2,
    BBox,
    Level,
    Stage,
)

from geoproducts._src.archive import DatasetInfo, DatasetKind


# The model writes ``chl``; the ocean-colour products write ``CHL``.
_MODEL_CHL = replace(CHL, aliases={"cmems": "chl"})

BGC_DATASETS: dict[str, DatasetInfo] = {
    "cmems_mod_glo_bgc_my_0.25deg_P1D-m": DatasetInfo(
        dataset_id="cmems_mod_glo_bgc_my_0.25deg_P1D-m",
        source="cmems",
        title="Global BGC reanalysis (PISCES) — 0.25°, daily mean",
        level=Level.L4,
        stage=Stage.REANALYSIS,
        kind=DatasetKind.GRIDDED,
        variables=(_MODEL_CHL, NO3, PO4, SI, O2),
        spatial_coverage=BBox.global_(),
        temporal_coverage=("1993-01-01", "present"),
        license="Copernicus Marine Service",
    ),
    "cmems_mod_glo_bgc_my_0.25deg_P1M-m": DatasetInfo(
        dataset_id="cmems_mod_glo_bgc_my_0.25deg_P1M-m",
        source="cmems",
        title="Global BGC reanalysis (PISCES) — 0.25°, monthly mean",
        level=Level.L4,
        stage=Stage.REANALYSIS,
        kind=DatasetKind.GRIDDED,
        variables=(_MODEL_CHL, NO3, PO4, SI, O2, PHYC, PH, SPCO2),
        spatial_coverage=BBox.global_(),
        temporal_coverage=("1993-01-01", "present"),
        license="Copernicus Marine Service",
    ),
}
