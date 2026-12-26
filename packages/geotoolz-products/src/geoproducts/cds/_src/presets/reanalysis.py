"""ERA5 and ERA5-Land reanalysis presets.

Surface / single-level and land datasets use the :data:`REANALYSIS`
profile (``format=netcdf``, ``product_type=reanalysis``, ``area``,
exploded ``year/month/day``, hourly ``time``); only the pressure-level
dataset uses :data:`REANALYSIS_PRESSURE`, which additionally serialises
``pressure_level``. The monthly means use :data:`REANALYSIS_MONTHLY`, which
has no ``day``.
"""

from __future__ import annotations

from geocontracts import (
    BLH,
    D2M,
    LSM,
    MSL,
    MSLHF,
    MSNLWRF,
    MSNSWRF,
    MSSHF,
    SP,
    SSRD,
    T2M,
    TAUX,
    TAUY,
    TP,
    U10,
    V10,
    W_OMEGA,
    BBox,
    Level,
    Q,
    Stage,
    T,
    U,
    V,
    Z,
)

from geoproducts._src.archive import DatasetInfo
from geoproducts.cds._src.profiles import (
    REANALYSIS,
    REANALYSIS_MONTHLY,
    REANALYSIS_PRESSURE,
)


# Means over the period, positive downward: what an ocean model is forced with.
_SURFACE_FLUXES = (TAUX, TAUY, MSNLWRF, MSNSWRF, MSLHF, MSSHF)


REANALYSIS_DATASETS: dict[str, DatasetInfo] = {
    "reanalysis-era5-single-levels": DatasetInfo(
        dataset_id="reanalysis-era5-single-levels",
        source="cds",
        title="ERA5 — Single levels (surface/near-surface, hourly)",
        level=Level.L4,
        stage=Stage.REANALYSIS,
        variables=(
            *(T2M, D2M, U10, V10, MSL, TP, SP, SSRD, BLH, LSM),
            *_SURFACE_FLUXES,
        ),
        spatial_coverage=BBox.global_(),
        temporal_coverage=("1940-01-01", "present"),
        license="Copernicus Climate Change Service",
        form_profile=REANALYSIS,
    ),
    "reanalysis-era5-single-levels-monthly-means": DatasetInfo(
        dataset_id="reanalysis-era5-single-levels-monthly-means",
        source="cds",
        title="ERA5 — Single levels (surface/near-surface, monthly means)",
        level=Level.L4,
        stage=Stage.REANALYSIS,
        # without TP and SSRD: their monthly means are per day, not the
        # hourly totals that the registry entries describe
        variables=(T2M, D2M, U10, V10, MSL, SP, BLH, LSM, *_SURFACE_FLUXES),
        spatial_coverage=BBox.global_(),
        temporal_coverage=("1940-01-01", "present"),
        license="Copernicus Climate Change Service",
        form_profile=REANALYSIS_MONTHLY,
    ),
    "reanalysis-era5-pressure-levels": DatasetInfo(
        dataset_id="reanalysis-era5-pressure-levels",
        source="cds",
        title="ERA5 — Pressure levels (hourly)",
        level=Level.L4,
        stage=Stage.REANALYSIS,
        variables=(U, V, W_OMEGA, T, Z, Q),
        spatial_coverage=BBox.global_(),
        temporal_coverage=("1940-01-01", "present"),
        license="Copernicus Climate Change Service",
        form_profile=REANALYSIS_PRESSURE,
    ),
    "reanalysis-era5-land": DatasetInfo(
        dataset_id="reanalysis-era5-land",
        source="cds",
        title="ERA5-Land — Hourly land-surface reanalysis",
        level=Level.L4,
        stage=Stage.REANALYSIS,
        variables=(T2M, D2M, TP, SP),
        spatial_coverage=BBox.global_(),
        temporal_coverage=("1950-01-01", "present"),
        license="Copernicus Climate Change Service",
        form_profile=REANALYSIS,
    ),
}
