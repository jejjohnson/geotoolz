"""CF conventions on xarray datasets: coordinate validation, time decoding, renames.

The matching operators are in `xrops.cf`.
"""

from __future__ import annotations

from geocontracts._src.cf import (
    LATITUDE_ALIASES,
    LONGITUDE_ALIASES,
    check_dataset_coords,
    decode_cf_time,
    rename_coords,
    rename_from_cf_standard_names,
    rename_to_cf_standard_names,
    rename_variables,
    validate_latitude,
    validate_longitude,
    validate_time,
)


__all__ = [
    "LATITUDE_ALIASES",
    "LONGITUDE_ALIASES",
    "check_dataset_coords",
    "decode_cf_time",
    "rename_coords",
    "rename_from_cf_standard_names",
    "rename_to_cf_standard_names",
    "rename_variables",
    "validate_latitude",
    "validate_longitude",
    "validate_time",
]
