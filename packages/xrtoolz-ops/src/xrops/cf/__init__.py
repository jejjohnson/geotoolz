"""CF conventions — coordinate validation, time decoding, and renaming.

The operators; the functions they wrap are in :mod:`geocontracts.cf`.
"""

from __future__ import annotations

from xrops.cf.operators import (
    DecodeCFTime,
    RenameCoords,
    RenameFromCFStandardNames,
    RenameToCFStandardNames,
    RenameVariables,
    ValidateCoords,
    ValidateLatitude,
    ValidateLongitude,
    ValidateTime,
)


__all__ = [
    "DecodeCFTime",
    "RenameCoords",
    "RenameFromCFStandardNames",
    "RenameToCFStandardNames",
    "RenameVariables",
    "ValidateCoords",
    "ValidateLatitude",
    "ValidateLongitude",
    "ValidateTime",
]
