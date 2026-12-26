"""GHGSat CH4 L2 per-plume opener."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from geocontracts import CH4_ENHANCEMENT, XCH4, apply_cf_attrs

from geoproducts._src.extras import require
from geoproducts.local._src.openers._common import attach_scene_time, promote_lonlat


if TYPE_CHECKING:
    import xarray as xr


def open_ghgsat_ch4_l2(path: str | Path) -> xr.Dataset:
    """Open a GHGSat per-plume NetCDF as a flat CF Dataset.

    Releases carry ``xch4`` (ppb) and/or ``ch4_enhancement`` on ``(y, x)``
    with 2-D ``latitude`` / ``longitude``; both are renamed through the
    registry (``ghgsat`` alias, falling back to the canonical name) and
    the geolocation becomes ``lon`` / ``lat`` coordinates.

    Args:
        path: Per-plume NetCDF file.

    Returns:
        Scene Dataset on ``(time, y, x)`` (``time`` of length 1 when the
        file exposes a timestamp) with 2-D ``lon`` / ``lat`` coordinates.

    Raises:
        KeyError: If neither ``xch4`` nor ``ch4_enhancement`` is present.
    """
    xr = require("xarray", "geoproducts.local", "local")
    ds = xr.open_dataset(path)
    found = False
    for var in (XCH4, CH4_ENHANCEMENT):
        raw = var.for_source("ghgsat")
        if raw not in ds.data_vars:
            continue
        found = True
        if raw != var.name:
            ds = ds.rename({raw: var.name})
        ds[var.name] = apply_cf_attrs(ds[var.name], var)
        # "ppb" is a unit of mole fraction, and 1e-9 is its CF spelling
        if var is XCH4 and ds[var.name].attrs["units"] == "ppb":
            ds[var.name].attrs["units"] = XCH4.units
    if not found:
        raise KeyError(
            f"{path!s} has neither {XCH4.for_source('ghgsat')!r} nor "
            f"{CH4_ENHANCEMENT.for_source('ghgsat')!r}"
        )
    return attach_scene_time(promote_lonlat(ds))
