"""Surface fluxes that force the ocean."""

from __future__ import annotations

import xarray as xr
from geocontracts import QNET, apply_cf_attrs


def net_heat_flux(
    ds: xr.Dataset,
    variable: str = "qnet",
    longwave: str = "msnlwrf",
    shortwave: str = "msnswrf",
    latent: str = "mslhf",
    sensible: str = "msshf",
) -> xr.Dataset:
    """Add the net heat flux into the ocean, the sum of its four parts.

    ``qnet = longwave + shortwave + latent + sensible``, in W m-2 and positive
    downward: a positive value warms the ocean. Every part must be positive
    downward, as ERA5's mean fluxes are. ERA5's accumulated fluxes (``slhf``,
    ``sshf``, ...) are in J m-2 and are refused.

    Args:
        ds: Dataset with the four fluxes.
        variable: Name of the output.
        longwave: Name of the net downward longwave flux.
        shortwave: Name of the net downward shortwave flux.
        latent: Name of the downward latent heat flux.
        sensible: Name of the downward sensible heat flux.

    Returns:
        ``ds`` with ``variable`` added.

    Raises:
        ValueError: A flux has units other than W m-2, or is positive up.

    Example:
        >>> parts = {n: 10.0 for n in ("msnlwrf", "msnswrf", "mslhf", "msshf")}
        >>> float(net_heat_flux(xr.Dataset(parts)).qnet)
        40.0
    """
    parts = [ds[name] for name in (longwave, shortwave, latent, sensible)]
    for part in parts:
        units = part.attrs.get("units", "W m-2")
        if units not in _WATTS:
            raise ValueError(f"{part.name!r} is in {units!r}, not W m-2")
        if part.attrs.get("positive") == "up":
            raise ValueError(f"{part.name!r} is positive up; change its sign first")
    # only the flux's own attributes: the coordinates keep theirs
    total = (parts[0] + parts[1] + parts[2] + parts[3]).drop_attrs(deep=False)
    total = apply_cf_attrs(total, QNET)
    total.attrs["positive"] = "down"
    return ds.assign({variable: total})


_WATTS = {"W m-2", "W m**-2", "W m^-2", "W/m2", "W/m^2", "W/m**2"}
