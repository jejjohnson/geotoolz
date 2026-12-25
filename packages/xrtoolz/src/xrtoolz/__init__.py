"""xrtoolz — the xarray side of the geostack in one install.

This distribution holds no code. It installs the family, each package
imported under its own name:

- ``xrtoolz-ops`` (``xrops``): operator families on xarray (atm, ocn,
  budgets, geo, interpolate, metrics, transforms, viz);
- ``geotoolz-products`` (``geoproducts``): readers, among them the CMEMS, CDS,
  AEMET and local L2 archives, each behind its extra.

Example:
    >>> import xrops
    >>> import geoproducts
"""

from __future__ import annotations


__version__ = "0.5.0"  # x-release-please-version

__all__ = ["__version__"]
