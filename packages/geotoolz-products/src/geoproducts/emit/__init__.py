"""EMIT L1B radiance reader: the swath in sensor geometry (``[emit]`` extra).

- ``read_l1b(radiance, loc=, obs=, bands=)`` — one L1B RAD granule as a
  `geoarray.Scene`. Its ``data`` is a `GeoSwath` on ``band row col``:
  radiance in µW cm⁻² sr⁻¹ nm⁻¹ with −9999 as nodata, band centres and FWHM
  in nm on its `SpectralAxis`, lat and lon per pixel, and the GLT as a
  `geoarray.GeoArray` in ``attrs["glt"]`` for a later orthorectification.
  With ``obs=`` its ``geometry`` holds the sun and sensor angles.
- ``open_l1b`` — the same granule as a lazy xarray ``Dataset`` (dask), for
  reading a band window or a crop before anything is loaded.
- ``CONTRACTS`` — what the two return: level, quantity, shape and the
  provider's level.

Nothing here orthorectifies: the matched filter runs on the swath, and only
its outputs go through the GLT.
"""

from __future__ import annotations

from geoproducts.emit._src.l1b import (
    ANGLES,
    CONTRACTS,
    FILL_VALUE,
    open_l1b,
    read_l1b,
)


__all__ = ["ANGLES", "CONTRACTS", "FILL_VALUE", "open_l1b", "read_l1b"]
