"""Sentinel-1 GRD reader: annotation, calibration and noise as arrays.

- ``read_grd(safe_path, pol)`` — one polarisation of a GRD ``.SAFE``
  product: an `S1Annotation` (orbit state vectors, line timing, slant-range
  timing, slant-to-ground polynomials, geolocation tie points, all as
  float64 arrays with times in seconds from one ``reference_time``), a
  `geoarray.Scene` whose ``data`` is a `geoarray.GeoSwath` of digital
  numbers with lat and lon per pixel, and an
  `S1Calibration` (sigma⁰, β⁰, gamma⁰ and noise tables at every pixel).
- ``S1Annotation`` / ``S1Calibration`` — the two records.
- ``CONTRACTS`` — what the scene is: level, quantity, shape and the
  provider's level.

No algorithm parses XML: radiomax's geometry and calibration take these
arrays (``radiomax.sar.dn_to_backscatter(scene.data.data, calibration.beta0)``).
Thermal-noise removal and terrain geocoding are left to radiomax.
"""

from __future__ import annotations

from geoproducts.sentinel1._src.annotation import S1Annotation
from geoproducts.sentinel1._src.calibration import S1Calibration
from geoproducts.sentinel1._src.reader import CONTRACTS, POLARISATIONS, read_grd


__all__ = ["CONTRACTS", "POLARISATIONS", "S1Annotation", "S1Calibration", "read_grd"]
