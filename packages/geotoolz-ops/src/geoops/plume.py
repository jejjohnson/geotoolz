"""Removed: the plume operators live in ``plumax.geo``.

geoops dropped this module (geotoolz#482). Re-exporting it would make geoops
depend on plumax, which depends on geoops, so importing it raises instead.
"""

from __future__ import annotations


raise ImportError(
    "geoops.plume was removed; its operators live in plumax.geo "
    "(pip install 'plumax[geo]'), and SBMP in radtrax.geo. Note that "
    "plumax.geo.ColumnToMass defaults "
    "to 288.15 K where geoops.plume used 298.15 K, which gives 3.4 % more "
    "mass; pass temperature_k=298.15 to keep the old numbers."
)
