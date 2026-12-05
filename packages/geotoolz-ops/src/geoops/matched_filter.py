"""Removed: the matched filter lives in ``radtrax.geo``.

geoops dropped this module (geotoolz#482). Re-exporting it would make geoops
depend on radtrax, which depends on geoops, so importing it raises instead.
"""

from __future__ import annotations


raise ImportError(
    "geoops.matched_filter was removed; the matched filter lives in "
    "radtrax.geo (pip install 'radtrax[geo]')."
)
