"""Lagrangian evaluation metrics — public re-export.

:func:`drifter_separation`: how far particles in the currents of a sea-level map
drift from real buoys. The scores of two trajectories (#700) are still to come.

Implementation lives in :mod:`xrops.metrics._src.lagrangian`.
"""

from xrops.metrics._src.lagrangian import drifter_separation


__all__ = ["drifter_separation"]
