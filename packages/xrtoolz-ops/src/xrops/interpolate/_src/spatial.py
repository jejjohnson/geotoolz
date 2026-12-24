"""Shared spatial helpers for interpolation primitives."""

from __future__ import annotations

from typing import Literal

import numpy as np
from jaxtyping import Float


Metric = Literal["euclidean", "haversine"]
BandwidthRule = Literal["scott", "silverman"]


def _to_metric_xy(
    lons: Float[np.ndarray, "n"], lats: Float[np.ndarray, "n"], metric: Metric
) -> Float[np.ndarray, "n two"]:
    """Convert lon/lat arrays to the coordinate order expected by sklearn trees."""
    if metric == "haversine":
        return np.deg2rad(np.column_stack([lats, lons]))
    return np.column_stack([lons, lats])


def _bandwidth_rule(pts: Float[np.ndarray, "n d"], rule: BandwidthRule) -> float:
    """Return Scott or Silverman bandwidth from mean coordinate variance."""
    n, d = pts.shape
    coordinate_variance = np.var(pts, axis=0, ddof=1)
    sigma = float(np.sqrt(np.mean(coordinate_variance)))
    if rule == "scott":
        bandwidth = n ** (-1.0 / (d + 4)) * sigma
    elif rule == "silverman":
        bandwidth = (n * (d + 2) / 4.0) ** (-1.0 / (d + 4)) * sigma
    else:
        raise ValueError(f"unknown bandwidth rule {rule!r}")
    if bandwidth <= 0 or not np.isfinite(bandwidth):
        raise ValueError(f"bandwidth rule {rule!r} produced {bandwidth!r}")
    return bandwidth


__all__ = ["BandwidthRule", "Metric", "_bandwidth_rule", "_to_metric_xy"]
