"""Compositing operators for co-registered GeoArray stacks, the
nodata-aware reductions they are built from (`reduce`, `argreduce`), and the
choice of a reference pass (`SelectReferenceScene`).
"""

from __future__ import annotations

from geoops.compositing._src.array import (
    bap_scores,
    blend_weighted,
    cloud_distance_score,
    doy_distance,
    doy_score,
    mask_frames,
    mean_composite,
    median_composite,
    opacity_score,
    scene_distance,
    take_by_spatial_index,
    view_angle_score,
)
from geoops.compositing._src.operators import (
    BAPComposite,
    BlendMatched,
    CloudFreeComposite,
    MaxNDVIComposite,
    MedianComposite,
    MinCloudComposite,
    SelectReferenceScene,
    StackMatched,
)
from geoops.compositing._src.reduce import argreduce, reduce


__all__ = [
    "BAPComposite",
    "BlendMatched",
    "CloudFreeComposite",
    "MaxNDVIComposite",
    "MedianComposite",
    "MinCloudComposite",
    "SelectReferenceScene",
    "StackMatched",
    "argreduce",
    "bap_scores",
    "blend_weighted",
    "cloud_distance_score",
    "doy_distance",
    "doy_score",
    "mask_frames",
    "mean_composite",
    "median_composite",
    "opacity_score",
    "reduce",
    "scene_distance",
    "take_by_spatial_index",
    "view_angle_score",
]
