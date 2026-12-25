"""Which events of a prediction are which of a reference."""

from __future__ import annotations

from typing import Literal

import numpy as np
import xarray as xr
from geophysix.earth import great_circle_distance
from scipy.sparse import coo_matrix

from xrops.phenomena._src.schema import LonLatGrid, check_objects, event_cells


type MatchMethod = Literal["iou", "centroid"]


def match_objects(
    objects_pred: xr.Dataset,
    objects_ref: xr.Dataset,
    *,
    method: MatchMethod = "iou",
    threshold: float | None = None,
) -> xr.Dataset:
    """The predicted events paired with the reference's, one to one.

    The best pair is matched first, then the best of the events that are left, and
    so on while pairs pass the threshold. The score of a pair is

    - ``"iou"``: the area of the cells and times that both events cover over that
      of those that either covers, |P ∩ R| / |P ∪ R|, 0 to 1;
    - ``"centroid"``: the great-circle distance between the centroids, the mean
      over the times that both events have, m. Events that share no time do not
      match.

    Args:
        objects_pred: The events of the prediction.
        objects_ref: The events of the reference, on the same grid and times.
        method: The score.
        threshold: The smallest overlap that matches, 0.1 if not given, or the
            longest distance, m, which has no default.

    Returns:
        The matches Dataset (see `xrops.phenomena`): the pairs, and the properties
        of every event on both sides, matched or not.

    Raises:
        ValueError: If an input holds no events, the grids or times differ, the
            method is unknown, or ``"centroid"`` has no threshold.
    """
    check_objects(objects_pred, "objects_pred")
    check_objects(objects_ref, "objects_ref")
    if method not in ("iou", "centroid"):
        raise ValueError(f"method must be 'iou' or 'centroid', got {method!r}")
    if threshold is None:
        if method == "centroid":
            raise ValueError("method='centroid' needs threshold=, a distance in metres")
        threshold = 0.1
    xr.align(objects_pred["label"], objects_ref["label"], join="exact")
    pred, ref, iou = _overlaps(objects_pred, objects_ref)
    if method == "iou":
        passes = iou >= threshold
        chosen = one_to_one(pred[passes], ref[passes], iou[passes])
    else:
        near_pred, near_ref, distance = _distances(objects_pred, objects_ref)
        passes = distance <= threshold
        chosen = one_to_one(near_pred[passes], near_ref[passes], -distance[passes])
    matches = xr.merge([_side(objects_pred, "pred"), _side(objects_ref, "ref")])
    overlap = dict(zip(zip(pred.tolist(), ref.tolist(), strict=True), iou, strict=True))
    ours, theirs = chosen
    # events matched by distance need not overlap
    shared = [
        overlap.get(p, 0.0) for p in zip(ours.tolist(), theirs.tolist(), strict=True)
    ]
    matches = matches.assign(
        pred=("pair", objects_pred["event"].values[ours]),
        ref=("pair", objects_ref["event"].values[theirs]),
        iou=("pair", np.asarray(shared, dtype=np.float64)),
        centroid_distance=("pair", _pair_distance(objects_pred, objects_ref, *chosen)),
    )
    matches["pred"].attrs["long_name"] = "event of the prediction in the pair"
    matches["ref"].attrs["long_name"] = "event of the reference in the pair"
    matches["iou"].attrs = {"long_name": "intersection over union", "units": "1"}
    matches["centroid_distance"].attrs = {
        "long_name": "mean distance between the centroids",
        "units": "m",
    }
    matches.attrs = {"method": method, "threshold": float(threshold)}
    if (name := objects_ref.attrs.get("variable")) is not None:
        matches.attrs["variable"] = name
    return matches


def one_to_one(
    pred: np.ndarray, ref: np.ndarray, score: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The pairs with the largest scores first, each side used once, in order."""
    free_pred, free_ref = set(pred.tolist()), set(ref.tolist())
    kept = []
    # equal scores go to the first events
    for k in np.lexsort((ref, pred, -score)):
        p, r = int(pred[k]), int(ref[k])
        if p in free_pred and r in free_ref:
            free_pred.remove(p)
            free_ref.remove(r)
            kept.append((p, r))
    pairs = np.asarray(sorted(kept), dtype=np.int64).reshape(-1, 2)
    return pairs[:, 0], pairs[:, 1]


def overlaps(
    pred: np.ndarray, ref: np.ndarray, area: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The intersection over union of each pair of labels that share a cell.

    Args:
        pred: The labels of one side, 0 for none.
        ref: The labels of the other, of the same shape.
        area: The area of each cell, broadcast against both.

    Returns:
        The positions of the labels, from 0, and |P ∩ R| / |P ∪ R|.
    """
    area = np.broadcast_to(area, pred.shape)
    area_pred = np.bincount(pred.ravel(), area.ravel())
    area_ref = np.bincount(ref.ravel(), area.ravel())
    both = (pred > 0) & (ref > 0)
    pairs = (pred[both] - 1, ref[both] - 1)
    shape = (area_pred.size - 1, area_ref.size - 1)
    shared = coo_matrix((area[both], pairs), shape=shape)
    shared.sum_duplicates()
    union = area_pred[shared.row + 1] + area_ref[shared.col + 1] - shared.data
    return shared.row, shared.col, shared.data / union


def overlap_of_all(objects_pred: xr.Dataset, objects_ref: xr.Dataset) -> float:
    """|P ∩ R| / |P ∪ R| of the cells and times in any event, by area."""
    check_objects(objects_pred, "objects_pred")
    check_objects(objects_ref, "objects_ref")
    xr.align(objects_pred["label"], objects_ref["label"], join="exact")
    ours, theirs = (event_cells(o) > 0 for o in (objects_pred, objects_ref))
    area = LonLatGrid.of(ours).area
    both = float(np.sum(area * (ours & theirs).values))
    either = float(np.sum(area * (ours | theirs).values))
    return both / either if either else np.nan


def _overlaps(
    objects_pred: xr.Dataset, objects_ref: xr.Dataset
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ours, theirs = (event_cells(o) for o in (objects_pred, objects_ref))
    return overlaps(ours.values, theirs.values, LonLatGrid.of(ours).area)


def _centroids(objects: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """The centroids, degrees, (events, times)."""
    lon, lat = (objects[f"centroid_{axis}"] for axis in ("lon", "lat"))
    if "time" not in lon.dims:
        lon, lat = lon.expand_dims("time"), lat.expand_dims("time")
    return (
        lon.transpose("event", "time").values,
        lat.transpose("event", "time").values,
    )


def _distances(
    objects_pred: xr.Dataset, objects_ref: xr.Dataset
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mean distance of the centroids of each pair that shares a time."""
    lon_pred, lat_pred = _centroids(objects_pred)
    lon_ref, lat_ref = _centroids(objects_ref)
    rows, columns, metres = [], [], []
    for t in range(lon_pred.shape[1]):
        ours = np.flatnonzero(np.isfinite(lon_pred[:, t]))
        theirs = np.flatnonzero(np.isfinite(lon_ref[:, t]))
        p, r = (a.ravel() for a in np.meshgrid(ours, theirs, indexing="ij"))
        rows.append(p)
        columns.append(r)
        metres.append(
            great_circle_distance(
                lon_pred[p, t], lat_pred[p, t], lon_ref[r, t], lat_ref[r, t]
            )
        )
    row, column = np.concatenate(rows), np.concatenate(columns)
    pairs, inverse, times = np.unique(
        np.stack([row, column]), axis=1, return_inverse=True, return_counts=True
    )
    total = np.bincount(
        inverse.reshape(-1), np.concatenate(metres), minlength=times.size
    )
    return pairs[0], pairs[1], total / times


def _pair_distance(
    objects_pred: xr.Dataset,
    objects_ref: xr.Dataset,
    pred: np.ndarray,
    ref: np.ndarray,
) -> np.ndarray:
    """The mean distance of the centroids of given pairs."""
    lon_pred, lat_pred = (c[pred] for c in _centroids(objects_pred))
    lon_ref, lat_ref = (c[ref] for c in _centroids(objects_ref))
    apart = great_circle_distance(lon_pred, lat_pred, lon_ref, lat_ref)
    shared = np.isfinite(apart)
    # a matched pair shares a time
    return np.where(shared, apart, 0.0).sum(axis=1) / shared.sum(axis=1)


def _side(objects: xr.Dataset, side: str) -> xr.Dataset:
    """The properties of the events, renamed for one side of the matches."""
    properties = objects.drop_vars(["label", "lat", "lon"])
    names = {name: f"{name}_{side}" for name in (*properties.data_vars, "event")}
    return properties.rename(names).drop_attrs(deep=False)
