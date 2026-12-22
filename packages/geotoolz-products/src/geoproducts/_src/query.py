"""Query-parameter helpers shared by provider clients: bounding boxes and times.

A request takes a `geocontracts.BBox` and a `geocontracts.TimeRange`. Most
catalogue APIs cannot take a box across the antimeridian: a listing asks for
each part of it (`boxes_of`), and a call that makes one request refuses it
(`single_box`).
"""

from __future__ import annotations

from datetime import UTC, datetime

from geocontracts import BBox


__all__ = ["as_utc", "boxes_of", "single_box"]


def boxes_of(bbox: BBox | None) -> tuple[BBox | None, ...]:
    """The boxes to ask an API for, in ``[-180, 180]``: one, or two across ±180°.

    ``None``, no filter, stays one request.

    Raises:
        TypeError: ``bbox`` is not a `geocontracts.BBox`.

    Examples:
        >>> [box.bounds for box in boxes_of(BBox(179.0, -179.0, 0.0, 1.0))]
        [(179.0, 0.0, 180.0, 1.0), (-180.0, 0.0, -179.0, 1.0)]
        >>> boxes_of(None)
        (None,)
    """
    if bbox is None:
        return (None,)
    if not isinstance(bbox, BBox):
        raise TypeError(
            f"bbox must be a geocontracts.BBox; got {bbox!r}. From (west, south, "
            "east, north), use BBox.from_bounds(west, south, east, north)."
        )
    return bbox.split_antimeridian()


def single_box(bbox: BBox) -> BBox:
    """``bbox`` in ``[-180, 180]``, for a call that can take only one box.

    Raises:
        TypeError: ``bbox`` is not a `geocontracts.BBox`.
        ValueError: The box crosses the antimeridian.

    Examples:
        >>> single_box(BBox(255.5, 258.5, 31.0, 33.5)).bounds
        (-104.5, 31.0, -101.5, 33.5)
    """
    box, *rest = boxes_of(bbox)
    if rest:
        raise ValueError(
            f"{bbox} crosses the antimeridian, which one request cannot express; "
            "call once per box of bbox.split_antimeridian()."
        )
    assert box is not None
    return box


def as_utc(value: datetime) -> datetime:
    """``value`` in UTC: naive datetimes are taken as UTC, aware ones converted.

    Examples:
        >>> as_utc(datetime(2026, 1, 1, 12)).isoformat()
        '2026-01-01T12:00:00+00:00'
    """
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
