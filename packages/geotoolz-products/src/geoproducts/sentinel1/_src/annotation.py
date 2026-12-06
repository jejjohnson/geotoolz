"""The Sentinel-1 product annotation as arrays: `S1Annotation`.

Read from the product annotation file (``annotation/s1?-*-grd-<pol>-*.xml``):

- ``generalAnnotation/orbitList/orbit``: ``time``, ``position/{x,y,z}``,
  ``velocity/{x,y,z}`` (ECEF, m and m s⁻¹);
- ``generalAnnotation/productInformation/rangeSamplingRate`` (Hz);
- ``imageAnnotation/imageInformation``: ``productFirstLineUtcTime``,
  ``productLastLineUtcTime``, ``azimuthTimeInterval``, ``slantRangeTime``,
  ``rangePixelSpacing``, ``numberOfLines``, ``numberOfSamples``;
- ``coordinateConversion/coordinateConversionList/coordinateConversion``:
  ``azimuthTime``, ``sr0``, ``srgrCoefficients``;
- ``geolocationGrid/geolocationGridPointList/geolocationGridPoint``:
  ``azimuthTime``, ``slantRangeTime``, ``line``, ``pixel``, ``latitude``,
  ``longitude``, ``height``, ``incidenceAngle``.

Every time is converted to float64 seconds from one ``reference_time``, the
UTC midnight before the first line, so differences keep sub-microsecond
precision.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from geoproducts.sentinel1._src.xml import (
    floats,
    number,
    parse,
    required,
    seconds,
    text,
)


__all__ = ["S1Annotation", "read_annotation"]

#: The tie-point fields of `S1Annotation.tie_points`, and their XML elements.
TIE_POINT_FIELDS: dict[str, str] = {
    "line": "line",
    "column": "pixel",
    "lat": "latitude",
    "lon": "longitude",
    "height": "height",
    "incidence": "incidenceAngle",
}


@dataclasses.dataclass(frozen=True)
class S1Annotation:
    """The geometry of a Sentinel-1 GRD product, as float64 arrays.

    Every time is in seconds from ``reference_time``.

    Attributes:
        orbit_time: tₖ of the orbit state vectors, ``(vector,)`` s.
        orbit_position: Sₖ, ``(vector, 3)`` m, ECEF.
        orbit_velocity: Vₖ, ``(vector, 3)`` m s⁻¹, ECEF.
        reference_time: The ISO UTC time every time field counts from: the
            midnight before the first line.
        first_line_time: t₀, the zero-Doppler time of the first line, s.
        last_line_time: The zero-Doppler time of the last line, s.
        azimuth_interval: Δt between lines, s.
        slant_range_time: τ₀, the two-way slant-range time of the first
            column, s.
        range_sampling_interval: Δτ = 1 / the range sampling rate, s
            (two-way time per slant-range sample before ground projection).
        ground_spacing: Δg, the ground-range pixel spacing, m.
        srgr_time: The azimuth time of each slant-to-ground polynomial set,
            ``(set,)`` s.
        srgr_origin: r₀ of each set, ``(set,)`` m.
        srgr_coefficients: cᵢ of g(r) = Σ cᵢ (r - r₀)ⁱ, ``(set, coefficient)``.
        tie_points: The geolocation grid, each ``(point,)``: ``line``,
            ``column``, ``lat``, ``lon`` (deg), ``height`` (m, above the
            ellipsoid), ``incidence`` (deg), ``azimuth_time`` (s from
            ``reference_time``) and ``slant_range_time`` (s, two-way).
        shape: The measurement's ``(lines, columns)``.

    Example:
        >>> annotation.first_line_time + annotation.azimuth_interval * (
        ...     annotation.shape[0] - 1
        ... )  # doctest: +SKIP
    """

    orbit_time: np.ndarray
    orbit_position: np.ndarray
    orbit_velocity: np.ndarray
    reference_time: str
    first_line_time: float
    last_line_time: float
    azimuth_interval: float
    slant_range_time: float
    range_sampling_interval: float
    ground_spacing: float
    srgr_time: np.ndarray
    srgr_origin: np.ndarray
    srgr_coefficients: np.ndarray
    tie_points: dict[str, np.ndarray]
    shape: tuple[int, int]


def _xyz(orbit: list, vector: str) -> np.ndarray:
    return np.array(
        [[number(o, f"{vector}/{axis}") for axis in "xyz"] for o in orbit],
        dtype=np.float64,
    )


def read_annotation(path: str | Path) -> S1Annotation:
    """An `S1Annotation` from a product annotation file.

    Args:
        path: The ``annotation/*.xml`` product annotation.

    Returns:
        The annotation's orbit, timing, slant-to-ground polynomials and
        geolocation grid as arrays.

    Raises:
        ValueError: An element this reader needs is missing.
    """
    root = parse(path)
    image = root.find("imageAnnotation/imageInformation")
    if image is None:
        raise ValueError(f"sentinel1: no imageAnnotation/imageInformation in {path}")
    first = text(image, "productFirstLineUtcTime")
    reference = np.datetime64(first, "D").astype("datetime64[ns]")
    orbit = root.findall("generalAnnotation/orbitList/orbit")
    if not orbit:
        raise ValueError(f"sentinel1: no generalAnnotation/orbitList/orbit in {path}")
    conversions = root.findall(
        "coordinateConversion/coordinateConversionList/coordinateConversion"
    )
    if not conversions:
        raise ValueError(
            "sentinel1: no coordinateConversion/coordinateConversionList/"
            f"coordinateConversion in {path}"
        )
    points = root.findall(
        "geolocationGrid/geolocationGridPointList/geolocationGridPoint"
    )
    if not points:
        raise ValueError(f"sentinel1: no geolocationGridPoint in {path}")
    tie_points = {
        name: np.array([number(p, element) for p in points], dtype=np.float64)
        for name, element in TIE_POINT_FIELDS.items()
    }
    tie_points["azimuth_time"] = seconds(
        [text(p, "azimuthTime") for p in points], reference
    )
    tie_points["slant_range_time"] = np.array(
        [number(p, "slantRangeTime") for p in points], dtype=np.float64
    )
    rate = number(root, "generalAnnotation/productInformation/rangeSamplingRate")
    return S1Annotation(
        orbit_time=seconds([text(o, "time") for o in orbit], reference),
        orbit_position=_xyz(orbit, "position"),
        orbit_velocity=_xyz(orbit, "velocity"),
        reference_time=str(reference.astype("datetime64[s]")),
        first_line_time=float(seconds([first], reference)[0]),
        last_line_time=float(
            seconds([text(image, "productLastLineUtcTime")], reference)[0]
        ),
        azimuth_interval=number(image, "azimuthTimeInterval"),
        slant_range_time=number(image, "slantRangeTime"),
        range_sampling_interval=1.0 / rate,
        ground_spacing=number(image, "rangePixelSpacing"),
        srgr_time=seconds([text(c, "azimuthTime") for c in conversions], reference),
        srgr_origin=np.array([number(c, "sr0") for c in conversions], np.float64),
        srgr_coefficients=np.array(
            [floats(required(c, "srgrCoefficients")) for c in conversions]
        ).reshape(len(conversions), -1),
        tie_points=tie_points,
        shape=(
            int(number(image, "numberOfLines")),
            int(number(image, "numberOfSamples")),
        ),
    )
