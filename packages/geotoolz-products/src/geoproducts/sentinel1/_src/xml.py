"""Small XML helpers for the Sentinel-1 annotation files.

The annotation, calibration and noise files are plain XML without
namespaces. Their numbers are text: a scalar per element, or a
space-separated list (``<pixel count="3">0 40 80</pixel>``). Times are ISO
UTC without a zone, to the microsecond.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from xml.etree.ElementTree import Element

import numpy as np


__all__ = ["floats", "ints", "number", "parse", "required", "seconds", "text"]


def parse(path: str | Path) -> Element:
    """The root element of an annotation file.

    The files come from the product (ESA's processor), not from a user, and
    declare no entities.
    """
    return ET.parse(path).getroot()


def required(element: Element, path: str) -> Element:
    """The child at ``path``, or a ValueError naming it."""
    child = element.find(path)
    if child is None:
        raise ValueError(f"sentinel1: <{element.tag}> has no {path}")
    return child


def text(element: Element, path: str) -> str:
    """The stripped text of the child at ``path``."""
    return (required(element, path).text or "").strip()


def number(element: Element, path: str) -> float:
    """The child at ``path`` as one float."""
    return float(text(element, path))


def floats(element: Element) -> np.ndarray:
    """A space-separated list of numbers as float64, ``(n,)``."""
    return np.array((element.text or "").split(), dtype=np.float64)


def ints(element: Element) -> np.ndarray:
    """A space-separated list of integers as int64, ``(n,)``."""
    return np.array((element.text or "").split(), dtype=np.int64)


def seconds(times: str | list[str], reference: np.datetime64) -> np.ndarray:
    """ISO UTC times as float64 seconds from ``reference``.

    The difference is taken in integer nanoseconds before it becomes a
    float, so it keeps sub-microsecond precision.

    Example:
        >>> ref = np.datetime64("2026-01-01T00:00:00", "ns")
        >>> seconds(["2026-01-01T00:01:00.000001"], ref).tolist()
        [60.000001]
    """
    stamps = np.array(times, dtype="datetime64[ns]")
    return (stamps - reference).astype(np.int64) / 1e9
