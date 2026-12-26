"""The width of the strip that two neighbours share: a number, or one per place.

`spatial.sampler.GeodesicStride` places patches by it and
`spatial.window.LinearEdge` lets their weights fall across it, so both take the
same thing and read it here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from geopatcher._src._serialize import jsonable_scalar


Strip = float | Callable[[float, float], float]


def forbid_config(owner: Any) -> None:
    """Mark one instance as ``forbid_in_yaml``: others of its class have a config."""
    owner.forbid_in_yaml = True


def check_strip(owner: Any, name: str) -> None:
    """Check a strip field, and mark an owner that holds a function.

    Raises:
        TypeError: The field is neither a number nor a function, such as the
            name that the config of a function holds.
        ValueError: The number is negative or not finite.
    """
    strip = getattr(owner, name)
    if callable(strip):
        forbid_config(owner)
        return
    if isinstance(strip, str | bool) or not np.isscalar(strip):
        raise TypeError(
            f"{type(owner).__name__}.{name} must be a number of km or a function "
            f"(lat, lon) -> km, got {strip!r} — a config that names a function "
            "cannot be rebuilt; construct it in code."
        )
    strip_km(strip, 0.0, 0.0)


def strip_km(strip: Strip, lat: float, lon: float) -> float:
    """The width of the strip at one place, in km.

    Raises:
        ValueError: It is negative or not finite.
    """
    number = isinstance(strip, int | float | np.number)
    width = float(strip) if number else float(strip(lat, lon))
    if not (np.isfinite(width) and width >= 0):
        raise ValueError(
            f"the strip must be finite and >= 0 km, got {width} at ({lat}, {lon})."
        )
    return width


def strip_config(strip: Strip) -> Any:
    """The number, or the name of the function, for a ``get_config``."""
    if callable(strip):
        return getattr(strip, "__name__", repr(strip))
    return jsonable_scalar(strip)
