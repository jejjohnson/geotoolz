"""RGB recipes as data, shared by every sensor's ``recipes`` module."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any


__all__ = ["Recipe"]


@dataclass(frozen=True)
class Recipe:
    """One RGB recipe: per-channel expression, stretch and gamma.

    Attributes:
        name: Short identifier.
        red: Red-channel band name or band-math expression.
        green: Green-channel band name or expression.
        blue: Blue-channel band name or expression.
        vmin: Per-channel value mapped to 0 (above ``vmax`` inverts).
        vmax: Per-channel value mapped to 1.
        gamma: Per-channel display gamma.
        channels: Bands the expressions read.
        description: What the composite shows.
    """

    name: str
    red: str
    green: str
    blue: str
    vmin: tuple[float, float, float]
    vmax: tuple[float, float, float]
    gamma: tuple[float, float, float]
    channels: tuple[str, ...]
    description: str

    @property
    def kwargs(self) -> Mapping[str, Any]:
        """Keyword arguments for ``geoops.viz.RGBRecipe``, read-only.

        Examples:
            >>> recipe = Recipe(
            ...     name="grey",
            ...     red="B1",
            ...     green="B1",
            ...     blue="B1",
            ...     vmin=(0.0, 0.0, 0.0),
            ...     vmax=(1.0, 1.0, 1.0),
            ...     gamma=(1.0, 1.0, 1.0),
            ...     channels=("B1",),
            ...     description="One band as grey.",
            ... )
            >>> sorted(recipe.kwargs)
            ['blue', 'gamma', 'green', 'red', 'vmax', 'vmin']
        """
        return MappingProxyType(
            {
                "red": self.red,
                "green": self.green,
                "blue": self.blue,
                "vmin": self.vmin,
                "vmax": self.vmax,
                "gamma": self.gamma,
            }
        )
