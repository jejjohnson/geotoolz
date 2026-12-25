"""functax's JAX side for geoops: its import and its float64 scope.

The functax plans (`geom.interp_at`, `geom.InterpAt` and
``geom.Reproject(engine="interp")`` on a JAX carrier, `geom.coordinate_plan`)
come from the ``[interp]`` extra, which brings JAX; `functax_module` imports
functax lazily with the install hint. A plan built for NumPy input runs under
``jax.enable_x64`` (`x64`), so float64 stays float64 whatever the caller's JAX
setting. functax's SciPy functions (``interp.inverse_distance_direct``,
``project.fill_gaps_direct``) need no extra: import them directly.

Everything here stays un-jitted, and the caller jits.
"""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, Any

from geoops._src.optional import optional_module


if TYPE_CHECKING:
    from contextlib import AbstractContextManager


__all__ = ["functax_module", "x64"]

_EXTRA = "interp"


def functax_module(name: str, *, feature: str) -> ModuleType:
    """``functax.<name>``, imported lazily with the ``[interp]`` install hint.

    Args:
        name: The functax namespace (``"interp"``, ``"geometry"``, ``"project"``).
        feature: What needs it, for the error message.

    Returns:
        The module.

    Raises:
        ImportError: functax (or its JAX extra) is missing; the
            message names ``geotoolz-ops[interp]``.
    """
    # without JAX, functax raises an error of its own, which names functax[jax]
    optional_module("jax", _EXTRA, feature=feature)
    return optional_module(f"functax.{name}", _EXTRA, feature=feature)


def x64(feature: str) -> AbstractContextManager[Any]:
    """``jax.enable_x64(True)``: float64 stays float64 inside functax."""
    jax = optional_module("jax", _EXTRA, feature=feature)
    enable = getattr(jax, "enable_x64", None)
    if enable is not None:
        return enable(True)
    from jax.experimental import enable_x64  # JAX before ``jax.enable_x64``

    return enable_x64()
