"""Shared serialization helpers for axis and patcher ``get_config`` methods.

Every patcher axis (geometry / sampler / window / aggregation) exposes a
``get_config() -> dict`` for YAML round-trip. Most of those configs are a
plain dump of the dataclass's init fields with a small scalar coercion —
this module centralises that boilerplate:

- `jsonable_scalar` — numpy generic / ``datetime64`` / ``timedelta64`` →
  plain Python value.
- `config_from_fields` — dataclass instance → ``{field: coerced value}``.
- `axis_envelope` — the ``{"class": ..., "config": ...}`` wrapper every
  nested component (an axis inside a patcher, a stencil inside a stencil
  axis, a patcher inside a matched patcher) is serialised as.
- `patcher_config` — the one ``get_config`` every patcher family uses: its
  init fields, with each component nested via `axis_envelope`.
- `from_config` — the inverse: rebuild an object from its envelope,
  resolving nested envelopes recursively.

The contract (enforced by ``tests/test_get_config.py``): for every object
whose ``forbid_in_yaml`` is ``False``, ``from_config(axis_envelope(obj))``
rebuilds an equivalent object — same config, same behaviour — and a leaf
axis also rebuilds as ``type(obj)(**obj.get_config())``. Objects whose
state cannot be expressed as JSON (closures, polygons, backend-native
anchors) set ``forbid_in_yaml = True``; their ``get_config`` is a debug
summary and `from_config` refuses them.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import sys
from collections.abc import Mapping
from typing import Any

import numpy as np


def jsonable_scalar(value: Any) -> Any:
    """Coerce a numpy scalar to a YAML-friendly Python value.

    ``datetime64`` / ``timedelta64`` become ``str(value)`` so YAML stays
    portable; other numpy generics unwrap via ``.item()``; everything else
    passes through unchanged.

    Args:
        value: Any scalar-like value.

    Returns:
        The coerced Python scalar, or ``value`` unchanged.
    """
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _jsonable(value: Any) -> Any:
    """`jsonable_scalar` extended over containers.

    Tuples, lists and arrays become lists and mappings become dicts, each
    with their elements coerced recursively.
    """
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value]
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _jsonable(v) for k, v in value.items()}
    return jsonable_scalar(value)


def config_from_fields(obj: Any, *, exclude: tuple[str, ...] = ()) -> dict[str, Any]:
    """Serialise a dataclass axis into its ``get_config`` dict.

    Walks the dataclass's init fields in declaration order (private
    ``init=False`` accumulator state is skipped automatically) and coerces
    each value with `jsonable_scalar`; tuples, lists and arrays are
    rebuilt as lists and mappings as dicts, with every element coerced
    recursively.

    Args:
        obj: A dataclass instance.
        exclude: Field names to omit (e.g. fields needing custom handling).

    Returns:
        ``{field_name: coerced_value}`` in field declaration order.
    """
    return {
        f.name: _jsonable(getattr(obj, f.name))
        for f in dataclasses.fields(obj)
        if f.init and f.name not in exclude
    }


# Public modules whose classes envelopes name by their public path.
_PUBLIC_MODULES = (
    "geopatcher",
    "geopatcher.spatial.geometry",
    "geopatcher.spatial.sampler",
    "geopatcher.spatial.window",
    "geopatcher.spatial.aggregation",
    "geopatcher.temporal.geometry",
    "geopatcher.temporal.sampler",
    "geopatcher.temporal.window",
    "geopatcher.temporal.aggregation",
    "geopatcher.temporal.stencils",
    "geopatcher.matched",
)


@functools.cache
def _public_paths() -> dict[type, str]:
    """``{class: public path}`` for every class geopatcher exports."""
    paths: dict[type, str] = {}
    for module_name in _PUBLIC_MODULES:
        module = importlib.import_module(module_name)
        prefix = module_name.removeprefix("geopatcher").lstrip(".")
        for name in module.__all__:
            obj = getattr(module, name)
            if isinstance(obj, type):
                paths.setdefault(obj, f"{prefix}.{name}" if prefix else name)
    return paths


def config_name(cls: type) -> str:
    """The name an envelope records for ``cls``.

    geopatcher's own classes are named by their public path, relative to
    the package (``"spatial.window.Hann"``, ``"temporal.aggregation.Mean"``,
    ``"SpatialPatcher"``); any other class — a user-defined axis — by its
    ``module.qualname``.

    Examples:
        >>> from geopatcher import spatial
        >>> config_name(spatial.window.Hann)
        'spatial.window.Hann'
    """
    return _public_paths().get(cls) or f"{cls.__module__}.{cls.__qualname__}"


def axis_envelope(obj: Any) -> dict[str, Any]:
    """Wrap one component as ``{"class": <config_name>, "config": <get_config()>}``.

    Args:
        obj: An axis, stencil or patcher instance exposing ``get_config()``.

    Returns:
        The class-name + config envelope used by every nested config.
    """
    return {"class": config_name(type(obj)), "config": obj.get_config()}


def _import_name(cls: type) -> str:
    """The module name under which ``cls``'s module is imported.

    That is ``cls.__module__``, unless a drop-in backend stands in for
    another package: with ``rasterio`` resolved to such a backend,
    `sys.modules` holds the backend's own module under ``rasterio.errors``
    too, and ``sys.modules["rasterio"]`` is a module of another name. Then
    the stand-in's name is the one the user wrote, and the one that
    resolves on every backend.

    An alias inside a genuine package (``requests.packages.urllib3`` for
    ``urllib3``) is not a stand-in, so the canonical name is kept.
    """
    module = sys.modules.get(cls.__module__)
    if module is None:
        return cls.__module__
    aliases = sorted(
        name
        for name, other in list(sys.modules.items())
        if other is module and name != cls.__module__ and _is_stand_in(name)
    )
    return aliases[0] if aliases else cls.__module__


def _is_stand_in(name: str) -> bool:
    """Whether the top-level package of ``name`` is another package's module."""
    top = name.split(".", 1)[0]
    package = sys.modules.get(top)
    return package is not None and getattr(package, "__name__", top) != top


def qualified_name(cls: type) -> str:
    """``module.qualname`` of ``cls``; the bare name for a builtin.

    The module is the name it is imported under (`_import_name`), so a
    class of an aliased backend module is named by its alias.

    Args:
        cls: Any class (in practice an exception class from ``retry_on``).

    Returns:
        ``"OSError"`` for a builtin, else e.g.
        ``"rasterio.errors.RasterioIOError"``.
    """
    if cls.__module__ == "builtins":
        return cls.__qualname__
    return f"{_import_name(cls)}.{cls.__qualname__}"


@functools.cache
def resolve_qualified_name(name: str) -> type | None:
    """The class a dotted ``module.qualname`` names in this process, if any.

    The inverse of `qualified_name`: the longest importable prefix of
    ``name`` is the module, the rest is looked up on it. A bare name (no
    dot) is not resolved. Cached, so each name is imported once per process.

    Args:
        name: E.g. ``"rasterio.errors.RasterioIOError"``.

    Returns:
        The class, or ``None`` when ``name`` has no dot, no prefix of it can
        be imported, or the attribute it names is missing or not a class.
    """
    parts = name.split(".")
    for split in range(len(parts) - 1, 0, -1):
        try:
            obj: Any = importlib.import_module(".".join(parts[:split]))
        except ImportError:
            continue
        for attr in parts[split:]:
            obj = getattr(obj, attr, None)
        return obj if isinstance(obj, type) else None
    return None


def _nested(value: Any) -> Any:
    """Config value of one patcher field — components become envelopes."""
    if isinstance(value, type):
        return qualified_name(value)
    if hasattr(value, "get_config"):
        return axis_envelope(value)
    if isinstance(value, Mapping):
        return {k: _nested(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_nested(v) for v in value]
    return _jsonable(value)


def patcher_config(obj: Any) -> dict[str, Any]:
    """The ``get_config`` shared by every patcher family.

    Dumps the dataclass's init fields in declaration order. Each component
    exposing ``get_config`` (an axis, an inner patcher, a per-source
    aggregator inside a mapping) nests as an `axis_envelope`; classes
    (``retry_on`` exception types) serialise as their `qualified_name`;
    everything else is coerced like `config_from_fields`.

    Args:
        obj: A patcher dataclass instance.

    Returns:
        A JSON-safe dict that `from_config` turns back into the patcher.
    """
    return {
        f.name: _nested(getattr(obj, f.name)) for f in dataclasses.fields(obj) if f.init
    }


def _is_envelope(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"class", "config"}
        and isinstance(value["class"], str)
        and isinstance(value["config"], Mapping)
    )


def _subclasses(cls: type) -> list[type]:
    out = [cls]
    for sub in cls.__subclasses__():
        out.extend(_subclasses(sub))
    return out


def _registry() -> dict[str, list[type]]:
    """Every loaded geopatcher component class, keyed by `config_name`.

    Built from the axis / stencil / patcher roots plus all their loaded
    subclasses, so a user-defined axis subclass resolves once imported.
    """
    from geopatcher._src.matched.patcher import (
        MatchedSpatialPatcher,
        MatchedSpatioTemporalPatcher,
        MatchedTemporalPatcher,
    )
    from geopatcher._src.spatial.aggregation import (
        Aggregation as SpatialAggregation,
    )
    from geopatcher._src.spatial.geometry import (
        Geometry as SpatialGeometry,
    )
    from geopatcher._src.spatial.patcher import AsyncSpatialPatcher, SpatialPatcher
    from geopatcher._src.spatial.sampler import (
        Sampler as SpatialSampler,
    )
    from geopatcher._src.spatial.window import (
        Window as SpatialWindow,
    )
    from geopatcher._src.spatial_time import SpatioTemporalPatcher
    from geopatcher._src.temporal.aggregation import (
        Aggregation as TemporalAggregation,
    )
    from geopatcher._src.temporal.geometry import (
        Geometry as TemporalGeometry,
    )
    from geopatcher._src.temporal.patcher import TemporalPatcher
    from geopatcher._src.temporal.sampler import (
        Sampler as TemporalSampler,
    )
    from geopatcher._src.temporal.stencils import Stencil
    from geopatcher._src.temporal.window import (
        Window as TemporalWindow,
    )

    roots: tuple[type, ...] = (
        SpatialGeometry,
        SpatialSampler,
        SpatialWindow,
        SpatialAggregation,
        TemporalGeometry,
        TemporalSampler,
        TemporalWindow,
        TemporalAggregation,
        Stencil,
        SpatialPatcher,
        AsyncSpatialPatcher,
        TemporalPatcher,
        SpatioTemporalPatcher,
        MatchedSpatialPatcher,
        MatchedTemporalPatcher,
        MatchedSpatioTemporalPatcher,
    )
    registry: dict[str, list[type]] = {}
    for root in roots:
        for cls in _subclasses(root):
            entries = registry.setdefault(config_name(cls), [])
            if cls not in entries:
                entries.append(cls)
    return registry


def _resolve(value: Any, registry: dict[str, list[type]]) -> Any:
    if _is_envelope(value):
        return _build(value, registry)
    if isinstance(value, Mapping):
        return {k: _resolve(v, registry) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, registry) for v in value]
    return value


def _build(envelope: Mapping[str, Any], registry: dict[str, list[type]]) -> Any:
    name = envelope["class"]
    candidates = registry.get(name, [])
    if not candidates:
        raise TypeError(
            f"from_config: {name!r} is not a loaded geopatcher axis, stencil or "
            "patcher class (import the module defining it first)."
        )
    if len(candidates) > 1:
        raise TypeError(
            f"from_config: class name {name!r} is ambiguous — defined in "
            f"{sorted(c.__module__ for c in candidates)}."
        )
    (cls,) = candidates
    if getattr(cls, "forbid_in_yaml", False):
        raise RuntimeError(
            f"from_config cannot rebuild {name}: it is marked forbid_in_yaml "
            "(its config is a debug summary, not a faithful round-trip). "
            "Rebuild it in code instead."
        )
    config = {k: _resolve(v, registry) for k, v in envelope["config"].items()}
    return cls(**config)


def from_config(envelope: Mapping[str, Any]) -> Any:
    """Rebuild an axis, stencil or patcher from its `axis_envelope`.

    Nested envelopes (the axes inside a patcher, the stencil inside a
    stencil axis, the per-source aggregators of a matched patcher) are
    rebuilt recursively. The class is looked up by name among the loaded
    geopatcher component classes and their subclasses.

    Args:
        envelope: ``{"class": <name>, "config": <get_config()>}`` — e.g.
            ``axis_envelope(obj)`` after a JSON / YAML round-trip.

    Returns:
        A new instance equivalent to the one the envelope was taken from.

    Raises:
        TypeError: if the envelope is malformed or names an unknown or
            ambiguous class.
        RuntimeError: if the class is marked ``forbid_in_yaml``.

    Examples:
        >>> geom = spatial.geometry.Rectangular(size=(64, 64), boundary="pad")
        >>> from_config(axis_envelope(geom)).get_config() == geom.get_config()
        True
        >>> stencil = TimeStencil("-9h", "3h", "1h", closed="both")
        >>> from_config(json.loads(json.dumps(axis_envelope(stencil)))) == stencil
        True
        >>> from_config({"class": "spatial.window.Custom", "config": {}})
        Traceback (most recent call last):
        RuntimeError: from_config cannot rebuild spatial.window.Custom: ...
    """
    if not _is_envelope(envelope):
        raise TypeError(
            "from_config expects a {'class': <name>, 'config': {...}} envelope, "
            f"got {envelope!r}."
        )
    return _build(envelope, _registry())
