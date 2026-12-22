"""Shared plumbing for fitted operators (the ``fit`` / ``transform`` seam).

Fitted operators (the ``normalize`` scalers, ``matched_filter.MatchedFilter``,
``restore.MNF``, ``learn.SklearnOp``) expose sklearn-style ``fit(x) -> self``
and a pure ``transform(x)`` so they satisfy
:class:`pipekit_ops.FittableTransformer`. Fitted state lives in
trailing-underscore attributes (``mean_``, ``cov_op_``, ...) that are never
constructor parameters, so ``get_config()`` -- which mirrors the
constructor -- never serialises it.

When an operator learns its state on the first call, ``_apply`` routes
through :func:`fit_once`: the check-fit-publish sequence runs under a
per-instance lock, so concurrent first calls under ``pipekit_ops.ThreadMap`` fit
exactly once and every call transforms with the same, fully published
state. *Which* item the state is learned from is still whichever call
takes the lock first; fit explicitly (``op.fit(x)``) before parallel use for
deterministic results.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Mapping
from typing import Any

from pipekit_ops import FittedAttr


class PicklableLock:
    """A re-entrant lock that pickles / deep-copies to a fresh, unlocked lock.

    Operators are pickled for ``ProcessMap`` and deep-copied by some
    callers; a raw ``threading.RLock`` supports neither.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def __enter__(self) -> bool:
        return self._lock.acquire()

    def __exit__(self, *exc: object) -> None:
        self._lock.release()

    def __reduce__(self) -> tuple[type[PicklableLock], tuple[()]]:
        return (PicklableLock, ())


def fit_lock(op: Any) -> PicklableLock:
    """The per-instance fit lock of ``op``, created on first use.

    ``dict.setdefault`` is atomic, so two threads racing on the first
    call still share a single lock.
    """
    return op.__dict__.setdefault("_fit_lock", PicklableLock())


def fit_once(op: Any, x: Any, is_fitted: Callable[[], bool]) -> None:
    """Call ``op.fit(x)`` unless ``is_fitted()``; at most once across threads.

    Double-checked: the cheap unlocked check keeps already-fitted calls
    lock-free; the locked re-check makes concurrent first calls fit once.
    ``op.fit`` must publish its state only after computing all of it.
    """
    if is_fitted():
        return
    with fit_lock(op):
        if not is_fitted():
            op.fit(x)


def require_concrete(x: Any, name: str, *, alternative: str) -> None:
    """Raise unless ``x`` holds concrete data, not a ``jax.jit`` tracer.

    A statistic computed inside a trace is itself a tracer, so storing it on
    an operator (fitted ``*_`` state, a tap's cache) would leak it out of the
    trace. Fitting and side-effecting operators call this before computing
    anything, so nothing is written.

    Args:
        x: A carrier (`GeoArray`, ``DataArray``, plain array, …).
        name: The call, for the message (``"StandardScaler.fit"``).
        alternative: What to do instead, named in the message.

    Raises:
        TypeError: ``x``'s data is a JAX tracer.

    Example:
        >>> require_concrete(np.zeros(2), "Op.fit", alternative="fit eagerly")
    """
    jax = sys.modules.get("jax")
    if jax is None:
        return
    data = getattr(x, "data", x)
    if isinstance(data, jax.core.Tracer):
        raise TypeError(
            f"{name} cannot run under jax.jit: it stores statistics on the "
            f"operator, and inside a trace they are tracers. {alternative}"
        )


def describe_fitted(
    values: Mapping[str, Any], *, prefix: str = ""
) -> dict[str, FittedAttr]:
    """The arrays among ``values`` as `pipekit_ops.FittedAttr`, keys prefixed.

    For an operator whose learned state is not in its own trailing-underscore
    attributes (a dict of arrays, a wrapped estimator), so its
    ``fitted_state`` can report it: shapes and dtypes only, never values.

    Args:
        values: Name to value; entries that are not arrays or numbers are
            left out.
        prefix: Put before each name (``"estimator."``).

    Returns:
        ``{prefix + name: FittedAttr}``, in the order of ``values``.

    Example:
        >>> import numpy as np
        >>> describe_fitted({"mean": np.zeros(3), "note": "x"}, prefix="state_.")
        {'state_.mean': FittedAttr(shape=(3,), dtype='float64', nbytes=24)}
    """
    found: dict[str, FittedAttr] = {}
    for name, value in values.items():
        described = FittedAttr.of(value)
        if described is not None:
            found[prefix + name] = described
    return found
