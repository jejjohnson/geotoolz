"""The pipekit `Operator` and `GeoArray` carrier contracts, as assertions.

One implementation of each check, shared by the public
`geoops.testing.check_operator` (an operator someone writes on top of the
stack) and the package's own contract suite
(``tests/test_operator_contract.py``, every built-in operator). The rules
are in the repository's ``.claude/rules/code.md`` ("The two contracts").
"""

from __future__ import annotations

import copy
import inspect
import json
from typing import Any

import numpy as np
from geoarray import GeoArray


def geoarrays(value: Any) -> list[Any]:
    """Every GeoArray in an operator output (a carrier, list or tuple)."""
    if isinstance(value, GeoArray):
        return [value]
    if isinstance(value, list | tuple):
        return [g for item in value for g in geoarrays(item)]
    return []


def is_nested_operator(value: Any) -> bool:
    """Whether a config value is a nested-operator payload (or a list of them)."""
    if isinstance(value, list):
        return bool(value) and all(map(is_nested_operator, value))
    return isinstance(value, dict) and set(value) == {"class", "config"}


def same(a: Any, b: Any) -> bool:
    """Config equality: NaN equals NaN, and a tuple never equals a list."""
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a):
        return bool(np.isnan(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        same_kind = type(a) is type(b)
        return same_kind and len(a) == len(b) and all(map(same, a, b))
    return a == b


def assert_keyword_only(cls: type) -> None:
    """``cls.__init__`` takes every parameter by keyword only.

    ``*args`` / ``**kwargs`` pass-throughs (inherited constructors) are
    allowed.
    """
    params = list(inspect.signature(cls.__init__).parameters.values())[1:]
    positional = [
        p.name for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    assert positional == [], (
        f"{cls.__qualname__}.__init__ takes {positional} positionally; "
        "use __init__(self, *, ...)"
    )


def assert_config_round_trips(op: Any) -> None:
    """``get_config()`` is strict JSON and ``loads(dumps(op))`` rebuilds ``op``.

    pipekit refuses to rebuild a ``forbid_in_yaml`` operator and a
    container whose config nests other operators (those are rebuilt in
    code, or by a YAML / Hydra loader); that refusal is the expected
    outcome for them. A config that is not JSON is a debug repr, allowed
    only on a ``forbid_in_yaml`` operator.
    """
    from pipekit_ops import dumps, loads

    cls = type(op)
    config = op.get_config()
    try:
        json.dumps(config, allow_nan=False)
    except (TypeError, ValueError) as exc:
        if cls.forbid_in_yaml:
            return
        raise AssertionError(
            f"{cls.__name__}.get_config() is not strict JSON ({exc}); hold "
            "only configuration, or set forbid_in_yaml = True for live objects"
        ) from exc
    refused = cls.forbid_in_yaml or any(map(is_nested_operator, config.values()))
    try:
        clone = loads(dumps(op))
    except RuntimeError:
        if refused:
            return
        raise
    assert not refused, f"pipekit rebuilt {cls.__name__}, which it should refuse"
    assert type(clone) is cls, f"loads built {type(clone).__name__}"
    assert same(clone.get_config(), config), (
        f"{cls.__name__} does not round-trip: {config} -> {clone.get_config()}; "
        "store each constructor argument under its own name"
    )


def assert_graph_mode(op: Any, n_inputs: int = 1) -> None:
    """``op`` called on ``Input`` nodes records a graph ``Node``."""
    from pipekit_ops import Input, Node

    node = op(*(Input(f"x{i}") for i in range(n_inputs)))
    assert isinstance(node, Node), (
        f"{type(op).__name__} on Input nodes returned {type(node).__name__}; "
        "implement _apply, never __call__"
    )
    assert node.operator is op
    assert len(node.parents) == n_inputs


def assert_same_carrier(src: Any, out: Any) -> None:
    """A GeoArray input gives GeoArrays on its CRS; a plain array plain arrays.

    Applies to each carrier of a fan-out (a list of carriers). A carrier on
    the input's pixel grid also keeps its transform. No output is ever a
    georeader ``GeoTensor``.
    """
    from geoops._src.geo import grid_matches, is_geotensor

    pieces = out if isinstance(out, list | tuple) else [out]
    for piece in pieces:
        assert not is_geotensor(piece), (
            "an operator returned a georeader GeoTensor; convert engine output "
            "with geoarray.interop.georeader.from_georeader"
        )
        if not (isinstance(piece, np.ndarray | GeoArray) and piece.ndim >= 2):
            continue
        if not isinstance(src, GeoArray):
            assert not isinstance(piece, GeoArray), (
                "a plain-array input returned a GeoArray"
            )
            continue
        assert isinstance(piece, GeoArray), (
            "a GeoArray input returned a plain array; rewrap with "
            "geoops.carrier.wrap_like"
        )
        assert piece.crs == src.crs, f"output CRS {piece.crs} is not {src.crs}"
        if piece.shape[-2:] == src.shape[-2:]:
            assert grid_matches(piece, src), (
                "output on the input's grid has another transform"
            )


def assert_consistent_attrs(inputs: Any, out: Any) -> None:
    """``out``'s per-band attrs match its band count.

    The band count is the size of the stored ``band`` dim (`GeoArray.count`,
    the rule geoarray keeps per-band attrs by), so an output with another dim
    at ``-3`` (a gradient's ``component``) is counted by name.
    ``inputs`` is the operator's input (a carrier or a list of carriers).
    Returning an input object itself is allowed (a pass-through). attrs
    are immutable (`geoarray.FrozenAttrs`), so sharing them is safe.
    """
    from geoops._src.bands import PER_BAND_KEYS

    sources = geoarrays(inputs)
    for gt in geoarrays(out):
        if any(gt is src for src in sources):
            continue
        n_bands = gt.count
        for key in PER_BAND_KEYS:
            value = gt.attrs.get(key)
            if value is None or isinstance(value, str | dict):
                continue
            assert len(value) == n_bands, (
                f"attrs[{key!r}] has {len(value)} entries for {n_bands} band(s)"
            )


def assert_fill_matches_dtype(
    src: Any,
    gt: Any,
    *,
    gap_filler: bool = False,
    nodata: np.ndarray | None = None,
) -> None:
    """``gt.fill_value`` suits ``gt``'s dtype and marks ``src``'s nodata.

    * boolean outputs declare ``False``;
    * integer outputs declare an integer their dtype can hold;
    * float outputs declare a fill, and ``NaN`` when ``src`` is an integer
      carrier (an integer fill such as ``0`` collides with promoted data);
    * every nodata pixel of ``src`` is still invalid in an output on the
      same grid (unless the operator fills gaps by design).

    ``nodata`` is the ``(H, W)`` mask of the input pixels that must stay
    invalid; it defaults to every invalid pixel of ``src``.
    """
    from geoops._src.valid import _is_nan_scalar, valid_pixels

    fill = gt.fill_value
    kind = gt.dtype.kind
    if kind == "b":
        assert isinstance(fill, bool | np.bool_) and not fill, (
            f"bool output declares fill {fill!r}, expected False"
        )
        return
    if kind in "iu":
        assert isinstance(fill, int | np.integer) and not isinstance(fill, bool), (
            f"{gt.dtype} output declares fill {fill!r}, expected an integer"
        )
        assert np.asarray(fill).astype(gt.dtype).item() == fill, (
            f"fill {fill!r} does not fit in {gt.dtype}"
        )
    elif kind == "f":
        assert fill is not None, "float output declares no fill"
        if np.asarray(src).dtype.kind in "biu":
            assert _is_nan_scalar(fill), (
                f"float output of a {np.asarray(src).dtype} input declares fill "
                f"{fill!r}, expected NaN"
            )
    if gap_filler or gt.shape[-2:] != src.shape[-2:]:
        return
    n_fill = int((~valid_pixels(src) if nodata is None else nodata).sum())
    n_invalid = int((~valid_pixels(gt)).sum())
    assert n_invalid >= n_fill, (
        f"input nodata pixels are valid in the output (fill {fill!r}): "
        f"{n_invalid} invalid pixels, expected >= {n_fill}"
    )


def assert_rejects_geotensor(op: Any, sample: Any, *others: Any) -> None:
    """``op`` refuses a georeader ``GeoTensor``, naming ``from_georeader``.

    A ``GeoTensor`` is an ``np.ndarray`` subclass, so an operator that only
    calls ``np.asarray`` would take it as a plain array and drop its
    georeferencing; every operator refuses it instead (gate GD1).
    """
    from geoarray.interop.georeader import to_georeader

    def convert(x: Any) -> Any:
        return to_georeader(x) if isinstance(x, GeoArray) and not x.batch_shape else x

    try:
        copy.deepcopy(op)(convert(sample), *(convert(o) for o in others))
    except TypeError as exc:
        assert "from_georeader" in str(exc), (
            f"{type(op).__name__} refused a GeoTensor without naming "
            f"from_georeader: {exc}"
        )
        return
    raise AssertionError(
        f"{type(op).__name__} accepted a georeader GeoTensor; refuse it with "
        "geoops.carrier.reject_geotensor (or rewrap with wrap_like, which does)"
    )


def assert_clear_rank_error(name: str, exc: BaseException) -> None:
    """A rejected rank is a ValueError / TypeError / GeoToolzIOError naming ``name``."""
    from geoops.io import GeoToolzIOError

    assert isinstance(exc, ValueError | TypeError | GeoToolzIOError), (
        f"library-internal {type(exc).__name__} on a 4-D input: {exc}"
    )
    assert name in str(exc), (
        f"4-D rejection does not name the operator: {type(exc).__name__}: {exc}"
    )


def time_stack_of(scene: Any) -> Any:
    """A 2-frame ``(T, C, H, W)`` stack: ``scene`` and a perturbed copy.

    Float scenes are rescaled per pixel (a fixed seed) so the frames
    differ; integer (label / QA) scenes repeat. A 2-D scene becomes
    ``(T, 1, H, W)``. The stack is on ``scene``'s carrier and grid.
    """
    from geoops._src.wrap import wrap_like

    values = np.asarray(scene)
    if values.ndim == 2:
        values = values[None]
    second = values.copy()
    if values.dtype.kind == "f":
        second = values * np.random.default_rng(1).uniform(0.8, 1.2, values.shape)
    return wrap_like(scene, np.stack([values, second]))


def time_series_of(scene: GeoArray) -> GeoArray:
    """A 2-frame single-band ``("time", "y", "x")`` series of a 2-D scene.

    Float scenes are rescaled per pixel (a fixed seed) so the frames
    differ; integer scenes repeat. No band dim is added (#531).
    """
    values = np.asarray(scene)
    second = values.copy()
    if values.dtype.kind == "f":
        second = values * np.random.default_rng(1).uniform(0.8, 1.2, values.shape)
    return scene.with_data(np.stack([values, second]), dims=("time", *scene.dims))


def frames(stack: Any) -> list[Any]:
    """The ``(C, H, W)`` frames of a 4-D stack (GeoArrays keep their grid).

    Args:
        stack: A ``(T, C, H, W)`` GeoArray or ndarray.

    Returns:
        One carrier per time step (``stack[t]`` for a GeoArray, with its
        attrs).
    """
    if isinstance(stack, GeoArray):
        return [stack[t] for t in range(stack.shape[0])]
    return [np.asarray(stack)[t] for t in range(np.shape(stack)[0])]


def assert_time_stack(op: Any, frame: Any) -> None:
    """``op`` on a ``(T, C, H, W)`` stack of ``frame`` matches it per frame.

    The output must equal the per-frame results restacked along time (a
    band-collapsing result keeps a singleton band axis, ``(T, 1, H, W)``),
    or ``op`` must reject the rank with an error naming itself. Each call
    uses a fresh copy of ``op``, so a seeded stochastic operator makes the
    same draws.
    """
    from geoops._src.shape import map_frames

    stack = time_stack_of(frame)
    try:
        out = copy.deepcopy(op)(stack)
    except Exception as exc:
        assert_clear_rank_error(type(op).__name__, exc)
        return
    try:
        want = map_frames(lambda f: copy.deepcopy(op)(f), stack, name=type(op).__name__)
    except ValueError:
        return  # per-frame results are not carriers (fan-outs, statistics)
    got, want = np.asarray(out), np.asarray(want)
    assert got.shape == want.shape, (
        f"4-D output shape {got.shape}; per-frame results restack to {want.shape}"
    )
    np.testing.assert_allclose(
        got.astype(np.float64), want.astype(np.float64), equal_nan=True
    )


#: The backends an operator may list.
KNOWN_BACKENDS = frozenset({"numpy", "jax", "dask"})


def assert_backends(op: Any, sample: Any, *others: Any) -> None:
    """``op`` declares its backends and keeps them (#532).

    - ``backends`` is a non-empty tuple of known backend names.
    - When JAX is installed: an operator that does not list ``"jax"`` runs on
      the host when it is called eagerly, matches its NumPy result and returns
      JAX data, and refuses a trace with `pipekit_ops.BackendError` naming
      itself (pipekit#253); one that lists it matches its NumPy result on JAX
      carriers, returns JAX data, and traces once under ``jax.jit`` for two
      same-shape inputs on different grids (the transform is a leaf, never
      static).
    - An operator that sets ``traceable = False`` (it stores what it
      computes on itself, as a tap does) runs eagerly on JAX and must
      refuse ``jax.jit`` with a ``TypeError`` naming itself instead.

    Each call uses a fresh copy of ``op``. 64-bit JAX is switched on for the
    check and restored after (a carrier's transform is float64).

    Args:
        op: The operator.
        sample: A NumPy `GeoArray` ``op`` accepts.
        *others: Further carriers of a multi-input operator, on ``sample``'s
            grid.
    """
    from pipekit_ops import BackendError, backend_of

    name = type(op).__name__
    backends = op.backends
    assert backends, (
        f"{name} declares no backends: set backends = ('numpy',), or "
        "('numpy', 'jax') when it runs on JAX carriers"
    )
    assert set(backends) <= KNOWN_BACKENDS, f"{name}: unknown backends {backends}"
    try:
        import jax
    except ImportError:
        return
    carriers = (sample, *others)
    if not all(isinstance(c, GeoArray) for c in carriers):
        return
    x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        jaxed = [c.to_jax() for c in carriers]
        want = copy.deepcopy(op)(*carriers)
        got = copy.deepcopy(op)(*jaxed)
        for g, w in zip(geoarrays(got), geoarrays(want), strict=True):
            assert backend_of(g) == "jax", f"{name} returned {backend_of(g)} data"
            np.testing.assert_allclose(
                np.asarray(g, dtype=np.float64),
                np.asarray(w, dtype=np.float64),
                equal_nan=True,
                err_msg=f"{name} on JAX does not match its NumPy result",
            )
        if "jax" not in backends:
            try:
                jax.jit(lambda *xs: copy.deepcopy(op)(*xs))(*jaxed)
            except BackendError as exc:
                assert name in str(exc), f"BackendError does not name {name}: {exc}"
            else:
                raise AssertionError(
                    f"{name} lists {backends} but ran under jax.jit: list 'jax' and "
                    "keep its contract"
                )
            return
        if not op.traceable:
            try:
                jax.jit(lambda *xs: copy.deepcopy(op)(*xs))(*jaxed)
            except TypeError as exc:
                assert name in str(exc), f"jit refusal does not name {name}: {exc}"
            else:
                raise AssertionError(
                    f"{name} sets traceable = False but ran under jax.jit"
                )
            return
        traces = 0

        def run(*xs: Any) -> Any:
            nonlocal traces
            traces += 1
            return copy.deepcopy(op)(*xs)

        jitted = jax.jit(run)
        shift = np.array([0.0, 0.0, 10.0, 0.0, 0.0, -10.0])
        moved = [
            c.replace(transform=np.asarray(c.transform) + shift).to_jax()
            for c in carriers
        ]
        first, second = jitted(*jaxed), jitted(*moved)
        assert traces == 1, f"{name} retraced under jax.jit for a new grid"
        for a, b in zip(geoarrays(first), geoarrays(second), strict=True):
            assert not np.array_equal(
                np.asarray(a.transform), np.asarray(b.transform)
            ), f"{name} under jax.jit lost the input's transform"
    finally:
        jax.config.update("jax_enable_x64", x64)
