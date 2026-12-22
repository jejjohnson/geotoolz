"""Tier-B operators of :mod:`geoops.learn` -- every ``pipekit_ops.Operator`` here.

Module rule for ``learn/_src``:

* ``array.py`` -- Tier A: axis bookkeeping (reshape modes, output fill
  values); no sklearn, no carriers.
* ``estimators.py`` -- :class:`GeoArrayEstimator`, the non-Operator
  adapter that marshals a carrier to ``(n_samples, n_features)``, applies
  the NaN strategy, calls the estimator and restores the grid, plus its
  joblib state I/O.
* ``operators.py`` (this module) -- the Operators: :class:`SklearnOp`
  (fitting lifecycle over a :class:`GeoArrayEstimator`), the named
  convenience wrappers (``PixelwisePCA``, ``PixelwiseKMeans``, ...), and the
  framework-agnostic :class:`ModelOp`, which wraps any callable (torch,
  JAX, sklearn ``predict``, a plain function) without importing a
  framework.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import numpy as np
from pipekit_ops import Carrier, FittedAttr, Operator, Predictor, Signature

from geoops._src.config import jsonable
from geoops._src.coupling import Coupling
from geoops._src.fitted import describe_fitted, fit_lock, fit_once
from geoops._src.geo import reject_geotensor
from geoops._src.signature import bands_changed, with_dtype, without
from geoops.learn._src.estimators import (
    GeoArrayEstimator,
    NanStrategy,
    ReshapeMode,
    Task,
)


if TYPE_CHECKING:
    from geoarray import GeoArray


FitMode = Literal["pre_fit", "fit_on_call", "refit", "fit_streaming", "fit_only"]


class SklearnOp(Operator):
    """Universal adapter for scikit-learn-compatible estimators on GeoArrays.

    Delegates the ``(C, H, W) <-> (n_samples, n_features)`` marshalling
    to :class:`GeoArrayEstimator` and adds the fitting lifecycle
    (``fit_mode``) plus joblib state persistence. Metadata-independent:
    accepts a ``GeoArray`` or a plain ``np.ndarray`` and returns a
    matching carrier whenever the estimator output preserves the input's
    spatial ``(H, W)`` layout; sample-only outputs (and
    ``nan_transform="drop"`` with invalid rows) come back as bare ndarrays.

    Args:
        estimator: scikit-learn-compatible object to wrap.
        mode: Named reshape mode passed to :class:`GeoArrayEstimator`.
        sample_axes: Explicit sample axes for ``mode="custom"``.
        feature_axes: Explicit feature axes for ``mode="custom"``.
        fit_mode: Fitting lifecycle: ``"pre_fit"`` (loaded state, never
            fitted in-graph), ``"fit_on_call"`` (fit once on the first
            call -- exactly once even under concurrent calls -- then
            reuse), ``"refit"`` (fit on every call), ``"fit_streaming"``
            (``partial_fit`` every call; invalid with
            ``task="fit_predict"``) or ``"fit_only"`` (fit, return the
            input). ``refit`` / ``fit_streaming`` / ``fit_only`` and
            ``task="fit_predict"`` mutate the estimator on every call, so
            their results depend on call history; each call's fit + apply
            runs under a per-operator lock, which serialises concurrent
            calls (``pipekit_ops.ThreadMap``) rather than racing them.
        task: Estimator method used at apply time. ``None`` auto-detects.
        nan_fit: NaN strategy used while fitting.
        nan_transform: NaN strategy used while applying the estimator.
        state_path: Optional joblib path to load immediately, in the
            constructor. Loading unpickles the file, which can execute
            arbitrary code: only pass files from a trusted source (see
            :meth:`load_state`).
        out_band_names: Names of the output bands, written to
            ``attrs["band_names"]`` of GeoArray outputs (must match the
            output band count). ``None`` keeps the input's band keys when
            the band count is unchanged and drops them otherwise.
        label_fill_value: Fill value of integer outputs such as
            cluster-label maps (default ``-1``). Float outputs always use
            ``NaN``. See :class:`GeoArrayEstimator` for the nodata rules
            (fill pixels of the input are excluded from fits and come back
            as the output fill).

    Fitted operator (see *Fitted operators* in the concepts guide):
    :meth:`fit` / :meth:`partial_fit` fit the estimator explicitly and
    :meth:`transform` / :meth:`predict` apply it without fitting, so the
    operator satisfies :class:`pipekit_ops.FittableTransformer` and
    :class:`pipekit_ops.Predictor`. The fitted estimator is never
    part of ``get_config()`` (persist it with :meth:`save_state`).

    Examples:
        >>> from sklearn.decomposition import PCA
        >>> op = SklearnOp(estimator=PCA(n_components=3), mode="pixel")
        >>> projected = op(scene)
        >>> # or fit on one scene, apply to others:
        >>> op = SklearnOp(estimator=PCA(n_components=3)).fit(train_scene)
        >>> projected = op.transform(scene)
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # every non-spatial axis is a feature; the estimator is fitted over every pixel
    coupling: ClassVar[Coupling] = Coupling(
        couples={"band", "time"},
        effects={"band": "mix", "time": "reduce"},
        fit={"space"},
    )

    forbid_in_yaml: ClassVar[bool] = True

    def __init__(
        self,
        *,
        estimator: Any,
        mode: ReshapeMode = "pixel",
        sample_axes: tuple[str | int, ...] | None = None,
        feature_axes: tuple[str | int, ...] | None = None,
        fit_mode: FitMode = "fit_on_call",
        task: Task | None = None,
        nan_fit: NanStrategy = "drop",
        nan_transform: NanStrategy = "propagate",
        impute_simple_strategy: str = "mean",
        impute_knn_n_neighbors: int = 5,
        impute_iterative_max_iter: int = 10,
        state_path: str | Path | None = None,
        out_band_names: list[str] | None = None,
        label_fill_value: int = -1,
    ) -> None:
        _validate_fit_mode(fit_mode)
        resolved_task = _resolve_task(estimator, task)
        if fit_mode == "fit_streaming" and not hasattr(estimator, "partial_fit"):
            raise TypeError(
                f"{type(estimator).__name__} does not support fit_streaming "
                "because it has no partial_fit method"
            )
        if fit_mode in {"pre_fit", "fit_streaming"} and resolved_task == "fit_predict":
            # fit_predict refits from scratch on every call, so it can
            # neither reuse a loaded state nor accumulate partial_fit batches.
            raise ValueError(
                f'fit_mode="{fit_mode}" is not valid with task="fit_predict"'
            )
        if fit_mode == "pre_fit" and state_path is None:
            raise ValueError(
                'fit_mode="pre_fit" requires state_path to point at a '
                "previously fitted estimator state"
            )

        self.estimator = estimator
        self.mode = mode
        self.sample_axes = sample_axes
        self.feature_axes = feature_axes
        self.fit_mode = fit_mode
        self.task = task
        self.nan_fit = nan_fit
        self.nan_transform = nan_transform
        self.impute_simple_strategy = impute_simple_strategy
        self.impute_knn_n_neighbors = impute_knn_n_neighbors
        self.impute_iterative_max_iter = impute_iterative_max_iter
        self.state_path = None if state_path is None else str(state_path)
        self.out_band_names = out_band_names
        self.label_fill_value = label_fill_value
        self._task = resolved_task
        self._geo_estimator = GeoArrayEstimator(
            estimator,
            mode=mode,
            sample_axes=sample_axes,
            feature_axes=feature_axes,
            nan_fit=nan_fit,
            nan_transform=nan_transform,
            impute_simple_strategy=impute_simple_strategy,
            impute_knn_n_neighbors=impute_knn_n_neighbors,
            impute_iterative_max_iter=impute_iterative_max_iter,
            out_band_names=out_band_names,
            label_fill_value=label_fill_value,
        )
        if state_path is not None:
            self.load_state(state_path)

    @property
    def is_fitted(self) -> bool:
        """Whether the wrapped estimator has been fitted (or loaded)."""
        return self._geo_estimator.is_fitted

    def fitted_state(self) -> dict[str, FittedAttr]:
        """The wrapped estimator's learned arrays, ``estimator.components_`` and so on.

        Read from the estimator's public trailing-underscore attributes, as
        scikit-learn names them; empty before `fit`.
        """
        learned = {
            name: value
            for name, value in vars(self.estimator).items()
            if name.endswith("_") and not name.startswith("_")
        }
        return describe_fitted(learned, prefix="estimator.")

    def fit(self, gt: GeoArray | np.ndarray) -> Self:
        """Fit the wrapped estimator on ``gt`` (``nan_fit`` strategy applies).

        Returns:
            This operator, for chaining.
        """
        self._geo_estimator.fit(gt)
        return self

    def partial_fit(self, gt: GeoArray | np.ndarray) -> Self:
        """Update a streaming estimator with one more batch.

        Returns:
            This operator, for chaining.
        """
        self._geo_estimator.partial_fit(gt)
        return self

    def transform(self, gt: GeoArray | np.ndarray) -> GeoArray | np.ndarray:
        """Apply ``estimator.transform`` without fitting."""
        return self._geo_estimator.transform(gt)

    def predict(self, gt: GeoArray | np.ndarray) -> GeoArray | np.ndarray:
        """Apply ``estimator.predict`` without fitting."""
        return self._geo_estimator.predict(gt)

    def compute_output_signature(self, input_signature: Any) -> Any:
        """Bands become components (``transform``, ``predict_proba``) or one map.

        Predicted for ``mode="pixel"`` only, where the bands are the features;
        sizes that only the fitted estimator knows, and the dtype, which
        scikit-learn picks, are left unknown.
        """
        if not isinstance(input_signature, Signature) or self.mode != "pixel":
            return None
        if self.fit_mode == "fit_only":
            return input_signature
        sizes = dict(input_signature.dims)
        if "band" not in sizes:
            return None
        if self._task in ("transform", "predict_proba"):
            n = _n_outputs(self.estimator, self._task, sizes["band"])
            out = bands_changed(input_signature, "band").replace_dims({"band": n})
            return with_dtype(out, None)
        return with_dtype(without(input_signature, "band"), None)

    def _apply(self, gt: GeoArray | np.ndarray) -> GeoArray | np.ndarray:
        geo = self._geo_estimator
        if self.fit_mode == "pre_fit":
            return getattr(geo, self._task)(gt)
        if self.fit_mode == "fit_on_call" and self._task != "fit_predict":
            fit_once(self, gt, lambda: geo.is_fitted)
            return getattr(geo, self._task)(gt)
        # The remaining modes mutate the estimator on every call; the lock
        # keeps each call's fit + apply atomic under concurrent callers.
        with fit_lock(self):
            if self._task == "fit_predict":
                return geo.fit_predict(gt)
            if self.fit_mode == "fit_streaming":
                geo.partial_fit(gt)
            else:  # "refit" / "fit_only"
                geo.fit(gt)
            if self.fit_mode == "fit_only":
                return gt
            return getattr(geo, self._task)(gt)

    def save_state(self, path: str | Path, *, write_meta: bool = False) -> None:
        """Persist fitted estimator state to ``path`` (a joblib pickle).

        Args:
            path: Destination file.
            write_meta: Also write a timestamped ``<path>.meta.json``
                sidecar (scikit-learn version, fit shape / sample count,
                UTC ``fit_timestamp``); off by default. See
                :meth:`GeoArrayEstimator.save_state`.
        """
        self._geo_estimator.save_state(path, write_meta=write_meta)
        self.estimator = self._geo_estimator.estimator
        self.state_path = str(path)

    def load_state(self, path: str | Path) -> None:
        """Load fitted estimator state from ``path``.

        Warning:
            The state file is a joblib pickle and unpickling can execute
            arbitrary code. Only load files you created or that come from
            a source you trust as much as the code you run.
        """
        self._geo_estimator.load_state(path)
        self.estimator = self._geo_estimator.estimator
        self.state_path = str(path)

    def get_config(self) -> dict[str, Any]:
        # Keys mirror the constructor; the estimator (a runtime object) is
        # summarised as a debug payload with the task it resolves to.
        params = (
            self.estimator.get_params(deep=False)
            if hasattr(self.estimator, "get_params")
            else {}
        )
        estimator_path = (
            f"{type(self.estimator).__module__}.{type(self.estimator).__name__}"
        )
        return {
            "estimator": {
                "class": estimator_path,
                # ``strict``: nested estimators (``Pipeline.steps``),
                # ``RandomState`` and callables become their ``repr`` and
                # non-finite floats ``'nan'`` / ``'inf'``, so the payload
                # always survives strict ``json.dumps`` with no key dropped.
                "params": jsonable(params, strict=True),
                "resolved_task": self._task,
            },
            "mode": self.mode,
            "sample_axes": jsonable(self.sample_axes),
            "feature_axes": jsonable(self.feature_axes),
            "fit_mode": self.fit_mode,
            "task": self.task,
            "nan_fit": self.nan_fit,
            "nan_transform": self.nan_transform,
            "impute_simple_strategy": self.impute_simple_strategy,
            "impute_knn_n_neighbors": self.impute_knn_n_neighbors,
            "impute_iterative_max_iter": self.impute_iterative_max_iter,
            "state_path": self.state_path,
            "out_band_names": self.out_band_names,
            "label_fill_value": self.label_fill_value,
        }


def _n_outputs(estimator: Any, task: str, n_bands: int | None) -> int | None:
    """How many output bands ``task`` gives: the components or the classes.

    ``n_components_`` / ``classes_`` once fitted, else ``n_components``; a
    ``transform`` that names no count (an imputer) keeps the bands.
    """
    for attr in ("n_components_", "n_components"):
        n = getattr(estimator, attr, None)
        if isinstance(n, int) and not isinstance(n, bool):
            return n
    classes = getattr(estimator, "classes_", None)
    if classes is not None:
        return len(classes)
    if task == "transform" and not hasattr(estimator, "n_components"):
        return n_bands
    return None


def _resolve_task(estimator: Any, task: Task | None) -> Task:
    if task is not None:
        if not hasattr(estimator, task):
            raise TypeError(f"{type(estimator).__name__} does not support {task}")
        return task
    for candidate in ("transform", "predict", "decision_function", "fit_predict"):
        if hasattr(estimator, candidate):
            return candidate  # type: ignore[return-value]
    raise TypeError(
        f"{type(estimator).__name__} must expose transform, predict, "
        "decision_function, or fit_predict"
    )


def _validate_fit_mode(fit_mode: FitMode) -> None:
    if fit_mode not in {"pre_fit", "fit_on_call", "refit", "fit_streaming", "fit_only"}:
        raise ValueError(f"Unknown fit mode: {fit_mode!r}")


class PixelwisePCA(SklearnOp):
    """Pixel-wise PCA convenience operator.

    Pins ``mode="pixel"``, ``task="transform"``, ``nan_fit="drop"``;
    every other :class:`SklearnOp` keyword argument passes through.
    """

    def __init__(self, *, estimator: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mode", "pixel")
        kwargs.setdefault("task", "transform")
        kwargs.setdefault("nan_fit", "drop")
        super().__init__(estimator=estimator, **kwargs)


class PixelwiseIPCA(SklearnOp):
    """Streaming IncrementalPCA convenience operator.

    Pins ``mode="pixel"``, ``fit_mode="fit_streaming"`` (each call routes
    through ``partial_fit``), ``task="transform"``; every other
    :class:`SklearnOp` keyword argument passes through.
    """

    # partial_fit on every call: the state follows each scene
    coupling: ClassVar[Coupling] = Coupling(
        couples={"band", "space", "time"},
        effects={"band": "mix", "time": "reduce"},
        reach=None,
    )

    def __init__(self, *, estimator: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mode", "pixel")
        kwargs.setdefault("fit_mode", "fit_streaming")
        kwargs.setdefault("task", "transform")
        super().__init__(estimator=estimator, **kwargs)


class PixelwiseNMF(SklearnOp):
    """Pixel-wise NMF convenience operator.

    Pins ``mode="pixel"`` and ``task="transform"``; every other
    :class:`SklearnOp` keyword argument passes through.
    """

    def __init__(self, *, estimator: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mode", "pixel")
        kwargs.setdefault("task", "transform")
        super().__init__(estimator=estimator, **kwargs)


class PixelwiseKMeans(SklearnOp):
    """Pixel-wise KMeans label convenience operator.

    Pins ``mode="pixel"`` and ``task="predict"`` — the output is a
    single-band cluster-label map; every other :class:`SklearnOp`
    keyword argument passes through.
    """

    def __init__(self, *, estimator: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mode", "pixel")
        kwargs.setdefault("task", "predict")
        super().__init__(estimator=estimator, **kwargs)


class PixelwiseMiniBatchKMeans(SklearnOp):
    """Streaming MiniBatchKMeans convenience operator.

    Pins ``mode="pixel"``, ``fit_mode="fit_streaming"`` (each call routes
    through ``partial_fit``), ``task="predict"``; every other
    :class:`SklearnOp` keyword argument passes through.
    """

    def __init__(self, *, estimator: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mode", "pixel")
        kwargs.setdefault("fit_mode", "fit_streaming")
        kwargs.setdefault("task", "predict")
        super().__init__(estimator=estimator, **kwargs)


class PixelwiseGMM(SklearnOp):
    """Gaussian mixture convenience operator.

    Pins ``mode="pixel"`` and ``task="predict_proba"`` — the output has
    one band per mixture component; every other :class:`SklearnOp`
    keyword argument passes through.
    """

    def __init__(self, *, estimator: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mode", "pixel")
        kwargs.setdefault("task", "predict_proba")
        super().__init__(estimator=estimator, **kwargs)


class PixelwiseIsolationForest(SklearnOp):
    """Pixel-wise IsolationForest anomaly-score convenience operator.

    Pins ``mode="pixel"`` and ``task="decision_function"`` — the output
    is a single-band anomaly-score map; every other :class:`SklearnOp`
    keyword argument passes through.
    """

    def __init__(self, *, estimator: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mode", "pixel")
        kwargs.setdefault("task", "decision_function")
        super().__init__(estimator=estimator, **kwargs)


class PixelwiseOneClassSVM(SklearnOp):
    """Pixel-wise OneClassSVM anomaly-score convenience operator.

    Pins ``mode="pixel"`` and ``task="decision_function"``; every other
    :class:`SklearnOp` keyword argument passes through.
    """

    def __init__(self, *, estimator: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mode", "pixel")
        kwargs.setdefault("task", "decision_function")
        super().__init__(estimator=estimator, **kwargs)


class PixelwiseLocalOutlierFactor(SklearnOp):
    """Pixel-wise LocalOutlierFactor convenience operator.

    Pins ``mode="pixel"`` and ``task="decision_function"``; requires the
    estimator to be constructed with ``novelty=True`` (sklearn only
    exposes ``decision_function`` in novelty mode). Every other
    :class:`SklearnOp` keyword argument passes through.
    """

    def __init__(self, *, estimator: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mode", "pixel")
        kwargs.setdefault("task", "decision_function")
        super().__init__(estimator=estimator, **kwargs)


class PixelwiseKNNImputer(SklearnOp):
    """Pixel-wise KNNImputer convenience operator.

    Pins ``mode="pixel"``, ``task="transform"``, and
    ``nan_fit=nan_transform="propagate"`` so the NaN-tolerant imputer
    fits on the clean rows and NaN placement is preserved for it to
    fill; every other :class:`SklearnOp` keyword argument passes
    through.
    """

    def __init__(self, *, estimator: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mode", "pixel")
        kwargs.setdefault("task", "transform")
        kwargs.setdefault("nan_fit", "propagate")
        kwargs.setdefault("nan_transform", "propagate")
        super().__init__(estimator=estimator, **kwargs)


class PixelwiseIterativeImputer(SklearnOp):
    """Pixel-wise IterativeImputer convenience operator.

    Pins ``mode="pixel"``, ``task="transform"``, and
    ``nan_fit=nan_transform="propagate"``; every other
    :class:`SklearnOp` keyword argument passes through.
    """

    def __init__(self, *, estimator: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mode", "pixel")
        kwargs.setdefault("task", "transform")
        kwargs.setdefault("nan_fit", "propagate")
        kwargs.setdefault("nan_transform", "propagate")
        super().__init__(estimator=estimator, **kwargs)


class ModelOp(Operator):
    """Wrap any callable as an Operator.

    Materialises the GeoArray to a plain ``np.ndarray`` (via
    ``np.asarray``) before handing it to the model — frameworks that
    strip the subclass (torch, JAX, sklearn) don't care, and frameworks
    that preserve it (numpy proper) still see something sensible.

    Output contract: the model's return value is passed through **as-is**
    and never rewrapped into the input carrier -- a ``GeoArray`` input
    yields whatever the model returns (an ``np.ndarray``, a torch tensor,
    ...) without ``transform`` / ``crs`` / ``fill_value``. Rewrap
    it yourself, or use :class:`SklearnOp`, which restores the grid for
    per-pixel estimators.

    Args:
        model: Any object that can be called as ``model(arr)`` or whose
            ``method`` attribute can be called as
            ``model.predict(arr)``. No framework imports; the shape is
            checked structurally at construction.
        method: Method name to invoke on ``model``. Default
            ``"__call__"`` — equivalent to ``model(arr)``. Set to
            ``"predict"`` for sklearn estimators; the model must then
            satisfy :class:`pipekit_ops.Predictor`.
        batch_size: If set, split the input along axis 0 into chunks of
            this size, call the model once per chunk, concatenate the
            results along axis 0. Useful when the model can't fit the
            whole input in GPU memory.

    Raises:
        TypeError: At construction, when ``method="predict"`` and
            ``model`` is not a :class:`pipekit_ops.Predictor`, when
            ``method="__call__"`` and ``model`` is not callable, or when
            ``model`` has no callable ``method`` attribute.

    Note:
        ``forbid_in_yaml = True`` — the model is a runtime object and
        won't round-trip to YAML. Users typically pin a model artifact
        (state-dict + class config) themselves.

    Examples:
        A scikit-learn estimator sees the raw array, so feed it the
        ``(n_samples, n_features)`` table it was fit on; for per-pixel
        prediction on a ``(C, H, W)`` scene use :class:`SklearnOp`,
        which flattens the pixels and restores the grid::

            op = ModelOp(model=rf_clf, method="predict")
            labels = op(features)  # features: (n_samples, n_features)

        Batched inference with a torch model::

            op = ModelOp(model=unet_model, batch_size=8)
            preds = op(chips_gt)  # iterates 8 chips at a time
    """

    backends: ClassVar[tuple[str, ...]] = ("numpy",)
    # any model: unknown until configured
    coupling: ClassVar[Coupling] = Coupling(
        couples={"band", "space", "time"}, reach=None
    )

    forbid_in_yaml: ClassVar[bool] = True
    # ConfigMixin would auto-derive `model` from `__init__` as a non-JSON
    # opaque object; override with a curated debug repr below.
    __config_mixin_auto__: ClassVar[bool] = False

    def __init__(
        self,
        *,
        model: Any,
        method: str = "__call__",
        batch_size: int | None = None,
    ) -> None:
        if method == "predict":
            if not isinstance(model, Predictor):
                raise TypeError(
                    f'ModelOp(method="predict") needs a pipekit Predictor (an '
                    f"object with a predict method); got {type(model).__name__}"
                )
        elif method == "__call__":
            if not callable(model):
                raise TypeError(
                    f"ModelOp model must be callable; got {type(model).__name__}"
                )
        elif not callable(getattr(model, method, None)):
            raise TypeError(
                f"ModelOp model {type(model).__name__} has no callable "
                f"{method!r} method"
            )
        self.model = model
        self.method = method
        self.batch_size = batch_size

    def _resolve_callable(self) -> Any:
        if self.method == "__call__":
            return self.model
        return getattr(self.model, self.method)

    def _apply(self, gt: Carrier) -> Any:
        reject_geotensor(gt, type(self).__name__)
        arr = np.asarray(gt)
        fn = self._resolve_callable()
        if self.batch_size is None:
            return fn(arr)
        return self._batched(fn, arr)

    def _batched(self, fn: Any, arr: np.ndarray) -> np.ndarray:
        """Split ``arr`` along axis 0, call ``fn`` per chunk, concatenate.

        Plain ``np.concatenate`` along axis 0 — works when the model's
        output preserves the batch dimension (the common case).

        Empty inputs (``arr.shape[0] == 0``) are passed straight to the
        model in one call: ``np.concatenate`` cannot accept an empty list
        of chunks, and the model is free to return a meaningful
        zero-length result.
        """
        n = arr.shape[0]
        if n == 0:
            return fn(arr)
        chunks: list[Any] = []
        bs = int(self.batch_size or n)
        for start in range(0, n, bs):
            chunks.append(fn(arr[start : start + bs]))
        return np.concatenate(chunks, axis=0)

    def get_config(self) -> dict[str, Any]:
        return {
            "model_type": type(self.model).__name__,
            "method": self.method,
            "batch_size": self.batch_size,
        }


__all__ = [
    "ModelOp",
    "PixelwiseGMM",
    "PixelwiseIPCA",
    "PixelwiseIsolationForest",
    "PixelwiseIterativeImputer",
    "PixelwiseKMeans",
    "PixelwiseKNNImputer",
    "PixelwiseLocalOutlierFactor",
    "PixelwiseMiniBatchKMeans",
    "PixelwiseNMF",
    "PixelwiseOneClassSVM",
    "PixelwisePCA",
    "SklearnOp",
]
