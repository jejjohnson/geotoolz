"""Lazy, indexable windowed-Zarr training dataset for pipekit-train.

`XarrayWindowDataset` samples ``(input, target)`` windows along a dimension
(default ``"time"``) from one or more **lazy** ``xarray.Dataset``/Zarr stores,
never materialising the whole store. It is a pipekit-train `TrainingDataset`
for ERA5-scale data: a window is ``source.isel({dim: slice})`` — random access
— so the dataset is indexable, and pipekit-train shuffles, batches and resumes
it like any other indexable dataset.

Two read paths share one class:

- **Per-example**: ``__getitem__`` reads and collates one window. Pass the
  dataset itself to ``TrainingLoop``, which batches it.
- **Block reader**: `XarrayWindowDataset.block_batches` returns an iterable of
  ``(X, Y)`` batches built from coalesced reads, a window shuffle and an
  explicit host shard. Pass it to ``TrainingLoop`` as the dataset; it needs
  pipekit-train 0.4.0 or later, which reads any iterable of batches.

The temporal sampling math is `geopatcher.temporal.stencils`; the read
machinery (ported from terrax) is `geopatcher._src.xreader`. It moved here
from ``pipekit_train.xarray_window``, so pipekit does not import geopatcher.

Install the ``[train]`` extra (pipekit-train with its Equinox adapter,
xarray, zarr, and Grain for the block reader)::

    from geopatcher.integrations.train import XarrayWindowDataset
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from geopatcher._src._extras import missing_extra


try:
    import xarray
    from pipekit_train.data import Split, TrainingDataset, hash_config
except ImportError as _e:  # pragma: no cover - exercised when [train] is missing
    raise missing_extra("geopatcher.integrations.train", "train") from _e

from geopatcher._src import xreader as _xreader
from geopatcher._src._digest import array_digest
from geopatcher.temporal.stencils import (
    build_sampling_slices,
    coord_step,
    stencil_offsets,
    valid_origin_points,
)


__all__ = ["BlockBatches", "XarrayWindowDataset"]


# Split → (start_tenth, stop_tenth) over a tenths denominator, mirroring
# SimulationDataset so the integer split sizes are exact (80 / 10 / 10).
#: The two source leaves every dataset pairs up, as ``(input, target)``.
_LEAVES = frozenset({"input", "target"})

_SPLIT_TENTHS: dict[Split, tuple[int, int]] = {
    "train": (0, 8),
    "val": (8, 9),
    "test": (9, 10),
}


def _intersect_valid_origins(
    source: dict[str, xarray.Dataset],
    stencils: dict[str, Any],
    sample_dim: str,
) -> np.ndarray:
    """Origins for which every leaf's stencil fits — intersection across leaves."""
    per_leaf = [
        valid_origin_points(ds[sample_dim].values, stencils[name])
        for name, ds in source.items()
    ]
    origins = per_leaf[0]
    for nxt in per_leaf[1:]:
        origins = np.intersect1d(origins, nxt)
    return origins


def _default_guard(
    source: dict[str, xarray.Dataset],
    stencils: dict[str, Any],
    sample_dim: str,
) -> int:
    """Widest stencil *reach* from the origin, expressed in source-steps.

    Dropping this many origins on the interior side of each split boundary
    guarantees no window straddles a train/val/test boundary, since origins sit
    at source resolution. The reach is the furthest a window extends from its
    origin in *either* direction, not its span: a single-point offset stencil
    (e.g. a target at ``+24h``) has zero span but reaches 24 steps across the
    boundary.

    The step and the window offsets come from `coord_step` and
    `stencil_offsets`, the same conversions `build_sampling_slices` uses, so
    the guard and the sampled windows cannot disagree.
    """
    guard = 0
    for name, ds in source.items():
        points = ds[sample_dim].values
        if len(points) < 2:  # no step to measure; no window can straddle
            continue
        lo, hi, _ = stencil_offsets(stencils[name], coord_step(points))
        # A window at origin index i covers indices [i + lo, i + hi).
        guard = max(guard, abs(lo), abs(hi - 1))
    return guard


def _source_view(ds: xarray.Dataset, sample_dim: str) -> dict[str, Any]:
    """What a leaf's examples look like beyond the store token and the origins.

    Two views of one store version (``ds.isel(x=slice(...))``, a spatial
    transpose) share variable names, stencils and origins but return
    different values or shapes. Dimension order, sizes and the index
    coordinates (in memory, so no store read) tell them apart.
    """
    return {
        "dims": {str(name): list(map(str, var.dims)) for name, var in ds.items()},
        "sizes": {str(dim): int(size) for dim, size in ds.sizes.items()},
        "coords": {
            str(name): array_digest(ds[name].values)
            for name in ds.xindexes
            if name != sample_dim
        },
    }


def _split_origins(origins: np.ndarray, split: Split, guard: int) -> np.ndarray:
    """Contiguous tenths split with a guard band on interior boundaries.

    Contiguous (not random) so splits don't temporally interleave; the guard
    band drops ``guard`` origins on each interior side so windows near a
    boundary don't leak across splits.
    """
    origins = np.asarray(origins)
    n = len(origins)
    start_t, stop_t = _SPLIT_TENTHS[split]
    start = n * start_t // 10
    end = n * stop_t // 10
    if start_t != 0:  # a split exists below → trim the low side
        start += guard
    if stop_t != 10:  # a split exists above → trim the high side
        end -= guard
    if start >= end:
        return origins[:0]
    return origins[start:end]


class XarrayWindowDataset(TrainingDataset):
    """Lazy, indexable ``(input, target)`` windows sampled from a Zarr store.

    Args:
        source: dict of lazy ``xarray.Dataset``s, e.g.
            ``{"input": ds, "target": ds}``, opened with ``chunks=None``.
        stencils: matching dict of stencils (one per source leaf).
        sample_origins: coordinate values to anchor windows on. ``None`` →
            derived via ``valid_origin_points`` (intersection across leaves).
        sample_dim: dimension to sample along (default ``"time"``).
        store_version: opaque token identifying the store contents for hashing
            (Zarr ``.zmetadata`` token or user-supplied). Required for a stable
            content-recipe hash.
        buffer_size_in_bytes: shuffle-buffer byte budget for the block reader
            (`block_batches`).
        buffer_diversity: blocks represented in the block reader's shuffle
            buffer.
        split_guard: origins to drop on the interior side of each split
            boundary. ``None`` → auto-derive from the widest stencil span.
        seed: RNG seed, the standard `TrainingDataset` knob.
        split: ``"train"``, ``"val"`` or ``"test"``, the standard
            `TrainingDataset` knob.
        collate: how a leaf's variables become one example. ``"stack"``
            (default) stacks them along a leading channel axis and needs equal
            shapes; ``"dict"`` returns ``{name: array}`` per leaf, so variables
            of different shapes (a radiance cube and a 2-D map) can share a
            leaf, and batches as a dict of ``(B, ...)`` arrays.
        squeeze_point: drop the length-one window axis that a point stencil
            leaves on every variable (and, with ``collate="stack"``, the
            channel axis of a single-variable leaf), so a catalogue of
            pre-cut patches reads as ``(C, P, P)`` rather than
            ``(1, 1, C, P, P)``.

    Raises:
        ValueError: If ``collate`` is not ``"stack"`` or ``"dict"``, or
            ``squeeze_point`` is set and a stencil spans more than one point.
    """

    forbid_in_yaml: ClassVar[bool] = True  # source carries an open store
    __config_mixin_auto__ = False

    def __init__(
        self,
        source: dict[str, xarray.Dataset],
        stencils: dict[str, Any],
        sample_origins: np.typing.ArrayLike | None = None,
        *,
        sample_dim: str = "time",
        store_version: str,
        buffer_size_in_bytes: float = 1e10,
        buffer_diversity: int = 10,
        split_guard: int | None = None,
        seed: int = 0,
        split: Split = "train",
        collate: str = "stack",
        squeeze_point: bool = False,
    ) -> None:
        super().__init__(seed=seed, split=split)
        if collate not in ("stack", "dict"):
            raise ValueError(f"collate must be 'stack' or 'dict'; got {collate!r}.")
        if set(source) != set(stencils):
            raise ValueError(
                "source and stencils must have matching keys; got "
                f"{sorted(source)} vs {sorted(stencils)}."
            )
        if set(source) != _LEAVES:
            raise ValueError(
                "source and stencils must have exactly the keys "
                f"{sorted(_LEAVES)}; got {sorted(source)}."
            )
        if split_guard is not None and (
            isinstance(split_guard, bool)
            or not isinstance(split_guard, (int, np.integer))
            or split_guard < 0
        ):
            raise ValueError(
                f"split_guard must be a non-negative integer or None; got "
                f"{split_guard!r}."
            )
        # Prepare each leaf (drop static vars + lead with sample_dim). The
        # resulting data_vars order is the channel order we collate + hash.
        self.source = {
            name: _xreader._prepare_xarray_source(ds, sample_dim)
            for name, ds in source.items()
        }
        if squeeze_point:
            for name, ds in self.source.items():
                lo, hi, stride = stencil_offsets(
                    stencils[name], coord_step(ds[sample_dim].values)
                )
                n_points = len(range(lo, hi, stride))
                if n_points != 1:
                    raise ValueError(
                        "squeeze_point needs a point stencil (one sample per "
                        f"window); the {name!r} stencil has {n_points}."
                    )
        self.stencils = stencils
        self.collate = collate
        self.squeeze_point = bool(squeeze_point)
        self.sample_dim = sample_dim
        self.store_version = store_version
        self.var_order = {name: list(ds.data_vars) for name, ds in self.source.items()}
        self.buffer_size_in_bytes = buffer_size_in_bytes
        self.buffer_diversity = buffer_diversity
        # Block-reader sources handed out by block_batches; close() shuts
        # their loader pools down too.
        self._block_sources: list[_xreader._PytreeSource] = []

        if sample_origins is not None:
            # A private copy: a caller mutating their array later must not
            # change the origins, the hash or the block reader's slices out
            # from under the per-example slices already built.
            self._all_origins = np.array(sample_origins, copy=True)
        else:
            self._all_origins = _intersect_valid_origins(
                self.source, stencils, sample_dim
            )
        self._all_origins.flags.writeable = False
        self._split_guard = (
            split_guard
            if split_guard is not None
            else _default_guard(self.source, stencils, sample_dim)
        )
        self.sample_origins = _split_origins(
            self._all_origins, split, self._split_guard
        )
        self._grain_source = self._build_grain_source()

    # --- construction helpers ----------------------------------------------

    def _build_grain_source(self) -> _xreader._PytreeSource:
        def _slices(ds: xarray.Dataset, stencil: Any) -> list[slice]:
            # A degenerate split (e.g. a guard band wider than a narrow band)
            # yields no origins; build_sampling_slices indexes origins[0], so
            # short-circuit to a length-0 source instead of crashing.
            if len(self.sample_origins) == 0:
                return []
            return build_sampling_slices(
                ds[self.sample_dim].values, self.sample_origins, stencil
            )

        return _xreader._PytreeSource(
            {
                name: _xreader._XarraySliceSource(
                    ds, _slices(ds, self.stencils[name]), self.sample_dim
                )
                for name, ds in self.source.items()
            }
        )

    def _collate_pair(self, pair: dict[str, Any]) -> tuple[Any, Any]:
        kw = {"mode": self.collate, "squeeze_point": self.squeeze_point}
        return (
            _xreader.collate(pair["input"], self.var_order["input"], **kw),
            _xreader.collate(pair["target"], self.var_order["target"], **kw),
        )

    # --- indexable contract → rides the adapter's Grain path ---------------

    def __len__(self) -> int:
        return len(self._grain_source)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        return self._collate_pair(self._grain_source[index])

    def __iter__(self) -> Any:
        for i in range(len(self)):
            yield self[i]

    # --- cloud-scale path: an iterable of batches ---------------------------

    def block_batches(
        self,
        batch_size: int,
        seed: int = 0,
        shard: tuple[int, int] = (0, 1),
    ) -> BlockBatches:
        """Batches of windows from the block reader, for one host.

        ``batch_size`` is the global batch: each of the P hosts in ``shard``
        reads ``batch_size // P`` windows per batch, so the P local batches
        make one global batch of ``batch_size``, as pipekit-train's own reader
        does. The hosts read disjoint blocks of windows. Reads are coalesced
        into blocks and the windows shuffled within a buffer of
        ``buffer_size_in_bytes`` spread over ``buffer_diversity`` blocks.

        Pass the result to ``TrainingLoop`` as its dataset (pipekit-train 0.4.0
        or later). Each ``iter()`` starts a new pass that repeats without end,
        and its iterator saves and restores its position (``get_state`` and
        ``set_state``), so a resumed run continues where it stopped. Needs
        Grain, which the ``[train]`` extra installs.

        Args:
            batch_size: The global number of windows per batch.
            seed: The window-shuffle seed.
            shard: ``(index, count)``: this host's index and the number of
                hosts, for example ``(jax.process_index(), jax.process_count())``.
                The default reads every window on one host.

        Returns:
            An iterable of collated ``(X, Y)`` batches whose ``content_hash()``
            is this dataset's.

        Raises:
            ValueError: If ``shard`` is not a valid ``(index, count)`` pair, or
                ``batch_size`` is not a positive multiple of its count.
        """
        return BlockBatches(self, batch_size, seed, shard)

    # --- split handling -----------------------------------------------------

    def with_split(self, split: Split) -> XarrayWindowDataset:
        """Return a clone of this dataset restricted to ``split``.

        The clone builds its own reader sources (and, lazily, its own
        loader thread pools); the parent keeps its own. Call `close`
        on datasets you no longer iterate to release their pools.
        """
        clone = XarrayWindowDataset.__new__(XarrayWindowDataset)
        clone.__dict__.update(self.__dict__)
        clone.split = split
        clone.sample_origins = _split_origins(
            self._all_origins, split, self._split_guard
        )
        clone._grain_source = clone._build_grain_source()
        clone._block_sources = []
        return clone

    def close(self, ok: bool = True) -> None:
        """Release the loader thread pools held by this dataset's sources.

        Each reader source lazily creates a large `ThreadPoolExecutor` on
        first read; without an explicit close those threads are only
        reclaimed by the garbage collector. This covers the per-example
        source and every block-reader source that the iterators of
        `block_batches` opened. Safe to call repeatedly; the pools are
        rebuilt on the next read if the dataset is used again.

        Args:
            ok: Passed by `pipekit_ops.opened` at the end of a run; the
                pools are released either way.
        """
        del ok
        self._grain_source.close()
        for source in self._block_sources:
            source.close()

    # --- reproducibility ----------------------------------------------------

    def content_hash(self) -> str:
        # NB: the block reader's buffer parameters are deliberately NOT hashed —
        # they change the iteration order, not the logical (x, y) set.
        # collate and squeeze_point enter only when non-default, so the hash
        # of a dataset that leaves them alone is the one it always had.
        return hash_config(
            "XarrayWindowDataset",
            {
                **self._collate_config(),
                "store_version": self.store_version,
                "stencils": {k: s.get_config() for k, s in self.stencils.items()},
                "var_order": self.var_order,
                "views": {
                    name: _source_view(ds, self.sample_dim)
                    for name, ds in self.source.items()
                },
                "origins_sha": array_digest(self.sample_origins),
                "sample_dim": self.sample_dim,
                "seed": self.seed,
                "split": self.split,
            },
        )

    def _collate_config(self) -> dict[str, Any]:
        config: dict[str, Any] = {}
        if self.collate != "stack":
            config["collate"] = self.collate
        if self.squeeze_point:
            config["squeeze_point"] = True
        return config

    def get_config(self) -> dict[str, Any]:
        return {
            **self._collate_config(),
            "sample_dim": self.sample_dim,
            "store_version": self.store_version,
            "stencils": {k: s.get_config() for k, s in self.stencils.items()},
            "var_order": self.var_order,
            "n_origins": len(self.sample_origins),
            "seed": self.seed,
            "split": self.split,
        }


class BlockBatches:
    """The block reader's ``(X, Y)`` batches for one host, as an iterable.

    Made by `XarrayWindowDataset.block_batches`; see there for the arguments.
    Each ``iter()`` opens a new block reader whose pass repeats without end and
    whose iterator has ``get_state`` and ``set_state``.
    """

    def __init__(
        self,
        dataset: XarrayWindowDataset,
        batch_size: int,
        seed: int,
        shard: tuple[int, int],
    ) -> None:
        index, count = _xreader.check_shards(*shard)
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, (int, np.integer))
            or batch_size <= 0
            or batch_size % count != 0
        ):
            raise ValueError(
                f"batch_size must be a positive multiple of the shard count "
                f"{count}, so the global batch stays batch_size; got "
                f"{batch_size!r}."
            )
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = seed
        self.shard = (index, count)
        self.local_batch_size = self.batch_size // count

    def __iter__(self) -> Any:
        dataset = self.dataset
        index, count = self.shard
        iter_ds, block_source = _xreader.training_iterator(
            dataset.source,
            dataset.stencils,
            dataset.sample_origins,
            sample_dim=dataset.sample_dim,
            num_epochs=None,
            buffer_size_in_bytes=dataset.buffer_size_in_bytes,
            buffer_diversity=dataset.buffer_diversity,
            shard_index=index,
            shard_count=count,
            seed=self.seed,
        )
        dataset._block_sources.append(block_source)
        iter_ds = iter_ds.map(dataset._collate_pair).batch(
            self.local_batch_size, drop_remainder=True
        )
        return iter(iter_ds)

    def content_hash(self) -> str:
        """The dataset's hash: the batches hold the same windows."""
        return self.dataset.content_hash()
