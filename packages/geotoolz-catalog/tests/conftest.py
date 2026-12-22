"""Shared fixtures for catalog tests — synthetic raster/vector files on disk."""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from hypothesis import settings
from rasterio.transform import from_bounds

from geocatalog._src.backends.memory import InMemoryGeoCatalog
from geocatalog._src.base import GeoCatalog


# Hypothesis profiles. Two are registered:
#
# - ``dev`` (loaded by default locally): random examples, no deadline,
#   ``print_blob=True`` so failure repro snippets show up in pytest output.
# - ``ci`` (selected by ``HYPOTHESIS_PROFILE=ci`` in `.github/workflows/ci.yml`):
#   ``derandomize=True`` so the same examples run on every build,
#   making regressions reproducible.
#
# The active profile is picked from ``HYPOTHESIS_PROFILE`` and falls
# back to ``dev``; neither call into Hypothesis's built-in ``default``.
settings.register_profile("ci", settings(derandomize=True, deadline=None))
settings.register_profile(
    "dev",
    settings(deadline=None, print_blob=True),
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Leave ``ic3`` tests out unless ``-m`` names the marker.

    They need the Icechunk 3 preview, which cannot be installed beside
    Icechunk 2. CI passes its own ``-m``, so ``addopts`` cannot do this.
    """
    if "ic3" in (config.option.markexpr or ""):
        return
    preview = [item for item in items if item.get_closest_marker("ic3")]
    if preview:
        config.hook.pytest_deselected(items=preview)
        items[:] = [item for item in items if item not in preview]


def catalog_from_rows(
    rows: list[dict[str, Any]],
    *,
    crs: str,
) -> InMemoryGeoCatalog:
    """Build an `InMemoryGeoCatalog` from a list of row dicts.

    Each row dict must carry ``geometry``, ``start_time`` and
    ``end_time`` (popped into the catalog's IntervalIndex) plus any
    extras columns the test needs (``filepath``, ``assets``, ...).

    Args:
        rows: Row dicts, one per catalog entry.
        crs: CRS assigned to the built GeoDataFrame.

    Returns:
        A raster-backend `InMemoryGeoCatalog` over the rows.
    """
    gdf = gpd.GeoDataFrame(rows, crs=crs)
    gdf.index = pd.IntervalIndex.from_arrays(
        gdf.pop("start_time"),
        gdf.pop("end_time"),
        closed="both",
        name="datetime",
    )
    return InMemoryGeoCatalog(gdf, kind="raster")


@pytest.fixture
def utm29_tile_factory(tmp_path: Path):
    """Build a small GeoTIFF with given bounds (UTM zone 29N) at 10 m res.

    Returns a `(bounds, date_str) -> path` callable so each test can
    populate ``tmp_path`` with the catalog files it needs.
    """

    def _make(
        bounds: tuple[float, float, float, float],
        date_str: str,
        *,
        n_bands: int = 3,
        value: int = 1,
        shape: tuple[int, int] = (32, 32),
    ) -> Path:
        xmin, ymin, xmax, ymax = bounds
        height, width = shape
        transform = from_bounds(xmin, ymin, xmax, ymax, width, height)
        path = tmp_path / f"S2_T29SND_{date_str}_{int(xmin)}_{int(ymin)}.tif"
        data = np.full((n_bands, height, width), value, dtype=np.uint16)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=n_bands,
            dtype="uint16",
            crs="EPSG:32629",
            transform=transform,
        ) as dst:
            dst.write(data)
        return path

    return _make


# ---------------------------------------------------------------------------
# Backend parity (#235)
# ---------------------------------------------------------------------------

needs_duckdb = pytest.mark.skipif(
    importlib.util.find_spec("duckdb") is None, reason="needs the [duckdb] extra"
)

needs_icechunk = pytest.mark.skipif(
    importlib.util.find_spec("icechunk") is None, reason="needs the [icechunk] extra"
)

needs_xarray = pytest.mark.skipif(
    importlib.util.find_spec("xarray") is None, reason="needs the [xarray-raster] extra"
)

needs_virtual = pytest.mark.skipif(
    importlib.util.find_spec("virtualizarr") is None, reason="needs the [virtual] extra"
)

needs_swath = pytest.mark.skipif(
    importlib.util.find_spec("virtualizarr") is None
    or importlib.util.find_spec("geoproducts") is None,
    reason="needs the [swath] extra",
)

#: Every way a catalog reaches a user: built in memory, wrapped in DuckDB,
#: and written to GeoParquet then opened lazily by DuckDB.
CATALOG_BACKENDS = [
    "memory",
    pytest.param("duckdb", marks=needs_duckdb),
    pytest.param("duckdb-parquet", marks=needs_duckdb),
]


@pytest.fixture
def cloud_stub() -> Any:
    """The real ``geocloud.files`` module, for tests to give a ``download``.

    Remote staging goes through `geocloud.cache.LocalCache.fetch`, which
    calls ``geocloud.files.download``; tests replace that one function
    (``monkeypatch.setattr(cloud_stub, "download", fake)``). Skipped on a
    base install, where the ``[cloud]`` extra is absent.
    """
    return pytest.importorskip("geocloud.files")


def local_cache(**kwargs: Any) -> Any:
    """A `geocloud.cache.LocalCache` (skips the test on a base install)."""
    return pytest.importorskip("geocloud.cache").LocalCache(**kwargs)


@pytest.fixture(params=CATALOG_BACKENDS)
def catalog_backend(request: pytest.FixtureRequest) -> str:
    """Name of the backend a parametrised behavioural test runs on."""
    return request.param


@pytest.fixture
def as_backend(
    catalog_backend: str, tmp_path_factory: pytest.TempPathFactory
) -> Callable[[InMemoryGeoCatalog], GeoCatalog]:
    """Convert an `InMemoryGeoCatalog` into the backend under test."""

    def convert(catalog: InMemoryGeoCatalog) -> GeoCatalog:
        if catalog_backend == "memory":
            return catalog
        from geocatalog._src.backends.duckdb_backend import DuckDBGeoCatalog

        if catalog_backend == "duckdb":
            return DuckDBGeoCatalog.from_memory(catalog)
        from geocatalog._src.storage.parquet import to_geoparquet

        path = tmp_path_factory.mktemp("parity") / "catalog.parquet"
        to_geoparquet(catalog, path)
        return DuckDBGeoCatalog.open(path)

    return convert


def assert_catalogs_equal(a: GeoCatalog, b: GeoCatalog) -> None:
    """Assert two catalogs hold the same rows, whatever their backend.

    Compares length, CRS, backend tag, spatial/temporal extent and every
    row (filepath, interval, normalised geometry, extras), ignoring row
    order (a SQL relation has none).
    """
    import shapely

    assert len(a) == len(b)
    assert a.crs == b.crs
    assert a.kind == b.kind
    if len(a):
        np.testing.assert_allclose(a.total_bounds, b.total_bounds)
    assert a.temporal_extent == b.temporal_extent

    def rows(cat: GeoCatalog) -> list[tuple[Any, ...]]:
        out = []
        for row in cat.iter_rows():
            extras = {
                k: (None if v is None or (np.isscalar(v) and pd.isna(v)) else v)
                for k, v in row.extras.items()
            }
            out.append(
                (
                    row.filepath,
                    row.interval.left,
                    row.interval.right,
                    shapely.normalize(row.geometry).wkb,
                    sorted(extras.items()),
                )
            )
        return sorted(out, key=repr)

    assert rows(a) == rows(b)
