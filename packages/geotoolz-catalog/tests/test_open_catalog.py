"""Tests for the `open_catalog` factory."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
import shapely.geometry

import geocatalog as gc
from tests.conftest import needs_duckdb


def _toy_catalog() -> gc.backends.InMemoryGeoCatalog:
    gdf = gpd.GeoDataFrame(
        {
            "filepath": ["a.tif", "b.tif"],
            "geometry": [
                shapely.geometry.box(0, 0, 100, 100),
                shapely.geometry.box(200, 0, 300, 100),
            ],
            "start_time": [
                pd.Timestamp("2024-01-01"),
                pd.Timestamp("2024-01-02"),
            ],
            "end_time": [
                pd.Timestamp("2024-01-02"),
                pd.Timestamp("2024-01-03"),
            ],
        },
        geometry="geometry",
        crs="EPSG:32629",
    )
    return gc.backends.InMemoryGeoCatalog(gdf, kind="raster")


@pytest.fixture
def parquet_path(tmp_path: Path) -> Path:
    cat = _toy_catalog()
    path = tmp_path / "cat.parquet"
    gc.storage.to_geoparquet(cat, path)
    return path


class TestOpenCatalogMemoryEngine:
    def test_returns_in_memory_catalog(self, parquet_path: Path) -> None:
        cat = gc.open_catalog(parquet_path, engine="memory")
        assert isinstance(cat, gc.backends.InMemoryGeoCatalog)
        assert len(cat) == 2

    def test_reads_a_partitioned_directory(self, tmp_path: Path) -> None:
        """Every shard, and the partition columns only the paths hold (#399)."""
        gdf = _toy_catalog().gdf.assign(tile=["01", "02"], cloud=[None, 0.5])
        source = gc.backends.InMemoryGeoCatalog(gdf, kind="xarray")
        archive = tmp_path / "archive"
        gc.storage.to_geoparquet(source, archive, partition_by=("year", "tile"))
        cat = gc.open_catalog(archive, engine="memory")
        assert cat.kind == "xarray"
        assert cat.gdf.crs == gdf.crs
        assert cat.gdf["cloud"].dtype == "float64"
        rows = cat.gdf.sort_values("filepath")
        assert rows["filepath"].tolist() == ["a.tif", "b.tif"]
        assert rows["tile"].tolist() == ["01", "02"]
        assert rows["year"].tolist() == [2024, 2024]
        assert rows.geometry.geom_equals(gdf.geometry, align=False).all()

    @needs_duckdb
    def test_a_column_null_in_the_first_shard(self, tmp_path: Path) -> None:
        """Each engine types it from the shard that has values (#1048)."""
        gdf = _toy_catalog().gdf.assign(tile=["a", "b"], cloud=[None, 0.5])
        source = gc.backends.InMemoryGeoCatalog(gdf, kind="raster")
        archive = tmp_path / "archive"
        gc.storage.to_geoparquet(source, archive, partition_by=("tile",))
        with gc.backends.DuckDBGeoCatalog.open(archive) as cat:
            lazy = cat.gdf.sort_values("filepath")
        eager = gc.open_catalog(archive, engine="memory").gdf.sort_values("filepath")
        assert lazy["cloud"].dtype == eager["cloud"].dtype == "float64"
        for rows in (lazy, eager):
            assert pd.isna(rows["cloud"].iloc[0])
            assert rows["cloud"].iloc[1] == 0.5

    def test_partition_values_come_back_as_written(self, tmp_path: Path) -> None:
        """An escape is not decoded, nor an ID too long for an int64."""
        ids = ["9223372036854775808", "1"]
        gdf = _toy_catalog().gdf.assign(sensor=["S%202", "S 2"], scene=ids)
        source = gc.backends.InMemoryGeoCatalog(gdf, kind="raster")
        archive = tmp_path / "archive"
        gc.storage.to_geoparquet(source, archive, partition_by=("sensor", "scene"))
        rows = gc.open_catalog(archive, engine="memory").gdf.sort_values("filepath")
        assert rows["sensor"].tolist() == ["S%202", "S 2"]
        assert rows["scene"].tolist() == ids

    def test_an_empty_directory_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="files found in directory"):
            gc.open_catalog(tmp_path, engine="memory")

    def test_backend_override(self, parquet_path: Path) -> None:
        cat = gc.open_catalog(parquet_path, engine="memory", kind="vector")
        assert cat.kind == "vector"

    def test_backend_default_preserves_tag(self, parquet_path: Path) -> None:
        cat = gc.open_catalog(parquet_path, engine="memory")
        assert cat.kind == "raster"


class TestOpenCatalogAutoEngine:
    def test_returns_duckdb_when_extra_installed(self, parquet_path: Path) -> None:
        pytest.importorskip("duckdb")
        cat = gc.open_catalog(parquet_path)
        assert type(cat).__name__ == "DuckDBGeoCatalog"
        assert len(list(cat.iter_rows())) == 2


class TestOpenCatalogDuckDBEngine:
    def test_explicit_duckdb_engine(self, parquet_path: Path) -> None:
        pytest.importorskip("duckdb")
        cat = gc.open_catalog(parquet_path, engine="duckdb")
        assert type(cat).__name__ == "DuckDBGeoCatalog"
        assert len(list(cat.iter_rows())) == 2
