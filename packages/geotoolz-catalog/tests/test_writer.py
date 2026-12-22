"""`DuckDBGeoCatalog.append`: rows added to a partitioned GeoParquet archive."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pyproj
import pytest
import shapely

from geocatalog.backends import CatalogRow, GeoCatalogWriter, InMemoryGeoCatalog
from geocatalog.storage import from_geoparquet, to_geoparquet
from tests.conftest import catalog_from_rows, needs_duckdb


pytestmark = needs_duckdb


def row(
    name: str, day: int, *, crs: str = "EPSG:32629", month: int = 6, **extras: Any
) -> CatalogRow:
    box = shapely.box(500_000, 4_000_000, 500_100, 4_000_100)
    if crs == "EPSG:4326":
        box = shapely.box(-9.0, 36.1, -8.9, 36.2)
    start = pd.Timestamp(f"2024-{month:02d}-{day:02d}")
    return CatalogRow(
        filepath=name,
        geometry=box,
        interval=pd.Interval(start, start + pd.Timedelta(hours=1), closed="both"),
        crs=pyproj.CRS.from_user_input(crs),
        extras={"sensor": "S2A", "cloud": 1.5} | extras,
    )


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    first = row("a.tif", 1)
    catalog: InMemoryGeoCatalog = catalog_from_rows(
        [
            {
                "geometry": first.geometry,
                "start_time": first.interval.left,
                "end_time": first.interval.right,
                "filepath": first.filepath,
                **first.extras,
            }
        ],
        crs="EPSG:32629",
    )
    path = tmp_path / "archive"
    to_geoparquet(catalog, path, partition_by=("year", "month"))
    return path


def test_append_adds_rows_once(archive: Path) -> None:
    from geocatalog.backends import DuckDBGeoCatalog

    with DuckDBGeoCatalog.open(archive) as catalog:
        assert isinstance(catalog, GeoCatalogWriter)
        catalog.append([row("b.tif", 2), row("c.tif", 3, crs="EPSG:4326")])
        catalog.append([row("b.tif", 2)])
        catalog.append([])
    with DuckDBGeoCatalog.open(archive) as again:
        frame = again.relation.order("filepath").df()
    assert list(frame["filepath"]) == ["a.tif", "b.tif", "c.tif"]
    assert set(frame["sensor"]) == {"S2A"}
    # In the archive's CRS, whatever the row's.
    shards = [from_geoparquet(p).gdf for p in archive.rglob("*.parquet")]
    c = next(g for g in shards if "c.tif" in set(g["filepath"]))
    bounds = c[c["filepath"] == "c.tif"].total_bounds
    assert 400_000 < bounds[0] < 600_000


def test_append_needs_the_archive_itself(archive: Path) -> None:
    from geocatalog.backends import DuckDBGeoCatalog

    shard = next(archive.rglob("*.parquet"))
    with (
        DuckDBGeoCatalog.open(shard) as one_file,
        pytest.raises(ValueError, match="part"),
    ):
        one_file.append([row("b.tif", 2)])
    with DuckDBGeoCatalog.open(archive) as catalog:
        derived = catalog.query(time=("2024-06-01", "2024-06-02"))
        with pytest.raises(ValueError, match="partitioned"):
            derived.append([row("b.tif", 2)])


def test_append_keeps_the_archive_column_types(archive: Path) -> None:
    from geocatalog.backends import DuckDBGeoCatalog

    no_cloud = row("missing.tif", 2, month=4)
    del no_cloud.extras["cloud"]
    with DuckDBGeoCatalog.open(archive) as catalog:
        # Each in a partition that sorts before the archive's own.
        catalog.append([no_cloud])
        catalog.append([row("null.tif", 1, month=3, cloud=None)])
        catalog.append([row("int.tif", 1, month=2, cloud=2)])
        shards = set(archive.rglob("*.parquet"))
        with pytest.raises(TypeError, match="cloud"):
            catalog.append([row("text.tif", 1, month=1, cloud="clear")])
        with pytest.raises(ValueError, match="view"):
            catalog.append([row("extra.tif", 1, month=1, view=3.0)])
    assert set(archive.rglob("*.parquet")) == shards
    assert [p.name for p in archive.parent.iterdir()] == [archive.name]
    cloud = {
        name: value
        for shard in shards
        for name, value in from_geoparquet(shard).gdf[["filepath", "cloud"]].values
    }
    assert cloud["a.tif"] == 1.5
    assert cloud["int.tif"] == 2.0
    assert pd.isna(cloud["null.tif"]) and pd.isna(cloud["missing.tif"])
    with DuckDBGeoCatalog.open(archive) as again:
        assert len(again) == 4


def test_append_keeps_the_first_of_two_rows_with_one_path(archive: Path) -> None:
    from geocatalog.backends import DuckDBGeoCatalog

    with DuckDBGeoCatalog.open(archive) as catalog:
        catalog.append([row("b.tif", 2, cloud=3.0), row("b.tif", 2, cloud=4.0)])
    with DuckDBGeoCatalog.open(archive) as again:
        frame = again.relation.filter("filepath = 'b.tif'").df()
    assert list(frame["cloud"]) == [3.0]
