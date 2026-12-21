"""Coverage counts per day, H3 cell and sensor (`geocatalog.coverage`)."""

from __future__ import annotations

import datetime as dt
import sys
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import shapely
from hypothesis import given, settings, strategies as st

from geocatalog.coverage import aggregate, counts
from geocatalog.sources import SourceRow


h3 = pytest.importorskip("h3")

COVERAGE_SCHEMA = pa.schema(
    {
        "day": pa.date32(),
        "cell": pa.string(),
        "sensor": pa.string(),
        "scenes": pa.int64(),
        "likely_clear": pa.int64(),
    }
)
PERMIAN = shapely.box(-103.0, 31.0, -102.0, 32.0)


def _scene(
    id_: str = "a",
    *,
    start: str = "2024-06-01T18:00",
    end: str | None = None,
    geometry: Any = PERMIAN,
    collection: str = "emit",
    **properties: Any,
) -> SourceRow:
    left = pd.Timestamp(start)
    return SourceRow(
        id=id_,
        source="stac",
        collection=collection,
        geometry=geometry,
        interval=pd.Interval(left, pd.Timestamp(end or start), closed="both"),
        properties=properties,
    )


def _cloudy(percent: Any) -> dict[str, Any]:
    return {"eo:cloud_cover": percent}


def _around(*cells: str) -> shapely.MultiPolygon:
    """A footprint holding the centres of ``cells`` and of no other cell."""
    centres = [h3.cell_to_latlng(cell) for cell in cells]
    return shapely.MultiPolygon(
        [shapely.box(x - 1e-3, y - 1e-3, x + 1e-3, y + 1e-3) for y, x in centres]
    )


def _total(table: pa.Table, column: str) -> int:
    return pc.sum(table[column]).as_py() or 0


def test_three_cells_on_two_days_give_six_rows() -> None:
    cells = sorted(h3.grid_disk(h3.latlng_to_cell(31.5, -102.5, 7), 1))[:3]
    footprint = _around(*cells)
    table = counts(
        [
            _scene("a", start="2024-06-01T18:00", geometry=footprint),
            _scene("b", start="2024-06-02T18:00", geometry=footprint),
        ]
    )
    assert table.schema == COVERAGE_SCHEMA
    assert [(r["day"].day, r["cell"], r["scenes"]) for r in table.to_pylist()] == [
        (day, cell, 1) for day in (1, 2) for cell in cells
    ]


@pytest.mark.parametrize(
    ("cloud", "clear"),
    [
        (_cloudy(0.0), 1),
        (_cloudy(29.9), 1),
        (_cloudy(30.0), 0),
        (_cloudy(40.0), 0),
        # not a cloud cover: the scene is there, whether it is clear is unknown
        ({}, 0),
        (_cloudy(None), 0),
        (_cloudy(float("nan")), 0),
        (_cloudy(-1), 0),
        (_cloudy("n/a"), 0),
    ],
)
def test_likely_clear_is_scene_cloud_under_the_threshold(
    cloud: dict[str, Any], clear: int
) -> None:
    table = counts([_scene(**cloud)], res=5)
    assert set(table["scenes"].to_pylist()) == {1}
    assert set(table["likely_clear"].to_pylist()) == {clear}


def test_cloud_max_moves_the_threshold() -> None:
    table = counts([_scene(**_cloudy(40.0))], res=5, cloud_max=50.0)
    assert set(table["likely_clear"].to_pylist()) == {1}


def test_a_cell_is_covered_when_its_centre_is() -> None:
    table = counts([_scene()], res=6)
    expected = {
        cell
        for cell in h3.geo_to_cells(PERMIAN.buffer(0.5), 6)
        if PERMIAN.contains(shapely.Point(h3.cell_to_latlng(cell)[::-1]))
    }
    assert set(table["cell"].to_pylist()) == expected


def test_a_scene_counts_once_on_its_utc_start_day() -> None:
    over_midnight = _scene(start="2024-06-01T23:59", end="2024-06-02T00:01")
    zoned = _scene("b", start="2024-06-01T20:00-05:00")
    table = counts([over_midnight, zoned], res=4)
    days = table["day"].unique().to_pylist()
    assert days == [dt.date(2024, 6, 1), dt.date(2024, 6, 2)]
    assert set(table["scenes"].to_pylist()) == {1}


def test_repeated_rows_are_one_scene() -> None:
    table = counts(iter([_scene("a"), _scene("a"), _scene("b")]), res=4)
    assert set(table["scenes"].to_pylist()) == {2}


def test_sensor_is_the_collection_unless_named() -> None:
    rows = [_scene("a", collection="s2-l2a"), _scene("b", collection="s2-l1c")]
    by_collection = counts(rows, res=4)
    assert by_collection["sensor"].unique().to_pylist() == ["s2-l1c", "s2-l2a"]
    pooled = counts(rows, res=4, sensor=lambda row: row.collection[:2])
    assert pooled["sensor"].unique().to_pylist() == ["s2"]
    assert set(pooled["scenes"].to_pylist()) == {2}


@pytest.mark.parametrize(
    "footprint",
    [
        shapely.box(-180.0, -90.0, 180.0, 90.0),
        shapely.box(-100.0, 0.0, 100.0, 10.0),
        shapely.MultiPolygon(
            [shapely.box(170, -10, 180, 10), shapely.box(-180, -10, -170, 10)]
        ),
    ],
    ids=["global", "wide", "antimeridian"],
)
def test_wide_and_split_footprints_select_the_inside(footprint: Any) -> None:
    covered = set(counts([_scene(geometry=footprint)], res=2)["cell"].to_pylist())
    every = [c for base in h3.get_res0_cells() for c in h3.cell_to_children(base, 2)]
    expected = {
        cell
        for cell in every
        if footprint.contains(shapely.Point(h3.cell_to_latlng(cell)[::-1]))
    }
    assert covered == expected


def test_no_rows_give_an_empty_table() -> None:
    empty = counts([])
    assert empty.num_rows == 0 and empty.schema == COVERAGE_SCHEMA
    assert aggregate(empty, res=3).equals(empty)


@settings(max_examples=25, deadline=None)
@given(
    scenes=st.lists(
        st.tuples(
            st.integers(1, 3),
            st.sampled_from(["emit", "s2"]),
            st.floats(-104.0, -102.0),
            st.floats(0, 100),
        ),
        max_size=6,
    )
)
def test_aggregate_keeps_the_totals(
    scenes: list[tuple[int, str, float, float]],
) -> None:
    fine = counts(
        _scene(
            str(i),
            start=f"2024-06-0{day}",
            collection=sensor,
            geometry=shapely.box(west, 31.0, west + 0.3, 31.3),
            **_cloudy(cloud),
        )
        for i, (day, sensor, west, cloud) in enumerate(scenes)
    )
    coarse = aggregate(fine, res=3)
    assert coarse.schema == COVERAGE_SCHEMA
    assert {h3.get_resolution(c) for c in coarse["cell"].to_pylist()} <= {3}
    for column in ("scenes", "likely_clear"):
        for key in ("day", "sensor"):
            for value in fine[key].unique():
                assert _total(
                    coarse.filter(pc.equal(coarse[key], value)), column
                ) == _total(fine.filter(pc.equal(fine[key], value)), column)


def test_aggregate_merges_concatenated_tables() -> None:
    first, second = counts([_scene("a")], res=5), counts([_scene("b")], res=5)
    merged = aggregate(pa.concat_tables([first, second]), res=5)
    assert merged.equals(counts([_scene("a"), _scene("b")], res=5))


def test_parquet_round_trip(tmp_path: Any) -> None:
    table = counts([_scene(**_cloudy(10.0))], res=5)
    pq.write_table(table, tmp_path / "coverage.parquet")
    assert pq.read_table(tmp_path / "coverage.parquet").equals(table)


def test_bad_inputs_name_the_problem() -> None:
    with pytest.raises(ValueError, match="H3 resolution"):
        counts([], res=16)
    with pytest.raises(ValueError, match="H3 resolution"):
        aggregate(counts([]), res=-1)
    with pytest.raises(ValueError):
        aggregate(counts([_scene()], res=4), res=5)
    with pytest.raises(ValueError, match="'line' has no polygon footprint"):
        counts([_scene("line", geometry=shapely.LineString([(0, 0), (1, 1)]))])


def test_missing_h3_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "h3", None)
    with pytest.raises(ModuleNotFoundError, match=r"\[coverage\]"):
        counts([_scene()])
    with pytest.raises(ModuleNotFoundError, match=r"\[coverage\]"):
        aggregate(COVERAGE_SCHEMA.empty_table(), res=3)
