"""geoops against the packages it is built on, geoarray and geopatcher.

These tests sit here and not in the two packages: a change to geoops must run
them, and neither package depends on geoops.
"""

from __future__ import annotations

import numpy as np
import pytest
import rasterio
from georeader.geotensor import GeoTensor

from geoarray import GeoArray
from geopatcher import RasterField, SpatialPatcher, spatial


TRANSFORM = (20.0, 0.0, 600000.0, 0.0, -20.0, 3550000.0)
CRS = "EPSG:32613"


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(
    ("dtype", "fill"),
    [(np.float32, np.nan), (np.float64, -9999.0), (np.uint16, 0), (np.int16, -1)],
)
def test_parity_with_geoops(seed: int, dtype: type, fill: float) -> None:
    """GB4: the same pixels as geoops' nodata rule, on random scenes."""
    valid = pytest.importorskip("geoops._src.valid")

    rng = np.random.default_rng(seed)
    data = rng.integers(0, 5, size=(3, 16, 16)).astype(dtype)
    holes = rng.random(data.shape) < 0.1
    data[holes] = fill
    if np.issubdtype(dtype, np.floating):
        data[rng.random(data.shape) < 0.05] = np.inf
    # geoops' plain-array path with an explicit fill: its own implementation.
    expected = np.asarray(valid.valid_pixels(data, fill_value=fill))
    mine = GeoArray(data, TRANSFORM, CRS, fill_value=fill).valid_mask()
    np.testing.assert_array_equal(mine, expected)


def test_geoops_merge_patches_refuses_a_geotensor_domain() -> None:
    patch_ops = pytest.importorskip("geoops.patch_ops")
    transform = rasterio.Affine(10.0, 0.0, 500_000.0, 0.0, -10.0, 4_600_000.0)
    values = np.arange(2 * 32 * 32, dtype=np.float32).reshape(2, 32, 32)
    scene = GeoArray(
        values,
        transform,
        "EPSG:32630",
        fill_value=-1.0,
        attrs={"k": 1},
        dims="band y x",
    )
    patcher = SpatialPatcher(
        geometry=spatial.geometry.Rectangular(size=(8, 8)),
        sampler=spatial.sampler.RegularStride(step=8),
        window=spatial.window.Boxcar(),
        aggregation=spatial.aggregation.OverlapAdd(),
    )
    patches = list(patcher.split(RasterField(scene)))
    domain = GeoTensor(np.zeros((2, 32, 32), np.float32), transform, "EPSG:32630")
    op = patch_ops.MergePatches(
        aggregation=spatial.aggregation.OverlapAdd(), domain=domain
    )
    with pytest.raises(TypeError, match="from_georeader"):
        op(patches)
