"""The slim base install (#538): `import geoops` needs none of the heavy extras.

GDAL (rasterio), the vector stack (geopandas, shapely), scikit-image,
georeader and functax sit behind ``[raster]``, ``[vector]``, ``[morph]``,
``[sensors]`` and ``[interp]``;
an operator imports them when it runs, and says which extra is missing.

Each check runs in a fresh interpreter: modules other tests imported cannot be
un-imported in this one.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest


HEAVY = {
    "raster": ("rasterio",),
    "vector": ("geopandas", "shapely"),
    "morph": ("skimage",),
    "sensors": ("georeader",),
    # functax's NumPy base comes with geoarray; its plans need JAX.
    "interp": ("jax", "jaxlib", "equinox", "lineax"),
}

_BLOCK = """
import sys

BLOCKED = {blocked!r}


class Block:  # an install without these packages: importing them fails
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)


sys.meta_path.insert(0, Block())
"""

_SCENE = """
import numpy as np
from geoarray import GeoArray, GeoPoints

T = (10.0, 0.0, 500_000.0, 0.0, -10.0, 4_600_000.0)
scene = GeoArray(
    np.random.default_rng(0).random((4, 16, 16)).astype("float32"),
    T, 32630, dims="band y x", fill_value=np.nan,
)
band = GeoArray(
    np.random.default_rng(1).random((16, 16)).astype("float32"),
    T, 32630, dims="y x", fill_value=np.nan,
)
gappy = np.where(np.eye(16, dtype=bool), np.nan, np.asarray(band))
xy, z = np.zeros((3, 2)), np.ones(3)
"""


def _run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_base_install_imports_geoops_and_runs_a_kernel() -> None:
    """The slim-base gate: no heavy extra installed, `import geoops` and NDVI work."""
    blocked = sorted(name for names in HEAVY.values() for name in names)
    result = _run(
        _BLOCK.format(blocked=blocked)
        + _SCENE
        + """
import geoops as gz

ndvi = gz.indices.NDVI(red=2, nir=3)(scene)
assert ndvi.shape[-2:] == (16, 16) and np.isfinite(np.asarray(ndvi)).all(), ndvi
loaded = sorted(set(BLOCKED) & {m.split(".")[0] for m in sys.modules})
assert not loaded, loaded
print("ok")
"""
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_importing_geoops_loads_no_heavy_extra_even_when_installed() -> None:
    heavy = sorted(name for names in HEAVY.values() for name in names)
    result = _run(
        f"""
import sys
import geoops, geoops.io, geoops.geom, geoops.mask, geoops.feature
loaded = sorted(set({heavy!r}) & {{m.split(".")[0] for m in sys.modules}})
print(loaded)
"""
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


# Operators whose run needs an extra, the packages blocked, and the extra named.
CASES = [
    (
        "raster",
        HEAVY["raster"],
        "gz.io.ReadWindow(src='scene.tif', window=(0, 0, 4, 4))()",
    ),
    ("vector", HEAVY["vector"], "gz.feature.PeakLocalMax()(band)"),
    ("morph", HEAVY["morph"], "gz.segment.SLIC()(scene)"),
    ("sensors", HEAVY["sensors"], "gz.geom.Reproject(dst_crs='EPSG:4326')(scene)"),
    # #577 review: engine-backed resampling names the engine's extra, and
    # the GDAL warp behind it names `raster`.
    ("sensors", HEAVY["sensors"], "gz.geom.Resize(shape=(8, 8))(scene)"),
    ("raster", HEAVY["raster"], "gz.geom.Resize(shape=(8, 8))(scene)"),
    # #577 review: the function-level imports of viz and coregister.
    ("raster", HEAVY["raster"], "gz.viz.AnnotatePoints(points=[[0.0, 0.0]])(scene)"),
    ("sensors", HEAVY["sensors"], "gz.viz.AnnotatePolygons(geometries=None)(scene)"),
    (
        "vector",
        ("geopandas",),
        "gz.geom.coregister.VectorToRasterAgg(agg='count')(None, band)",
    ),
    (
        "raster",
        HEAVY["raster"],
        "gz.geom.coregister.VectorToRasterAgg(agg='count')(None, band)",
    ),
    # #643: InterpAt's plan, H with its adjoint, is functax's, which needs JAX.
    (
        "interp",
        HEAVY["interp"],
        "gz.InterpAt().plan(band, GeoPoints(np.zeros(1), xy=np.zeros((1, 2)),"
        " dims='obs', crs=band.crs))",
    ),
]


@pytest.mark.parametrize(
    ("extra", "blocked", "call"), CASES, ids=[f"{c[0]}-{c[2][3:30]}" for c in CASES]
)
def test_an_operator_names_the_extra_it_is_missing(
    extra: str, blocked: tuple[str, ...], call: str
) -> None:
    result = _run(
        _BLOCK.format(blocked=list(blocked))
        + _SCENE
        + f"""
import geoops as gz

try:
    {call}
except ImportError as exc:
    print(exc)
else:
    raise SystemExit("no ImportError")
"""
    )
    assert result.returncode == 0, result.stderr
    assert f"pip install 'geotoolz-ops[{extra}]'" in result.stdout, result.stdout


def test_the_gap_fills_need_no_extra() -> None:
    """#897, #1003: they run on SciPy, a base dependency."""
    result = _run(
        _BLOCK.format(blocked=list(HEAVY["interp"]))
        + _SCENE
        + """
import geoops as gz

for op in (
    gz.restore.GapFillLaplacian(),
    gz.restore.GapFillInpaintBiharmonic(),
    gz.restore.GapFillNearest(),
    gz.restore.GapFillIDW(),
):
    print(np.isfinite(np.asarray(op(gappy))).all())
"""
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True"] * 4


def test_numpy_point_reads_need_no_extra() -> None:
    """#1004: a NumPy grid is read at NumPy points without JAX."""
    result = _run(
        _BLOCK.format(blocked=list(HEAVY["interp"]))
        + _SCENE
        + """
import geoops as gz
from geoops.geom._src.coregister.array import raster_to_point_cloud

centre = np.array([[500_005.0, 4_599_995.0]])
points = GeoPoints(np.zeros(1), xy=centre, dims="obs", crs=band.crs)
want = float(np.asarray(band)[0, 0])
print(float(gz.geom.interp_at(band, points).data[0]) == want)
print(float(gz.InterpAt(method="nearest")(band, points).data[0]) == want)
print(float(raster_to_point_cloud(np.asarray(band), T, centre)[0]) == want)
"""
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True"] * 3


def test_the_idw_gridders_need_no_extra() -> None:
    """#1008: scattered IDW runs on SciPy."""
    result = _run(
        _BLOCK.format(blocked=list(HEAVY["interp"]))
        + _SCENE
        + """
import geoops as gz

one = gz.geom.coregister.PointCloudToRaster(method="idw")((xy, z), band)
every = gz.geom.coregister.PointCloudToRaster(method="idw", workers=-1)((xy, z), band)
print(np.isfinite(np.asarray(one)).all())
print(np.array_equal(np.asarray(one), np.asarray(every)))
"""
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True", "True"]


def test_the_interp_warp_of_a_numpy_raster_needs_no_extra() -> None:
    """#1005: SciPy and NumPy hold the same taps and weights as the JAX plan."""
    result = _run(
        _BLOCK.format(blocked=list(HEAVY["interp"]))
        + _SCENE
        + """
import geoops as gz

for name in ("nearest", "bilinear", "cubic", "cubic_spline"):
    op = gz.geom.Reproject(target=band.grid, resampling=name, engine="interp")
    print(np.allclose(np.asarray(op(band)), np.asarray(band), atol=1e-6))
"""
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True"] * 4
