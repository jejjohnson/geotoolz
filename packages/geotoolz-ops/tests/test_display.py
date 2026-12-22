"""geoops in pipekit's display: output signatures, fitted state, doc links (#939)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from geoarray import GeoArray, GeoSwath
from geoarray.coords import SpectralAxis
from pipekit_ops import Operator, Sequential, Signature, signature_of

import geoops
from geoops._src.fitted import describe_fitted
from geoops._src.signature import regrid, scale_res, with_dtype
from geoops.geom import Reproject, Resize
from geoops.indices import NDVI
from geoops.radiometry import ToFloat32
from geoops.restore import MNF
from geoops.spectral import SelectBands


def _emit_swath() -> GeoSwath:
    """An EMIT L1B radiance granule's metadata: 285 bands on 1280 x 1242 pixels.

    The values are a broadcast zero, so the 1.8 GB cube costs nothing: the
    display reads metadata only.
    """
    wavelengths = tuple(np.linspace(381.0, 2493.0, 285).round(2))
    names = tuple(f"b{i:03d}" for i in range(285))
    return GeoSwath(
        np.broadcast_to(np.float32(0), (285, 1280, 1242)),
        np.broadcast_to(31.5, (1280, 1242)),
        np.broadcast_to(-103.0, (1280, 1242)),
        dims="band row col",
        coords=(SpectralAxis(names, wavelengths),),
        attrs={"units": "uW cm-2 sr-1 nm-1"},
    )


#: The expected summary, kept beside the tests: its table is wider than a line
EMIT_SUMMARY = Path(__file__).parent / "data" / "emit_summary.txt"


def test_the_emit_summary_snapshot() -> None:
    """The summary of a short EMIT pipeline on a real granule's shape."""
    pipeline = Sequential(
        {
            "swir": SelectBands(bands=list(range(200, 285))),
            "f32": ToFloat32(),
            "ratio": NDVI(nir=60, red=10),
        }
    )
    assert pipeline.summary(_emit_swath(), line_length=140) == EMIT_SUMMARY.read_text(
        encoding="utf-8"
    )


def test_a_reprojection_shows_its_new_grid() -> None:
    scene = GeoArray(
        np.zeros((3, 8, 8), np.uint16),
        (20.0, 0, 6e5, 0, -20.0, 3.5e6),
        "EPSG:32611",
        dims="band y x",
    )
    sig = Reproject(dst_crs="EPSG:4326", resolution=0.001).compute_output_signature(
        signature_of(scene)
    )
    assert sig.dims == (("band", 3), ("y", None), ("x", None))
    assert sig.extras == {"crs": "EPSG:4326", "res": "0.001°"}
    resized = Resize(shape=(4, 4)).compute_output_signature(signature_of(scene))
    assert resized.dims[-2:] == (("y", 4), ("x", 4))
    assert "res" not in resized.extras


def test_an_index_is_a_dimensionless_float_map() -> None:
    sig = Signature(
        dims=(("band", 4), ("y", 8), ("x", 8)),
        dtype="uint16",
        extras={"units": "DN", "wavelengths": "450-860 nm"},
    )
    out = NDVI(nir=3, red=2).compute_output_signature(sig)
    assert out.format() == "(y=8, x=8) float32"
    assert out.extras == {"units": ""}


def test_a_mask_has_no_units_and_a_float_keeps_them() -> None:
    sig = Signature(dims=(("y", 2), ("x", 2)), dtype="float32", extras={"units": "K"})
    assert with_dtype(sig, bool).extras["units"] == ""
    assert with_dtype(sig, "float64").extras["units"] == "K"


@pytest.mark.parametrize(
    ("res", "want"), [("20 m", "40 m"), ("0.25°", "0.5°"), ("20x30 m", "40x60 m")]
)
def test_scale_res_reads_the_resolution_geoarray_writes(res: str, want: str) -> None:
    sig = Signature(dims=(("y", 4), ("x", 4)), extras={"res": res})
    assert scale_res(sig, 2, 2).extras["res"] == want


def test_scale_res_drops_a_resolution_it_cannot_read() -> None:
    sig = Signature(dims=(("y", 4), ("x", 4)), extras={"res": "fine", "crs": "X"})
    assert scale_res(sig, 2, 2).extras == {"crs": "X"}


def test_helpers_pass_an_unknown_signature_through_as_unknown() -> None:
    assert regrid(None, 1, 1) is None
    assert NDVI().compute_output_signature(None) is None


def test_mnf_reports_its_basis() -> None:
    rng = np.random.default_rng(0)
    scene = GeoArray(
        rng.normal(size=(5, 12, 12)), (1.0, 0, 0, 0, -1.0, 0), None, dims="band y x"
    )
    op = MNF(n_components=2)
    assert op.fitted_state() == {}
    op.fit(scene)
    state = op.fitted_state()
    assert list(state) == [
        "state_.components",
        "state_.loadings",
        "state_.mean",
        "state_.noise_covariance",
        "eigenvalues_",
        "snr_",
    ]
    assert state["state_.mean"].shape == (5,)
    assert op.compute_output_signature(signature_of(scene)).dims[0] == ("band", 2)


def test_sklearn_op_reports_the_estimators_learned_arrays() -> None:
    pytest.importorskip("sklearn")
    from sklearn.decomposition import PCA

    from geoops.learn import SklearnOp

    rng = np.random.default_rng(0)
    scene = GeoArray(
        rng.normal(size=(4, 10, 10)), (1.0, 0, 0, 0, -1.0, 0), None, dims="band y x"
    )
    op = SklearnOp(estimator=PCA(n_components=2))
    assert op.fitted_state() == {}
    op.fit(scene)
    state = op.fitted_state()
    assert state["estimator.components_"].shape == (2, 4)
    assert op.compute_output_signature(signature_of(scene)).dims[0] == ("band", 2)


def test_describe_fitted_keeps_arrays_and_numbers_only() -> None:
    found = describe_fitted({"a": np.zeros(2), "n": 3, "s": "x"}, prefix="p.")
    assert list(found) == ["p.a", "p.n"]


def test_every_public_operator_links_to_its_api_page() -> None:
    pages = "https://jejjohnson.github.io/geotoolz/reference/operators/api/"
    for name in geoops.__all__:
        obj = getattr(geoops, name)
        if not (isinstance(obj, type) and issubclass(obj, Operator)):
            continue
        if not obj.__module__.startswith("geoops."):
            continue
        assert obj.__doc_url__.startswith(pages), name
        assert obj.__doc_url__.endswith(f".{name}"), name
    assert NDVI.__doc_url__ == f"{pages}indices/#geoops.indices.NDVI"
