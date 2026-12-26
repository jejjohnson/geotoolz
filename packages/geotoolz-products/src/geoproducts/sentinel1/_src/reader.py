"""`read_grd`: a Sentinel-1 GRD SAFE product as arrays and a `GeoSwath`.

The SAFE folder holds, per polarisation, a product annotation
(``annotation/*.xml``), a calibration and a noise annotation
(``annotation/calibration/calibration-*.xml``, ``noise-*.xml``) and the
measurement GeoTIFF of digital numbers (``measurement/*.tiff``). Files are
found by the polarisation in their names, so both ESA's long names
(``s1a-iw-grd-vv-<start>-<stop>-…-001.xml``) and short ones (``iw-vv.xml``)
work.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
from geoarray import GeoSwath, Scene
from geocontracts import SAR_DIGITAL_NUMBER, Contract

from geoproducts._src.contracts import ProductContract
from geoproducts._src.query import as_utc
from geoproducts.sentinel1._src.annotation import S1Annotation, read_annotation
from geoproducts.sentinel1._src.calibration import (
    S1Calibration,
    interpolate_vectors,
    read_calibration,
    read_noise,
)
from geoproducts.sentinel1._src.xml import parse, text


__all__ = ["CONTRACTS", "POLARISATIONS", "read_grd"]

#: The polarisations a GRD product can hold.
POLARISATIONS = ("VV", "VH", "HH", "HV")

#: What the scene of `read_grd` is, by the function's name.
CONTRACTS: dict[str, ProductContract] = {
    "read_grd": ProductContract((Contract("L1", SAR_DIGITAL_NUMBER, "scene"),), "L1")
}


def _safe_root(safe_path: str | Path) -> Path:
    path = Path(safe_path)
    if path.name == "manifest.safe":
        path = path.parent
    if not (path / "annotation").is_dir() or not (path / "measurement").is_dir():
        raise FileNotFoundError(
            f"sentinel1.read_grd: {path} is not a SAFE folder (it needs "
            "annotation/ and measurement/)"
        )
    return path


def _find(folder: Path, pol: str, suffixes: tuple[str, ...], prefix: str = "") -> Path:
    """The one file in ``folder`` whose name has ``-<pol>-`` or ends ``-<pol>``."""
    matches = sorted(
        f
        for f in folder.iterdir()
        if f.is_file()
        and f.suffix.lower() in suffixes
        and f.name.lower().startswith(prefix)
        and pol.lower() in f.stem.lower().split("-")
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"sentinel1.read_grd: expected one {prefix or 'product'} file for "
            f"{pol} in {folder}, found {[m.name for m in matches]}"
        )
    return matches[0]


def _lonlat(annotation: S1Annotation) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel lat and lon, bilinear between the geolocation tie points.

    float64, because `GeoSwath` stores lat and lon as float64 (a float32
    array would be copied up to float64 there); built in place, with no
    full-size temporaries.
    """
    tie = annotation.tie_points
    lines = np.unique(tie["line"])
    lon = tie["lon"]
    # across the antimeridian, interpolate on 0…360 and wrap back
    crosses = lon.max() - lon.min() > 180.0
    lon = np.where(crosses & (lon < 0.0), lon + 360.0, lon)
    rows = [np.flatnonzero(tie["line"] == line) for line in lines]
    pixels = [tie["column"][r] for r in rows]
    lat = interpolate_vectors(
        lines, pixels, [tie["lat"][r] for r in rows], annotation.shape
    )
    lon_px = interpolate_vectors(
        lines, pixels, [lon[r] for r in rows], annotation.shape
    )
    if crosses:
        # back to -180…180 in place: (λ + 180) mod 360 - 180
        np.add(lon_px, 180.0, out=lon_px)
        np.mod(lon_px, 360.0, out=lon_px)
        np.subtract(lon_px, 180.0, out=lon_px)
    return lat, lon_px


def read_grd(
    safe_path: str | Path, pol: str = "VV"
) -> tuple[S1Annotation, Scene, S1Calibration]:
    """One polarisation of a Sentinel-1 GRD product, as arrays.

    The scene's ``data`` is a `GeoSwath` of the digital numbers on ``row col``
    (lines along track, ground-range columns across), with lat and lon per
    pixel interpolated bilinearly from the annotation's geolocation grid. Those
    positions are on the ellipsoid at the tie points' heights, not on the
    terrain: a pixel's true ground position needs a DEM and the geometry in
    `S1Annotation`. Zero DN is nodata (``fill_value=0``).

    The calibration and noise tables are interpolated to every pixel as
    float32: H·W·4 bytes each, 2.3 GB for a 22 541 by 25 900 IW scene.
    Building one peaks about 0.16 GB above its output (measured on a
    4 000 by 25 900 image), since the interpolation runs a block of lines
    at a time. Lat and lon are float64, as `GeoSwath` stores them, so the
    outputs of a full scene (the DN, four tables, lat and lon) add up to
    about 20 GB.

    Args:
        safe_path: A ``.SAFE`` folder, or its ``manifest.safe``.
        pol: ``"VV"``, ``"VH"``, ``"HH"`` or ``"HV"``.

    Returns:
        The annotation, the DN `Scene` and the calibration tables. The
        scene's id is the SAFE folder's name with the polarisation, its time
        is the start of the first line, and it has no ``geometry``: the
        annotation gives the incidence angle only at the tie points.

    Raises:
        ValueError: ``pol`` is not a GRD polarisation, the files disagree on
            the image shape, or an element is missing.
        FileNotFoundError: The folder is not a SAFE product, or its files for
            ``pol`` are not there.

    Example:
        >>> import geoproducts
        >>> import radiomax as rmx
        >>> annotation, scene, cal = geoproducts.sentinel1.read_grd(  # doctest: +SKIP
        ...     "S1A_IW_GRDH_1SDV_….SAFE", pol="VV"
        ... )
        >>> beta0 = rmx.sar.dn_to_backscatter(  # doctest: +SKIP
        ...     scene.data.data, cal.beta0
        ... )
    """
    import rasterio

    pol = pol.upper()
    if pol not in POLARISATIONS:
        raise ValueError(
            f"sentinel1.read_grd: pol is one of {POLARISATIONS}, got {pol!r}"
        )
    root = _safe_root(safe_path)
    annotation_path = _find(root / "annotation", pol, (".xml",))
    calibration_dir = root / "annotation" / "calibration"
    calibration_path = _find(calibration_dir, pol, (".xml",), "calibration")
    noise_path = _find(calibration_dir, pol, (".xml",), "noise")
    measurement_path = _find(root / "measurement", pol, (".tiff", ".tif"))

    annotation = read_annotation(annotation_path)
    with rasterio.open(measurement_path) as src:
        dn = src.read(1)
    if dn.shape != annotation.shape:
        raise ValueError(
            f"sentinel1.read_grd: the measurement is {dn.shape} but the annotation "
            f"says {annotation.shape}"
        )
    sigma0, beta0, gamma0 = read_calibration(str(calibration_path), annotation.shape)
    noise = read_noise(str(noise_path), annotation.shape)
    header = parse(annotation_path)
    attrs = {
        "mission": text(header, "adsHeader/missionId"),
        "product_type": text(header, "adsHeader/productType"),
        "mode": text(header, "adsHeader/mode"),
        "polarisation": pol,
        "units": "DN",
    }
    lat, lon = _lonlat(annotation)
    swath = GeoSwath(dn, lat, lon, dims="row col", fill_value=0, attrs=attrs)
    first_line = "imageAnnotation/imageInformation/productFirstLineUtcTime"
    scene = Scene(
        data=swath,
        geometry=None,
        scene_id=f"{root.resolve().name.removesuffix('.SAFE')}_{pol}",
        # the header gives UTC without an offset
        time=as_utc(datetime.fromisoformat(text(header, first_line))),
        sensor=f"{attrs['mission']} SAR",
    )
    return annotation, scene, S1Calibration(sigma0, beta0, gamma0, noise)
