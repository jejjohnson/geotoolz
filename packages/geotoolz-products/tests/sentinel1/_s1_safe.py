"""A tiny synthetic Sentinel-1 GRD SAFE product for the reader tests.

The element names and nesting copy a real IW GRDH product (S1C, IPF with
``noiseAzimuthVectorList``), read from Microsoft Planetary Computer's
``sentinel-1-grd`` collection; the values are made up and small: a 6 x 9
image, three calibration vectors (the last one past the image, as in real
products), two noise range vectors, two azimuth noise blocks and a 2 x 3
geolocation grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


LINES, COLUMNS = 6, 9
FIRST_LINE = "2026-03-01T10:00:00.000000"
LAST_LINE = "2026-03-01T10:00:01.250000"  # t0 + 0.25 s x (6 - 1)
AZIMUTH_INTERVAL = 0.25
SLANT_RANGE_TIME = 5.335561158162056e-03
RANGE_SAMPLING_RATE = 6.4345241e07
GROUND_SPACING = 10.0

ORBIT_TIMES = (
    "2026-03-01T09:59:50.000000",
    "2026-03-01T10:00:00.000000",
    "2026-03-01T10:00:10.000000",
)
ORBIT_POSITION = np.array(
    [[5.5e6, 2.1e6, 3.8e6], [5.54e6, 2.1e6, 3.74e6], [5.58e6, 2.1e6, 3.68e6]]
)
ORBIT_VELOCITY = np.array(
    [[4375.97, -134.83, -6205.95], [4380.1, -130.2, -6200.4], [4384.2, -125.6, -6194.8]]
)

SRGR_TIMES = ("2026-03-01T10:00:00.000000", "2026-03-01T10:00:01.000000")
SRGR_ORIGIN = np.array([799780.4972, 799781.0])
SRGR_COEFFICIENTS = np.array(
    [
        [3.4e-02, 1.95, -3.9e-06, 2.0e-11, -1.2e-16],
        [3.5e-02, 1.96, -3.8e-06, 2.1e-11, -1.1e-16],
    ]
)

CAL_LINES = np.array([0, 3, 6])
CAL_PIXELS = np.array([0, 4, 8])
#: A_beta at (CAL_LINES, CAL_PIXELS); not a plane, so bilinear is tested
BETA = np.array([[450.0, 452.0, 459.0], [451.0, 455.0, 458.0], [449.0, 454.0, 462.0]])
SIGMA = BETA * 1.3
GAMMA = BETA * 1.1

NOISE_LINES = np.array([0, 5])
NOISE_PIXELS = np.array([0, 8])
NOISE_RANGE = np.array([[100.0, 180.0], [120.0, 200.0]])
#: (first line, last line, first sample, last sample, lines, LUT)
NOISE_AZIMUTH = (
    (0, 5, 0, 4, np.array([0, 5]), np.array([1.0, 2.0])),
    (0, 5, 5, 8, np.array([0, 5]), np.array([0.5, 0.5])),
)

TIE_LINES = np.array([0, 5])
TIE_PIXELS = np.array([0, 4, 8])
TIE_LAT = np.array([[29.98, 30.00, 30.02], [29.90, 29.92, 29.94]])
TIE_LON = np.array([[16.42, 16.30, 16.18], [16.40, 16.28, 16.16]])
TIE_HEIGHT = np.array([[265.98, 252.98, 240.0], [260.0, 250.0, 241.0]])
TIE_INCIDENCE = np.array([[30.76, 31.66, 32.5], [30.77, 31.67, 32.51]])
TIE_SLANT_RANGE = np.array([5.3356e-03, 5.3804e-03, 5.4252e-03])


def _list(values: np.ndarray) -> str:
    flat = np.asarray(values).ravel()
    return f'count="{flat.size}">' + " ".join(
        repr(float(v)) if flat.dtype.kind == "f" else str(int(v)) for v in flat
    )


def _time(seconds: float) -> str:
    stamp = np.datetime64(FIRST_LINE, "us") + np.timedelta64(round(seconds * 1e6), "us")
    return str(stamp)


def annotation_xml(lon: np.ndarray = TIE_LON, *, conversion: bool = True) -> str:
    orbit = "".join(
        f"<orbit><time>{t}</time><frame>Earth Fixed</frame>"
        f"<position><x>{float(p[0])!r}</x><y>{float(p[1])!r}</y><z>{float(p[2])!r}</z></position>"
        f"<velocity><x>{float(v[0])!r}</x><y>{float(v[1])!r}</y><z>{float(v[2])!r}</z></velocity></orbit>"
        for t, p, v in zip(ORBIT_TIMES, ORBIT_POSITION, ORBIT_VELOCITY, strict=True)
    )
    conversions = "".join(
        f"<coordinateConversion><azimuthTime>{t}</azimuthTime>"
        f"<slantRangeTime>{float(SLANT_RANGE_TIME)!r}</slantRangeTime><sr0>{float(r0)!r}</sr0>"
        f"<srgrCoefficients {_list(c)}</srgrCoefficients><gr0>0.0</gr0>"
        f'<grsrCoefficients count="1">1.0</grsrCoefficients></coordinateConversion>'
        for t, r0, c in zip(SRGR_TIMES, SRGR_ORIGIN, SRGR_COEFFICIENTS, strict=True)
        if conversion
    )
    points = "".join(
        "<geolocationGridPoint>"
        f"<azimuthTime>{_time(AZIMUTH_INTERVAL * line)}</azimuthTime>"
        f"<slantRangeTime>{float(TIE_SLANT_RANGE[j])!r}</slantRangeTime>"
        f"<line>{line}</line><pixel>{pixel}</pixel>"
        f"<latitude>{float(TIE_LAT[i, j])!r}</latitude>"
        f"<longitude>{float(lon[i, j])!r}</longitude>"
        f"<height>{float(TIE_HEIGHT[i, j])!r}</height>"
        f"<incidenceAngle>{float(TIE_INCIDENCE[i, j])!r}</incidenceAngle>"
        f"<elevationAngle>27.4</elevationAngle></geolocationGridPoint>"
        for i, line in enumerate(TIE_LINES)
        for j, pixel in enumerate(TIE_PIXELS)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?><product>'
        "<adsHeader><missionId>S1C</missionId><productType>GRD</productType>"
        "<polarisation>VV</polarisation><mode>IW</mode><swath>IW</swath></adsHeader>"
        "<generalAnnotation><productInformation><pass>Descending</pass>"
        f"<rangeSamplingRate>{float(RANGE_SAMPLING_RATE)!r}</rangeSamplingRate>"
        "<radarFrequency>5.405e9</radarFrequency></productInformation>"
        f'<orbitList count="3">{orbit}</orbitList></generalAnnotation>'
        "<imageAnnotation><imageInformation>"
        f"<productFirstLineUtcTime>{FIRST_LINE}</productFirstLineUtcTime>"
        f"<productLastLineUtcTime>{LAST_LINE}</productLastLineUtcTime>"
        f"<slantRangeTime>{float(SLANT_RANGE_TIME)!r}</slantRangeTime>"
        f"<rangePixelSpacing>{float(GROUND_SPACING)!r}</rangePixelSpacing>"
        f"<azimuthTimeInterval>{float(AZIMUTH_INTERVAL)!r}</azimuthTimeInterval>"
        f"<numberOfSamples>{COLUMNS}</numberOfSamples>"
        f"<numberOfLines>{LINES}</numberOfLines>"
        "</imageInformation></imageAnnotation>"
        f'<coordinateConversion><coordinateConversionList count="2">{conversions}'
        "</coordinateConversionList></coordinateConversion>"
        f'<geolocationGrid><geolocationGridPointList count="6">{points}'
        "</geolocationGridPointList></geolocationGrid></product>"
    )


def calibration_xml() -> str:
    vectors = "".join(
        "<calibrationVector>"
        f"<azimuthTime>{_time(AZIMUTH_INTERVAL * line)}</azimuthTime>"
        f"<line>{line}</line><pixel {_list(CAL_PIXELS)}</pixel>"
        f"<sigmaNought {_list(SIGMA[k])}</sigmaNought>"
        f"<betaNought {_list(BETA[k])}</betaNought>"
        f"<gamma {_list(GAMMA[k])}</gamma>"
        f"<dn {_list(np.full(3, 1.0))}</dn></calibrationVector>"
        for k, line in enumerate(CAL_LINES)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?><calibration>'
        "<calibrationInformation><absoluteCalibrationConstant>1.0"
        "</absoluteCalibrationConstant></calibrationInformation>"
        f'<calibrationVectorList count="3">{vectors}</calibrationVectorList>'
        "</calibration>"
    )


def noise_xml(*, azimuth: bool = True, legacy: bool = False) -> str:
    vector, lut = (
        ("noiseVector", "noiseLut") if legacy else ("noiseRangeVector", "noiseRangeLut")
    )
    ranges = "".join(
        f"<{vector}><azimuthTime>{_time(AZIMUTH_INTERVAL * line)}</azimuthTime>"
        f"<line>{line}</line><pixel {_list(NOISE_PIXELS)}</pixel>"
        f"<{lut} {_list(NOISE_RANGE[k])}</{lut}></{vector}>"
        for k, line in enumerate(NOISE_LINES)
    )
    blocks = "".join(
        f"<noiseAzimuthVector><swath>IW{k + 1}</swath>"
        f"<firstAzimuthLine>{fl}</firstAzimuthLine><firstRangeSample>{fs}</firstRangeSample>"
        f"<lastAzimuthLine>{ll}</lastAzimuthLine><lastRangeSample>{ls}</lastRangeSample>"
        f"<line {_list(lines)}</line><noiseAzimuthLut {_list(values)}</noiseAzimuthLut>"
        "</noiseAzimuthVector>"
        for k, (fl, ll, fs, ls, lines, values) in enumerate(NOISE_AZIMUTH)
    )
    azimuth_list = (
        f'<noiseAzimuthVectorList count="2">{blocks}</noiseAzimuthVectorList>'
        if azimuth
        else ""
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?><noise>'
        f'<{vector}List count="2">{ranges}</{vector}List>{azimuth_list}</noise>'
    )


@dataclass
class Safe:
    """Where `write_safe` put the product, and its DN."""

    path: Path
    dn: np.ndarray
    files: dict[str, Path] = field(default_factory=dict)


def write_safe(
    root: Path,
    *,
    long_names: bool = True,
    lon: np.ndarray = TIE_LON,
    azimuth_noise: bool = True,
    legacy_noise: bool = False,
    measurement_shape: tuple[int, int] = (LINES, COLUMNS),
    conversion: bool = True,
) -> Safe:
    """Write the synthetic product as a SAFE folder under ``root``."""
    import rasterio
    from rasterio.control import GroundControlPoint

    safe = (
        root
        / "S1C_IW_GRDH_1SDV_20260301T100000_20260301T100001_000001_000001_ABCD.SAFE"
    )
    stem = (
        "s1c-iw-grd-vv-20260301t100000-20260301t100001-000001-000001-001"
        if long_names
        else "iw-vv"
    )
    (safe / "annotation" / "calibration").mkdir(parents=True)
    (safe / "measurement").mkdir()
    (safe / "manifest.safe").write_text("<xfdu:XFDU/>")
    files = {
        "annotation": safe / "annotation" / f"{stem}.xml",
        "calibration": safe / "annotation" / "calibration" / f"calibration-{stem}.xml",
        "noise": safe / "annotation" / "calibration" / f"noise-{stem}.xml",
        "measurement": safe / "measurement" / f"{stem}.tiff",
    }
    files["annotation"].write_text(annotation_xml(lon, conversion=conversion))
    files["calibration"].write_text(calibration_xml())
    files["noise"].write_text(noise_xml(azimuth=azimuth_noise, legacy=legacy_noise))
    rng = np.random.default_rng(0)
    dn = rng.integers(1, 1000, size=measurement_shape, dtype=np.uint16)
    dn[0, 0] = 0
    gcps = [
        GroundControlPoint(
            row=float(line),
            col=float(pixel),
            x=float(lon[i, j]),
            y=float(TIE_LAT[i, j]),
            z=float(TIE_HEIGHT[i, j]),
        )
        for i, line in enumerate(TIE_LINES)
        for j, pixel in enumerate(TIE_PIXELS)
    ]
    with rasterio.open(
        files["measurement"],
        "w",
        driver="GTiff",
        width=measurement_shape[1],
        height=measurement_shape[0],
        count=1,
        dtype="uint16",
        gcps=gcps,
        crs="EPSG:4326",
    ) as dst:
        dst.write(dn, 1)
    return Safe(safe, dn, files)
