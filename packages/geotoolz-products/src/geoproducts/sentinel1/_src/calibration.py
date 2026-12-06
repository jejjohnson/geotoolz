"""Sentinel-1 calibration and noise tables, interpolated to every pixel.

The calibration annotation gives the tables A_sigma, A_β, A_gamma on sparse vectors:
one vector per annotated line, each with its own pixel (column) positions.
`interpolate_vectors` turns such a table into a value per pixel bilinearly:
first along each vector's columns, then between the two vectors around each
line. At a table point it returns the table value exactly. Past the first
or last vector, or the first or last column of a vector, it holds the edge
value.

The noise annotation gives the range noise N_r on vectors of the same kind
and, from IPF 2.9, an azimuth noise N_a in blocks, each covering a span of
lines and of range samples (one per sub-swath and burst group). The noise
per pixel is N = N_r · N_a, with N_a = 1 where the product has no azimuth
vector (products before IPF 2.9). Older products name the range vectors
``noiseVectorList/noiseVector/noiseLut``; both names are read.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from xml.etree.ElementTree import Element

import numpy as np

from geoproducts.sentinel1._src.xml import floats, ints, parse, required


__all__ = ["S1Calibration", "interpolate_vectors", "read_calibration", "read_noise"]

#: Lines interpolated at once: the float64 temporaries are a few blocks of
#: this many lines (about 50 MB each for a 25 900-column IW scene).
_BLOCK_LINES = 256


@dataclasses.dataclass(frozen=True)
class S1Calibration:
    """The calibration and noise tables of one polarisation, at every pixel.

    Each table is interpolated bilinearly from the product's sparse vectors
    to every (line, column) of the measurement, as float32. Calibration is
    x = (DN / A)², with A the table of β⁰, sigma⁰ or gamma⁰ (Miranda and Meadows
    2015, ESA-EOPG-CSCOP-TN-0002); the noise η = N / A² in the same units is
    left to the caller.

    Attributes:
        sigma0: A_sigma, ``(line, column)``.
        beta0: A_β, ``(line, column)``.
        gamma0: A_gamma, ``(line, column)``.
        noise: N = N_r · N_a, ``(line, column)``: the range noise times the
            azimuth noise where the product has both, the range noise alone
            otherwise.

    Example:
        >>> import numpy as np
        >>> table = np.full((2, 3), 500.0, dtype=np.float32)
        >>> cal = S1Calibration(table, table, table, np.zeros((2, 3), np.float32))
        >>> cal.beta0.shape
        (2, 3)
    """

    sigma0: np.ndarray
    beta0: np.ndarray
    gamma0: np.ndarray
    noise: np.ndarray


def interpolate_vectors(
    lines: Sequence[float] | np.ndarray,
    pixels: Sequence[np.ndarray],
    values: Sequence[np.ndarray],
    shape: tuple[int, int],
    dtype: type = np.float64,
) -> np.ndarray:
    """A table given on sparse vectors, bilinearly at every pixel.

    Vector k sits on line ℓₖ and holds values vₖⱼ at columns pₖⱼ. Each
    vector is first interpolated to every column, then each line between
    the two vectors around it, so the result is bilinear in (line, column)
    between table points and equals the table at them.

    Args:
        lines: ℓₖ, ``(K,)``, increasing.
        pixels: pₖ, K arrays of increasing columns.
        values: vₖ, K arrays, each the length of its pₖ.
        shape: The ``(lines, columns)`` of the image.
        dtype: The output dtype. The output is allocated once in it, and
            the interpolation runs in float64 a block of lines at a time.

    Returns:
        The table at every pixel, ``shape``.

    Raises:
        ValueError: The vectors are empty or do not line up.

    Example:
        >>> out = interpolate_vectors(
        ...     [0, 2], [np.array([0, 2])] * 2,
        ...     [np.array([0.0, 2.0]), np.array([4.0, 6.0])], (3, 3),
        ... )
        >>> out.tolist()
        [[0.0, 1.0, 2.0], [2.0, 3.0, 4.0], [4.0, 5.0, 6.0]]
    """
    lines = np.asarray(lines, dtype=np.float64)
    if (
        lines.ndim != 1
        or lines.size == 0
        or not len(pixels) == len(values) == lines.size
    ):
        raise ValueError(
            "interpolate_vectors: one line, one pixel array and one value array "
            f"per vector, got {lines.size}, {len(pixels)} and {len(values)}"
        )
    if np.any(np.diff(lines) <= 0):
        raise ValueError("interpolate_vectors: the vector lines must increase")
    n_lines, n_columns = shape
    columns = np.arange(n_columns, dtype=np.float64)
    # each vector at every column, (K, W)
    across = np.stack(
        [
            np.interp(columns, np.asarray(p, np.float64), np.asarray(v, np.float64))
            for p, v in zip(pixels, values, strict=True)
        ]
    )
    out = np.empty((n_lines, n_columns), dtype=dtype)
    if lines.size == 1:
        out[...] = across[0]
        return out
    # between the two vectors around each line, held at the ends, a block of
    # lines at a time so the float64 temporaries stay a block, not the image
    for start in range(0, n_lines, _BLOCK_LINES):
        stop = min(start + _BLOCK_LINES, n_lines)
        rows = np.clip(np.arange(start, stop, dtype=np.float64), lines[0], lines[-1])
        upper = np.clip(np.searchsorted(lines, rows, side="right"), 1, lines.size - 1)
        lower = upper - 1
        weight = ((rows - lines[lower]) / (lines[upper] - lines[lower]))[:, None]
        block = across[lower] * (1.0 - weight)
        block += across[upper] * weight
        out[start:stop] = block
    return out


def _vectors(
    root: Element, path: str, field: str
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """The (line, pixel, ``field``) of every vector at ``path``."""
    vectors = root.findall(path)
    lines = np.array([float(required(v, "line").text or "nan") for v in vectors])
    pixels = [ints(required(v, "pixel")) for v in vectors]
    values = [floats(required(v, field)) for v in vectors]
    return lines, pixels, values


def read_calibration(
    path: str, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A_sigma, A_β and A_gamma at every pixel, from a calibration annotation file.

    Args:
        path: The ``annotation/calibration/calibration-*.xml`` file.
        shape: The measurement's ``(lines, columns)``.

    Returns:
        A_sigma, A_β and A_gamma, each ``shape``, float32.

    Raises:
        ValueError: The file has no calibration vectors.
    """
    root = parse(path)
    vector = "calibrationVectorList/calibrationVector"
    if not root.findall(vector):
        raise ValueError(f"sentinel1: no {vector} in {path}")
    tables = []
    for field in ("sigmaNought", "betaNought", "gamma"):
        lines, pixels, values = _vectors(root, vector, field)
        tables.append(interpolate_vectors(lines, pixels, values, shape, np.float32))
    sigma0, beta0, gamma0 = tables
    return sigma0, beta0, gamma0


def read_noise(path: str, shape: tuple[int, int]) -> np.ndarray:
    """N = N_r · N_a at every pixel, from a noise annotation file.

    Args:
        path: The ``annotation/calibration/noise-*.xml`` file.
        shape: The measurement's ``(lines, columns)``.

    Returns:
        The noise, ``shape``, float32.

    Raises:
        ValueError: The file has no range noise vectors.
    """
    root = parse(path)
    for vector, lut in (
        ("noiseRangeVectorList/noiseRangeVector", "noiseRangeLut"),
        ("noiseVectorList/noiseVector", "noiseLut"),
    ):
        if root.findall(vector):
            lines, pixels, values = _vectors(root, vector, lut)
            noise = interpolate_vectors(lines, pixels, values, shape, np.float32)
            break
    else:
        raise ValueError(f"sentinel1: no range noise vectors in {path}")
    n_lines, _ = shape
    for block in root.findall("noiseAzimuthVectorList/noiseAzimuthVector"):
        first_line = int(required(block, "firstAzimuthLine").text or 0)
        last_line = int(required(block, "lastAzimuthLine").text or 0)
        first_sample = int(required(block, "firstRangeSample").text or 0)
        last_sample = int(required(block, "lastRangeSample").text or 0)
        block_lines = ints(required(block, "line"))
        lut = floats(required(block, "noiseAzimuthLut"))
        rows = np.arange(first_line, min(last_line, n_lines - 1) + 1)
        if rows.size == 0:
            continue  # the block lies past the image's last line
        # N_a along the block's lines, the same on each of its range samples
        azimuth = np.interp(rows, block_lines, lut).astype(np.float32)
        noise[rows[0] : rows[-1] + 1, first_sample : last_sample + 1] *= azimuth[
            :, None
        ]
    return noise
