"""Output signatures: what an operator gives, predicted without running it.

pipekit's display (``summary``, ``card``, ``inspect``, ``plot``) carries a
`pipekit_ops.Signature` through each step's ``compute_output_signature``.
The default passes the input through, which is right for an operator that
keeps the dims and dtype; every operator that changes them overrides it
with these helpers, and the operator contract test checks the prediction
against a real output.

Each helper takes the input signature and returns ``None`` for anything
that is not a `Signature` (an unknown input stays unknown). The carrier
and the display extras (grid, units) are kept; the labels of a dim that
changes are dropped, and so is the ``wavelengths`` extra when ``band``
changes.

- `as_float` — the dtype of `geoops._src.dtype.as_float` (integers of up
  to 16 bits and booleans become ``float32``, wider integers ``float64``).
- `with_dtype` — the same dims, another dtype; a boolean or integer
  result (a mask, labels, an 8-bit image) has no units.
- `collapse` — a dim reduced away, as `geoops._src.kernels.band_kernel`
  does it: dropped, or kept as a singleton on a ``(time, band, y, x)``
  stack.
- `resize` — new sizes for some dims (``None`` for sizes known only at
  run time).
- `insert_dim` — a new dim before another (``component`` before ``y``).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pyproj
from geoarray import crs_label, res_label
from pipekit_ops import Signature

from geoops._src.dtype import float_dtype


__all__ = [
    "as_float",
    "band_map",
    "bands_changed",
    "collapse",
    "float_like",
    "insert_dim",
    "regrid",
    "resize",
    "resize_spatial",
    "scale_res",
    "spatial",
    "with_dtype",
    "without",
]


def as_float(dtype: str | None, min_dtype: Any = np.float32) -> str | None:
    """The dtype name `geoops._src.dtype.as_float` gives ``dtype`` data.

    Example:
        >>> as_float("uint16"), as_float("int32"), as_float("float64")
        ('float32', 'float64', 'float64')
    """
    return None if dtype is None else float_dtype(dtype, min_dtype).name


def with_dtype(sig: Any, dtype: Any) -> Signature | None:
    """``sig`` with another dtype (a name or anything `numpy.dtype` takes).

    Example:
        >>> s = Signature(dims=(("y", 4), ("x", 4)), dtype="float64")
        >>> with_dtype(s, bool).format()
        '(y=4, x=4) bool'
    """
    if not isinstance(sig, Signature):
        return None
    name = None if dtype is None else np.dtype(dtype).name
    out = replace(sig, dtype=name)
    if name is not None and np.dtype(name).kind in "biu" and sig.dtype != name:
        # a mask, a label map or an 8-bit image counts, it does not measure
        out = replace(out, extras={**out.extras, "units": ""})
    return out


def collapse(sig: Any, dim: str, *, dtype: Any = None) -> Signature | None:
    """``sig`` with ``dim`` reduced away, as the band kernels reduce it.

    The dim is dropped, except on a 4-D signature with a ``time`` dim, where
    it stays as a singleton so time is not read as bands. A signature
    without ``dim`` is unchanged.

    Args:
        sig: The input signature.
        dim: The dim reduced away (usually ``"band"``).
        dtype: The output dtype; ``None`` keeps the input's.

    Example:
        >>> s = Signature(dims=(("band", 3), ("y", 4), ("x", 4)), dtype="uint16")
        >>> collapse(s, "band", dtype=as_float(s.dtype)).format()
        '(y=4, x=4) float32'
    """
    if not isinstance(sig, Signature):
        return None
    names = [name for name, _ in sig.dims]
    if dtype is not None:
        sig = with_dtype(sig, dtype)
        assert sig is not None
    if dim not in names:
        return sig
    sig = bands_changed(sig, dim)
    if len(names) == 4 and "time" in names:
        return sig.replace_dims({dim: 1})
    return sig.drop_dims((dim,))


def resize(sig: Any, sizes: dict[str, int | None]) -> Signature | None:
    """``sig`` with new sizes for the dims it has among ``sizes``.

    Example:
        >>> s = Signature(dims=(("band", 3), ("y", 16), ("x", 16)))
        >>> resize(s, {"y": None, "x": None}).format()
        '(band=3, y=?, x=?) ?'
    """
    if not isinstance(sig, Signature):
        return None
    names = {name for name, _ in sig.dims}
    return sig.replace_dims({k: v for k, v in sizes.items() if k in names})


def insert_dim(
    sig: Any, dim: str, size: int | None, *, before: str | None = None
) -> Signature | None:
    """``sig`` with a new ``dim`` before ``before`` (default: before ``y``).

    A ``dim`` already there gets the new size instead.

    Example:
        >>> s = Signature(dims=(("y", 16), ("x", 16)), dtype="float64")
        >>> insert_dim(s, "band", 4).format()
        '(band=4, y=16, x=16) float64'
    """
    if not isinstance(sig, Signature):
        return None
    names = [name for name, _ in sig.dims]
    sig = bands_changed(sig, dim)
    if dim in names:
        return sig.replace_dims({dim: size})
    anchor = before or ("y" if "y" in names else names[-2] if len(names) >= 2 else None)
    at = names.index(anchor) if anchor in names else 0
    dims = (*sig.dims[:at], (dim, size), *sig.dims[at:])
    return replace(sig, dims=dims)


def float_like(sig: Any) -> Signature | None:
    """``sig`` with the float dtype arithmetic on it gives (`as_float`)."""
    if not isinstance(sig, Signature):
        return None
    return replace(sig, dtype=as_float(sig.dtype))


def band_map(sig: Any, dim: str) -> Signature | None:
    """One float map from the bands along ``dim``: what `band_kernel` gives.

    Example:
        >>> s = Signature(dims=(("band", 4), ("y", 8), ("x", 8)), dtype="uint16")
        >>> band_map(s, "band").format()
        '(y=8, x=8) float32'
    """
    out = collapse(float_like(sig), dim)
    # an index is a ratio of bands: dimensionless
    return None if out is None else replace(out, extras={**out.extras, "units": ""})


def bands_changed(sig: Signature, dim: str) -> Signature:
    """``sig`` without the band extras that stop holding when ``dim`` changes."""
    if dim != "band" or "wavelengths" not in sig.extras:
        return sig
    extras = {k: v for k, v in sig.extras.items() if k != "wavelengths"}
    return replace(sig, extras=extras)


def spatial(sig: Any, dtype: Any = None) -> Signature | None:
    """Only the two spatial dims of ``sig``: a map of the grid (a region mask).

    Example:
        >>> s = Signature(dims=(("band", 3), ("y", 8), ("x", 8)), dtype="float32")
        >>> spatial(s, bool).format()
        '(y=8, x=8) bool'
    """
    if not isinstance(sig, Signature) or len(sig.dims) < 2:
        return None
    out = replace(sig, dims=sig.dims[-2:], labels={})
    return out if dtype is None else with_dtype(out, dtype)


def without(sig: Any, dim: str, dtype: Any = None) -> Signature | None:
    """``sig`` with ``dim`` dropped, if it has it (a reduction over bands).

    Unlike `collapse`, a ``(time, band, y, x)`` signature loses the dim too.

    Example:
        >>> s = Signature(dims=(("band", 3), ("y", 8), ("x", 8)), dtype="uint16")
        >>> without(s, "band", bool).format()
        '(y=8, x=8) bool'
    """
    if not isinstance(sig, Signature):
        return None
    if dim in {name for name, _ in sig.dims}:
        sig = bands_changed(sig, dim).drop_dims((dim,))
    return sig if dtype is None else with_dtype(sig, dtype)


def resize_spatial(sig: Any, height: int | None, width: int | None) -> Signature | None:
    """``sig`` on a grid of ``height`` x ``width`` (``None`` for unknown).

    Example:
        >>> s = Signature(dims=(("band", 3), ("y", 16), ("x", 16)))
        >>> resize_spatial(s, 4, 4).format()
        '(band=3, y=4, x=4) ?'
    """
    if not isinstance(sig, Signature) or len(sig.dims) < 2:
        return None
    (ny, _), (nx, _) = sig.dims[-2:]
    return sig.replace_dims({ny: height, nx: width})


def scale_res(sig: Any, fy: float, fx: float) -> Signature | None:
    """``sig`` with its ``res`` extra scaled by ``(fy, fx)`` (a coarser grid).

    geoarray writes ``res`` as ``"20 m"`` or ``"20x30 m"`` (x then y); one it
    cannot read is dropped rather than shown wrong.

    Example:
        >>> extras = {"crs": "EPSG:32611", "res": "20 m"}
        >>> s = Signature(dims=(("y", 8), ("x", 8)), extras=extras)
        >>> scale_res(s, 2, 2).extras["res"]
        '40 m'
    """
    if not isinstance(sig, Signature):
        return None
    extras = dict(sig.extras)
    res = extras.pop("res", None)
    parsed = _parse_res(res)
    if parsed is not None:
        (rx, ry), unit = parsed
        extras["res"] = res_label((rx * fx, ry * fy), unit)
    return replace(sig, extras=extras)


def regrid(
    sig: Any,
    height: int | None,
    width: int | None,
    *,
    crs: Any = None,
    res: Any = None,
) -> Signature | None:
    """``sig`` on a new grid: its size, and the ``crs`` / ``res`` extras.

    Args:
        sig: The input signature.
        height: Rows of the new grid, ``None`` when known only at run time.
        width: Columns, likewise.
        crs: The new CRS (anything `pyproj.CRS.from_user_input` takes);
            ``None`` keeps the input's.
        res: The new pixel size, a number or ``(x, y)``, in the CRS's units;
            ``None`` drops the input's, which no longer holds.

    Example:
        >>> extras = {"crs": "EPSG:32611", "res": "20 m"}
        >>> s = Signature(dims=(("y", 8), ("x", 8)), extras=extras)
        >>> regrid(s, None, None, crs="EPSG:4326", res=0.25).extras
        {'crs': 'EPSG:4326', 'res': '0.25°'}
    """
    out = resize_spatial(sig, height, width)
    if out is None:
        return None
    extras = dict(out.extras)
    extras.pop("res", None)
    unit: Any = _parse_res(sig.extras.get("res"))
    unit = None if unit is None else unit[1]
    if crs is not None:
        unit = pyproj.CRS.from_user_input(crs)
        extras["crs"] = crs_label(unit)
    if res is not None:
        extras["res"] = res_label(res, unit)
    return replace(out, extras=extras)


def _parse_res(res: Any) -> tuple[tuple[float, float], str] | None:
    """``((x, y), unit)`` from a `geoarray.res_label` string, else ``None``."""
    if not isinstance(res, str):
        return None
    size, _, unit = res.partition(" ")
    if size.endswith("°"):
        size, unit = size[:-1], "°"
    try:
        parts = [float(v) for v in size.split("x")]
    except ValueError:
        return None
    if len(parts) not in (1, 2):
        return None
    return (parts[0], parts[-1]), unit
