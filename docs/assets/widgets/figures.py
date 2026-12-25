"""Put the data of a page's interactive figures into its widget file.

    from figures import HEAT, put, scale
    put("ocean-events.mjs", {"data": {...}, "result": {...}})

A page draws figure "data" with an `anywidget` directive whose body is
{"figure": "data"} (see the top of any .mjs file here). `put` writes the numbers only:
the code that draws them is already in the file, so start a new page from a copy of an
existing one. Needs numpy.

A figure is a dict with one or more panels, side by side and stacked on a phone.
Moving one map moves all the maps of its figure.

  maps    kind="maps", box=[west, east, south, north], panels=[...]
          axes="lonlat" when the box is in degrees (it draws the degrees);
          km=dict(by=1, x="east", y="north") when it is in km from a corner;
          aspect=1/cos(latitude) for degrees; outline=(n, 2) coast, NaN rows between
          pieces; cut=True to draw only inside the outline (a country), False to
          cover it (the sea).
          panel: title, line, alt, scale=scale(...), layers=[...]
          layers: dict(kind="field", values=(ny, nx) south row first, x=[first, last],
                       y=[first, last], name=...)       cells=True for blocky pixels
                  dict(kind="dots", x, y, values, size=3.4, name, labels=[...],
                       edge=True)
                  dict(kind="rings", x, y, name, labels)       to point at some readings
                  dict(kind="box", edges=[west, east, south, north])
  series  kind="series", panels=[...], columns=1, height=250, linked=True for a shared
          y axis; dates=True when x is days since 1970; else say="% km", decimals=0 for
          the text that names the x position
          panel: title, line, alt, unit (of y), digits, shade=[[x0, x1, "f1"]],
                 layers=[...]
          layers: dict(kind="line", x, y, name, pen=[colour, width, dash])
                  dict(kind="band", x, low, high, name, colour=...)
                  dict(kind="points", x, y, name, style="seen", colour=...)
          Curves such as a posterior density or a correlation are series too.
  colours of the page: "f1" orange, "f2" purple, "f3" green, "f4" blue, "ink", "muted"

Every panel needs a unit, and an `alt` that says in words what the picture shows.
"""

import base64
import gzip
import json
import re
import struct
from pathlib import Path

import numpy as np


# Temperatures and other "how much": dark is low, but never as dark as the dark theme.
HEAT = [
    "#420a68",
    "#6a176e",
    "#932667",
    "#bc3754",
    "#dd513a",
    "#f37819",
    "#fca50a",
    "#f6d746",
    "#fcffa4",
]


def scale(steps, low, high, unit, extend="both"):
    """A colour scale; `extend` says which ends run on: both, min, max or neither."""
    return dict(steps=steps, low=float(low), high=float(high), unit=unit, extend=extend)


def pack(figures):
    """Compress the figures: a JSON head, then every array as 16-bit differences."""
    chunks = []

    def store(node):
        if isinstance(node, dict):
            return {key: store(value) for key, value in node.items()}
        if isinstance(node, list | tuple):
            return [store(value) for value in node]
        if isinstance(node, np.generic):
            return node.item()
        if not isinstance(node, np.ndarray):
            return node
        array = node.astype(float)
        flat = (array.T if array.shape[1:] == (2,) else array).ravel()
        good = np.isfinite(flat)
        low, high = (flat[good].min(), flat[good].max()) if good.any() else (0.0, 1.0)
        step = (high - low) / 65534 or 1.0
        if high - low < 65534 and np.allclose(flat[good], np.round(flat[good])):
            low, step = np.round(low), 1.0
        codes = np.full(flat.size, 65535)
        codes[good] = np.round((flat[good] - low) / step)
        change = np.diff(codes, prepend=0) & 65535
        start = sum(map(len, chunks))
        chunks.append(
            np.concatenate([change & 255, change >> 8]).astype(np.uint8).tobytes()
        )
        return {
            "$array": start,
            "shape": list(array.shape),
            "low": float(low),
            "step": float(step),
        }

    head = json.dumps(
        store(figures), ensure_ascii=False, separators=(",", ":")
    ).encode()
    whole = struct.pack("<I", len(head)) + head + b"".join(chunks)
    return base64.b64encode(gzip.compress(whole, 9)).decode()


def as_arrays(figures):
    """Lists of numbers inside layers become arrays, which is what the page reads."""
    for figure in figures.values():
        if "outline" in figure:
            figure["outline"] = np.asarray(figure["outline"], float)
        for panel in figure["panels"]:
            for layer in panel["layers"]:
                for key in ("x", "y", "values", "low", "high"):
                    if key in layer and not (layer["kind"] == "field" and key in "xy"):
                        layer[key] = np.asarray(layer[key], float)
    return figures


def put(path, figures):
    """Replace the data of every figure in the widget file at `path`."""
    file = Path(path)
    code, count = re.subn(
        r'^const DATA = "[^"]*";$',
        lambda _: f'const DATA = "{pack(as_arrays(figures))}";',
        file.read_text(encoding="utf-8"),
        flags=re.M,
    )
    if count != 1:
        raise ValueError(
            f"{path} needs one DATA line: copy it from another widget file"
        )
    file.write_text(code, encoding="utf-8")
    print(f"{path}: {len(figures)} figures, {len(code) // 1000} kB")
