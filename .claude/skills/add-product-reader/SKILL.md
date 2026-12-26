---
name: add-product-reader
description: Add a reader for a new Earth-observation product or sensor to geotoolz-products (geoproducts) — e.g. MTG FCI, SEVIRI, VIIRS, MODIS, TROPOMI, Sentinel-3. Use when asked to read, decode, support or ingest a new satellite product, file format or provider API.
---

# Add a product reader

The subpackage layout, the `ProductReader` methods to implement and the
shared `_src/` toolkit table live in one place:
[`docs/products/product-readers.md`](../../../docs/products/product-readers.md).
Read it, plus `packages/geotoolz-products/AGENTS.md`, before writing code.
`goes/` and `himawari/` are the most complete references; `toy_sensor/` is
the minimal one.

## 1. Research, then reuse

- Find the product's format spec and an independent reference reader to
  validate against (GDAL / rasterio, the provider's own tool, published
  values). Satpy may be **read** for reference; it is never a dependency.
- Map every piece of plumbing to a row of the toolkit table before
  writing any. Object-store reads go through `geocloud.store`.
- Anything the new sensor needs that the next sensor will need too (a grid
  type, a decoder, a download pattern) goes into `_src/` **first**, with its
  own tests, then the sensor uses it. Add its row to the toolkit table.

## 2. Build the subpackage

Follow the layout on the docs page. A reader is a `geoarray.RasterSource`
and every read returns a `geoarray.GeoArray` (`packages/geotoolz-array/AGENTS.md`):

- `_read_window(window)` takes a `geoarray.PixelWindow` and returns the
  pixels as a numpy array (use `_read_boundless`);
- bands on axis `-3`;
- `_fill_value` (read as `fill_value`) set to the product's nodata,
  explicitly — never left to a default;
- band names under `attrs["band_names"]` (the base class sets them from
  `_bands`);
- `contract`, a `ProductContract` with the level of what the data holds and the
  provider's own level (a function goes in its subpackage's `CONTRACTS`), and
  `_provenance` when the file says when it was acquired, for `read_scene`;
- per-band extras (units, `wavelengths` in nm) through `_band_attrs`;
- no georeader `GeoTensor` / `GeoData` in the public API: georeader may be
  an internal engine, converting at the boundary with
  `geoarray.interop.georeader`, and a georeader object passed in is
  refused (`_src/carrier.py`).

That is what lets every geotoolz operator consume the read unchanged.
Calibrate with the file's own coefficients; document units and the
equation in the docstring. Put heavy dependencies behind a per-sensor
extra, imported lazily through `_src/extras.py`. Register the subpackage
in `geoproducts/__init__.py`.

## 3. Tests (`packages/geotoolz-products/tests/<sensor>/`)

- Build small synthetic files in a fixture module (`_<format>.py`, like
  `tests/goes/_goes_abi.py`) — no downloads in the fast tier.
- Check geolocation and calibrated values against the independent
  reference.
- Real downloads: `@pytest.mark.integration` (public data) or
  `@pytest.mark.live` (needs credentials).
- Assert that the reader is a `geoarray.RasterSource` and that
  `read_window`, `load` and `read_from_bounds` agree on the same pixels.
- Assert that the fixture's read passes `reader.contract.check(...)`.
- Coverage gate: 80 %.

## 4. Docs and checklist

- [ ] A page `docs/products/<sensor>.md` on the sensor template (see the
      docs page's "Tests and docs"), typed and shape-annotated, in the
      products part of the `toc` in `docs/myst.yml`.
- [ ] The sensor in the sensor table of `docs/products/index.md`; its
      extra in that page's extras table and in
      `packages/geotoolz-products/README.md`.
- [ ] `docs/products/api.md` has a section for the new namespace.
- [ ] `uv run poe capabilities`, then the `pre-pr-check` skill.
