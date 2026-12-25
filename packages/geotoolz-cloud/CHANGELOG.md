# Changelog

## [0.7.2](https://github.com/jejjohnson/geotoolz/compare/geotoolz-cloud-v0.7.1...geotoolz-cloud-v0.7.2) (2026-12-25)


### Features

* **catalog:** add files to a collection by reference with ingest_virtual ([#967](https://github.com/jejjohnson/geotoolz/issues/967)) ([c5f37d9](https://github.com/jejjohnson/geotoolz/commit/c5f37d9e42ac0b5938351d688ae8bd1c20143703)), refs [#668](https://github.com/jejjohnson/geotoolz/issues/668)
* **cloud:** geocloud.icechunk opens Icechunk repositories by URI with the stack's credentials ([#876](https://github.com/jejjohnson/geotoolz/issues/876)) ([c2bc070](https://github.com/jejjohnson/geotoolz/commit/c2bc070712f18f5219f0bb89c2f7d07e974a21ba)), refs [#860](https://github.com/jejjohnson/geotoolz/issues/860)


### Bug Fixes

* **cloud:** merge_resolver picks the rebase resolver by spec version ([#942](https://github.com/jejjohnson/geotoolz/issues/942)) ([1f96c15](https://github.com/jejjohnson/geotoolz/commit/1f96c157956ce8fc481670962320ffc3551f8206)), refs [#899](https://github.com/jejjohnson/geotoolz/issues/899)
* read network-share file uris on python 3.14 ([#923](https://github.com/jejjohnson/geotoolz/issues/923)) ([2f63fde](https://github.com/jejjohnson/geotoolz/commit/2f63fde606a60276e1a2ee26182c4c7badd1650c))

## [0.7.1](https://github.com/jejjohnson/geotoolz/compare/geotoolz-cloud-v0.7.0...geotoolz-cloud-v0.7.1) (2026-10-27)


### Features

* **cloud:** name the dims of COG and NetCDF reads ([#572](https://github.com/jejjohnson/geotoolz/issues/572)) ([68690ec](https://github.com/jejjohnson/geotoolz/commit/68690ecdb87c2ad7916e6083215c008ddd2a5644))

## [0.7.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-cloud-v0.6.0...geotoolz-cloud-v0.7.0) (2026-10-24)


### ⚠ BREAKING CHANGES

* **array:** GeoArray's dims are stored. Construction without dims is deprecated and removed in 0.4.0; geoarray.stack without dim= is deprecated; geoarray.combine is pipekit_array.combine.

### Features

* **array:** store dims and coordinates on GeoArray and register its pipekit adapter ([#546](https://github.com/jejjohnson/geotoolz/issues/546)) ([8480596](https://github.com/jejjohnson/geotoolz/commit/84805969f6e633299ef0b447a10578f6af993628))
* **array:** xarray converters with a CF spatial_ref and GeoTransform ([#551](https://github.com/jejjohnson/geotoolz/issues/551)) ([5a1ff0c](https://github.com/jejjohnson/geotoolz/commit/5a1ff0c708372856c88dd886956e214ed6f21fbf))

## [0.6.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-cloud-v0.5.0...geotoolz-cloud-v0.6.0) (2026-10-19)


### ⚠ BREAKING CHANGES

* **geotoolz:** geotoolz installs a stack whose public APIs take and return geoarray.GeoArray and geoarray.RasterSource; a georeader GeoTensor or reader is refused with a TypeError naming from_georeader / source_from_georeader.
* **cloud:** geocloud returns geoarray.GeoArray, never GeoTensor; CogSource / CogDomain / AsyncCogReader fill_value_default is fill_value; write_cog no longer accepts a GeoTensor or georeader reader.

### Features

* **cloud:** read and write geoarray.GeoArray instead of GeoTensor ([#502](https://github.com/jejjohnson/geotoolz/issues/502)) ([e04df54](https://github.com/jejjohnson/geotoolz/commit/e04df54fbfda97271b34d7ec9ccf5d7e1a68ed41))
* **geotoolz:** describe the stack on geoarray.GeoArray and require the GeoArray releases ([#507](https://github.com/jejjohnson/geotoolz/issues/507)) ([336156d](https://github.com/jejjohnson/geotoolz/commit/336156da80925020cfc2247692ba9674dc0b5cd7))

## [0.5.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-cloud-v0.4.1...geotoolz-cloud-v0.5.0) (2026-10-17)


### ⚠ BREAKING CHANGES

* `import geotoolz` no longer provides the operators. Use `import geoops` (distribution `geotoolz-ops`). `pip install geotoolz` now installs the whole stack.

### Bug Fixes

* **build:** ship a LICENSE in each package so it builds ([#491](https://github.com/jejjohnson/geotoolz/issues/491)) ([48a705a](https://github.com/jejjohnson/geotoolz/commit/48a705a382a53ec0125c52817f3b4f29353de2aa))


### Code Refactoring

* rename the operator package to geotoolz-ops (import geoops) ([#489](https://github.com/jejjohnson/geotoolz/issues/489)) ([278b8af](https://github.com/jejjohnson/geotoolz/commit/278b8afbc675b9e082ac75488200a4729da38097))

## [0.4.1](https://github.com/jejjohnson/geotoolz/compare/geotoolz-cloud-v0.4.0...geotoolz-cloud-v0.4.1) (2026-10-12)


### Bug Fixes

* **cloud:** read_netcdf derives the transform from CF x/y or lon/lat coordinates ([#469](https://github.com/jejjohnson/geotoolz/issues/469)) ([a241ed8](https://github.com/jejjohnson/geotoolz/commit/a241ed852238d541b8e7fded868d16f2713233b6))
* **cloud:** retry S3's spurious NoSuchBucket in every geocloud store call ([#471](https://github.com/jejjohnson/geotoolz/issues/471)) ([f1ffa76](https://github.com/jejjohnson/geotoolz/commit/f1ffa7697a0db7406d6b7f8f1cf2ded41328f7e3))

## [0.4.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-cloud-v0.3.0...geotoolz-cloud-v0.4.0) (2026-10-09)


### ⚠ BREAKING CHANGES

* **cloud:** geotoolz.io no longer exports select_indexes, read_indexes, fill_value_from_attrs or affine_from_geotransform (they are geocloud.hdf's, and raise ValueError rather than GeoToolzIOError). gz.io.WriteCOG takes write_cog's options (compress, level, predictor, blocksize, overviews, resampling, nodata, descriptions, tags, creation_options) instead of a rasterio profile, and needs the new geotoolz [cloud] extra; geotoolz's [hdf5] / [hdf4] / [netcdf] extras now install geotoolz-cloud with that backend. geoproducts' [goes] / [himawari] extras install geotoolz-cloud[hdf5] in place of h5py.
* **cloud:** geocatalog.staging.LocalCache and cache_key move to geocloud.cache (no alias). The default cache directory is $GEOCLOUD_CACHE, else ~/.cache/geocloud (was $GEOCATALOG_CACHE / ~/.cache/geocatalog).
* **cloud:** geotoolz-catalog drops its [fsspec] extra; remote reads need [cloud] (now geotoolz-cloud[fsspec]). Catalog storage_options are obstore store options forwarded to geocloud.store.get_obstore ({"skip_signature": True} for a public bucket), not s3fs / gcsfs options ({"anon": True}).
* **cloud:** SUPPORTED_SCHEMES still lists only remote schemes, but get_obstore no longer raises for a local path or file:// URI - it returns the pooled LocalStore.

### Features

* **cloud:** geocloud.cache — local copies of remote objects; catalog staging fetches into it ([#457](https://github.com/jejjohnson/geotoolz/issues/457)) ([f605f9b](https://github.com/jejjohnson/geotoolz/commit/f605f9be383229f4394e0f3320eb1658e6c37af1))
* **cloud:** geocloud.fs, an fsspec filesystem on the pool; the catalog reads through it ([#455](https://github.com/jejjohnson/geotoolz/issues/455)) ([951b85a](https://github.com/jejjohnson/geotoolz/commit/951b85a7938adec28d4fbc29b3923573cb0db317))
* **cloud:** geocloud.hdf — the stack's HDF5 / NetCDF / HDF4 readers; gz.io and the product readers build on it ([#458](https://github.com/jejjohnson/geotoolz/issues/458)) ([5396274](https://github.com/jejjohnson/geotoolz/commit/539627449a3901c3c17e9ace74ba1ea09d529359))
* **cloud:** serve local paths from the pool, and one public local-vs-remote rule ([#454](https://github.com/jejjohnson/geotoolz/issues/454)) ([eb994cb](https://github.com/jejjohnson/geotoolz/commit/eb994cba402ec2bb3ba30ffb70ac62850eca3ba7))

## [0.3.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-cloud-v0.2.1...geotoolz-cloud-v0.3.0) (2026-10-08)


### ⚠ BREAKING CHANGES

* geocatalog.staging.stage() needs the [cloud] extra (geotoolz-cloud) for remote URIs instead of [fsspec]. goes.aws / himawari.aws need geotoolz-cloud (the [goes] / [himawari] / [obstore] extras) and raise obstore errors (FileNotFoundError for a missing key) instead of urllib.error.URLError.

### Features

* **cloud:** add geocloud.cog.write_cog — validated COG writes, local or to a bucket ([#445](https://github.com/jejjohnson/geotoolz/issues/445)) ([562e00b](https://github.com/jejjohnson/geotoolz/commit/562e00b553acb64214343971b4c3c3e9f2b434ad))
* **cloud:** add geocloud.credentials — register credentials once per store root ([#442](https://github.com/jejjohnson/geotoolz/issues/442)) ([0bfe99a](https://github.com/jejjohnson/geotoolz/commit/0bfe99ac8fb924e195c54010c22f9c18609689f7))
* **cloud:** add geocloud.files — list, read, write, move and sign objects by uri ([#441](https://github.com/jejjohnson/geotoolz/issues/441)) ([a6a4371](https://github.com/jejjohnson/geotoolz/commit/a6a437110e30b6f5c66abcdaeffe6abbf4afd57f))


### Code Refactoring

* download through geocloud.files in catalog staging and the NOAA bucket helpers ([#443](https://github.com/jejjohnson/geotoolz/issues/443)) ([1450117](https://github.com/jejjohnson/geotoolz/commit/14501176866ff3003405cebffc45b99d7758f9a7))

## [0.2.1](https://github.com/jejjohnson/geotoolz/compare/geotoolz-cloud-v0.2.0...geotoolz-cloud-v0.2.1) (2026-10-08)


### Features

* **agents:** agent rules, contracts, capability index, recipe skills and a downstream plugin ([#436](https://github.com/jejjohnson/geotoolz/issues/436)) ([b11e390](https://github.com/jejjohnson/geotoolz/commit/b11e390c24de0d0c29d1c3ee8c1f9bb6681bbc15))

## [0.2.0](https://github.com/jejjohnson/geotoolz/compare/geotoolz-cloud-v0.1.0...geotoolz-cloud-v0.2.0) (2026-10-08)


### ⚠ BREAKING CHANGES

* **patcher:** no aliases are kept. The prefixed axis names (SpatialHann, TemporalMean, ...) and the root re-exports of axes, runners, hooks and caches are gone; geopatcher.time is geopatcher.temporal; geopatcher.objstore / geopatcher.cog become geocloud.store / geocloud.cog; geopatcher.runners / dask / jax / hooks fold into geopatcher.run and geopatcher.observe; ObstoreCogField becomes geopatcher.fields.CogField; the patcher extras obstore / obstore-cog are replaced by [cog]; and geotoolz-catalog[obstore] is removed (install geotoolz-cloud). Saved config envelopes that use the old class names must be regenerated.

### Code Refactoring

* **patcher:** organise geopatcher by task and split object storage into geotoolz-cloud ([#431](https://github.com/jejjohnson/geotoolz/issues/431)) ([a7a4d6e](https://github.com/jejjohnson/geotoolz/commit/a7a4d6e4fbec075260f8f4a9fd371a791ff13b30))
