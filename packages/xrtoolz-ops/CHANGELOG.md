# Changelog

## [0.12.0](https://github.com/jejjohnson/geotoolz/compare/xrtoolz-ops-v0.11.1...xrtoolz-ops-v0.12.0) (2026-12-31)


### ⚠ BREAKING CHANGES

* **xrops:** the segmented spectra hold csd_real and csd_imag in place of coherence; energy_distance returns E(a, b), the square of what it returned.

### Features

* **xrops:** add cyclogeostrophic velocities from sea level ([#1059](https://github.com/jejjohnson/geotoolz/issues/1059)) ([0624f09](https://github.com/jejjohnson/geotoolz/commit/0624f099fccdc0d16c0281b84256ade474d6c0a5)), refs [#1058](https://github.com/jejjohnson/geotoolz/issues/1058)


### Bug Fixes

* **interpolate:** place refine_2d values at their own coordinates ([#1055](https://github.com/jejjohnson/geotoolz/issues/1055)) ([67f882d](https://github.com/jejjohnson/geotoolz/commit/67f882d45cc31ca297873a2eec9e0aae6d5d332b))
* **xrops:** correct regional coherence, sample pairing and energy distance ([#1057](https://github.com/jejjohnson/geotoolz/issues/1057)) ([172ad9b](https://github.com/jejjohnson/geotoolz/commit/172ad9b5916f1a527b50cccebc53a04e53592612))

## [0.11.1](https://github.com/jejjohnson/geotoolz/compare/xrtoolz-ops-v0.11.0...xrtoolz-ops-v0.11.1) (2026-12-26)


### Bug Fixes

* **deps:** install a release from another project without overrides ([#1053](https://github.com/jejjohnson/geotoolz/issues/1053)) ([4c90993](https://github.com/jejjohnson/geotoolz/commit/4c90993c580fa8f8cfe4dbc75898fcc0ffcf766d))

## [0.11.0](https://github.com/jejjohnson/geotoolz/compare/xrtoolz-ops-v0.10.0...xrtoolz-ops-v0.11.0) (2026-12-26)


### ⚠ BREAKING CHANGES

* **xrops:** the [functax] extra of xrtoolz-ops and xrtoolz is gone. Nothing behind it needs JAX any more; the base install has all of it.

### Features

* patch the globe in km and score global maps by regime ([#1040](https://github.com/jejjohnson/geotoolz/issues/1040)) ([36e30c8](https://github.com/jejjohnson/geotoolz/commit/36e30c810fb1bc971bbcfc6a90b472d12be00d31))
* **patcher:** cut boxes in km from a lon-lat grid, across the date line ([#1037](https://github.com/jejjohnson/geotoolz/issues/1037)) ([36e30c8](https://github.com/jejjohnson/geotoolz/commit/36e30c810fb1bc971bbcfc6a90b472d12be00d31))
* **xrops:** add events as objects, their labels and their matches ([#1021](https://github.com/jejjohnson/geotoolz/issues/1021)) ([d82a3f6](https://github.com/jejjohnson/geotoolz/commit/d82a3f67e272c28d60ff56ac100739758baabef3))
* **xrops:** detect eddies and fronts ([#1023](https://github.com/jejjohnson/geotoolz/issues/1023)) ([46cf520](https://github.com/jejjohnson/geotoolz/commit/46cf520d0bd43eacbb55f1c0d98a886071ef5ff0))
* **xrops:** detect marine heatwaves ([#1024](https://github.com/jejjohnson/geotoolz/issues/1024)) ([0e927bd](https://github.com/jejjohnson/geotoolz/commit/0e927bdb7bb2e2f6ac386cfae9dca928308627f7))
* **xrops:** release particles at several times in one run ([#1001](https://github.com/jejjohnson/geotoolz/issues/1001)) ([20d5c3a](https://github.com/jejjohnson/geotoolz/commit/20d5c3a42cb3cf2d4319b598a02ce8917083bc93))
* **xrops:** score a map's error bars against observations ([#1041](https://github.com/jejjohnson/geotoolz/issues/1041)) ([866ea33](https://github.com/jejjohnson/geotoolz/commit/866ea33efd915ff6ce623703defb1dff4c375397)), refs [#994](https://github.com/jejjohnson/geotoolz/issues/994)
* **xrops:** score global maps by regime, against drifters and at seams ([#1038](https://github.com/jejjohnson/geotoolz/issues/1038)) ([36e30c8](https://github.com/jejjohnson/geotoolz/commit/36e30c810fb1bc971bbcfc6a90b472d12be00d31))
* **xrops:** score matched events and add object properties ([#1022](https://github.com/jejjohnson/geotoolz/issues/1022)) ([ea9fe2a](https://github.com/jejjohnson/geotoolz/commit/ea9fe2a34123ed264c00b98d487c99467eafd31c))
* **xrops:** score sea-level maps the way the mapping challenges do ([#1009](https://github.com/jejjohnson/geotoolz/issues/1009)) ([e13f4ad](https://github.com/jejjohnson/geotoolz/commit/e13f4ad5bc9b4a748a958de8f0bbc706b6c0260a)), refs [#988](https://github.com/jejjohnson/geotoolz/issues/988) [#989](https://github.com/jejjohnson/geotoolz/issues/989) [#990](https://github.com/jejjohnson/geotoolz/issues/990) [#991](https://github.com/jejjohnson/geotoolz/issues/991) [#992](https://github.com/jejjohnson/geotoolz/issues/992) [#993](https://github.com/jejjohnson/geotoolz/issues/993)
* **xrops:** score the events of two products in one call ([#1032](https://github.com/jejjohnson/geotoolz/issues/1032)) ([ad7e440](https://github.com/jejjohnson/geotoolz/commit/ad7e4409f705af4b2eda3e94223f226ebf291821))


### Bug Fixes

* **xrops:** declare bottleneck, which fillnan_temporal needs for max_gap ([#1029](https://github.com/jejjohnson/geotoolz/issues/1029)) ([2a0fb21](https://github.com/jejjohnson/geotoolz/commit/2a0fb21b0ac4008aeefede28438d6e8548ca1d15))
* **xrops:** make the identity of sampling operators see their coordinates ([#1036](https://github.com/jejjohnson/geotoolz/issues/1036)) ([b37d4c2](https://github.com/jejjohnson/geotoolz/commit/b37d4c282e56520873e63912f7e7ecc2e48d8cd6))


### Performance Improvements

* **xrops:** release the buoys of drifter_separation together ([#1011](https://github.com/jejjohnson/geotoolz/issues/1011)) ([083f7f0](https://github.com/jejjohnson/geotoolz/commit/083f7f0412dea89282b1dda781b04ba29f5b0650)), refs [#1000](https://github.com/jejjohnson/geotoolz/issues/1000)
* **xrops:** time regions with tracerax's region_time ([#1020](https://github.com/jejjohnson/geotoolz/issues/1020)) ([17d8117](https://github.com/jejjohnson/geotoolz/commit/17d81174e0a3b9692e28212a2b76f36fa9c984aa))


### Code Refactoring

* **xrops:** weigh scattered neighbours on SciPy, without JAX ([#1018](https://github.com/jejjohnson/geotoolz/issues/1018)) ([1f4ab13](https://github.com/jejjohnson/geotoolz/commit/1f4ab13178163d45f36acf8e39dac26af03f7d1a))

## [0.10.0](https://github.com/jejjohnson/geotoolz/compare/xrtoolz-ops-v0.9.0...xrtoolz-ops-v0.10.0) (2026-12-25)


### ⚠ BREAKING CHANGES

* **products:** the distribution xrtoolz-products and the import xrproducts are gone, with no alias. A provider's names are in its subpackage (xrproducts.CDSSource is geoproducts.cds.CDSSource) and the shared ones in geoproducts; the extras keep their names on geotoolz-products. The cache moves from ~/.cache/xrproducts and XRPRODUCTS_CACHE to ~/.cache/geoproducts and GEOPRODUCTS_CACHE, so cached files are downloaded again once.
* **contracts:** `xrproducts.types` is gone and `xrproducts` no longer re-exports its names: import them from `geocontracts` (`Request`, `Station` and `StationCollection` stay in `xrproducts`). The functions of `xrops.cf` are in `geocontracts.cf`; its operators stay. `xrops.ocn.validate_ssh` and `validate_velocity` are gone: use `ValidateSSH` and `ValidateVelocity`, which now write the registry's attributes, so the standard names become `sea_surface_height_above_geoid`, `eastward_sea_water_velocity` and `northward_sea_water_velocity`.

### Features

* **contracts:** add geotoolz-contracts, the types readers and operators share ([#953](https://github.com/jejjohnson/geotoolz/issues/953)) ([829e5ab](https://github.com/jejjohnson/geotoolz/commit/829e5ab28c6156093bb18ce6cc39ffaf4b20aa36))
* **ops:** display hooks for carriers, fitted operators and docs ([#957](https://github.com/jejjohnson/geotoolz/issues/957)) ([f74b797](https://github.com/jejjohnson/geotoolz/commit/f74b797feef32aa61f522dc2af075ae0ac878d44)), refs [#939](https://github.com/jejjohnson/geotoolz/issues/939)
* **products:** fold xrproducts into geoproducts ([#956](https://github.com/jejjohnson/geotoolz/issues/956)) ([ea7da29](https://github.com/jejjohnson/geotoolz/commit/ea7da29a4b26a96df90f87abdd5c23804af695fd))
* **products:** read ERA5 surface stresses and heat fluxes, monthly means included ([#962](https://github.com/jejjohnson/geotoolz/issues/962)) ([edbca2a](https://github.com/jejjohnson/geotoolz/commit/edbca2aa72ff6dcfd2215c341eae957f20766742)), refs [#731](https://github.com/jejjohnson/geotoolz/issues/731)
* **xrops:** add f_beta_plane and mercator_local_grid ([#946](https://github.com/jejjohnson/geotoolz/issues/946)) ([07c93ef](https://github.com/jejjohnson/geotoolz/commit/07c93efe5b1ce895080444c329b3376cd3b48ad1))
* **xrops:** add Laplacian, Divergence and Curl operators to xrops.grad ([#944](https://github.com/jejjohnson/geotoolz/issues/944)) ([589585d](https://github.com/jejjohnson/geotoolz/commit/589585dc86915277aebdc1b4bc9ea2b9eb8aae6a))
* **xrops:** add particle advection and transport diagnostics over tracerax ([#949](https://github.com/jejjohnson/geotoolz/issues/949)) ([f8cf168](https://github.com/jejjohnson/geotoolz/commit/f8cf1684364d85df58cc424178ab86694ac0f48e))
* **xrops:** add potential temperature, column water and moisture transport to xrops.atm ([#947](https://github.com/jejjohnson/geotoolz/issues/947)) ([07232f0](https://github.com/jejjohnson/geotoolz/commit/07232f0fa8aab242cc1aadfe9f0f34bcd99cf833))
* **xrops:** add relative humidity, saturation vapour pressure and equivalent potential temperature to xrops.atm ([#950](https://github.com/jejjohnson/geotoolz/issues/950)) ([09d21b1](https://github.com/jejjohnson/geotoolz/commit/09d21b18d3335dbd35fe546cac31c63c4c8cca85))
* **xrops:** add relaxation weights from the coast, open sides and observations ([#969](https://github.com/jejjohnson/geotoolz/issues/969)) ([87dc359](https://github.com/jejjohnson/geotoolz/commit/87dc3592ab0fa3febb6b9bed735e3f7c47326dae)), refs [#735](https://github.com/jejjohnson/geotoolz/issues/735)
* **xrops:** add the trajectory schema and particle seeding ([#948](https://github.com/jejjohnson/geotoolz/issues/948)) ([0cda7d7](https://github.com/jejjohnson/geotoolz/commit/0cda7d717b8869b02e2fe84b57c18a928aa506b0))
* **xrops:** build, check and read a basin bundle ([#965](https://github.com/jejjohnson/geotoolz/issues/965)) ([8ddb0f9](https://github.com/jejjohnson/geotoolz/commit/8ddb0f9918ce61ad4fe56f25c27c3dc2caa68621)), refs [#734](https://github.com/jejjohnson/geotoolz/issues/734)
* **xrops:** derive a clean ocean mask and a matching depth from a bathymetry ([#960](https://github.com/jejjohnson/geotoolz/issues/960)) ([2702f9e](https://github.com/jejjohnson/geotoolz/commit/2702f9e3075a75eadb88ba220f20bc0b1c26c872)), refs [#732](https://github.com/jejjohnson/geotoolz/issues/732)
* **xrops:** read GDP and Copernicus drifters as trajectory Datasets ([#997](https://github.com/jejjohnson/geotoolz/issues/997)) ([be77ec5](https://github.com/jejjohnson/geotoolz/commit/be77ec595122997dfadf92866f2135e49fe3a943)), refs [#701](https://github.com/jejjohnson/geotoolz/issues/701)
* **xrops:** score maps through time over frequency and wavenumber with psd_score ([#951](https://github.com/jejjohnson/geotoolz/issues/951)) ([105117f](https://github.com/jejjohnson/geotoolz/commit/105117fed761872aac3357468735549fde7c5c35))
* **xrops:** score trajectories against drifters or another run ([#998](https://github.com/jejjohnson/geotoolz/issues/998)) ([893b984](https://github.com/jejjohnson/geotoolz/commit/893b9844ba97079385361b3b1b0a3103d2495a98)), refs [#700](https://github.com/jejjohnson/geotoolz/issues/700)
* **xrops:** take cell widths from CF bounds in grid_metrics_from_coords ([#945](https://github.com/jejjohnson/geotoolz/issues/945)) ([906715d](https://github.com/jejjohnson/geotoolz/commit/906715d2263fc9754de41de7b10fc2ab7c649b19))


### Bug Fixes

* **geom:** difference two samples with the edge stencils ([#609](https://github.com/jejjohnson/geotoolz/issues/609)) ([#973](https://github.com/jejjohnson/geotoolz/issues/973)) ([02d426d](https://github.com/jejjohnson/geotoolz/commit/02d426d086897063af5b8b58f9362963c272c2d0))
* **xrops:** leave detached islands out of the 2-d resolved scale ([#982](https://github.com/jejjohnson/geotoolz/issues/982)) ([61fffee](https://github.com/jejjohnson/geotoolz/commit/61fffeec33e716c2aeb898793daac39f37e0d33b))
* **xrops:** solve uneven derivatives on the coordinate's own distances ([#750](https://github.com/jejjohnson/geotoolz/issues/750)) ([#974](https://github.com/jejjohnson/geotoolz/issues/974)) ([2ba82fd](https://github.com/jejjohnson/geotoolz/commit/2ba82fdf2b61276939717135554a33116e1ca896))

## [0.9.0](https://github.com/jejjohnson/geotoolz/compare/xrtoolz-ops-v0.8.0...xrtoolz-ops-v0.9.0) (2026-12-02)


### ⚠ BREAKING CHANGES

* **xrops:** xrops.wavelets.morlet2_ft is removed; the 2-D Morlet transform is functax.transform.cwt_2d, which cwt2 calls.

### Features

* **xrops:** object scores call diagnostix's contingency table ([#841](https://github.com/jejjohnson/geotoolz/issues/841)) ([3981178](https://github.com/jejjohnson/geotoolz/commit/39811780798bfc7db2715df7efcc51937f8fd22a))


### Code Refactoring

* **xrops:** the wavelets call functax.transform ([#843](https://github.com/jejjohnson/geotoolz/issues/843)) ([e51288f](https://github.com/jejjohnson/geotoolz/commit/e51288fda523d4db7cfb2d5c6b68a74e47036bd6))

## [0.8.0](https://github.com/jejjohnson/geotoolz/compare/xrtoolz-ops-v0.7.3...xrtoolz-ops-v0.8.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* **xrops:** xrops.metrics.rank_methods is removed; ranking methods is pipekit-evaluate's EvaluationReport.rank (pipekit-evaluate 0.4.1).

### Features

* **xrops:** a ThresholdWeightedCRPS operator over diagnostix's twCRPS ([#828](https://github.com/jejjohnson/geotoolz/issues/828)) ([473ea91](https://github.com/jejjohnson/geotoolz/commit/473ea91409e8eb364eb78d2b63990430e62d6161))


### Bug Fixes

* **deps:** pipekit at pipekit-evaluate-v0.4.1, with diagnostix v0.0.11 and the releases on it ([#831](https://github.com/jejjohnson/geotoolz/issues/831)) ([3412c86](https://github.com/jejjohnson/geotoolz/commit/3412c86df93ec91e00a4569d8a9bf18d691a7d4f))


### Code Refactoring

* **xrops:** metrics call diagnostix for the moved formulas; rank_methods leaves ([#830](https://github.com/jejjohnson/geotoolz/issues/830)) ([7af7299](https://github.com/jejjohnson/geotoolz/commit/7af7299b96a7d0b2a9b8fc93f2561af95309b496))

## [0.7.3](https://github.com/jejjohnson/geotoolz/compare/xrtoolz-ops-v0.7.2...xrtoolz-ops-v0.7.3) (2026-12-01)


### Features

* **xrops:** metric operators declare their unit and lens for pipekit-evaluate ([#822](https://github.com/jejjohnson/geotoolz/issues/822)) ([c557b8e](https://github.com/jejjohnson/geotoolz/commit/c557b8e34c568241d85a8f879bd7e6ee66bec750)), closes [#821](https://github.com/jejjohnson/geotoolz/issues/821)

## [0.7.2](https://github.com/jejjohnson/geotoolz/compare/xrtoolz-ops-v0.7.1...xrtoolz-ops-v0.7.2) (2026-11-26)


### Bug Fixes

* **deps:** geotoolz imports the areas of pipekit-ops 0.4.0 and pipekit-train 0.3.0 ([#819](https://github.com/jejjohnson/geotoolz/issues/819)) ([2223b6c](https://github.com/jejjohnson/geotoolz/commit/2223b6c92669275b1ddc19ded418c2c9731879c5))

## [0.7.1](https://github.com/jejjohnson/geotoolz/compare/xrtoolz-ops-v0.7.0...xrtoolz-ops-v0.7.1) (2026-11-25)


### Bug Fixes

* **deps:** pipekit-array 0.2.0 and its areas ([#816](https://github.com/jejjohnson/geotoolz/issues/816)) ([52c0583](https://github.com/jejjohnson/geotoolz/commit/52c0583b26701e4054fc027c1ec0c74c06e17af9))

## [0.7.0](https://github.com/jejjohnson/geotoolz/compare/xrtoolz-ops-v0.6.0...xrtoolz-ops-v0.7.0) (2026-11-25)


### ⚠ BREAKING CHANGES

* **xrops:** spectral, physical and Diebold–Mariano metrics call diagnostix.skill ([#814](https://github.com/jejjohnson/geotoolz/issues/814))
* **xrops:** pixel and ensemble metrics call diagnostix.skill ([#813](https://github.com/jejjohnson/geotoolz/issues/813))
* **xrops:** the Torrence–Compo and 2-D Morlet wavelets call diagnostix.spectra ([#809](https://github.com/jejjohnson/geotoolz/issues/809))
* **xrops:** eof calls diagnostix.eofs, with weights and land ([#808](https://github.com/jejjohnson/geotoolz/issues/808))
* **xrops:** spectra, fluxes and shapes call diagnostix.spectra, and xrft goes ([#807](https://github.com/jejjohnson/geotoolz/issues/807))
* **xrops:** budgets call diagnostix.budgets, and boundary_flux is the flux through a boundary ([#806](https://github.com/jejjohnson/geotoolz/issues/806))
* **xrops:** climatologies have one slot per calendar date, and the smoothing is centred ([#805](https://github.com/jejjohnson/geotoolz/issues/805))
* **xrops:** ocn's and atm's column diagnostics call diagnostix.columns ([#803](https://github.com/jejjohnson/geotoolz/issues/803))

### Features

* **xrops:** budgets call diagnostix.budgets, and boundary_flux is the flux through a boundary ([#806](https://github.com/jejjohnson/geotoolz/issues/806)) ([65d04d9](https://github.com/jejjohnson/geotoolz/commit/65d04d987c55371f34f06c5993f686847ea0ba83))
* **xrops:** eof calls diagnostix.eofs, with weights and land ([#808](https://github.com/jejjohnson/geotoolz/issues/808)) ([a30fb26](https://github.com/jejjohnson/geotoolz/commit/a30fb26c4b7b7041a589f6b7dff499d72301ff2f))
* **xrops:** spectra, fluxes and shapes call diagnostix.spectra, and xrft goes ([#807](https://github.com/jejjohnson/geotoolz/issues/807)) ([bed49c6](https://github.com/jejjohnson/geotoolz/commit/bed49c6370528e5e89e48c89d9cbf51f6dc1d032))


### Bug Fixes

* **xrops:** a diagnostic does not have the units of its input ([#811](https://github.com/jejjohnson/geotoolz/issues/811)) ([a0e31ca](https://github.com/jejjohnson/geotoolz/commit/a0e31ca42b2f911a1961ada32e76d3f83f66b41a))
* **xrops:** climatologies have one slot per calendar date, and the smoothing is centred ([#805](https://github.com/jejjohnson/geotoolz/issues/805)) ([2b0e8b1](https://github.com/jejjohnson/geotoolz/commit/2b0e8b144043d0130931cfe97b2fac464a527834))
* **xrops:** ocn's and atm's column diagnostics call diagnostix.columns ([#803](https://github.com/jejjohnson/geotoolz/issues/803)) ([2804109](https://github.com/jejjohnson/geotoolz/commit/28041097c915c1e3f8f292bbb33fbba5f866082d))
* **xrops:** ocn's horizontal diagnostics call gridax and diagnostix, with the sphere's curvature terms ([#802](https://github.com/jejjohnson/geotoolz/issues/802)) ([030e333](https://github.com/jejjohnson/geotoolz/commit/030e33378daa88649c8f229e5c772c51fd4b88a8))
* **xrops:** pixel and ensemble metrics call diagnostix.skill ([#813](https://github.com/jejjohnson/geotoolz/issues/813)) ([d7b29ff](https://github.com/jejjohnson/geotoolz/commit/d7b29ff8c11fe1b788b301372d184f99e0a49d9d))
* **xrops:** spectral, physical and Diebold–Mariano metrics call diagnostix.skill ([#814](https://github.com/jejjohnson/geotoolz/issues/814)) ([fcb9506](https://github.com/jejjohnson/geotoolz/commit/fcb95062d68f141ee50a667298c66bf4436dd77c))
* **xrops:** the Torrence–Compo and 2-D Morlet wavelets call diagnostix.spectra ([#809](https://github.com/jejjohnson/geotoolz/issues/809)) ([f49ece3](https://github.com/jejjohnson/geotoolz/commit/f49ece3792092e8e65459f38127959fe008a28b4))

## [0.6.0](https://github.com/jejjohnson/geotoolz/compare/xrtoolz-ops-v0.5.1...xrtoolz-ops-v0.6.0) (2026-11-24)


### ⚠ BREAKING CHANGES

* **array:** carriers join NumPy and JAX, on pipekit's backend rule and guard ([#778](https://github.com/jejjohnson/geotoolz/issues/778))

### Bug Fixes

* **xrops:** geophysix takes the DataArrays itself, so the elementwise wrapper goes ([#781](https://github.com/jejjohnson/geotoolz/issues/781)) ([a02cebc](https://github.com/jejjohnson/geotoolz/commit/a02cebcbf1e57ff205507b8bd0f9687f6fc4184c))


### Code Refactoring

* **array:** carriers join NumPy and JAX, on pipekit's backend rule and guard ([#778](https://github.com/jejjohnson/geotoolz/issues/778)) ([f120d74](https://github.com/jejjohnson/geotoolz/commit/f120d749fe51968c3102dc3727ea687d22c4c8b8))

## [0.5.1](https://github.com/jejjohnson/xrtoolz/compare/xrtoolz-ops-v0.5.0...xrtoolz-ops-v0.5.1) (2026-11-12)


### Features

* **interpolate:** run the gap fills and IDW on functax plans ([#401](https://github.com/jejjohnson/xrtoolz/issues/401)) ([d81a2e8](https://github.com/jejjohnson/xrtoolz/commit/d81a2e8ae91fdf9cf34024604e4120b5a1c21125))

## [0.5.0](https://github.com/jejjohnson/xrtoolz/compare/xrtoolz-ops-v0.4.0...xrtoolz-ops-v0.5.0) (2026-10-30)


### ⚠ BREAKING CHANGES

* **xrops:** xrops.geo is gone, with no shim (PL-Q5): import from xrops.geom, xrops.mask, xrops.anomaly, xrops.extremes, xrops.wavelets or xrops.cf; xrops.geo.Reduce is xrops.utils.ReduceDims and FillNaN is xrops.interpolate.FillNaN.

### Features

* **xrops:** declared backends and the lane rules on every xrops operator ([#390](https://github.com/jejjohnson/xrtoolz/issues/390)) ([266dfbf](https://github.com/jejjohnson/xrtoolz/commit/266dfbfdaed7c279e455f7b1b391eaa2dd2136ee))
* **xrops:** xrops.lift, a geoops geometry operator per item over a cube ([#389](https://github.com/jejjohnson/xrtoolz/issues/389)) ([57151e3](https://github.com/jejjohnson/xrtoolz/commit/57151e313e4f6add4ae455a690a67e01df8513e1))


### Bug Fixes

* **xrops:** an unknown input signature passes through every operator ([#386](https://github.com/jejjohnson/xrtoolz/issues/386)) ([41bc514](https://github.com/jejjohnson/xrtoolz/commit/41bc514f8c8cb9c38895da58584e725f0f99489e))


### Code Refactoring

* **xrops:** split xrops.geo into geom, mask, anomaly, extremes, wavelets and cf ([#387](https://github.com/jejjohnson/xrtoolz/issues/387)) ([c23740b](https://github.com/jejjohnson/xrtoolz/commit/c23740ba3bd750c70dfa79bfc034a7803aa4e317))

## [0.4.0](https://github.com/jejjohnson/xrtoolz/compare/xrtoolz-ops-v0.3.0...xrtoolz-ops-v0.4.0) (2026-10-30)


### ⚠ BREAKING CHANGES

* the xrtoolz-grad (xrgrad) distribution is gone, with no shim (PL-Q5): use from xrops import grad.
* **xrops:** the xrtoolz-core distribution and the xrcore import are gone, with no shim (PL-Q5): use from xrops import Operator and from pipekit import Signature.

### Features

* **xrops:** lazy xrops.grad on dask, per chunk with stencil halos ([#383](https://github.com/jejjohnson/xrtoolz/issues/383)) ([e835d77](https://github.com/jejjohnson/xrtoolz/commit/e835d771d81052fb693401c2d41af66a746a1371))
* **xrops:** xrops.grad on geoops's difference kernels, with Gradient and Difference ([#381](https://github.com/jejjohnson/xrtoolz/issues/381)) ([3223e82](https://github.com/jejjohnson/xrtoolz/commit/3223e828090de98d5c3b5838363bcd13ccb9e098))


### Code Refactoring

* delete xrtoolz-grad; xrops.grad is the calculus ([#382](https://github.com/jejjohnson/xrtoolz/issues/382)) ([82f6fa7](https://github.com/jejjohnson/xrtoolz/commit/82f6fa78faf510fde4cd8a389dd97b529645a4fe))
* **xrops:** fold xrcore into xrops._src and delete xrtoolz-core ([#380](https://github.com/jejjohnson/xrtoolz/issues/380)) ([756fc30](https://github.com/jejjohnson/xrtoolz/commit/756fc3074317737e8546ffa08890d7565aee3aa0))

## [0.3.0](https://github.com/jejjohnson/xrtoolz/compare/xrtoolz-ops-v0.2.0...xrtoolz-ops-v0.3.0) (2026-10-29)


### ⚠ BREAKING CHANGES

* **xrops:** knn regridding, kde_to_grid, xrops.learn and the decomposition presets need pip install 'xrtoolz-ops[sklearn]'.
* the xrtoolz-einx (xreinx) and xrtoolz-sklearn (xrsklearn) distributions are gone, with no shim (PL-Q5).
* **xrops:** the presets take sample_dims= (one dim or several) instead of sample_dim=, and name a new output dim with feature_dim. xrtoolz-ops no longer depends on xrtoolz-einx or xrtoolz-sklearn.

### Features

* **xrops:** xrops.learn and pack_dataset on pipekit-array's shared bridges ([#375](https://github.com/jejjohnson/xrtoolz/issues/375)) ([9c61801](https://github.com/jejjohnson/xrtoolz/commit/9c6180191af592b6a9dc5e7418a51435c73b0119))


### Code Refactoring

* delete xrtoolz-einx and xrtoolz-sklearn ([#376](https://github.com/jejjohnson/xrtoolz/issues/376)) ([6b51221](https://github.com/jejjohnson/xrtoolz/commit/6b51221771b2975cdeb019e5637e5f5ef4922539))
* **xrops:** a light base install without einx or scikit-learn ([#377](https://github.com/jejjohnson/xrtoolz/issues/377)) ([2b9bd37](https://github.com/jejjohnson/xrtoolz/commit/2b9bd37f7d7e2edb4b9d451b9e20ae6e4aa271a2))

## [0.2.0](https://github.com/jejjohnson/xrtoolz/compare/xrtoolz-ops-v0.1.0...xrtoolz-ops-v0.2.0) (2026-10-29)


### ⚠ BREAKING CHANGES

* **products:** install xrtoolz-products and import xrproducts; xrreader no longer exists, and the cache env var is XRPRODUCTS_CACHE.

### Code Refactoring

* **products:** rename xrtoolz-reader to xrtoolz-products (import xrproducts) ([#372](https://github.com/jejjohnson/xrtoolz/issues/372)) ([b1e642d](https://github.com/jejjohnson/xrtoolz/commit/b1e642d27ea6a42d0dc661634f993814f38a613b))

## 0.1.0 (2026-10-29)


### ⚠ BREAKING CHANGES

* **xrops:** import the operators from xrops (pip install xrtoolz-ops); xrtoolz.* paths, xrtoolz.Operator/Signature/Sequential and the calc, einx, signature and geo metric/encoder shims are gone.

### Code Refactoring

* **xrops:** create xrtoolz-ops (import xrops) and a code-free xrtoolz umbrella ([#368](https://github.com/jejjohnson/xrtoolz/issues/368)) ([d654087](https://github.com/jejjohnson/xrtoolz/commit/d654087aa6aeec67683930b8c98c492ed1e67083))

## Changelog
