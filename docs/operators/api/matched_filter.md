# Matched filter (moved)

The matched filter moved to radtrax in [geotoolz#482](https://github.com/jejjohnson/geotoolz/issues/482): `MatchedFilter`, `ColumnEnhancement`, the background estimators (`EstimateMean`, `EstimateCovEmpirical`, `EstimateCovShrunk`, `EstimateCovLowRank`, `GMMClusterBackground`, `AdaptiveWindowBackground`, `StreamingBackground`), the target builders and the detection operators are in `radtrax.geo`. Install them with `pip install "radtrax[geo]"`.

Importing `geoops.matched_filter` raises an `ImportError` that names the new home. geoops cannot re-export it, because radtrax depends on geoops.

See the [radtrax](https://github.com/jejjohnson/radtrax) documentation.
