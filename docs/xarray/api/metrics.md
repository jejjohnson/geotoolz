# Metrics

`xrops.metrics` groups evaluation metrics by *scientific diagnostic
family*. Each family pairs Layer-0 xarray functions with Layer-1 `Operator`
wrappers that compose into `Sequential` pipelines and `Graph` networks.

For the design rationale, see the [validation design
doc](../design/validation.md) and the [validation API
map](../design/api/validation.md).

## Diagnostic families

| Submodule | Family | Status |
|---|---|---|
| [`metrics.pixel`](#pixel-pointwise-errors) | Pointwise scalar errors | shipped |
| [`metrics.spectral`](#spectral-power-spectrum-skill) | Power-spectrum scores, resolved scale | shipped |
| [`metrics.multiscale`](#multiscale-region-band-conditioned) | Region- and band-conditioned skill | shipped |
| [`metrics.physical`](#physical-balance-residuals) | Physical-balance / conservation residuals | shipped |
| [`metrics.masked`](#masked-coverage-aware) | Coverage-aware masked wrappers | shipped |
| [`metrics.distributional`](#distributional-distances) | Distributional distances (CRPS, Wasserstein, …) | shipped |
| `metrics.structural` | Structural / geometric similarity (SSIM, …) | partial |
| `metrics.probabilistic` | Ensemble calibration | partial |
| `metrics.object` | Event / object verification (POD, FAR, CSI, IoU, start, duration, intensity and centroid errors), and `score_events` from fields to scores in one call | done |
| `metrics.forecast` | Lead-time skill | stub |
| [`metrics.lagrangian`](#trajectories-against-drifters) | Trajectories and transport against a reference | shipped |

## Tags for evaluation

Each metric operator says what it scores and what failure it can see, as the class attributes `unit` and `lens`. The values are plain strings in the `Unit x Lens` vocabulary of pipekit-evaluate, whose `tags_of` reads them, so `MetricScorer(CRPS("t"))` is filed as a probabilistic score without being told. A pixel metric is `("field", "pointwise")`, a spectral or structural one `("field", "spectral")` or `("field", "structural")`, an ensemble score `("field", "probabilistic")`, a distance between two samples `("statistic", "probabilistic")`, a balance residual `("field", "physical")`, an instance or object metric `("event", "detection")`, and a trajectory score `("trajectory", "pointwise")` or, for the transport, `("trajectory", "physical")`. `MaskedMetric` and `EvaluateByRegion` take the tags of the metric they wrap. `DieboldMariano`, `SkillByLeadTime`, `BinnedResiduals2D`, `RegionScores` and `EndpointErrorMap` have none, because each returns a test or a table rather than one score. xrops does not import pipekit-evaluate.

!!! tip "Ergonomic re-exports"
    The Layer-1 operators are re-exported flat from the package root, and a
    dedicated `xrops.metrics.operators` module mirrors them:

    ```python
    from xrops.metrics import RMSE, MSE, MAE, NRMSE, Bias, Correlation, R2Score, PSDScore
    # equivalently:
    from xrops.metrics.operators import RMSE, PSDScore
    ```

## Pixel — pointwise errors

Per-pixel scalar error and skill: MSE, RMSE, MAE, bias, normalized RMSE
(and its skill-score form), correlation, and R².

::: xrops.metrics.operators.MSE

::: xrops.metrics.operators.RMSE

::: xrops.metrics.operators.MAE

::: xrops.metrics.operators.Bias

::: xrops.metrics.operators.NRMSE

::: xrops.metrics.operators.NRMSEScore

::: xrops.metrics.operators.Correlation

::: xrops.metrics.operators.R2Score

### Functions

::: xrops.metrics.pixel

## Spectral — power-spectrum skill

Power-spectral-density scores and the resolved-scale diagnostic (the
wavelength at which a prediction's PSD score crosses a threshold).

For maps through time, the scorecard of sea-surface-height mapping (the
shortest wavelength *and* period that a map resolves) is `psd_score` with
`psd_dims=("time", "y", "x"), isotropic=True`, a score over frequency and the
size of the wavenumber, and `resolved_scale_2d(score, space_dim="freq_r")`.
A section in `(time, lon)` misses what drifts north or south; the maps do not.

::: xrops.metrics.operators.PSDScore

::: xrops.metrics.operators.SegmentedPSDScore

::: xrops.metrics.operators.WaveletPSDScore

### Functions

::: xrops.metrics.spectral

## Multiscale — region & band conditioned

Stratify skill by geographic region or by frequency band.

::: xrops.metrics.operators.EvaluateByRegion

::: xrops.metrics.operators.RegionScores

::: xrops.metrics.operators.FrequencyBandSkill

::: xrops.metrics.operators.BandLimitedRMSE

::: xrops.metrics.operators.SkillByLeadTime

## Mapping challenges

The scores of the ocean data challenges, which compare maps of sea-surface
height. `map_scores` takes a simulated truth on the grid of the map, and
`along_track_scores` takes the passes of an altimeter that the map was not
given; `map_score_row` is the first one as plain floats, one row of a
leaderboard.

```python
from xrops.interpolate import along_track
from xrops.metrics import along_track_scores, map_scores

# maps and truth on the same days and grid, in metres
scores = map_scores(ssh_map, ssh_truth)
scores["mu"], scores["sigma"]                     # error over time: mean, spread
scores["lambda_x"], scores["lambda_t"]            # shortest scales resolved

sampled = along_track(ssh_map, track)             # the map at the altimeter's points
along_track_scores(sampled, track["ssh"])["lambda_x"]   # km
```

::: xrops.metrics.map_scores

::: xrops.metrics.map_score_row

::: xrops.metrics.along_track_scores

::: xrops.metrics.current_scores

### The error bars of a map

A map from optimal interpolation or a Gaussian process comes with an error map.
`gaussian_map_scores` says whether those error bars are honest. The noise of the
altimeter has to be given, since an honest map looks overconfident without it.

```python
from xrops.metrics import gaussian_map_scores

honesty = gaussian_map_scores(map_at_track, std_at_track, track["ssh"], noise_std=0.03)
honesty["spread_ratio"]                # 1 = the right size, below 1 = overconfident
honesty["coverage"].sel(level=0.9)     # 0.9 when honest
```

::: xrops.metrics.gaussian_map_scores

### The globe, by regime

The global challenge of 2023 scores a map against a satellite that was left out,
over all points and in six regimes that may overlap, and its currents against
drifters.

```python
from xrops.interpolate import along_track
from xrops.mask import challenge_regimes
from xrops.metrics import drifter_current_scores, effective_resolution, regime_scores

track = track.dropna("points")                    # as the challenge: no point with a gap
sampled = along_track(sla_map, track, wrap_lon="lon")   # over the date line too
sla = track["sla_unfiltered"] - track["lwe"]

regimes = challenge_regimes(distance_km, variance)      # (regime, lat, lon)
scores = regime_scores(sampled, sla, regimes, ref_variance=track["sla_unfiltered"])
scores["mu_rms"].sel(regime="all")                # the global score it publishes
scores["mu_challenge"], scores["mu"]              # its scores by regime; with one signal
effective_resolution(sampled, track["sla_unfiltered"])["lambda_x_mean"]   # km

drifter_current_scores(adt_map, drifters, regimes)["mu"]    # (component, regime)
```

DUACS scored this way, on the files of the challenge, gives its published numbers:

| | published | here |
|---|---|---|
| global, `mu_rms` | 0.684 | 0.685 |
| coastal, `mu_challenge` | 0.684 | 0.684 |
| offshore, strong | 0.941 | 0.942 |
| offshore, quiet | 0.800 | 0.801 |
| equatorial | 0.765 | 0.765 |
| Arctic | 0.667 | 0.667 |
| Antarctic | −0.415 | −0.415 |

The error is of `sla_unfiltered − lwe` but the variance of the regimes is of
`sla_unfiltered`. With the variance of the same signal the Antarctic score is
+0.212, not −0.415.

::: xrops.metrics.regime_scores

::: xrops.metrics.effective_resolution

::: xrops.metrics.drifter_current_scores

### The seams of a map joined from patches

`seam_scores` reads the variance that `geopatcher.spatial.aggregation.Variance`
gives over the patches, and a satellite; see the recipe
[Patch the globe in km](../../patcher/recipes/global-maps.md).

::: xrops.metrics.seam_scores

## Physical — balance residuals

Conservation- and balance-law residuals used as physical evaluation
diagnostics (geostrophic balance, divergence, potential-vorticity
conservation, density inversions).

The derivative-based metrics default to lon/lat in degrees with
latitude-derived Coriolis. Idealised f/β-plane model output in metres
passes the horizontal dims, the geometry and an explicit Coriolis
parameter (same `f=` forms as [`xrops.ocn`](ocn.md)):

```python
from xrops.metrics import divergence_error, geostrophic_imbalance

cart = {"dims": ("x", "y"), "geometry": "cartesian"}
geostrophic_imbalance(run, ssh_var="eta", **cart, f=(1e-4, 1.6e-11))  # 0 = balanced
divergence_error(run, **cart, reduce="rms")                           # 1/s
```

`geostrophic_imbalance` is the scale-invariant ratio
$\mathrm{rms}(f\,\hat k\times\mathbf u + g\nabla\eta)\,/\,\mathrm{rms}(f\,\hat k\times\mathbf u)$:
0 for exact geostrophy, 1 for purely inertial flow.

::: xrops.metrics.operators.GeostrophicBalanceError

::: xrops.metrics.operators.GeostrophicImbalance

::: xrops.metrics.operators.DivergenceError

::: xrops.metrics.operators.PVConservationError

::: xrops.metrics.operators.DensityInversionFraction

## Masked — coverage aware

Wrap any metric so it ignores masked / missing cells and reports coverage.

::: xrops.metrics.operators.MaskedMetric

::: xrops.metrics.operators.BinnedResiduals2D

## Distributional distances

Distance between predicted and reference distributions.

::: xrops.metrics.operators.CRPS

::: xrops.metrics.operators.ThresholdWeightedCRPS

::: xrops.metrics.operators.Wasserstein1

::: xrops.metrics.operators.EnergyDistance

## Structural & probabilistic

::: xrops.metrics.operators.SSIM

::: xrops.metrics.operators.GradientDifference

::: xrops.metrics.operators.PhaseShiftError

::: xrops.metrics.operators.EnsembleCoverage

::: xrops.metrics.operators.SpreadSkillRatio

::: xrops.metrics.operators.RankHistogram

::: xrops.metrics.operators.ReliabilityCurve

## Object / event verification

::: xrops.metrics.operators.InstanceMatcher

::: xrops.metrics.operators.InstanceF1AtIoU

::: xrops.metrics.operators.AveragePrecisionMatched

::: xrops.metrics.operators.CentroidDisplacement

::: xrops.metrics.operators.MaskIoU

### Events of `xrops.phenomena`

`score_events` detects the events of a prediction and a reference, matches them and scores them. The functions after it read the matches of [`match_objects`](phenomena.md), and each has an operator of the same name in capitals (`ProbabilityOfDetection`). See [Ocean events](https://jejjohnson.github.io/geotoolz/ocean-events/) for the method and what the scores say.

```python
from xrops.metrics.object import score_events
from xrops.phenomena import DetectMarineHeatwaves, heatwave_climatology

normal = heatwave_climatology(ref.sel(time=slice("1991", "2020")))
detect = DetectMarineHeatwaves(climatology=normal)
scores = score_events(model, ref, detect)  # a Dataset of five numbers
```

::: xrops.metrics.object.score_events

::: xrops.metrics.object.ScoreEvents

::: xrops.metrics.object.probability_of_detection

::: xrops.metrics.object.false_alarm_ratio

::: xrops.metrics.object.critical_success_index

::: xrops.metrics.object.intersection_over_union

::: xrops.metrics.object.start_error

::: xrops.metrics.object.duration_error

::: xrops.metrics.object.intensity_bias

::: xrops.metrics.object.centroid_distance

## Trajectories — against drifters

How far simulated particles end up from a reference, which can be real drifters or the particles of another run. Both are trajectory Datasets (see [Lagrangian](lagrangian.md)); particles are matched by `particle_id`, and only the times that both have count.

```python
import numpy as np
from xrops.lagrangian import advect_particles
from xrops.metrics import separation_distance, trajectory_rmse, trajectory_skill

# drifters: from xrops.lagrangian.from_gdp, all known at the first time
seeds = drifters.isel(time=[0])                       # keeps their particle_id
tracks = advect_particles(currents, seeds, u_var="uo", v_var="vo", dt="1h")

km = separation_distance(tracks, drifters) / 1e3      # (particle, time)
km.sel(time=km.time[0] + np.timedelta64(3, "D"))      # after three days
trajectory_rmse(tracks, drifters, dims="particle")    # a curve over time [m]
trajectory_skill(tracks, drifters)                    # Liu and Weisberg (2011)
```

| Question | Operator | Result |
|---|---|---|
| How far off is each particle, and when? | `SeparationDistance` | m, `(particle, time)` |
| How far off are they on average? | `TrajectoryRMSE` | m, over `dims` |
| Where do they end up? | `EndpointError` | m, `(particle)` |
| Where on the map is it worst? | `EndpointErrorMap` | m, `(horizon, lat_bin, lon_bin)` |
| How large is the error for the distance travelled? | `CumulativeSeparation`, `TrajectorySkill` | 1, `(particle)` |
| Do particles spread too fast? | `DispersionError` | m², a scalar |
| Do they stay too long somewhere? | `ResidenceTimeError` | s, `(region)` |
| Do they reach the right places? | `ConnectivityError` | 1, a scalar |

Distances are great-circle ones. `ResidenceTimeError` and `ConnectivityError` need the `lagrangian` extra, as the diagnostics they compare do; the others need none.

::: xrops.metrics.operators.ConnectivityError

::: xrops.metrics.operators.CumulativeSeparation

::: xrops.metrics.operators.DispersionError

::: xrops.metrics.operators.EndpointError

::: xrops.metrics.operators.EndpointErrorMap

::: xrops.metrics.operators.ResidenceTimeError

::: xrops.metrics.operators.SeparationDistance

::: xrops.metrics.operators.TrajectoryRMSE

::: xrops.metrics.operators.TrajectorySkill

::: xrops.metrics.connectivity_error

::: xrops.metrics.cumulative_separation

::: xrops.metrics.dispersion_error

::: xrops.metrics.endpoint_error

::: xrops.metrics.endpoint_error_map

::: xrops.metrics.residence_time_error

::: xrops.metrics.separation_distance

::: xrops.metrics.trajectory_rmse

::: xrops.metrics.trajectory_skill

### In the currents of a map

How far a buoy that moves with the current of a map drifts from the real one
released at the same place and time.

::: xrops.metrics.drifter_separation

## Forecast comparison

::: xrops.metrics.operators.DieboldMariano

::: xrops.metrics.compare_methods_by_box
