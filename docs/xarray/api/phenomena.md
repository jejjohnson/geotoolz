# Phenomena

Events in gridded fields. A detector turns maps into a list of events, each with a
footprint, a life and an intensity, and `match_objects` pairs the events of a
prediction with those of a reference. A model can have a low RMSE and still smooth
an eddy away or end a heatwave a week early; events show it.

```python
from xrops.phenomena import DetectAnomalyObjects, EventDefinition, MatchObjects

# at least 1.5 K above the climatology, for five days, over 10,000 km²
spell = EventDefinition(
    variable="sst",
    threshold=1.5,
    baseline=sst_climatology,  # xrops.anomaly.calculate_climatology
    min_duration=5,
    min_area=1e10,
)
detect = DetectAnomalyObjects(spell)
# the same definition for both: (time, lat, lon) → events
matches = MatchObjects(threshold=0.2)(detect(ds_pred), detect(ds_ref))
```

The scores of [`xrops.metrics.object`](metrics.md) read the matches:

```python
from xrops.metrics.object import DurationError, IntensityBias, ProbabilityOfDetection

found = ProbabilityOfDetection()(matches)  # a / (a + c), over the record
late = DurationError()(matches)  # (pair,), a time; .mean() for all of them
weak = IntensityBias(variable="sst")(matches)  # (pair,), the peak, K
```

`xrops.metrics.object.score_events(ds_pred, ds_ref, detect)` detects, matches and scores
in one call. It returns the probability of detection, the false alarm ratio, the critical
success index, the median start error and the equitable threat score of the cells.

Fields are on 1-D `lat` and `lon` in degrees, and optionally `time`. A grid that goes
once around the globe has no edge at the dateline. The labels are found in memory,
so a dask input is computed.

::: xrops.phenomena
    options:
      members: false
      show_root_heading: false
      show_source: false

## Defining and detecting

::: xrops.phenomena.EventDefinition

::: xrops.phenomena.detect_anomaly_objects

::: xrops.phenomena.operators.DetectAnomalyObjects

## Eddies and fronts

```python
from xrops.phenomena import DetectEddies, DetectFronts

# ssh: (time, lat, lon) in metres, daily
eddies = DetectEddies(ssh_var="ssh", min_radius=25e3, min_lifetime="28D")(ds)
anticyclones = eddies.isel(event=(eddies["polarity"] == 1).values)
# at least 1 K in 50 km, over 200 km
fronts = DetectFronts(variable="sst", gradient_threshold=2e-5, min_length=200e3)(ds)
```

::: xrops.phenomena.detect_eddies

::: xrops.phenomena.operators.DetectEddies

::: xrops.phenomena.detect_fronts

::: xrops.phenomena.operators.DetectFronts

## Marine heatwaves

The model and the reference share the reference's climatology; with its own, a
model that is 4 K too cold would score as well as one with no bias.

```python
from xrops.metrics.object import probability_of_detection
from xrops.phenomena import DetectMarineHeatwaves, MatchObjects, heatwave_climatology

base = heatwave_climatology(ref.sel(time=slice("1991", "2020")))
detect = DetectMarineHeatwaves(climatology=base)
matches = MatchObjects()(detect(model), detect(ref))
probability_of_detection(matches)
```

::: xrops.phenomena.heatwave_climatology

::: xrops.phenomena.detect_marine_heatwaves

::: xrops.phenomena.operators.DetectMarineHeatwaves

## Labelling

::: xrops.phenomena.label_objects

::: xrops.phenomena.operators.LabelObjects

## Matching

::: xrops.phenomena.match_objects

::: xrops.phenomena.operators.MatchObjects

## Properties and counts

::: xrops.phenomena.object_properties

::: xrops.phenomena.operators.ObjectProperties

::: xrops.phenomena.contingency_table

::: xrops.phenomena.operators.ContingencyTable
