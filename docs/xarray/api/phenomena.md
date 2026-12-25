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

## Labelling

::: xrops.phenomena.label_objects

::: xrops.phenomena.operators.LabelObjects

## Matching

::: xrops.phenomena.match_objects

::: xrops.phenomena.operators.MatchObjects
