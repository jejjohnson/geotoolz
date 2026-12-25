"""Events in gridded fields: definition, detection, labelling and matching.

A detector turns maps into a list of events, and `match_objects` pairs the events
of a prediction with those of a reference. ``xrops.metrics.object`` scores the
pairs. Fields are on 1-D ``lat`` and ``lon`` in degrees, and optionally ``time``.

**The objects Dataset** is what every detector and `label_objects` return.
``event`` numbers the events 1 … N; a property at a time is NaN where the event
is not there, so ``.max("time")`` and ``.mean("time")`` are those of its life.

==================  ===================  ====================================
Variable            Dims                 What it is
==================  ===================  ====================================
``label``           (time, lat, lon)     the event of each cell, 0 for none
``area``            (event, time)        area, m²
``centroid_lon``    (event, time)        longitude of the centroid, degrees
``centroid_lat``    (event, time)        latitude of the centroid, degrees
``intensity_max``   (event, time)        the strongest intensity; for lows, the
                                         most negative one
``intensity_mean``  (event, time)        the area-weighted mean intensity
``polarity``        (event)              1 where a larger intensity is a
                                         stronger one, −1 for lows
``start_time``      (event)              the first time
``end_time``        (event)              the last time
``duration``        (event)              end − start + one time step
==================  ===================  ====================================

``attrs["variable"]`` names what the intensity is of. `label_objects` sees a mask
only and leaves out the intensities and the polarity. Without ``time`` in the input
there is none in the output, and no start, end or duration. Detectors add variables
of their own on the same dims. Select events with ``.sel(event=…)`` or
``.isel(event=…)``: a label of an event that is not selected then counts as none.

**The matches Dataset** is what `match_objects` returns, and what the scores read.

=====================  ==================  ================================
Variable               Dims                What it is
=====================  ==================  ================================
``pred``, ``ref``      (pair)              the two events of each pair
``iou``                (pair)              their overlap, 0 to 1
``centroid_distance``  (pair)              between their centroids, m
``<property>_pred``    (event_pred, …)     each property of every predicted
                                           event, but ``label``
``<property>_ref``     (event_ref, …)      the same of the reference
=====================  ==================  ================================

An event in no pair is a false alarm on the ``pred`` side and a miss on the
``ref`` side; `contingency_table` counts them. `object_properties` adds statistics
of any field inside the events.
"""

from xrops.phenomena._src.definition import EventDefinition, detect_anomaly_objects
from xrops.phenomena._src.eddies import detect_eddies
from xrops.phenomena._src.fronts import detect_fronts
from xrops.phenomena._src.label import label_objects
from xrops.phenomena._src.match import match_objects
from xrops.phenomena._src.mhw import detect_marine_heatwaves, heatwave_climatology
from xrops.phenomena._src.properties import contingency_table, object_properties
from xrops.phenomena.operators import (
    ContingencyTable,
    DetectAnomalyObjects,
    DetectEddies,
    DetectFronts,
    DetectMarineHeatwaves,
    LabelObjects,
    MatchObjects,
    ObjectProperties,
)


__all__ = [
    "ContingencyTable",
    "DetectAnomalyObjects",
    "DetectEddies",
    "DetectFronts",
    "DetectMarineHeatwaves",
    "EventDefinition",
    "LabelObjects",
    "MatchObjects",
    "ObjectProperties",
    "contingency_table",
    "detect_anomaly_objects",
    "detect_eddies",
    "detect_fronts",
    "detect_marine_heatwaves",
    "heatwave_climatology",
    "label_objects",
    "match_objects",
    "object_properties",
]
