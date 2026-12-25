# Ocean events

> {span .role-verb}`Find` the {span .role-noun}`events` in two sets of {span .role-noun}`ocean maps` with one {span .role-model}`detector that remembers what is normal`, {span .role-verb}`pair` them {span .role-adverb}`by overlap`, and {span .role-verb}`score` what was found, missed and made up.

The colours say what each word is: a {span .role-noun}`noun` is what the method acts on, a {span .role-verb}`verb` is what is done, an {span .role-adverb}`adverb` is how, and can be swapped, and a {span .role-model}`noun phrase` holds state between calls.

We usually compare two ocean products cell by cell, with one average error in °C or cm. That number says little about whether both products saw the same heatwave or the same eddy. So here we turn each product into a list of events first, and then we compare the lists.

:::{tip} ELI5 · did both satellites see the same heatwave?
Imagine two people watching the Gulf Stream from two satellites, where one of them often has clouds in the way. Comparing them pixel by pixel tells us their **average difference**. Asking each one to write down every heatwave (where, when, how strong) and then comparing the two notebooks tells us **what one of them missed**.
:::

## The data

We want to know whether a satellite product with cloud gaps still shows the marine heatwaves of 2023 and 2024 in the Gulf Stream region. A warm patch on one map could just be summer.

OSTIA fills every gap by blending satellites with buoys and ships. ODYSSEA keeps only what satellites saw that day. Both are maps of the foundation temperature, which leaves out the daily warming of the skin.

:::::{figure}
:label: fig-ocean-events-data
```{anywidget} ../../assets/widgets/ocean-events.mjs
:css: ../../assets/widgets/figures.css
{"figure": "data"}
```

Sea surface temperature on 24 July 2023, at 0.1°. Point at a map or tap it to read both. The warm Gulf Stream water is in both maps, and the blank parts of the sea on the right are mostly clouds.
:::::

| Fact | Value |
|---|---|
| Region | 30 to 45°N, 70 to 50°W |
| Days scored, T | 488 (June 2023 to September 2024) |
| Grid used for the events (means of 0.05° and 0.1° cells) | 0.5° |
| Sea cells on it | 1,167 |
| Share of sea cells ODYSSEA sees on a day | 38 % |
| ODYSSEA minus OSTIA, mean and spread | −0.08 and 0.34 °C |
| Years behind the normal (OSTIA, 1991 to 2020) | 30 |

Both come from the Copernicus Marine Service: [OSTIA, reprocessed](https://data.marine.copernicus.eu/product/SST_GLO_SST_L4_REP_OBSERVATIONS_010_011), and ODYSSEA, the reprocessed multi-sensor product (`cmems_obs-sst_glo_phy_my_l3s_P1D-m`). They share satellites, so this is not an independent check. The [heatwave notebook](../notebooks/validation_v5_phenomena.ipynb) loads both and computes the scores below.

## When to reach for it

| | Good fit | Poor fit |
|---|---|---|
| **Data** | Daily maps on one grid: satellite temperature, altimeter sea level, reanalyses, forecasts, learned reconstructions | Along-track altimetry, single moorings, monthly means (eddies move too far between maps) |
| **Question** | Does this product show the right heatwaves, in the right place, at the right time? | How large is the error in °C? An RMSE is simpler and does that well |

## The pieces

We treat reading and regridding the maps as given.

### The nouns: what it acts on

**The maps** are daily fields on latitude and longitude, $x(\mathbf{s}, t)$, blank where nothing was seen. **The events** are a table with one row per event: when it started and ended, its area, centre and strength on each day, and a map of which cells belong to it. The table has the same layout for heatwaves, eddies and fronts.

### The verbs: what is done

**Find.** Which cells and days belong to an event? For a heatwave, [`detect_marine_heatwaves`](xref:api#xrops.phenomena.detect_marine_heatwaves) follows [Hobday et al. (2016)](https://doi.org/10.1016/j.pocean.2015.12.014): five days or more above the 90th percentile of that calendar day, with breaks of up to two days bridged. [`detect_eddies`](xref:api#xrops.phenomena.detect_eddies) takes the largest closed sea-level contour around a high or a low, and [`detect_fronts`](xref:api#xrops.phenomena.detect_fronts) takes the cells with a steep gradient.

**Pair.** Which event in one list is the same as which event in the other? [`match_objects`](xref:api#xrops.phenomena.match_objects) gives each event at most one partner. With $P$ and $R$ the cells and days of the two events, the overlap is

$$
\mathrm{IoU}(P, R) = \frac{\vert P \cap R \vert}{\vert P \cup R \vert} \in [0, 1]
$$

**Score.** How good is the list? We count pairs, misses and false alarms with the scores of [`xrops.metrics.object`](https://jejjohnson.github.io/geotoolz/reference/xarray/api/metrics/). For heatwaves we also score the days, and here luck matters: about one day in ten is above a 90th percentile by definition. With $a$ hits, $b$ false alarms, $c$ misses and $n$ cells and days in total, the equitable threat score takes the lucky hits $a_r$ away:

$$
\mathrm{ETS} = \frac{a - a_r}{a + b + c - a_r}, \qquad a_r = \frac{(a + b)(a + c)}{n}
$$

It is 1 for a perfect product and 0 for a random one.

### The adverbs: how, and what you can swap

**How to pair.** `"iou"` pairs by overlap, which suits large, slow events such as heatwaves. `"centroid"` pairs by the distance between centres, which suits small events that are a little out of place. The question stays the same, but the numbers move, so state which one was used.

### The noun phrases: what holds state between calls

**`DetectMarineHeatwaves`** is a detector that remembers what is normal. Its state is the mean and the threshold of each calendar day in each cell, built once by [`heatwave_climatology`](xref:api#xrops.phenomena.heatwave_climatology) from 30 years of the reference. Both products must share it. With its own normal, a product that is 1 °C too warm hides its error in its own threshold.

## Back to the sentence

The method is four moves:

1. **Learn the normal**: 30 years of the reference to one threshold per calendar day.
2. **Find**: two sets of maps to two lists of events.
3. **Pair**: the lists, by overlap or by distance.
4. **Score**: events, start dates, and days beyond luck.

## The contract

Seen from outside, the method is one function: two sets of maps and a detector go in, and a handful of scores comes out. `score_events` is not in `xrops`: you write it from library calls, and its body is under [Calling it](#ocean-events-calling-it). In the comments, `today` marks a call that a library has now, and `user` a function that you write.

:::{note} Symbols in the code
:class: dropdown

| Symbol | Meaning | Shape |
|---|---|---|
| x, x_ref | temperature of the product and of the reference, °C | T × N_lat × N_lon |
| m | 1 where the satellite saw the sea, 0 elsewhere | T × N_lat × N_lon |
| μ_d, y_thr | mean and threshold of calendar day d, °C | 366 × N_lat × N_lon |
| P_i, R_j | the cells and days of event i of the product, and j of the reference | sets |
| E, E_ref | the two lists of events, {P_i} and {R_j} | N_P and N_R events |
| N_hit | number of pairs | scalar |
| t_P, t_R | first days of the two events of a pair | N_hit |
| a, b, c, a_r | area-weighted hits, false alarms, misses and lucky hits, over seen cells and days | scalars |
| w | weight of a cell, cos of its latitude φ | T × N_lat × N_lon |
:::

```python
from collections.abc import Callable
from dataclasses import dataclass

import xarray as xr
from jaxtyping import Bool, Float

from xrops import phenomena

# Shapes: T days; N_lat × N_lon cells; N_P, N_R events; N_hit pairs

# Types
# x ∈ ℝ^(T×N_lat×N_lon)
SSTMaps = Float[xr.DataArray, "time lat lon"]
# m ∈ {0, 1}^(T×N_lat×N_lon)
SeenMask = Bool[xr.DataArray, "time lat lon"]
# E = {P_1, …, P_N_P}, each with its dates, area, centre and strength
Events = xr.Dataset


# Input
# x(s, t), the product to score, °C
maps: SSTMaps
# x_ref(s, t), on the same grid and days, °C
maps_ref: SSTMaps
# m(s, t) = 1 where the satellite saw the sea
seen: SeenMask
# today (xrops)
# x ↦ {P_i}: x(s, t) > y_thr(s, d(t)) for 5 days or more
detect: Callable[[xr.Dataset], Events] = phenomena.DetectMarineHeatwaves(
    climatology=normal
)


# Parameters
# score of a pair: IoU(P_i, R_j), or the distance of the centres, the adverb
method: str = "iou"
# a pair needs IoU ≥ 0.1, or a distance ≤ threshold in metres
threshold: float = 0.1


# Output
@dataclass
class EventScores:
    # POD = N_hit / N_R
    found: float
    # FAR = 1 - N_hit / N_P
    false_alarms: float
    # CSI = N_hit / (N_P + N_R - N_hit)
    success: float
    # median over the pairs of t_P - t_R, days
    start_error: float
    # ETS = (a - a_r) / (a + b + c - a_r), on seen cells and days
    day_score: float


# Function
# user
# (x, x_ref, m) → {P_i}, {R_j} → N_hit pairs → scores
score_events: Callable[
    # inputs: maps, maps_ref, seen, detect
    # parameters: method, threshold
    [SSTMaps, SSTMaps, SeenMask, Callable[[xr.Dataset], Events], str, float],
    # output: POD, FAR, CSI, start error, ETS
    EventScores,
] = ...


# Use
# user
# (x, x_ref, m) → (POD, FAR, CSI, start error, ETS)
scores: EventScores = score_events(
    maps, maps_ref, seen, detect, method, threshold
)
```

| | |
|---|---|
| **Takes** | Two daily products on the same grid and days, in the unit of the normal; a mask of what was really seen |
| **Gives** | Five numbers. Keep the lists of events too, since a map of the misses says more than any of the five |
| **Needs** | One normal for both products, and maps one day apart. A missing day ends a heatwave, so gaps break long events into short ones |
| **Promises** | A product scored against itself gets POD 1, FAR 0, start error 0 and ETS 1. Each event has at most one partner |
| **Does not promise** | That the reference is the truth, or that two scores compare across regions, grids or smallest areas |
| **Costs** | Grows with cells × days in the detector. Pairing and scoring are small next to it |

(ocean-events-calling-it)=
## Calling it

Build the normal once from the reference, put it in the detector, and make the one call. `method` swaps the adverb. To score eddies instead, pass `DetectEddies` and sea-level maps named `ssh`; the pairing and event scores stay as they are, while the day score is meant for heatwaves.

```python
from xrops import phenomena

# Shapes: T days; N_lat × N_lon cells; 366 calendar days

# today (xrops)
# μ_d = mean, y_thr = 90th percentile, over days d ± 5 of 1991 to 2020
# (10,958, N_lat, N_lon) → 2 × (366, N_lat, N_lon)
normal = phenomena.heatwave_climatology(archive.to_dataset())

# today (xrops)
# x ↦ {P_i}, each at least 10,000 km² on its largest day
detect = phenomena.DetectMarineHeatwaves(climatology=normal, min_area=1e10)

# user
# (x, x_ref, m) → (POD, FAR, CSI, start error, ETS)
scores = score_events(maps, maps_ref, seen, detect, method="iou")
```

:::{note} The body of the function, in library calls
:class: dropdown

```python
import numpy as np
from diagnostix import skill

from xrops import phenomena
from xrops.metrics import object as object_scores

# Shapes: T days; N_lat × N_lon cells; N_P, N_R events; N_hit pairs
def score_events(
    maps: SSTMaps,
    maps_ref: SSTMaps,
    seen: SeenMask,
    detect: Callable[[xr.Dataset], Events],
    method: str = "iou",
    threshold: float = 0.1,
) -> EventScores:
    # today (xrops)
    # E = {P_i}
    events = detect(maps.to_dataset())
    # today (xrops)
    # E_ref = {R_j}
    events_ref = detect(maps_ref.to_dataset())

    # today (xrops)
    # pairs (i, j), the largest IoU(P_i, R_j) first, one partner each
    matches = phenomena.match_objects(
        events, events_ref, method=method, threshold=threshold
    )

    # t_P
    # (N_P,) → (N_hit,)
    starts = events["start_time"].sel(event=matches["pred"])
    # t_R
    # (N_R,) → (N_hit,)
    starts_ref = events_ref["start_time"].sel(event=matches["ref"])
    # t_P - t_R, days
    # → (N_hit,)
    start_errors = (starts.values - starts_ref.values) / np.timedelta64(1, "D")

    # w = cos φ
    # (N_lat,) → (T, N_lat, N_lon)
    cell_weights = np.cos(np.deg2rad(maps_ref["lat"])).broadcast_like(maps_ref)
    # today (diagnostix)
    # a, b, c, d = sums of w m over hits, false alarms, misses, neither
    table = skill.contingency_table(
        (events["label"] > 0).values,
        (events_ref["label"] > 0).values,
        weights=cell_weights.values,
        valid=seen.values,
    )
    return EventScores(
        # today (xrops)
        # N_hit / N_R
        found=float(object_scores.probability_of_detection(matches)),
        # today (xrops)
        # 1 - N_hit / N_P
        false_alarms=float(object_scores.false_alarm_ratio(matches)),
        # today (xrops)
        # N_hit / (N_P + N_R - N_hit)
        success=float(object_scores.critical_success_index(matches)),
        # median of t_P - t_R
        start_error=float(np.median(start_errors)),
        # today (diagnostix)
        # (a - a_r) / (a + b + c - a_r)
        day_score=float(skill.equitable_threat_score(table)),
    )
```
:::

## What it gives

**ODYSSEA finds the large heatwaves and loses most of the small ones.** We built the normal from OSTIA, looked for heatwaves in both products with it, and scored ODYSSEA after filling its gaps of up to 2 days. OSTIA has 66 heatwaves of 10,000 km² or more. ODYSSEA finds 20 of them (30 %), but all 5 that reached 100,000 km² are among the 20. Its paired events start 5.5 days late in the median. Counted in days, where it saw the sea, its score beyond luck is 0.63.

:::::{figure}
:label: fig-ocean-events-result
```{anywidget} ../../assets/widgets/ocean-events.mjs
:css: ../../assets/widgets/figures.css
{"figure": "result"}
```

Departure from the normal inside heatwaves on 24 July 2023; the rest is left blank. On that day 38 % of the sea is in a heatwave in OSTIA and 23 % in ODYSSEA. Point at the same place in both.
:::::

Most of its false alarms are not made up. Of the 39 events in its list without a partner, 32 overlap an OSTIA heatwave that already has one: the gaps cut one long heatwave into pieces, and only one piece gets the partner.

:::::{figure}
:label: fig-ocean-events-gaps
```{anywidget} ../../assets/widgets/ocean-events.mjs
:css: ../../assets/widgets/figures.css
{"figure": "gaps"}
```

Scores of ODYSSEA against the longest gap that is filled in time by a straight line before looking for heatwaves. With no filling at all, ODYSSEA finds 8 % of the events. Filling longer gaps helps up to about a week, and then the event scores stop improving.
:::::

### What these numbers say about the Gulf Stream region

The normal is the only thing learned from the data, and the other settings are the definition's own.

:::::{figure}
:label: fig-ocean-events-cell
```{anywidget} ../../assets/widgets/ocean-events.mjs
:css: ../../assets/widgets/figures.css
{"figure": "settings"}
```

One cell at 33.25°N, 60.25°W. Shaded: OSTIA's heatwaves there. The dots are the days ODYSSEA saw.
:::::

- **Threshold above the normal: 1.15 °C [0.73 to 3.05].** Median and 90 % range over cells and calendar days. In the calm water near Bermuda about 1 °C is already unusual. Along the Gulf Stream it takes 2 °C or more, since the meanders move the front back and forth there.
- **Days in a heatwave: 60 of 488, or 12 %, in the median cell.** The definition gives fewer than 10 % of days in an average year from 1991 to 2020, so these two summers were warm.
- **Longest event: 139 days, 1.7 million km² at its largest.** It runs from 15 May 2024 to the end of the record. Heatwaves that touch count as one, so an event lasts far longer than the heatwave of any one cell.

## The budget

The unit of work is **one detector run over the record**. A score takes two of them, one per product, plus the normal, which is built once and kept. Sizes are in cell-days: cells on the map times days.

| Largest problem | Memory, per million cell-days | Time for 10,000 cells, 1 year | In 1 hour | In 12 hours | 16 GB holds | 64 GB holds |
|---|--:|--:|--:|--:|--:|--:|
| Building the normal, 30 years | 0.02 GB | ≈ 80 s | ≈ 5 billion | ≈ 60 billion | ≈ 0.5 billion | ≈ 2 billion |
| Heatwaves | 0.05 GB | ≈ 0.5 s | ≈ 26 billion | ≈ 310 billion | ≈ 0.25 billion | ≈ 1 billion |
| Eddies | 0.06 GB | ≈ 4 s | ≈ 3 billion | ≈ 36 billion | ≈ 0.2 billion | ≈ 0.8 billion |
| Fronts | 0.09 GB | ≈ 0.8 s | ≈ 16 billion | ≈ 200 billion | ≈ 0.14 billion | ≈ 0.5 billion |

Numbers with ≈ are extrapolated from three measured sizes each (0.1 to 18 million cell-days, on one 2.1 GHz Xeon core and artificial maps), where the time grew in proportion to the size. A quarter of the memory is left free. Not measured: the download, which took about 6 minutes for 34 years of this box, and real sea-level maps.

**The ceiling.** Memory runs out long before time. One year of global quarter-degree maps is 0.4 billion cell-days, which needs about 20 GB for heatwaves, but only one minute. So twice the memory buys twice the problem. The normal treats each cell on its own, so we can build it in bands of latitude. The events cannot be cut like that, since one can cross the cut.

**The floor.** The normal needs years. On artificial temperature with a known threshold, 5 years behind the normal gave a day score of 0.48 (9.4 % of days flagged, against a true 6.5 %), 10 years 0.60 and 30 years 0.74. So use 30 years where we have them.

## One method, three kinds of event

The three versions differ only in what counts as an event.

| Kind | What an event is | Needs | Suits | Run on real maps |
|---|---|---|---|---|
| Heatwaves | 5 days above the 90th percentile of the day | Daily temperature, 30 years for the normal | Fisheries, reefs, reconstructions | [this region](../notebooks/validation_v5_phenomena.ipynb), 66 events in OSTIA |
| Eddies | Largest closed contour around a high or a low | Sea-level anomaly maps | SWOT and altimeter mapping, forecasts | not yet |
| Fronts | Cells with a steep gradient | Temperature, salinity or density | Is the Gulf Stream front in its place? | not yet |

## Every piece in one table

| Piece | Role | Kind | Used by |
|---|---|---|---|
| `SSTMaps`, `SeenMask` | {span .role-noun}`noun` | array types | the detectors, the day score |
| `Events` | {span .role-noun}`noun` | Dataset | pairing and scoring |
| `heatwave_climatology` | setup | function | `DetectMarineHeatwaves` |
| `detect_marine_heatwaves`, `detect_eddies`, `detect_fronts` | {span .role-verb}`verb` | functions | the detectors |
| `match_objects` | {span .role-verb}`verb` | function | `score_events` |
| `probability_of_detection`, `false_alarm_ratio`, `critical_success_index` | {span .role-verb}`verb` | functions, on events | `score_events` |
| `equitable_threat_score` | {span .role-verb}`verb` | function, on days (from diagnostix) | `score_events` |
| `"iou"`, `"centroid"` | {span .role-adverb}`adverb` | options of `method` | `match_objects`; state which one |
| `DetectMarineHeatwaves`, `DetectEddies` | {span .role-model}`noun phrase` | classes | `score_events`; one for both products |
| `score_events` | the sentence | function | the caller |

## Where to go next

- **See it run**: [heatwaves as events](../notebooks/validation_v5_phenomena.ipynb), the notebook behind the numbers above.
- **Look up an argument**: the [`xrops.phenomena` reference](https://jejjohnson.github.io/geotoolz/reference/xarray/api/phenomena/).
- **Start from the problem**: the [ocean problems in geoknowledge](https://github.com/jejjohnson/geoknowledge/tree/main/kb/domain/geoscience/ocean/sentences).
- **Read the definitions**: heatwaves in [Hobday et al. (2016)](https://doi.org/10.1016/j.pocean.2015.12.014), eddies in [Chelton et al. (2011)](https://doi.org/10.1016/j.pocean.2011.01.002).
