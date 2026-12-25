"""Events followed from one map to the next by the overlap of their footprints."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from xrops.phenomena._src.match import one_to_one, overlaps


def follow(
    maps: Iterable[tuple[np.ndarray, np.ndarray]], area: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One label for each event through time, from the objects of each map.

    An object continues the event of the step before that it overlaps most, by
    intersection over union, among those of its polarity. The best pairs go
    first and one to one, so when an event splits, one part keeps its label and
    the other is a new event; when two merge, one of them ends.

    Args:
        maps: For each time, the objects 1 … n on (y, x), 0 for none, and the
            polarity of each object, 1 or −1.
        area: The area of each cell, (y, x).

    Returns:
        The labels 1 … N on (time, y, x), in order of appearance, and the polarity
        of each event.
    """
    tracked: list[np.ndarray] = []
    polarity: list[int] = []
    for objects, signs in maps:
        event = np.zeros(signs.size + 1, dtype=np.int32)
        if tracked:
            before, now, score = overlaps(tracked[-1], objects, area)
            same = np.asarray(polarity, dtype=int)[before] == signs[now]
            before, now = one_to_one(before[same], now[same], score[same])
            event[now + 1] = before + 1
        for new in np.flatnonzero(event[1:] == 0):
            polarity.append(int(signs[new]))
            event[new + 1] = len(polarity)
        tracked.append(event[objects])
    return np.stack(tracked), np.asarray(polarity, dtype=np.int8)
