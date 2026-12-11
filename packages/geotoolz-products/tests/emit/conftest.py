"""The synthetic EMIT granule fixture (built by `_emit_granule.write_granule`)."""

from __future__ import annotations

from pathlib import Path

import pytest
from _emit_granule import Granule, write_granule


@pytest.fixture
def granule(tmp_path: Path) -> Granule:
    """A RAD, LOC and OBS file of 3 bands on a 4 × 5 swath, in ``tmp_path``."""
    return write_granule(tmp_path)
