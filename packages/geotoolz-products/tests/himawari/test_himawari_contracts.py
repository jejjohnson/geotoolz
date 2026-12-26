"""What the Himawari readers say they return, against what they return (#928)."""

from __future__ import annotations

import _hsd as fx
import pytest

from geoproducts import himawari


@pytest.mark.parametrize(
    ("band", "calibration", "level"),
    [
        (13, "counts", "L0"),
        (13, "radiance", "L1"),
        (13, "brightness_temperature", "L1"),
        (3, "reflectance", "L1"),
    ],
)
def test_hsd_reads_meet_their_contract(full_disk, band, calibration, level) -> None:
    reader = himawari.Reader(full_disk(band=band), calibration=calibration)
    (contract,) = reader.contract.contracts
    assert contract.level == level
    assert not reader.contract.check(reader.load()).errors()


def test_read_scene_carries_the_satellite_and_the_time(full_disk) -> None:
    scene = himawari.Reader(full_disk()).read_scene()
    assert scene.time == fx.START
    assert scene.sensor == "AHI"
    assert "20261007T030020" in scene.scene_id
