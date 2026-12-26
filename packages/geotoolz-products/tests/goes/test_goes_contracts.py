"""What the GOES readers say they return, against what they return (#928)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
from geoarray import PixelWindow, Scene

from geoproducts import goes


pytest.importorskip("h5py")


COUNTS = np.arange(48, dtype=np.uint16).reshape(6, 8) + 100


@pytest.mark.parametrize(
    ("channel", "calibration", "level"),
    [
        (1, "counts", "L0"),
        (1, "radiance", "L1"),
        (1, "reflectance", "L1"),
        (13, "radiance", "L1"),
        (13, "brightness_temperature", "L1"),
    ],
)
def test_l1b_reads_meet_their_contract(abi_file, channel, calibration, level) -> None:
    path = abi_file(counts=COUNTS, band_id=channel)
    reader = goes.Reader(path, calibration=calibration)
    (contract,) = reader.contract.contracts
    assert (contract.level, reader.contract.provider_level) == (level, "L1b")
    assert not reader.contract.check(reader.load()).errors()


def test_quality_flags_meet_their_contract(abi_file) -> None:
    flags = goes.Reader(abi_file(counts=COUNTS, band_id=1)).quality
    assert not flags.contract.check(flags.load()).errors()


@pytest.mark.parametrize(
    ("code", "name", "units", "level"),
    [("ACHA", "HT", "m", "L2"), ("MCMIP", "CMI_C13", "K", "L1")],
)
def test_l2_files_are_placed_by_what_they_hold(
    l2_file, code, name, units, level
) -> None:
    extra = {"band_wavelength_C13": np.array([10.3])} if code == "MCMIP" else None
    variables = {name: (COUNTS, {"units": np.bytes_(units)})}
    reader = goes.L2Reader(l2_file(variables, code=code, extra=extra))
    (contract,) = reader.contract.contracts
    assert (contract.level, contract.variable.units) == (level, units)
    assert not reader.contract.check(reader.load()).errors()


def test_read_scene_carries_the_files_name_and_time(abi_file) -> None:
    reader = goes.Reader(abi_file(counts=COUNTS, band_id=13))
    scene = reader.read_scene()
    assert isinstance(scene, Scene)
    assert scene.sensor == "ABI" and scene.geometry is None
    assert scene.time == reader.start_time
    assert scene.time.tzinfo is UTC and isinstance(scene.time, datetime)
    window = PixelWindow(col_off=1, row_off=2, width=3, height=2)
    chip = reader.read_scene(window)
    np.testing.assert_array_equal(chip.data.data, reader.read_window(window).data)
    assert not reader.contract.check(scene).errors()
