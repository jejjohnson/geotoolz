"""The checks that read the docs and every package at once (scripts/)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.docs
@pytest.mark.parametrize(
    ("script", "arguments"),
    [
        # docs/capabilities.md matches the public names of the code, and no two
        # packages export one bare name for different objects
        ("capabilities.py", ["--check"]),
        # every Python example in the docs, notebooks and READMEs parses and
        # names only stack objects that exist
        ("check_docs.py", []),
        # the operator families of geoops and xrops keep the same names
        ("family_parity.py", ["--check"]),
    ],
    ids=["capabilities", "docs-examples", "family-parity"],
)
def test_repository_check(script: str, arguments: list[str]) -> None:
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr
