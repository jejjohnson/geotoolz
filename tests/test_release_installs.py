"""A release installs by its git tag from another project."""

from __future__ import annotations

import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_the_workspace_overrides_no_dependency() -> None:
    # uv reads overrides from the project it runs in, not from what it installs:
    # one here hides a conflict that every other project then meets.
    uv = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["uv"]
    assert "override-dependencies" not in uv
