"""Pytest plugin: in CI, a skipped test fails the run.

CI installs every extra, so a test that skips there lost its optional dependency
or its ``importorskip`` is broken, and nobody would notice. The lanes of
``[tool.geostack.ci]`` in the root ``pyproject.toml`` that allow no skips load it
with ``-p pytest_no_skips``. The validation tier is left out: its tests may need
credentials.
"""

from __future__ import annotations

import os

import pytest


ACTIVE = os.environ.get("CI") == "true" and os.environ.get("CI_TIER") != "validation"

_skipped: list[str] = []


def _record(report: pytest.TestReport | pytest.CollectReport) -> None:
    if ACTIVE and report.skipped and not hasattr(report, "wasxfail"):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else ""
        _skipped.append(f"{report.nodeid}: {reason}")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Remember a test that skipped, but not one that is expected to fail."""
    _record(report)


def pytest_collectreport(report: pytest.CollectReport) -> None:
    """Remember a module that skipped as a whole."""
    _record(report)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Fail a run that passed with skips."""
    if _skipped and session.exitstatus in {
        pytest.ExitCode.OK,
        pytest.ExitCode.NO_TESTS_COLLECTED,
    }:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Name the skipped tests."""
    if _skipped:
        terminalreporter.section("skipped, and this lane allows no skips")
        for line in _skipped:
            terminalreporter.write_line(line)
