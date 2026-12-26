"""CF-metadata-aware validators for downloaded / in-memory data.

Validators are cheap checks that verify an :class:`xarray.DataArray`, an
:class:`xarray.Dataset` or a geoarray carrier (``GeoArray``, ``GeoSwath``,
``GeoPoints``) matches a :class:`Variable` description. A carrier is read by
its ``attrs``, ``data`` and ``fill_value``, so geoarray is never imported:

- presence of the variable
- CF attribute agreement (``standard_name``, ``units``)
- value range inside :attr:`Variable.valid_range`
- dtype agreement with :attr:`Variable.dtype`

Failures surface as a :class:`ValidationReport` — a list of
:class:`Issue` records — rather than exceptions, so callers can decide
whether to warn, raise, or autofix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np

from geocontracts._src.variable import Variable, resolve


if TYPE_CHECKING:
    import xarray as xr


class Severity(StrEnum):
    """Two-level severity for validation issues."""

    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class Issue:
    """Single validation finding."""

    variable: str
    severity: Severity
    code: str
    message: str


@dataclass
class ValidationReport:
    """Aggregate validation result with convenience accessors."""

    issues: list[Issue] = field(default_factory=list)

    def add(self, issue: Issue) -> None:
        self.issues.append(issue)

    @property
    def ok(self) -> bool:
        return not any(i.severity is Severity.ERROR for i in self.issues)

    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity is Severity.ERROR]

    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity is Severity.WARNING]

    def raise_if_errors(self) -> None:
        """Raise :class:`ValueError` if any error-level issues are present."""
        errs = self.errors()
        if errs:
            lines = [f"[{i.code}] {i.variable}: {i.message}" for i in errs]
            raise ValueError("Validation failed:\n  " + "\n  ".join(lines))


def _finite_range(da: Any) -> tuple[float, float] | None:
    """``(min, max)`` over the entries that hold data; ``None`` if none do.

    NaN, infinities and the nodata value are left out. The nodata value is a
    carrier's ``fill_value``, which its xarray form keeps in ``attrs``.
    """
    fill = getattr(da, "fill_value", None)
    if fill is None:
        fill = da.attrs.get("fill_value")
    has_fill = fill is not None and not (isinstance(fill, float) and math.isnan(fill))
    if not hasattr(da, "where"):  # a geoarray carrier
        values = np.asarray(da.data)
        kept = np.isfinite(values) & (values != fill if has_fill else True)
        values = values[kept]
        return (float(values.min()), float(values.max())) if values.size else None
    kept = np.isfinite(da) & (da != fill) if has_fill else np.isfinite(da)
    finite_vals = da.where(kept)
    # Reduce once, eagerly. `.item()` is not implemented for dask arrays, and
    # lazily opened reader output is routinely dask-backed, so compute the
    # three reductions together rather than scalarizing a lazy 0-d DataArray.
    counted, lo, hi = finite_vals.count(), finite_vals.min(), finite_vals.max()
    if counted.chunks is not None:  # dask-backed
        counted, lo, hi = (v.compute() for v in (counted, lo, hi))
    return (float(lo.values), float(hi.values)) if int(counted.values) else None


def validate_variable(
    da: Any,
    variable: str | Variable,
    *,
    check_range: bool = True,
    check_units: bool = True,
    check_standard_name: bool = True,
    check_dtype: bool = False,
) -> ValidationReport:
    """Validate one array against a :class:`Variable`.

    Args:
        da: Array under test: an :class:`xarray.DataArray` or a geoarray
            carrier.
        variable: Either a :class:`Variable` or a name looked up in
            :data:`geocontracts.REGISTRY`.
        check_range: If ``True`` and the variable defines ``valid_range``,
            flag finite values falling outside as errors.
        check_units: Compare ``da.attrs["units"]``, one string or one per
            band, to the canonical units. Missing ``units`` is a warning;
            mismatch is an error.
        check_standard_name: Compare ``da.attrs["standard_name"]`` to
            the canonical standard name. Missing is a warning; mismatch
            is an error.
        check_dtype: Require ``da.dtype == variable.dtype`` (opt-in).

    Returns:
        A :class:`ValidationReport` aggregating all findings.
    """
    var = resolve(variable)
    report = ValidationReport()

    if check_standard_name and var.standard_name is not None:
        attr = da.attrs.get("standard_name")
        if attr is None:
            report.add(
                Issue(
                    variable=var.name,
                    severity=Severity.WARNING,
                    code="missing_standard_name",
                    message=f"no standard_name; expected {var.standard_name!r}",
                )
            )
        elif attr != var.standard_name:
            report.add(
                Issue(
                    variable=var.name,
                    severity=Severity.ERROR,
                    code="wrong_standard_name",
                    message=f"standard_name={attr!r}, expected {var.standard_name!r}",
                )
            )

    if check_units and var.units is not None:
        attr = da.attrs.get("units")
        # a carrier may hold its units once per band
        if isinstance(attr, tuple | list) and len(set(attr)) == 1:
            attr = attr[0]
        if attr is None:
            report.add(
                Issue(
                    variable=var.name,
                    severity=Severity.WARNING,
                    code="missing_units",
                    message=f"no units; expected {var.units!r}",
                )
            )
        elif attr != var.units:
            report.add(
                Issue(
                    variable=var.name,
                    severity=Severity.ERROR,
                    code="wrong_units",
                    message=f"units={attr!r}, expected {var.units!r}",
                )
            )

    if check_range and var.valid_range is not None:
        lo, hi = var.valid_range
        found = _finite_range(da)
        if found is not None and (found[0] < lo or found[1] > hi):
            report.add(
                Issue(
                    variable=var.name,
                    severity=Severity.ERROR,
                    code="out_of_range",
                    message=(
                        f"values in [{found[0]:.3g}, {found[1]:.3g}] fall outside "
                        f"valid_range [{lo}, {hi}]"
                    ),
                )
            )

    if check_dtype and var.dtype is not None and str(da.dtype) != var.dtype:
        report.add(
            Issue(
                variable=var.name,
                severity=Severity.ERROR,
                code="wrong_dtype",
                message=f"dtype={da.dtype}, expected {var.dtype}",
            )
        )

    return report


def validate_dataset(
    ds: xr.Dataset,
    variables: list[str | Variable],
    **kwargs: bool,
) -> ValidationReport:
    """Validate multiple variables in a dataset.

    Missing variables are reported as errors; present ones are checked
    via :func:`validate_variable`. Keyword arguments are forwarded.
    """
    report = ValidationReport()
    for spec in variables:
        var = resolve(spec)
        if var.name not in ds.data_vars:
            report.add(
                Issue(
                    variable=var.name,
                    severity=Severity.ERROR,
                    code="missing_variable",
                    message=(
                        f"{var.name!r} not in dataset; have {sorted(ds.data_vars)}"
                    ),
                )
            )
            continue
        sub = validate_variable(ds[var.name], var, **kwargs)
        report.issues.extend(sub.issues)
    return report


def apply_cf_attrs(
    da: xr.DataArray,
    variable: str | Variable,
    *,
    overwrite: bool = False,
) -> xr.DataArray:
    """Stamp CF attributes from ``variable`` onto ``da``.

    By default, existing attrs are kept. Set ``overwrite=True`` to
    replace them with the canonical values from the registry.
    """
    var = resolve(variable)
    # Shallow copy: we only mutate ``attrs`` below, so there's no reason
    # to duplicate the underlying array buffer.
    out = da.copy(deep=False)
    for k, v in var.cf_attrs().items():
        if overwrite or k not in out.attrs:
            out.attrs[k] = v
    return out
