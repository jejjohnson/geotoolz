"""Climate Data Store (CDS) adapter built on ``cdsapi``.

The underlying client is imported lazily so ``geoproducts`` can be
imported without the optional ``cdsapi`` dependency.
"""

from __future__ import annotations

import calendar
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

from geocontracts import (
    BBox,
    DepthRange,
    PressureLevels,
    TimeRange,
    Variable,
    apply_cf_attrs,
)
from geocontracts.cf import rename_variables

from geoproducts._src.archive import DatasetInfo, DataSource
from geoproducts._src.extras import require
from geoproducts.cds._src.catalog import CDS_DATASETS
from geoproducts.cds._src.credentials import CDSCredentials, load_cds
from geoproducts.cds._src.profiles import resolve_profile


if TYPE_CHECKING:
    import xarray as xr


class CDSSource(DataSource):
    """Adapter around the ``cdsapi`` Python client.

    Args:
        credentials: Explicit :class:`CDSCredentials`. When ``None``,
            credentials are resolved from env vars / ``~/.cdsapirc``.
        client: Optional pre-built ``cdsapi.Client`` (or test double).
        format: CDS output format. When ``None`` (default) the family
            profile picks — ``"netcdf"`` for reanalyses, ``"zip"`` for
            in-situ. Override with ``"grib"`` / ``"netcdf"`` / ``"zip"``
            to force a format for every request from this source.
        product_type: Default ``product_type`` form entry when the
            dataset's profile admits it (reanalysis datasets; ignored
            for in-situ). ``"reanalysis"`` means the monthly averages for the
            monthly-mean datasets.
    """

    source_id = "cds"

    def __init__(
        self,
        credentials: CDSCredentials | None = None,
        client: Any | None = None,
        format: str | None = None,
        product_type: str | None = "reanalysis",
    ) -> None:
        self.credentials = credentials or load_cds()
        self._client = client
        self.format = format
        self.product_type = product_type

    # ---- client handling --------------------------------------------------

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import cdsapi
        except ImportError as exc:  # pragma: no cover - defensive
            raise ImportError(
                "CDSSource requires the 'cdsapi' package. "
                "Install with: pip install 'geotoolz-products[cds]'"
            ) from exc
        kwargs: dict[str, str] = {}
        if self.credentials is not None:
            kwargs["url"] = self.credentials.url
            kwargs["key"] = self.credentials.key
        self._client = cdsapi.Client(**kwargs)
        return self._client

    # ---- DataSource API ---------------------------------------------------

    def list_datasets(self) -> list[DatasetInfo]:
        return list(CDS_DATASETS.values())

    def describe(self, dataset_id: str) -> DatasetInfo:
        if dataset_id in CDS_DATASETS:
            return CDS_DATASETS[dataset_id]
        return DatasetInfo(
            dataset_id=dataset_id,
            source=self.source_id,
            title=dataset_id,
        )

    def download(
        self,
        dataset_id: str,
        output: Path,
        *,
        variables: list[str | Variable] | None = None,
        bbox: BBox | None = None,
        time: TimeRange | None = None,
        depth: DepthRange | None = None,
        levels: PressureLevels | None = None,
        **extras: Any,
    ) -> Path:
        """Retrieve a dataset to ``output`` via ``cdsapi.Client.retrieve``."""
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        form = self._build_form(
            dataset_id=dataset_id,
            variables=variables,
            bbox=bbox,
            time=time,
            levels=levels,
            extras=extras,
        )
        self._get_client().retrieve(dataset_id, form, str(output))
        return output

    def open(
        self,
        dataset_id: str,
        *,
        variables: list[str | Variable] | None = None,
        bbox: BBox | None = None,
        time: TimeRange | None = None,
        depth: DepthRange | None = None,
        levels: PressureLevels | None = None,
        **extras: Any,
    ) -> xr.Dataset:
        """Download then open the resulting file with ``xarray.open_dataset``.

        CDS has no native lazy access path, so this always materialises
        a local file (under the request cache) before handing back an
        ``xr.Dataset``. Both the cache file suffix and the xarray engine
        follow :attr:`format`, so reconfiguring to ``"grib"`` remains
        consistent end-to-end.

        The surface stresses and mean heat fluxes of ERA5 come back under
        their registry names (``tau_x``, ``msnlwrf``, ...) with CF
        attributes, whichever name the file has for them.
        """
        from geoproducts._src.cache import cache_path

        request = {
            "dataset_id": dataset_id,
            # Source-level form options change the bytes CDS returns, so they
            # must be part of the cache key — otherwise a source configured
            # with a different product_type/format would reuse a stale file.
            "product_type": self.product_type,
            "format": self.format,
            "variables": [v if isinstance(v, str) else v.name for v in variables or []],
            "bbox": bbox.__dict__ if bbox else None,
            "time": {
                "start": time.start.isoformat(),
                "end": time.end.isoformat(),
                "freq": time.freq,
            }
            if time is not None
            else None,
            "levels": levels.levels if levels else None,
            "extras": extras,
        }
        # Same format-resolution order as ``_build_form``. Respect the
        # profile's ``format_key`` (``format`` vs ``data_format``) and
        # treat ``None`` as "not provided" so a stale kwarg can't blank
        # the resolved format out.
        profile = resolve_profile(dataset_id)
        candidate = extras.get(profile.format_key) or extras.get("format")
        resolved_format = (
            candidate
            if isinstance(candidate, str) and candidate
            else (self.format or profile.format_default)
        )
        # Fail fast before the (potentially long, CDS-queued) download
        # when the output format isn't xarray-readable — use
        # ``CDSInsituArchive`` or ``download()`` for those.
        if resolved_format.lower() in {"zip", "csv"}:
            raise ValueError(
                f"CDS dataset {dataset_id!r} returns a {resolved_format} "
                "bundle, not an xarray-readable file. Use CDSInsituArchive "
                "or download() directly and parse the result yourself."
            )
        # before the download, which can wait hours in the CDS queue
        xr = require("xarray", "geoproducts.cds", "cds")
        suffix = _suffix_for_format(resolved_format)
        path = cache_path(self.source_id, dataset_id, request, suffix=suffix)
        if not path.exists():
            self.download(
                dataset_id,
                path,
                variables=variables,
                bbox=bbox,
                time=time,
                depth=depth,
                levels=levels,
                **extras,
            )
        engine = _engine_for_format(resolved_format)
        try:
            ds = (
                xr.open_dataset(path, engine=engine)
                if engine
                else xr.open_dataset(path)
            )
        except (ImportError, ValueError) as exc:
            # cfgrib is not in the `cds` extra — it drags in the ecCodes
            # binaries and the CDS profiles default to NetCDF. Point at
            # the extra that provides it rather than at xarray's
            # "unrecognized engine" wording.
            if engine == "cfgrib":
                raise ImportError(
                    f"Reading {resolved_format} output requires the 'cfgrib' "
                    "backend (and the ecCodes binaries it wraps). Install "
                    "with: pip install 'geotoolz-products[grib]'"
                ) from exc
            raise
        # CDS may over-fetch (year/month/day cartesian); trim to the window.
        ds = _name_surface_fluxes(_trim_to_time(ds, time))
        return _stamp_registry_attrs(ds, self.describe(dataset_id).variables)

    # ---- payload construction --------------------------------------------

    def _build_form(
        self,
        *,
        dataset_id: str,
        variables: list[str | Variable] | None,
        bbox: BBox | None,
        time: TimeRange | None,
        levels: PressureLevels | None,
        extras: dict[str, Any],
    ) -> dict[str, Any]:
        """Shape the ``cdsapi`` form for ``dataset_id`` per its profile.

        Priority for ``format`` / ``product_type`` / fixed defaults:
        caller-supplied ``extras`` > source-level override > profile default.
        The profile's ``format_key`` ("format" for reanalysis,
        "data_format" for in-situ) determines which field name the
        output format goes under.
        """
        profile = resolve_profile(dataset_id)
        # Work on a copy — tests assert the outer extras dict isn't mutated.
        extras = dict(extras)
        form: dict[str, Any] = {}

        # Start with profile-fixed baseline (e.g. {"version": "2_0_0"}).
        # Extras override on the same key.
        for fk, fv in profile.fixed.items():
            form[fk] = extras.pop(fk, fv)

        # Output format: caller > source > profile default. The caller
        # may pass the override under either the profile's
        # ``format_key`` ("data_format" for in-situ) or the generic
        # alias ``"format"`` — both are recognised. ``None`` is treated
        # as "not provided" so a stale ``format=None`` kwarg doesn't
        # blank out the form key.
        fmt_key = profile.format_key
        caller_fmt: Any = None
        for alias in (fmt_key, "format"):
            if alias in extras:
                caller_fmt = extras.pop(alias)
                if caller_fmt is not None:
                    break
        if isinstance(caller_fmt, str) and caller_fmt:
            form[fmt_key] = caller_fmt
        elif self.format is not None:
            form[fmt_key] = self.format
        else:
            form[fmt_key] = profile.format_default

        if profile.includes_product_type:
            default = self.product_type
            if default == "reanalysis":
                default = profile.product_type
            pt = extras.pop("product_type", default)
            if pt is not None:
                form["product_type"] = pt
        elif "product_type" in extras:
            # The dataset family has no ``product_type`` form key —
            # forwarding a caller's value would make CDS reject the
            # request. Surface the mismatch clearly.
            raise ValueError(
                f"CDS dataset {dataset_id!r} (profile={profile.family!r}) "
                "does not accept the 'product_type' form key; remove the "
                "product_type argument for this dataset."
            )

        if profile.required_extras:
            missing = [k for k in profile.required_extras if k not in extras]
            if missing:
                raise ValueError(
                    f"CDS dataset {dataset_id!r} (profile={profile.family!r}) "
                    f"requires form key(s) {missing!r}; pass them as keyword "
                    "arguments to download()/open()."
                )

        if variables:
            form["variable"] = self._encode_variables(variables)
        if bbox is not None and profile.uses_area:
            form["area"] = bbox.as_cds_area()
        if time is not None:
            time_form: dict[str, Any] = dict(time.as_cds_form())
            if not profile.year_is_array:
                # In-situ: ``year`` is a single string. We require a
                # single-year window; callers needing multi-year pull
                # should loop (the archive does this by year-chunking).
                years = time_form.get("year", [])
                if len(years) > 1:
                    raise ValueError(
                        f"CDS dataset {dataset_id!r} (profile="
                        f"{profile.family!r}) accepts one year per request; "
                        f"got {years!r}."
                    )
                if years:
                    time_form["year"] = years[0]
            else:
                # Reanalyses are hourly: a request with only year/month/day
                # is rejected. Derive the hours from the TimeRange ``freq``
                # (default daily -> ["00:00"]); let an explicit ``time`` in
                # ``extras`` win via the ``form.update(extras)`` below.
                if not profile.uses_day:
                    del time_form["day"]
                if profile.uses_time and "time" not in extras:
                    time_form["time"] = time.cds_times()
                # CDS only accepts year/month/day arrays, so a partial-month
                # range is requested as a cartesian superset. Warn when that
                # over-fetches beyond the dates the caller actually asked for
                # (open() trims the result; download() returns the superset).
                if _date_cartesian_overfetches(time, by_day=profile.uses_day):
                    warnings.warn(
                        f"CDS dataset {dataset_id!r}: the requested time range "
                        "spans a partial month/year, so the CDS form "
                        "fetches a cartesian superset of dates. open() trims the "
                        "result to the window; download() returns the superset.",
                        stacklevel=3,
                    )
            form.update(time_form)
        if levels is not None and profile.uses_pressure_level:
            form["pressure_level"] = levels.as_cds_form()
        form.update(extras)
        return form


# ---- time-window helpers ----------------------------------------------------


def _date_cartesian_overfetches(time: TimeRange, *, by_day: bool = True) -> bool:
    """Whether the CDS ``year/month/day`` cartesian over-covers the range.

    CDS has no way to express an arbitrary set of dates, so a partial-month
    or partial-year window is requested as ``product(years, months, days)``.
    Returns ``True`` when that product (restricted to calendar-valid dates)
    is a strict superset of the dates the :class:`TimeRange` actually spans.
    With ``by_day=False`` it compares ``product(years, months)`` with the months.
    """
    idx = time.to_index()
    if not by_day:
        spanned = {(t.year, t.month) for t in idx}
        years, months = ({t[i] for t in spanned} for i in (0, 1))
        return len(years) * len(months) > len(spanned)
    realized = {(t.year, t.month, t.day) for t in idx}
    years = {t.year for t in idx}
    months = {t.month for t in idx}
    days = {t.day for t in idx}
    cartesian = {
        (y, m, d)
        for y in years
        for m in months
        for d in days
        if d <= calendar.monthrange(y, m)[1]
    }
    return len(cartesian) > len(realized)


_TIME_COORDS = ("time", "valid_time", "forecast_reference_time")


def _trim_to_time(ds: xr.Dataset, time: TimeRange | None) -> xr.Dataset:
    """Trim ``ds`` to ``[time.start, time.end]`` on its time coordinate.

    A no-op when ``time`` is ``None`` or the dataset exposes no recognised
    time coordinate (static fields, or test stubs). The window bounds are
    made tz-naive to match xarray's ``datetime64`` coordinates.
    """
    if time is None:
        return ds
    lo = time.start.tz_localize(None) if time.start.tzinfo else time.start
    hi = time.end.tz_localize(None) if time.end.tzinfo else time.end
    for name in _TIME_COORDS:
        if name in ds.coords or name in ds.dims:
            try:
                return ds.sel({name: slice(lo, hi)})
            except (TypeError, KeyError, ValueError):
                return ds
    return ds


# ---- file names of the surface fluxes ---------------------------------------


# ecCodes 2.39 renamed these fields, so a file has one name or the other,
# depending on when it was made.
_SURFACE_FLUX_NAMES: dict[str, str] = {
    "avg_iews": "tau_x",
    "metss": "tau_x",
    "avg_inss": "tau_y",
    "mntss": "tau_y",
    "avg_snlwrf": "msnlwrf",
    "avg_snswrf": "msnswrf",
    "avg_slhtf": "mslhf",
    "avg_ishf": "msshf",
}


def _name_surface_fluxes(ds: xr.Dataset) -> xr.Dataset:
    """Give the stresses and mean heat fluxes their registry names and attributes."""
    ds = rename_variables(ds, _SURFACE_FLUX_NAMES)
    present = [n for n in set(_SURFACE_FLUX_NAMES.values()) if n in ds.data_vars]
    return ds.assign({n: apply_cf_attrs(ds[n], n, overwrite=True) for n in present})


def _stamp_registry_attrs(
    ds: xr.Dataset, variables: tuple[Variable, ...]
) -> xr.Dataset:
    """Give the variables a dataset lists their registry units and names.

    CDS files write ``m s**-1`` for ``m s-1`` and ``(0 - 1)`` for ``1``, and
    many standard names are ``unknown``. Only the spelling changes: a variable
    in other units keeps all its attributes.
    """
    stamped = {}
    for variable in variables:
        if variable.name not in ds.data_vars:
            continue
        units = str(ds[variable.name].attrs.get("units", "")).replace("**", "")
        if units in ("(0 - 1)", "~", "dimensionless"):
            units = "1"
        if units == variable.units:
            stamped[variable.name] = apply_cf_attrs(
                ds[variable.name], variable, overwrite=True
            )
    return ds.assign(stamped)


# ---- format <-> filesystem / xarray glue ------------------------------------


_FORMAT_SUFFIX: dict[str, str] = {
    "netcdf": ".nc",
    "netcdf4": ".nc",
    "nc": ".nc",
    "grib": ".grib",
    "grib2": ".grib",
    # CDS in-situ downloads: ``data_format=csv`` usually returns a zip
    # of CSVs, not a bare CSV, but we treat both the same on-disk.
    "zip": ".zip",
    "csv": ".zip",
}

_FORMAT_ENGINE: dict[str, str | None] = {
    "netcdf": None,  # xarray picks the best netcdf engine
    "netcdf4": None,
    "nc": None,
    "grib": "cfgrib",
    "grib2": "cfgrib",
    # No xarray engine for raw zip / csv bundles — CDSInsituArchive
    # unpacks and parses them.
    "zip": None,
    "csv": None,
}


def _suffix_for_format(fmt: str) -> str:
    """File suffix to use when caching a CDS download of format ``fmt``."""
    try:
        return _FORMAT_SUFFIX[fmt.lower()]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported CDS format {fmt!r}; known: {sorted(_FORMAT_SUFFIX)}"
        ) from exc


def _engine_for_format(fmt: str) -> str | None:
    """xarray engine to use when opening a cached file of format ``fmt``."""
    return _FORMAT_ENGINE.get(fmt.lower())
