"""Rich ``Variable`` type with CF metadata and a small built-in registry.

A ``Variable`` carries everything a well-behaved data request needs:

- ``name`` — canonical short name used across the ecosystem (e.g. ``"sst"``).
- ``standard_name`` — CF-1.x standard name (e.g. ``"sea_surface_temperature"``).
- ``long_name`` — human-readable description.
- ``units`` — canonical CF units string (e.g. ``"K"``, ``"m s-1"``).
- ``aliases`` — per-source identifiers, e.g. ``{"cmems": "thetao",
  "cds": "sea_surface_temperature"}`` so each adapter can translate.
- ``valid_range`` — optional ``(min, max)`` tuple used by validators.
- ``dtype`` — optional expected dtype, used by validators.
- ``cmap`` — optional matplotlib colormap name used by spatial viz
  panels (e.g. ``"RdBu_r"`` for SSH, ``"RdYlBu_r"`` for SST).

The registry (``REGISTRY``) holds curated variables. Users are free to
construct their own ``Variable`` instances; the registry is a
convenience, not a boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class Variable:
    """CF-aware variable descriptor used across adapters and validators.

    The class is an immutable dataclass so instances are hashable and
    safe to share; per-source identifiers live in ``aliases`` and are
    resolved with :meth:`for_source`.
    """

    name: str
    standard_name: str | None = None
    long_name: str | None = None
    units: str | None = None
    # ``hash=False`` so the mutable dict default doesn't leak into the
    # auto-generated ``__hash__``; equality still compares aliases.
    aliases: Mapping[str, str] = field(default_factory=dict, hash=False)
    valid_range: tuple[float, float] | None = None
    dtype: str | None = None
    cmap: str | None = None

    def __post_init__(self) -> None:
        # Wrap any Mapping input in a read-only view so callers can't
        # mutate ``var.aliases`` after construction (would otherwise
        # silently change equality/hashing semantics).
        if not isinstance(self.aliases, MappingProxyType):
            frozen = MappingProxyType(dict(self.aliases))
            object.__setattr__(self, "aliases", frozen)

    def for_source(self, source: str) -> str:
        """Return the identifier this variable uses in ``source``.

        Falls back to :attr:`name` if no alias is registered.
        """
        return self.aliases.get(source, self.name)

    def cf_attrs(self) -> dict[str, str]:
        """Return the CF-1.x metadata dict suitable for ``da.attrs``."""
        attrs: dict[str, str] = {}
        if self.standard_name is not None:
            attrs["standard_name"] = self.standard_name
        if self.long_name is not None:
            attrs["long_name"] = self.long_name
        if self.units is not None:
            attrs["units"] = self.units
        return attrs


# ---- Curated registry ----------------------------------------------------


SST = Variable(
    name="sst",
    standard_name="sea_surface_temperature",
    long_name="Sea surface temperature",
    units="K",
    aliases={"cmems": "thetao", "cds": "sea_surface_temperature"},
    valid_range=(270.0, 320.0),
    cmap="RdYlBu_r",
)

# GLORYS temperature at every depth, in Celsius. The units are spelled as the
# files spell them, so a file meets the contract as it is.
THETAO = Variable(
    name="thetao",
    standard_name="sea_water_potential_temperature",
    long_name="Sea water potential temperature",
    units="degrees_C",
    aliases={"cmems": "thetao"},
    valid_range=(-3.0, 45.0),
    cmap="RdYlBu_r",
)

# CMEMS observation products use the CF standard_name as the file variable
# (sea_surface_temperature) instead of the model alias (thetao). Used by
# the SST L3 single-sensor groups and the ODYSSEA L3S multi-sensor product.
SST_OBS = Variable(
    name="sst_obs",
    standard_name="sea_surface_temperature",
    long_name="Sea surface temperature (satellite L3)",
    units="K",
    aliases={"cmems": "sea_surface_temperature"},
    valid_range=(270.0, 320.0),
    cmap="RdYlBu_r",
)

# OSTIA L4 ships the analysis field as ``analysed_sst``.
ANALYSED_SST = Variable(
    name="analysed_sst",
    standard_name="sea_surface_temperature",
    long_name="Analysed sea surface temperature (OSTIA L4)",
    units="K",
    aliases={"cmems": "analysed_sst"},
    valid_range=(270.0, 320.0),
    cmap="RdYlBu_r",
)

SSH = Variable(
    name="ssh",
    standard_name="sea_surface_height_above_geoid",
    long_name="Sea surface height above geoid",
    units="m",
    aliases={"cmems": "zos"},
    valid_range=(-5.0, 5.0),
    cmap="RdBu_r",
)

SLA = Variable(
    name="sla",
    standard_name="sea_surface_height_above_sea_level",
    long_name="Sea level anomaly",
    units="m",
    aliases={"cmems": "sla"},
    valid_range=(-2.0, 2.0),
    cmap="RdBu_r",
)

MDT = Variable(
    name="mdt",
    standard_name="sea_surface_height_above_geoid",
    long_name="Mean dynamic topography",
    units="m",
    aliases={"cmems": "mdt"},
    cmap="RdBu_r",
)

UO = Variable(
    name="uo",
    standard_name="eastward_sea_water_velocity",
    long_name="Eastward sea water velocity",
    units="m s-1",
    aliases={"cmems": "uo"},
    valid_range=(-5.0, 5.0),
    cmap="RdBu_r",
)

VO = Variable(
    name="vo",
    standard_name="northward_sea_water_velocity",
    long_name="Northward sea water velocity",
    units="m s-1",
    aliases={"cmems": "vo"},
    valid_range=(-5.0, 5.0),
    cmap="RdBu_r",
)

SO = Variable(
    name="so",
    standard_name="sea_water_salinity",
    long_name="Sea water salinity",
    units="1e-3",
    aliases={"cmems": "so"},
    valid_range=(0.0, 45.0),
    cmap="viridis",
)

T2M = Variable(
    name="t2m",
    standard_name="air_temperature",
    long_name="2 metre temperature",
    units="K",
    aliases={"cds": "2m_temperature"},
    valid_range=(150.0, 350.0),
    cmap="RdYlBu_r",
)

D2M = Variable(
    name="d2m",
    standard_name="dew_point_temperature",
    long_name="2 metre dewpoint temperature",
    units="K",
    aliases={"cds": "2m_dewpoint_temperature"},
    valid_range=(150.0, 350.0),
    cmap="RdYlBu_r",
)

U10 = Variable(
    name="u10",
    standard_name="eastward_wind",
    long_name="10 metre U wind component",
    units="m s-1",
    aliases={"cds": "10m_u_component_of_wind"},
    valid_range=(-100.0, 100.0),
    cmap="RdBu_r",
)

V10 = Variable(
    name="v10",
    standard_name="northward_wind",
    long_name="10 metre V wind component",
    units="m s-1",
    aliases={"cds": "10m_v_component_of_wind"},
    valid_range=(-100.0, 100.0),
    cmap="RdBu_r",
)

MSL = Variable(
    name="msl",
    standard_name="air_pressure_at_mean_sea_level",
    long_name="Mean sea level pressure",
    units="Pa",
    aliases={"cds": "mean_sea_level_pressure"},
    valid_range=(87000.0, 108500.0),
    cmap="viridis",
)

TP = Variable(
    name="tp",
    standard_name="lwe_thickness_of_precipitation_amount",
    long_name="Total precipitation",
    units="m",
    aliases={"cds": "total_precipitation"},
    valid_range=(0.0, 1.0),
    cmap="Blues",
)

SP = Variable(
    name="sp",
    standard_name="surface_air_pressure",
    long_name="Surface pressure",
    units="Pa",
    aliases={"cds": "surface_pressure", "tropomi": "surface_pressure"},
    valid_range=(50000.0, 110000.0),
    cmap="viridis",
)

SSRD = Variable(
    name="ssrd",
    standard_name="surface_downwelling_shortwave_flux_in_air",
    long_name="Surface solar radiation downwards",
    units="J m-2",
    aliases={"cds": "surface_solar_radiation_downwards"},
    cmap="inferno",
)

# ---- Surface momentum and heat fluxes --------------------------------------
# ERA5 "mean" fluxes: averages over the accumulation period, in N m-2 and
# W m-2, positive downward (into the ocean). The accumulated fields (``ewss``,
# ``nsss``, ``sshf``, ...) are per square metre and time step, and are not these.

TAUX = Variable(
    name="tau_x",
    standard_name="surface_downward_eastward_stress",
    long_name="Eastward surface stress",
    units="N m-2",
    aliases={"cds": "mean_eastward_turbulent_surface_stress"},
    valid_range=(-10.0, 10.0),
    cmap="RdBu_r",
)

TAUY = Variable(
    name="tau_y",
    standard_name="surface_downward_northward_stress",
    long_name="Northward surface stress",
    units="N m-2",
    aliases={"cds": "mean_northward_turbulent_surface_stress"},
    valid_range=(-10.0, 10.0),
    cmap="RdBu_r",
)

MSNLWRF = Variable(
    name="msnlwrf",
    standard_name="surface_net_downward_longwave_flux",
    long_name="Net downward longwave flux at the surface",
    units="W m-2",
    aliases={"cds": "mean_surface_net_long_wave_radiation_flux"},
    cmap="RdBu_r",
)

MSNSWRF = Variable(
    name="msnswrf",
    standard_name="surface_net_downward_shortwave_flux",
    long_name="Net downward shortwave flux at the surface",
    units="W m-2",
    aliases={"cds": "mean_surface_net_short_wave_radiation_flux"},
    cmap="inferno",
)

MSLHF = Variable(
    name="mslhf",
    standard_name="surface_downward_latent_heat_flux",
    long_name="Downward latent heat flux at the surface",
    units="W m-2",
    aliases={"cds": "mean_surface_latent_heat_flux"},
    cmap="RdBu_r",
)

MSSHF = Variable(
    name="msshf",
    standard_name="surface_downward_sensible_heat_flux",
    long_name="Downward sensible heat flux at the surface",
    units="W m-2",
    aliases={"cds": "mean_surface_sensible_heat_flux"},
    cmap="RdBu_r",
)

QNET = Variable(
    name="qnet",
    standard_name="surface_downward_heat_flux_in_sea_water",
    long_name="Net downward heat flux into the ocean",
    units="W m-2",
    cmap="RdBu_r",
)

# ---- Topography and bathymetry (GEBCO, ETOPO) ------------------------------
ELEVATION = Variable(
    name="elevation",
    standard_name="height_above_mean_sea_level",
    long_name="Elevation relative to sea level",
    units="m",
    valid_range=(-11500.0, 9000.0),
    cmap="cmo.topo",
)

BATHYMETRY = Variable(
    name="bathymetry",
    standard_name="sea_floor_depth_below_geoid",
    long_name="Sea floor depth",
    units="m",
    aliases={"gebco": "elevation"},
    valid_range=(0.0, 11500.0),
    dtype="float32",
    cmap="cmo.deep",
)

# ERA5's own land, on its grid: lakes count as water.
LSM = Variable(
    name="lsm",
    standard_name="land_area_fraction",
    long_name="Fraction of land",
    units="1",
    aliases={"cds": "land_sea_mask"},
    valid_range=(0.0, 1.0),
    cmap="gray",
)

LAND_MASK = Variable(
    name="land_mask",
    standard_name="land_binary_mask",
    long_name="Land mask (1 on land)",
    units="1",
    aliases={"gebco": "elevation"},
    valid_range=(0.0, 1.0),
    dtype="int8",
    cmap="gray",
)

# ---- ERA5 boundary layer + pressure levels --------------------------------
# Single-level boundary-layer height plus the pressure-level fields CDS
# returns as ``u, v, w, t, z, q`` on ``(valid_time, pressure_level,
# latitude, longitude)``. The ``wrf`` aliases name the raw ``wrfout``
# variables that map onto the same CF quantity.

BLH = Variable(
    name="blh",
    standard_name="atmosphere_boundary_layer_thickness",
    long_name="Boundary layer height",
    units="m",
    aliases={"cds": "boundary_layer_height", "wrf": "PBLH"},
    valid_range=(0.0, 6000.0),
    cmap="viridis",
)

U = Variable(
    name="u",
    standard_name="eastward_wind",
    long_name="U component of wind",
    units="m s-1",
    aliases={"cds": "u_component_of_wind", "wrf": "U"},
    valid_range=(-150.0, 150.0),
    cmap="RdBu_r",
)

V = Variable(
    name="v",
    standard_name="northward_wind",
    long_name="V component of wind",
    units="m s-1",
    aliases={"cds": "v_component_of_wind", "wrf": "V"},
    valid_range=(-150.0, 150.0),
    cmap="RdBu_r",
)

W_OMEGA = Variable(
    name="w",
    standard_name="lagrangian_tendency_of_air_pressure",
    long_name="Vertical velocity (omega)",
    units="Pa s-1",
    aliases={"cds": "vertical_velocity"},
    valid_range=(-50.0, 50.0),
    cmap="RdBu_r",
)

T = Variable(
    name="t",
    standard_name="air_temperature",
    long_name="Temperature",
    units="K",
    aliases={"cds": "temperature"},
    valid_range=(150.0, 350.0),
    cmap="RdYlBu_r",
)

Z = Variable(
    name="z",
    standard_name="geopotential",
    long_name="Geopotential",
    units="m2 s-2",
    aliases={"cds": "geopotential"},
    valid_range=(-5000.0, 600000.0),
    cmap="viridis",
)

# No ``wrf`` alias: ``QVAPOR`` is a mixing ratio w.r.t. dry air and must be
# converted first (q = r / (1 + r)).
Q = Variable(
    name="q",
    standard_name="specific_humidity",
    long_name="Specific humidity",
    units="kg kg-1",
    aliases={"cds": "specific_humidity"},
    valid_range=(0.0, 0.05),
    cmap="Blues",
)

# ---- Methane L2 products ---------------------------------------------------
# TROPOMI names (S5P CH4 L2 PUM, ``PRODUCT`` and
# ``PRODUCT/SUPPORT_DATA/{DETAILED_RESULTS,INPUT_DATA}``) are the primary
# aliases; EMIT / GHGSat carry their own where the product exposes the
# quantity.

XCH4 = Variable(
    name="xch4",
    standard_name="dry_atmosphere_mole_fraction_of_methane",
    long_name="Column-averaged dry-air mole fraction of methane",
    units="1e-9",
    aliases={"tropomi": "methane_mixing_ratio", "ghgsat": "xch4"},
    valid_range=(1500.0, 3000.0),
    cmap="magma",
)

XCH4_BC = Variable(
    name="xch4_bias_corrected",
    standard_name="dry_atmosphere_mole_fraction_of_methane",
    long_name="Bias-corrected XCH4",
    units="1e-9",
    aliases={"tropomi": "methane_mixing_ratio_bias_corrected"},
    valid_range=(1500.0, 3000.0),
    cmap="magma",
)

XCH4_PRECISION = Variable(
    name="xch4_precision",
    long_name="XCH4 retrieval precision (1-sigma)",
    units="1e-9",
    aliases={"tropomi": "methane_mixing_ratio_precision"},
    valid_range=(0.0, 100.0),
    cmap="viridis",
)

CH4_ENHANCEMENT = Variable(
    name="ch4_enhancement",
    long_name="Methane column enhancement above background",
    units="ppm m",
    aliases={"emit": "ch4_enhancement"},
    cmap="magma",
)

# Matched-filter sensitivity of the EMIT / AVIRIS-3 L2B rasters: unitless
# per the EMIT L2B GHG and AVIRIS-3 L2B GHG user guides.
CH4_SENSITIVITY = Variable(
    name="ch4_sensitivity",
    long_name="Methane matched-filter sensitivity",
    units="1",
    cmap="viridis",
)

COLUMN_AK = Variable(
    name="column_averaging_kernel",
    long_name="Column averaging kernel",
    units="1",
    aliases={"tropomi": "column_averaging_kernel"},
    valid_range=(0.0, 2.0),
    cmap="viridis",
)

CH4_PRIOR_PROFILE = Variable(
    name="ch4_profile_apriori",
    long_name="A-priori CH4 profile per layer",
    units="mol m-2",
    aliases={"tropomi": "methane_profile_apriori"},
    cmap="viridis",
)

DRY_AIR_SUBCOLUMNS = Variable(
    name="dry_air_subcolumns",
    long_name="Dry-air sub-columns per layer",
    units="mol m-2",
    aliases={"tropomi": "dry_air_subcolumns"},
    cmap="viridis",
)

CH4_EMISSION_FLUX = Variable(
    name="ch4_emission_flux",
    standard_name="tendency_of_atmosphere_mass_content_of_methane_due_to_emission",
    long_name="Methane emission flux",
    units="kg m-2 s-1",
    cmap="magma",
)

QA_VALUE = Variable(
    name="qa_value",
    long_name="Quality assurance value",
    units="1",
    aliases={"tropomi": "qa_value"},
    valid_range=(0.0, 1.0),
    cmap="viridis",
)

CH4_COLUMN = Variable(
    name="ch4_column",
    standard_name="atmosphere_mass_content_of_methane",
    long_name="Methane column mass",
    units="kg m-2",
    cmap="magma",
)


# ---- Ocean — altimetry-derived (DUACS) ----------------------------------
ADT = Variable(
    name="adt",
    standard_name="sea_surface_height_above_geoid",
    long_name="Absolute dynamic topography",
    units="m",
    aliases={"cmems": "adt"},
    valid_range=(-3.0, 3.0),
    cmap="RdBu_r",
)

UGOS = Variable(
    name="ugos",
    standard_name="surface_geostrophic_eastward_sea_water_velocity",
    long_name="Surface geostrophic eastward velocity",
    units="m s-1",
    aliases={"cmems": "ugos"},
    valid_range=(-5.0, 5.0),
    cmap="RdBu_r",
)

VGOS = Variable(
    name="vgos",
    standard_name="surface_geostrophic_northward_sea_water_velocity",
    long_name="Surface geostrophic northward velocity",
    units="m s-1",
    aliases={"cmems": "vgos"},
    valid_range=(-5.0, 5.0),
    cmap="RdBu_r",
)

# ---- Ocean — salinity companion -----------------------------------------

SOS = Variable(
    name="sos",
    standard_name="sea_surface_salinity",
    long_name="Sea surface salinity",
    units="1e-3",
    aliases={"cmems": "sos"},
    valid_range=(0.0, 45.0),
    cmap="viridis",
)

# SMOS L3 (asc/des) on CMEMS publishes the salinity field as
# ``Sea_Surface_Salinity`` rather than the lowercase ``sos`` used by the
# MULTIOBS L4 product family.
SEA_SURFACE_SALINITY = Variable(
    name="sea_surface_salinity",
    standard_name="sea_surface_salinity",
    long_name="Sea surface salinity (SMOS L3)",
    units="1e-3",
    aliases={"cmems": "Sea_Surface_Salinity"},
    valid_range=(0.0, 45.0),
    cmap="viridis",
)

DENS = Variable(
    name="dens",
    standard_name="sea_water_density",
    long_name="Sea surface density",
    units="kg m-3",
    aliases={"cmems": "dos"},
    valid_range=(1000.0, 1050.0),
    cmap="viridis",
)

# ---- Ocean — sea-ice ----------------------------------------------------

ICE_CONC = Variable(
    name="ice_conc",
    standard_name="sea_ice_area_fraction",
    long_name="Sea ice area fraction",
    units="1",
    aliases={"cmems": "sea_ice_fraction"},
    valid_range=(0.0, 1.0),
    cmap="Blues",
)

# ---- Ocean colour -------------------------------------------------------

CHL = Variable(
    name="chl",
    standard_name="mass_concentration_of_chlorophyll_a_in_sea_water",
    long_name="Chlorophyll-a concentration",
    units="mg m-3",
    aliases={"cmems": "CHL"},
    valid_range=(0.0, 100.0),
    cmap="viridis",
)

KD490 = Variable(
    name="kd490",
    standard_name="volume_attenuation_coefficient_of_downwelling_radiative_flux_in_sea_water",
    long_name="Diffuse attenuation coefficient at 490 nm",
    units="m-1",
    aliases={"cmems": "KD490"},
    valid_range=(0.0, 10.0),
    cmap="viridis",
)

ZSD = Variable(
    name="zsd",
    standard_name="secchi_depth_of_sea_water",
    long_name="Secchi disk depth",
    units="m",
    aliases={"cmems": "ZSD"},
    valid_range=(0.0, 100.0),
    cmap="viridis",
)

SPM = Variable(
    name="spm",
    standard_name="mass_concentration_of_suspended_matter_in_sea_water",
    long_name="Total suspended matter",
    units="g m-3",
    aliases={"cmems": "SPM"},
    valid_range=(0.0, 1000.0),
    cmap="viridis",
)

BBP443 = Variable(
    name="bbp443",
    standard_name="volume_backwards_scattering_coefficient_of_radiative_flux_in_sea_water",
    long_name="Particulate backscattering at 443 nm",
    units="m-1",
    aliases={"cmems": "BBP443"},
    valid_range=(0.0, 1.0),
    cmap="viridis",
)

PP = Variable(
    name="pp",
    standard_name="net_primary_production_of_biomass_expressed_as_carbon_per_unit_area_in_sea_water",
    long_name="Primary production",
    units="mg m-2 day-1",
    aliases={"cmems": "PP"},
    valid_range=(0.0, 10000.0),
    cmap="viridis",
)

# Remote-sensing reflectance — one Variable per wavelength so CF metadata
# and ``valid_range`` stay per-band (Rrs spectra differ across sensors).

RRS412 = Variable(
    name="rrs412",
    standard_name="surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air",
    long_name="Remote sensing reflectance at 412 nm",
    units="sr-1",
    aliases={"cmems": "RRS412"},
    valid_range=(0.0, 0.1),
    cmap="viridis",
)

RRS443 = Variable(
    name="rrs443",
    standard_name="surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air",
    long_name="Remote sensing reflectance at 443 nm",
    units="sr-1",
    aliases={"cmems": "RRS443"},
    valid_range=(0.0, 0.1),
    cmap="viridis",
)

RRS490 = Variable(
    name="rrs490",
    standard_name="surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air",
    long_name="Remote sensing reflectance at 490 nm",
    units="sr-1",
    aliases={"cmems": "RRS490"},
    valid_range=(0.0, 0.1),
    cmap="viridis",
)

RRS510 = Variable(
    name="rrs510",
    standard_name="surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air",
    long_name="Remote sensing reflectance at 510 nm",
    units="sr-1",
    aliases={"cmems": "RRS510"},
    valid_range=(0.0, 0.1),
    cmap="viridis",
)

RRS555 = Variable(
    name="rrs555",
    standard_name="surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air",
    long_name="Remote sensing reflectance at 555 nm",
    units="sr-1",
    aliases={"cmems": "RRS555"},
    valid_range=(0.0, 0.1),
    cmap="viridis",
)

RRS670 = Variable(
    name="rrs670",
    standard_name="surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air",
    long_name="Remote sensing reflectance at 670 nm",
    units="sr-1",
    aliases={"cmems": "RRS670"},
    valid_range=(0.0, 0.1),
    cmap="viridis",
)

# ---- Ocean biogeochemistry ----------------------------------------------

NO3 = Variable(
    name="no3",
    standard_name="mole_concentration_of_nitrate_in_sea_water",
    long_name="Nitrate concentration",
    units="mmol m-3",
    aliases={"cmems": "no3"},
    valid_range=(0.0, 100.0),
    cmap="viridis",
)

PO4 = Variable(
    name="po4",
    standard_name="mole_concentration_of_phosphate_in_sea_water",
    long_name="Phosphate concentration",
    units="mmol m-3",
    aliases={"cmems": "po4"},
    valid_range=(0.0, 10.0),
    cmap="viridis",
)

SI = Variable(
    name="si",
    standard_name="mole_concentration_of_silicate_in_sea_water",
    long_name="Silicate concentration",
    units="mmol m-3",
    aliases={"cmems": "si"},
    valid_range=(0.0, 200.0),
    cmap="viridis",
)

O2 = Variable(
    name="o2",
    standard_name="mole_concentration_of_dissolved_molecular_oxygen_in_sea_water",
    long_name="Dissolved oxygen",
    units="mmol m-3",
    aliases={"cmems": "o2"},
    valid_range=(0.0, 500.0),
    cmap="viridis",
)

PHYC = Variable(
    name="phyc",
    standard_name="mole_concentration_of_phytoplankton_expressed_as_carbon_in_sea_water",
    long_name="Phytoplankton carbon concentration",
    units="mmol m-3",
    aliases={"cmems": "phyc"},
    valid_range=(0.0, 50.0),
    cmap="viridis",
)

ZOOC = Variable(
    name="zooc",
    standard_name="mole_concentration_of_zooplankton_expressed_as_carbon_in_sea_water",
    long_name="Zooplankton carbon concentration",
    units="mmol m-3",
    aliases={"cmems": "zooc"},
    valid_range=(0.0, 50.0),
    cmap="viridis",
)

PH = Variable(
    name="ph",
    standard_name="sea_water_ph_reported_on_total_scale",
    long_name="Sea water pH",
    units="1",
    aliases={"cmems": "ph"},
    valid_range=(7.0, 9.0),
    cmap="viridis",
)

SPCO2 = Variable(
    name="spco2",
    standard_name="surface_partial_pressure_of_carbon_dioxide_in_sea_water",
    long_name="Surface partial pressure of CO2",
    units="Pa",
    aliases={"cmems": "spco2"},
    valid_range=(0.0, 100.0),
    cmap="viridis",
)

# ---- Surface-station observations ---------------------------------------
#
# Canonical names chosen to be adapter-agnostic. AEMET aliases are the
# raw JSON field names the OpenData API returns (``tmed``, ``prec``,
# ``velmedia``, ...). Hourly and daily endpoints use overlapping but
# distinct field names, hence variables suffixed ``_daily``/``_hourly``
# where the AEMET schemas differ. ``_daily`` aliases cite the daily
# climatological endpoint; unsuffixed names use the hourly endpoint.

AIR_TEMPERATURE = Variable(
    name="air_temperature",
    standard_name="air_temperature",
    long_name="Air temperature",
    units="degC",
    aliases={"aemet": "ta", "cds": "air_temperature"},
    valid_range=(-80.0, 60.0),
    cmap="RdYlBu_r",
)

AIR_TEMPERATURE_MIN = Variable(
    name="air_temperature_min",
    standard_name="air_temperature",
    long_name="Minimum air temperature within the observation interval",
    units="degC",
    aliases={"aemet": "tamin"},
    valid_range=(-80.0, 60.0),
    cmap="RdYlBu_r",
)

AIR_TEMPERATURE_MAX = Variable(
    name="air_temperature_max",
    standard_name="air_temperature",
    long_name="Maximum air temperature within the observation interval",
    units="degC",
    aliases={"aemet": "tamax"},
    valid_range=(-80.0, 60.0),
    cmap="RdYlBu_r",
)

AIR_TEMPERATURE_DAILY_MEAN = Variable(
    name="air_temperature_daily_mean",
    standard_name="air_temperature",
    long_name="Daily mean air temperature",
    units="degC",
    aliases={"aemet": "tmed"},
    valid_range=(-80.0, 60.0),
    cmap="RdYlBu_r",
)

AIR_TEMPERATURE_DAILY_MIN = Variable(
    name="air_temperature_daily_min",
    standard_name="air_temperature",
    long_name="Daily minimum air temperature",
    units="degC",
    aliases={"aemet": "tmin"},
    valid_range=(-80.0, 60.0),
    cmap="RdYlBu_r",
)

AIR_TEMPERATURE_DAILY_MAX = Variable(
    name="air_temperature_daily_max",
    standard_name="air_temperature",
    long_name="Daily maximum air temperature",
    units="degC",
    aliases={"aemet": "tmax"},
    valid_range=(-80.0, 60.0),
    cmap="RdYlBu_r",
)

DEW_POINT_TEMPERATURE = Variable(
    name="dew_point_temperature",
    standard_name="dew_point_temperature",
    long_name="Dew-point temperature",
    units="degC",
    aliases={"aemet": "tpr", "cds": "dew_point_temperature"},
    valid_range=(-80.0, 50.0),
    cmap="RdYlBu_r",
)

RELATIVE_HUMIDITY = Variable(
    name="relative_humidity",
    standard_name="relative_humidity",
    long_name="Relative humidity",
    units="%",
    aliases={"aemet": "hr", "cds": "relative_humidity"},
    valid_range=(0.0, 100.0),
    cmap="BuPu",
)

PRECIPITATION_AMOUNT = Variable(
    name="precipitation_amount",
    standard_name="precipitation_amount",
    long_name="Precipitation accumulated over the observation interval",
    units="mm",
    aliases={"aemet": "prec", "cds": "accumulated_precipitation"},
    valid_range=(0.0, 2000.0),
    cmap="Blues",
)

SURFACE_PRESSURE_HPA = Variable(
    name="surface_pressure_hpa",
    standard_name="surface_air_pressure",
    long_name="Surface air pressure at station level",
    units="hPa",
    aliases={"aemet": "pres", "cds": "air_pressure"},
    valid_range=(500.0, 1085.0),
    cmap="viridis",
)

MEAN_SEA_LEVEL_PRESSURE_HPA = Variable(
    name="mean_sea_level_pressure_hpa",
    standard_name="air_pressure_at_mean_sea_level",
    long_name="Air pressure reduced to mean sea level",
    units="hPa",
    aliases={"aemet": "pres_nmar", "cds": "air_pressure_at_sea_level"},
    valid_range=(870.0, 1085.0),
    cmap="viridis",
)

SURFACE_PRESSURE_MAX_HPA = Variable(
    name="surface_pressure_max_hpa",
    standard_name="surface_air_pressure",
    long_name="Daily maximum surface pressure",
    units="hPa",
    aliases={"aemet": "presMax"},
    valid_range=(500.0, 1085.0),
    cmap="viridis",
)

SURFACE_PRESSURE_MIN_HPA = Variable(
    name="surface_pressure_min_hpa",
    standard_name="surface_air_pressure",
    long_name="Daily minimum surface pressure",
    units="hPa",
    aliases={"aemet": "presMin"},
    valid_range=(500.0, 1085.0),
    cmap="viridis",
)

WIND_SPEED = Variable(
    name="wind_speed",
    standard_name="wind_speed",
    long_name="Mean wind speed",
    units="m s-1",
    aliases={"aemet": "vv", "cds": "wind_speed"},
    valid_range=(0.0, 120.0),
    cmap="magma",
)

WIND_SPEED_DAILY_MEAN = Variable(
    name="wind_speed_daily_mean",
    standard_name="wind_speed",
    long_name="Daily mean wind speed",
    units="m s-1",
    aliases={"aemet": "velmedia"},
    valid_range=(0.0, 120.0),
    cmap="magma",
)

WIND_FROM_DIRECTION = Variable(
    name="wind_from_direction",
    standard_name="wind_from_direction",
    long_name="Wind direction (meteorological)",
    units="degree",
    aliases={"aemet": "dv", "cds": "wind_from_direction"},
    valid_range=(0.0, 360.0),
    cmap="twilight",
)

WIND_FROM_DIRECTION_DAILY = Variable(
    name="wind_from_direction_daily",
    standard_name="wind_from_direction",
    long_name="Dominant daily wind direction (10° sectors)",
    units="degree",
    aliases={"aemet": "dir"},
    valid_range=(0.0, 360.0),
    cmap="twilight",
)

WIND_SPEED_OF_GUST = Variable(
    name="wind_speed_of_gust",
    standard_name="wind_speed_of_gust",
    long_name="Maximum wind gust",
    units="m s-1",
    aliases={"aemet": "vmax"},
    valid_range=(0.0, 150.0),
    cmap="magma",
)

WIND_SPEED_OF_GUST_DAILY = Variable(
    name="wind_speed_of_gust_daily",
    standard_name="wind_speed_of_gust",
    long_name="Daily maximum wind gust",
    units="m s-1",
    aliases={"aemet": "racha"},
    valid_range=(0.0, 150.0),
    cmap="magma",
)

WIND_FROM_DIRECTION_OF_GUST = Variable(
    name="wind_from_direction_of_gust",
    standard_name="wind_from_direction",
    long_name="Direction of maximum wind gust",
    units="degree",
    aliases={"aemet": "dmax"},
    valid_range=(0.0, 360.0),
    cmap="twilight",
)

SUNSHINE_DURATION = Variable(
    name="sunshine_duration",
    standard_name="duration_of_sunshine",
    long_name="Sunshine duration within the observation interval",
    units="min",
    aliases={"aemet": "inso", "cds": "sunshine_duration"},
    valid_range=(0.0, 60.0),
    cmap="inferno",
)

SUNSHINE_DURATION_DAILY = Variable(
    name="sunshine_duration_daily",
    standard_name="duration_of_sunshine",
    long_name="Daily sunshine duration",
    units="h",
    aliases={"aemet": "sol"},
    valid_range=(0.0, 24.0),
    cmap="inferno",
)

VISIBILITY = Variable(
    name="visibility",
    standard_name="visibility_in_air",
    long_name="Horizontal visibility",
    units="km",
    aliases={"aemet": "vis"},
    valid_range=(0.0, 100.0),
    cmap="cividis",
)

SURFACE_SNOW_THICKNESS = Variable(
    name="surface_snow_thickness",
    standard_name="surface_snow_thickness",
    long_name="Depth of snow on the ground",
    units="cm",
    aliases={"aemet": "nieve", "cds": "snow_depth"},
    valid_range=(0.0, 1000.0),
    cmap="Blues",
)

SOIL_TEMPERATURE_5CM = Variable(
    name="soil_temperature_5cm",
    standard_name="soil_temperature",
    long_name="Soil temperature at 5 cm depth",
    units="degC",
    aliases={"aemet": "tss5cm"},
    valid_range=(-60.0, 80.0),
    cmap="RdYlBu_r",
)

SOIL_TEMPERATURE_20CM = Variable(
    name="soil_temperature_20cm",
    standard_name="soil_temperature",
    long_name="Soil temperature at 20 cm depth",
    units="degC",
    aliases={"aemet": "tss20cm"},
    valid_range=(-60.0, 80.0),
    cmap="RdYlBu_r",
)

# ---- CDS in-situ additions ----------------------------------------------

WATER_VAPOUR_PRESSURE = Variable(
    name="water_vapour_pressure",
    standard_name="water_vapor_partial_pressure_in_air",
    long_name="Water vapour partial pressure in air",
    units="hPa",
    aliases={"cds": "water_vapour_pressure"},
    valid_range=(0.0, 60.0),
    cmap="BuPu",
)

TOTAL_CLOUD_COVER = Variable(
    name="total_cloud_cover",
    standard_name="cloud_area_fraction",
    long_name="Total cloud cover",
    units="1",
    aliases={"cds": "total_cloud_cover"},
    valid_range=(0.0, 1.0),
    cmap="gray_r",
)

DOWNWARD_LONGWAVE_RADIATION = Variable(
    name="downward_longwave_radiation",
    standard_name="surface_downwelling_longwave_flux_in_air",
    long_name="Downward longwave radiation at Earth surface",
    units="W m-2",
    aliases={"cds": "downward_longwave_radiation_at_earth_surface"},
    valid_range=(0.0, 1000.0),
    cmap="inferno",
)

DOWNWARD_SHORTWAVE_RADIATION = Variable(
    name="downward_shortwave_radiation",
    standard_name="surface_downwelling_shortwave_flux_in_air",
    long_name="Downward shortwave radiation at Earth surface",
    units="W m-2",
    aliases={"cds": "downward_shortwave_radiation_at_earth_surface"},
    valid_range=(0.0, 1500.0),
    cmap="inferno",
)

# Marine surface observations

SEA_LEVEL_PRESSURE = Variable(
    name="sea_level_pressure",
    standard_name="air_pressure_at_mean_sea_level",
    long_name="Air pressure at mean sea level (marine platform)",
    units="hPa",
    aliases={"cds": "air_pressure_at_sea_level"},
    valid_range=(870.0, 1085.0),
    cmap="viridis",
)

SEA_SURFACE_TEMPERATURE_INSITU = Variable(
    name="sea_surface_temperature_insitu",
    standard_name="sea_surface_temperature",
    long_name="Sea surface temperature (in-situ platform)",
    units="degC",
    aliases={"cds": "water_temperature"},
    valid_range=(-2.5, 40.0),
    cmap="RdYlBu_r",
)

WAVE_SIGNIFICANT_HEIGHT = Variable(
    name="wave_significant_height",
    standard_name="sea_surface_wave_significant_height",
    long_name="Significant wave height",
    units="m",
    aliases={"cds": "significant_wave_height"},
    valid_range=(0.0, 25.0),
    cmap="viridis",
)

WAVE_PERIOD = Variable(
    name="wave_period",
    standard_name="sea_surface_wave_period",
    long_name="Mean wave period",
    units="s",
    aliases={"cds": "wave_period"},
    valid_range=(0.0, 30.0),
    cmap="viridis",
)

WAVE_FROM_DIRECTION = Variable(
    name="wave_from_direction",
    standard_name="sea_surface_wave_from_direction",
    long_name="Mean wave direction (from)",
    units="degree",
    aliases={"cds": "wave_direction"},
    valid_range=(0.0, 360.0),
    cmap="twilight",
)

FRESH_SNOW = Variable(
    name="fresh_snow",
    standard_name="thickness_of_snowfall_amount",
    long_name="Fresh snow accumulation in the observation interval",
    units="cm",
    aliases={"cds": "fresh_snow"},
    valid_range=(0.0, 500.0),
    cmap="Blues",
)

SNOW_WATER_EQUIVALENT = Variable(
    name="snow_water_equivalent",
    standard_name="lwe_thickness_of_surface_snow_amount",
    long_name="Liquid-water equivalent of the snowpack",
    units="mm",
    aliases={"cds": "snow_water_equivalent"},
    valid_range=(0.0, 5000.0),
    cmap="Blues",
)

# ---- Ocean kinematic diagnostics ----------------------------------------
#
# Output names produced by ``xrops.ocn.operators`` (RelativeVorticity,
# KineticEnergy, Streamfunction, etc.). These are derived diagnostics
# rather than CF physical variables, so ``standard_name`` mirrors the
# Layer-0 op's ``standard_name`` attribute (see ``ocn/_src/kinematics.py``)
# and ``aliases`` is empty — they aren't sourced from external adapters.
# The ``cmap`` choices follow the diagnostic family: signed quantities
# (vorticity, divergence, streamfunction, Okubo-Weiss) get ``RdBu_r``;
# magnitudes (KE, EKE, speed, enstrophy, strain) get ``magma``.

PSI = Variable(
    name="psi",
    standard_name="stream_function",
    long_name="Geostrophic streamfunction",
    units="m2 s-1",
    cmap="RdBu_r",
)

KE = Variable(
    name="ke",
    standard_name="kinetic_energy",
    long_name="Specific kinetic energy",
    units="m2 s-2",
    cmap="magma",
)

EKE = Variable(
    name="eke",
    standard_name="eddy_kinetic_energy",
    long_name="Specific eddy kinetic energy",
    units="m2 s-2",
    cmap="magma",
)

SPEED = Variable(
    name="speed",
    standard_name="velocity_magnitude",
    long_name="Velocity magnitude",
    units="m s-1",
    cmap="magma",
)

ENS = Variable(
    name="ens",
    standard_name="enstrophy",
    long_name="Enstrophy ½ζ²",
    units="s-2",
    cmap="magma",
)

VORT_R = Variable(
    name="vort_r",
    standard_name="relative_vorticity",
    long_name="Relative vorticity ζ",
    units="s-1",
    cmap="RdBu_r",
)

VORT_A = Variable(
    name="vort_a",
    standard_name="absolute_vorticity",
    long_name="Absolute vorticity ζ + f",
    units="s-1",
    cmap="RdBu_r",
)

VORT_SHEAR = Variable(
    name="vort_shear",
    standard_name="shear_vorticity",
    long_name="Shear vorticity",
    units="s-1",
    cmap="RdBu_r",
)

VORT_CURV = Variable(
    name="vort_curv",
    standard_name="curvature_vorticity",
    long_name="Curvature vorticity",
    units="s-1",
    cmap="RdBu_r",
)

DIV = Variable(
    name="div",
    standard_name="divergence",
    long_name="Horizontal divergence",
    units="s-1",
    cmap="RdBu_r",
)

SHEAR_STRAIN = Variable(
    name="shear_strain",
    standard_name="shear_strain",
    long_name="Shear strain",
    units="s-1",
    cmap="RdBu_r",
)

TENSOR_STRAIN = Variable(
    name="tensor_strain",
    standard_name="tensor_strain",
    long_name="Tensor (normal) strain",
    units="s-1",
    cmap="RdBu_r",
)

STRAIN = Variable(
    name="strain",
    standard_name="strain",
    long_name="Strain magnitude",
    units="s-1",
    cmap="magma",
)

OW = Variable(
    name="ow",
    standard_name="okubo_weiss",
    long_name="Okubo-Weiss parameter",
    units="s-2",
    cmap="RdBu_r",
)

U_AGEO = Variable(
    name="u_a",
    standard_name="ageostrophic_zonal_velocity",
    long_name="Ageostrophic zonal velocity",
    units="m s-1",
    cmap="RdBu_r",
)

V_AGEO = Variable(
    name="v_a",
    standard_name="ageostrophic_meridional_velocity",
    long_name="Ageostrophic meridional velocity",
    units="m s-1",
    cmap="RdBu_r",
)

N_SQUARED = Variable(
    name="n_squared",
    standard_name="square_of_brunt_vaisala_frequency_in_sea_water",
    long_name="Brunt-Vaisala frequency squared N^2",
    units="s-2",
    cmap="RdBu_r",
)

LAPSE_RATE = Variable(
    name="lapse_rate",
    standard_name="air_temperature_lapse_rate",
    long_name="Lapse rate",
    units="K m-1",
    cmap="RdBu_r",
)

MLD = Variable(
    name="mld",
    standard_name="ocean_mixed_layer_thickness",
    long_name="Mixed-layer depth",
    units="m",
    cmap="viridis_r",
)

PV_BAROTROPIC = Variable(
    name="pv_barotropic",
    standard_name="barotropic_potential_vorticity",
    long_name="Barotropic potential vorticity",
    units="s-1 m-1",
    cmap="RdBu_r",
)

# ---- Imagery, before a retrieval (L0, L1) ----------------------------------

TOA_SPECTRAL_RADIANCE = Variable(
    name="toa_spectral_radiance",
    standard_name="toa_outgoing_radiance_per_unit_wavelength",
    long_name="Top-of-atmosphere spectral radiance",
    units="uW cm-2 sr-1 nm-1",
    aliases={"emit": "radiance"},
    cmap="viridis",
)

# What the infrared channels of ABI are delivered in.
TOA_SPECTRAL_RADIANCE_WAVENUMBER = Variable(
    name="toa_spectral_radiance_wavenumber",
    standard_name="toa_outgoing_radiance_per_unit_wavenumber",
    long_name="Top-of-atmosphere spectral radiance per unit wavenumber",
    units="mW m-2 sr-1 (cm-1)-1",
    cmap="viridis",
)

# No standard name: CF's toa_bidirectional_reflectance is divided by the
# cosine of the solar zenith, and the imagers' reflectance factor is not.
TOA_REFLECTANCE_FACTOR = Variable(
    name="toa_reflectance_factor",
    long_name="Top-of-atmosphere reflectance factor",
    units="1",
    cmap="gray",
)

TOA_BRIGHTNESS_TEMPERATURE = Variable(
    name="toa_brightness_temperature",
    standard_name="toa_brightness_temperature",
    long_name="Top-of-atmosphere brightness temperature",
    units="K",
    cmap="gray_r",
)

DETECTOR_COUNTS = Variable(
    name="detector_counts",
    long_name="Uncalibrated detector counts",
    units="1",
    cmap="gray",
)

SAR_DIGITAL_NUMBER = Variable(
    name="sar_digital_number",
    long_name="Detected SAR amplitude, before its calibration table",
    units="DN",
    cmap="gray",
)


REGISTRY: dict[str, Variable] = {
    v.name: v
    for v in (
        SST,
        THETAO,
        SST_OBS,
        ANALYSED_SST,
        SSH,
        SLA,
        MDT,
        ADT,
        UO,
        VO,
        UGOS,
        VGOS,
        SO,
        SOS,
        SEA_SURFACE_SALINITY,
        DENS,
        ICE_CONC,
        T2M,
        D2M,
        U10,
        V10,
        MSL,
        TP,
        SP,
        SSRD,
        # Surface momentum and heat fluxes
        TAUX,
        TAUY,
        MSNLWRF,
        MSNSWRF,
        MSLHF,
        MSSHF,
        QNET,
        # ERA5 boundary layer + pressure levels
        ELEVATION,
        BATHYMETRY,
        LAND_MASK,
        LSM,
        BLH,
        U,
        V,
        W_OMEGA,
        T,
        Z,
        Q,
        # Methane L2 products
        XCH4,
        XCH4_BC,
        XCH4_PRECISION,
        CH4_ENHANCEMENT,
        CH4_SENSITIVITY,
        COLUMN_AK,
        CH4_PRIOR_PROFILE,
        DRY_AIR_SUBCOLUMNS,
        QA_VALUE,
        CH4_COLUMN,
        CH4_EMISSION_FLUX,
        # Ocean colour
        CHL,
        KD490,
        ZSD,
        SPM,
        BBP443,
        PP,
        RRS412,
        RRS443,
        RRS490,
        RRS510,
        RRS555,
        RRS670,
        # Biogeochemistry
        NO3,
        PO4,
        SI,
        O2,
        PHYC,
        ZOOC,
        PH,
        SPCO2,
        # Surface-station observations (AEMET and friends)
        AIR_TEMPERATURE,
        AIR_TEMPERATURE_MIN,
        AIR_TEMPERATURE_MAX,
        AIR_TEMPERATURE_DAILY_MEAN,
        AIR_TEMPERATURE_DAILY_MIN,
        AIR_TEMPERATURE_DAILY_MAX,
        DEW_POINT_TEMPERATURE,
        RELATIVE_HUMIDITY,
        PRECIPITATION_AMOUNT,
        SURFACE_PRESSURE_HPA,
        MEAN_SEA_LEVEL_PRESSURE_HPA,
        SURFACE_PRESSURE_MAX_HPA,
        SURFACE_PRESSURE_MIN_HPA,
        WIND_SPEED,
        WIND_SPEED_DAILY_MEAN,
        WIND_FROM_DIRECTION,
        WIND_FROM_DIRECTION_DAILY,
        WIND_SPEED_OF_GUST,
        WIND_SPEED_OF_GUST_DAILY,
        WIND_FROM_DIRECTION_OF_GUST,
        SUNSHINE_DURATION,
        SUNSHINE_DURATION_DAILY,
        VISIBILITY,
        SURFACE_SNOW_THICKNESS,
        SOIL_TEMPERATURE_5CM,
        SOIL_TEMPERATURE_20CM,
        # CDS in-situ additions
        WATER_VAPOUR_PRESSURE,
        TOTAL_CLOUD_COVER,
        DOWNWARD_LONGWAVE_RADIATION,
        DOWNWARD_SHORTWAVE_RADIATION,
        SEA_LEVEL_PRESSURE,
        SEA_SURFACE_TEMPERATURE_INSITU,
        WAVE_SIGNIFICANT_HEIGHT,
        WAVE_PERIOD,
        WAVE_FROM_DIRECTION,
        FRESH_SNOW,
        SNOW_WATER_EQUIVALENT,
        # Ocean kinematic diagnostics (xrops.ocn outputs)
        PSI,
        KE,
        EKE,
        SPEED,
        ENS,
        VORT_R,
        VORT_A,
        VORT_SHEAR,
        VORT_CURV,
        DIV,
        SHEAR_STRAIN,
        TENSOR_STRAIN,
        STRAIN,
        OW,
        U_AGEO,
        V_AGEO,
        N_SQUARED,
        LAPSE_RATE,
        MLD,
        PV_BAROTROPIC,
        # Imagery, before a retrieval (L0, L1)
        TOA_SPECTRAL_RADIANCE,
        TOA_SPECTRAL_RADIANCE_WAVENUMBER,
        TOA_REFLECTANCE_FACTOR,
        TOA_BRIGHTNESS_TEMPERATURE,
        DETECTOR_COUNTS,
        SAR_DIGITAL_NUMBER,
    )
}


def resolve(v: str | Variable) -> Variable:
    """Return a :class:`Variable` given an instance or its canonical name.

    Raises:
        KeyError: if ``v`` is a string not present in :data:`REGISTRY`.
    """
    if isinstance(v, Variable):
        return v
    try:
        return REGISTRY[v]
    except KeyError as exc:
        raise KeyError(
            f"Unknown variable {v!r}. Known: {sorted(REGISTRY)}. "
            "Pass a Variable instance to use a variable outside the registry."
        ) from exc


def register(variable: Variable) -> Variable:
    """Add ``variable`` to :data:`REGISTRY` (keyed on :attr:`Variable.name`)."""
    REGISTRY[variable.name] = variable
    return variable
