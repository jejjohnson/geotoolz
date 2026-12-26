# API reference

## Contracts

::: geocontracts.Contract
::: geocontracts.Level
::: geocontracts.Stage
::: geocontracts.Shape
::: geocontracts.L1_RADIANCE_SCENE
::: geocontracts.L2_CH4_ENHANCEMENT_SCENE
::: geocontracts.L4_REANALYSIS_WIND

## Variables

::: geocontracts.Variable
::: geocontracts.REGISTRY
::: geocontracts.resolve
::: geocontracts.register

Each entry of `REGISTRY` can also be imported by its name, as in
`from geocontracts import SST`:

| Name | Key | CF standard name | Units |
|---|---|---|---|
| `ADT` | `adt` | `sea_surface_height_above_geoid` | m |
| `AIR_TEMPERATURE` | `air_temperature` | `air_temperature` | degC |
| `AIR_TEMPERATURE_DAILY_MAX` | `air_temperature_daily_max` | `air_temperature` | degC |
| `AIR_TEMPERATURE_DAILY_MEAN` | `air_temperature_daily_mean` | `air_temperature` | degC |
| `AIR_TEMPERATURE_DAILY_MIN` | `air_temperature_daily_min` | `air_temperature` | degC |
| `AIR_TEMPERATURE_MAX` | `air_temperature_max` | `air_temperature` | degC |
| `AIR_TEMPERATURE_MIN` | `air_temperature_min` | `air_temperature` | degC |
| `ANALYSED_SST` | `analysed_sst` | `sea_surface_temperature` | K |
| `BBP443` | `bbp443` | `volume_backwards_scattering_coefficient_of_radiative_flux_in_sea_water` | m-1 |
| `BLH` | `blh` | `atmosphere_boundary_layer_thickness` | m |
| `CH4_COLUMN` | `ch4_column` | `atmosphere_mass_content_of_methane` | kg m-2 |
| `CH4_EMISSION_FLUX` | `ch4_emission_flux` | `tendency_of_atmosphere_mass_content_of_methane_due_to_emission` | kg m-2 s-1 |
| `CH4_ENHANCEMENT` | `ch4_enhancement` |  | ppm m |
| `CH4_PRIOR_PROFILE` | `ch4_profile_apriori` |  | mol m-2 |
| `CH4_SENSITIVITY` | `ch4_sensitivity` |  | 1 |
| `CHL` | `chl` | `mass_concentration_of_chlorophyll_a_in_sea_water` | mg m-3 |
| `COLUMN_AK` | `column_averaging_kernel` |  | 1 |
| `D2M` | `d2m` | `dew_point_temperature` | K |
| `DENS` | `dens` | `sea_water_density` | kg m-3 |
| `DETECTOR_COUNTS` | `detector_counts` |  | 1 |
| `DEW_POINT_TEMPERATURE` | `dew_point_temperature` | `dew_point_temperature` | degC |
| `DOWNWARD_LONGWAVE_RADIATION` | `downward_longwave_radiation` | `surface_downwelling_longwave_flux_in_air` | W m-2 |
| `DOWNWARD_SHORTWAVE_RADIATION` | `downward_shortwave_radiation` | `surface_downwelling_shortwave_flux_in_air` | W m-2 |
| `DRY_AIR_SUBCOLUMNS` | `dry_air_subcolumns` |  | mol m-2 |
| `FRESH_SNOW` | `fresh_snow` | `thickness_of_snowfall_amount` | cm |
| `ICE_CONC` | `ice_conc` | `sea_ice_area_fraction` | 1 |
| `KD490` | `kd490` | `volume_attenuation_coefficient_of_downwelling_radiative_flux_in_sea_water` | m-1 |
| `MDT` | `mdt` | `sea_surface_height_above_geoid` | m |
| `MEAN_SEA_LEVEL_PRESSURE_HPA` | `mean_sea_level_pressure_hpa` | `air_pressure_at_mean_sea_level` | hPa |
| `MSL` | `msl` | `air_pressure_at_mean_sea_level` | Pa |
| `NO3` | `no3` | `mole_concentration_of_nitrate_in_sea_water` | mmol m-3 |
| `O2` | `o2` | `mole_concentration_of_dissolved_molecular_oxygen_in_sea_water` | mmol m-3 |
| `PH` | `ph` | `sea_water_ph_reported_on_total_scale` | 1 |
| `PHYC` | `phyc` | `mole_concentration_of_phytoplankton_expressed_as_carbon_in_sea_water` | mmol m-3 |
| `PO4` | `po4` | `mole_concentration_of_phosphate_in_sea_water` | mmol m-3 |
| `PP` | `pp` | `net_primary_production_of_biomass_expressed_as_carbon_per_unit_area_in_sea_water` | mg m-2 day-1 |
| `PRECIPITATION_AMOUNT` | `precipitation_amount` | `precipitation_amount` | mm |
| `Q` | `q` | `specific_humidity` | kg kg-1 |
| `QA_VALUE` | `qa_value` |  | 1 |
| `RELATIVE_HUMIDITY` | `relative_humidity` | `relative_humidity` | % |
| `RRS412` | `rrs412` | `surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air` | sr-1 |
| `RRS443` | `rrs443` | `surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air` | sr-1 |
| `RRS490` | `rrs490` | `surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air` | sr-1 |
| `RRS510` | `rrs510` | `surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air` | sr-1 |
| `RRS555` | `rrs555` | `surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air` | sr-1 |
| `RRS670` | `rrs670` | `surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air` | sr-1 |
| `SAR_DIGITAL_NUMBER` | `sar_digital_number` |  | DN |
| `SEA_LEVEL_PRESSURE` | `sea_level_pressure` | `air_pressure_at_mean_sea_level` | hPa |
| `SEA_SURFACE_SALINITY` | `sea_surface_salinity` | `sea_surface_salinity` | 1e-3 |
| `SEA_SURFACE_TEMPERATURE_INSITU` | `sea_surface_temperature_insitu` | `sea_surface_temperature` | degC |
| `SI` | `si` | `mole_concentration_of_silicate_in_sea_water` | mmol m-3 |
| `SLA` | `sla` | `sea_surface_height_above_sea_level` | m |
| `SNOW_WATER_EQUIVALENT` | `snow_water_equivalent` | `lwe_thickness_of_surface_snow_amount` | mm |
| `SO` | `so` | `sea_water_salinity` | 1e-3 |
| `SOIL_TEMPERATURE_20CM` | `soil_temperature_20cm` | `soil_temperature` | degC |
| `SOIL_TEMPERATURE_5CM` | `soil_temperature_5cm` | `soil_temperature` | degC |
| `SOS` | `sos` | `sea_surface_salinity` | 1e-3 |
| `SP` | `sp` | `surface_air_pressure` | Pa |
| `SPCO2` | `spco2` | `surface_partial_pressure_of_carbon_dioxide_in_sea_water` | Pa |
| `SPM` | `spm` | `mass_concentration_of_suspended_matter_in_sea_water` | g m-3 |
| `SSH` | `ssh` | `sea_surface_height_above_geoid` | m |
| `SSRD` | `ssrd` | `surface_downwelling_shortwave_flux_in_air` | J m-2 |
| `SST` | `sst` | `sea_surface_temperature` | K |
| `SST_OBS` | `sst_obs` | `sea_surface_temperature` | K |
| `SUNSHINE_DURATION` | `sunshine_duration` | `duration_of_sunshine` | min |
| `SUNSHINE_DURATION_DAILY` | `sunshine_duration_daily` | `duration_of_sunshine` | h |
| `SURFACE_PRESSURE_HPA` | `surface_pressure_hpa` | `surface_air_pressure` | hPa |
| `SURFACE_PRESSURE_MAX_HPA` | `surface_pressure_max_hpa` | `surface_air_pressure` | hPa |
| `SURFACE_PRESSURE_MIN_HPA` | `surface_pressure_min_hpa` | `surface_air_pressure` | hPa |
| `SURFACE_SNOW_THICKNESS` | `surface_snow_thickness` | `surface_snow_thickness` | cm |
| `T` | `t` | `air_temperature` | K |
| `T2M` | `t2m` | `air_temperature` | K |
| `THETAO` | `thetao` | `sea_water_potential_temperature` | degrees_C |
| `TOA_BRIGHTNESS_TEMPERATURE` | `toa_brightness_temperature` | `toa_brightness_temperature` | K |
| `TOA_REFLECTANCE_FACTOR` | `toa_reflectance_factor` |  | 1 |
| `TOA_SPECTRAL_RADIANCE` | `toa_spectral_radiance` | `toa_outgoing_radiance_per_unit_wavelength` | uW cm-2 sr-1 nm-1 |
| `TOA_SPECTRAL_RADIANCE_WAVENUMBER` | `toa_spectral_radiance_wavenumber` | `toa_outgoing_radiance_per_unit_wavenumber` | mW m-2 sr-1 (cm-1)-1 |
| `TOTAL_CLOUD_COVER` | `total_cloud_cover` | `cloud_area_fraction` | 1 |
| `TP` | `tp` | `lwe_thickness_of_precipitation_amount` | m |
| `U` | `u` | `eastward_wind` | m s-1 |
| `U10` | `u10` | `eastward_wind` | m s-1 |
| `UGOS` | `ugos` | `surface_geostrophic_eastward_sea_water_velocity` | m s-1 |
| `UO` | `uo` | `eastward_sea_water_velocity` | m s-1 |
| `V` | `v` | `northward_wind` | m s-1 |
| `V10` | `v10` | `northward_wind` | m s-1 |
| `VGOS` | `vgos` | `surface_geostrophic_northward_sea_water_velocity` | m s-1 |
| `VISIBILITY` | `visibility` | `visibility_in_air` | km |
| `VO` | `vo` | `northward_sea_water_velocity` | m s-1 |
| `WATER_VAPOUR_PRESSURE` | `water_vapour_pressure` | `water_vapor_partial_pressure_in_air` | hPa |
| `WAVE_FROM_DIRECTION` | `wave_from_direction` | `sea_surface_wave_from_direction` | degree |
| `WAVE_PERIOD` | `wave_period` | `sea_surface_wave_period` | s |
| `WAVE_SIGNIFICANT_HEIGHT` | `wave_significant_height` | `sea_surface_wave_significant_height` | m |
| `WIND_FROM_DIRECTION` | `wind_from_direction` | `wind_from_direction` | degree |
| `WIND_FROM_DIRECTION_DAILY` | `wind_from_direction_daily` | `wind_from_direction` | degree |
| `WIND_FROM_DIRECTION_OF_GUST` | `wind_from_direction_of_gust` | `wind_from_direction` | degree |
| `WIND_SPEED` | `wind_speed` | `wind_speed` | m s-1 |
| `WIND_SPEED_DAILY_MEAN` | `wind_speed_daily_mean` | `wind_speed` | m s-1 |
| `WIND_SPEED_OF_GUST` | `wind_speed_of_gust` | `wind_speed_of_gust` | m s-1 |
| `WIND_SPEED_OF_GUST_DAILY` | `wind_speed_of_gust_daily` | `wind_speed_of_gust` | m s-1 |
| `W_OMEGA` | `w` | `lagrangian_tendency_of_air_pressure` | Pa s-1 |
| `XCH4` | `xch4` | `dry_atmosphere_mole_fraction_of_methane` | 1e-9 |
| `XCH4_BC` | `xch4_bias_corrected` | `dry_atmosphere_mole_fraction_of_methane` | 1e-9 |
| `XCH4_PRECISION` | `xch4_precision` |  | 1e-9 |
| `Z` | `z` | `geopotential` | m2 s-2 |
| `ZOOC` | `zooc` | `mole_concentration_of_zooplankton_expressed_as_carbon_in_sea_water` | mmol m-3 |
| `ZSD` | `zsd` | `secchi_depth_of_sea_water` | m |

## Validation

::: geocontracts.validate_variable
::: geocontracts.validate_dataset
::: geocontracts.apply_cf_attrs
::: geocontracts.ValidationReport
::: geocontracts.Issue
::: geocontracts.Severity

## Requests

::: geocontracts.BBox
::: geocontracts.TimeRange
::: geocontracts.DepthRange
::: geocontracts.PressureLevels

## Subsetting

On xarray datasets.

::: geocontracts.subset_bbox
::: geocontracts.subset_time
::: geocontracts.subset_where

## `geocontracts.cf`

Coordinate validation, time decoding, and renames to and from CF standard
names. The matching operators are in `xrops.cf`.

::: geocontracts.cf.LATITUDE_ALIASES
::: geocontracts.cf.LONGITUDE_ALIASES
::: geocontracts.cf.check_dataset_coords
::: geocontracts.cf.decode_cf_time
::: geocontracts.cf.rename_coords
::: geocontracts.cf.rename_from_cf_standard_names
::: geocontracts.cf.rename_to_cf_standard_names
::: geocontracts.cf.rename_variables
::: geocontracts.cf.validate_latitude
::: geocontracts.cf.validate_longitude
::: geocontracts.cf.validate_time
