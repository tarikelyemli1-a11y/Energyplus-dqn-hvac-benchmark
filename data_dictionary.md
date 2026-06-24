# Data dictionary

This file describes the main variables and files used in the EnergyPlus-informed RL-HVAC benchmark audit.

## Main variables

- `period_label`: label of the calibration, holdout, or evaluation window.
- `controller`: evaluated controller or policy.
- `policy`: cooling-setpoint policy name used in EnergyPlus/OpenStudio validation.
- `seed`: DQN random seed.
- `step`: hourly step within an evaluation window.
- `setpoint`: selected cooling setpoint in °C.
- `occupancy`: binary occupancy state; `1` = occupied, `0` = unoccupied.
- `T_ref`: EnergyPlus indoor reference temperature used for calibration and comparison.
- `T_out`: outdoor dry-bulb temperature used by the simplified environment.
- `outdoor_temperature`: EnergyPlus outdoor dry-bulb temperature, when exported under a descriptive column name.
- `T_simplified`: indoor temperature predicted by the calibrated lightweight thermal model.
- `comfort_component`: comfort part of the benchmark reward.
- `energy_component`: designed setpoint-dependent energy-proxy component; not kWh.
- `switching_component`: setpoint-switching penalty.
- `proxy_reward`: mean within-benchmark reward used for proxy-based ranking.
- `available_authority_hours`: hours where alternative valid actions could change the next thermal state by more than 0.10 °C.
- `actual_effect_hours`: hours where the selected action produced a realised thermal effect above 0.10 °C.
- `realised_effect_hours`: same concept as `actual_effect_hours`, used in manuscript tables.
- `cooling_activations`: simplified cooling-correction activations.
- `authority_use_ratio`: realised-effect hours divided by available-authority hours.
- `cooling_demand_kBtu`: annual EnergyPlus/OpenStudio cooling demand in kBtu/year.
- `cooling_demand_kWh_th`: annual thermal cooling demand converted from kBtu to kWh_th/year.
- `physical_cooling_kWh_m2`: annual thermal cooling demand in kWh_th/m²/year.
- `indicative_electricity_kWh_COP3`: indicative electricity estimate obtained by dividing thermal cooling demand by COP = 3.0.

## Important interpretation notes

The energy proxy is not calibrated against physical HVAC electricity consumption and must not be interpreted as kWh savings.

The EnergyPlus/OpenStudio validation reports thermal cooling demand under Ideal Air Loads. The indicative electrical estimate uses a uniform COP = 3.0 and therefore does not affect policy ranking.

The DQN physical-validation case uses the learned policy's mean occupied/unoccupied setpoint profile, approximately 27/28 °C. It is a physical consistency check of the mean behaviour, not an exact hourly replay of the trained controller.

## Main data files

- `data/processed/00_canonical_energyplus_hourly.csv`: processed hourly EnergyPlus data used for calibration and audit windows.
- `data/processed/01_selected_periods.csv`: selected calibration, holdout, and evaluation windows.
- `results/tables/table2_closed_loop_audit.csv`: published Table 2 audit summary.
- `results/tables/table3_energyplus_validation.csv`: published Table 3 EnergyPlus/OpenStudio physical-validation results.
- `results/tables/table4_proxy_vs_physical_ranking.csv`: published Table 4 proxy-based versus physical ranking comparison.
