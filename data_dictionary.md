# Data dictionary

## Terminology

- **trained DQN policy**: one state-to-action mapping learned with random seed 0, 1, or 2;
- **seed-specific DQN action sequence**: hourly setpoints selected by one trained DQN policy over the evaluation windows;
- **rule**: deterministic setpoint-selection logic evaluated in the simplified benchmark;
- **schedule**: prescribed thermostat-setpoint sequence used in EnergyPlus;
- **DQN-derived mean setpoint approximation**: occupancy-conditioned average across the three trained policies, represented as 27 °C when occupied and 28 °C when unoccupied; not an exact hourly replay.

## Main variables

- `period_label`: calibration, holdout, or stress-test window label.
- `seed`: DQN random seed (0, 1, or 2).
- `step`: hourly position within a selected window.
- `setpoint`: selected cooling setpoint in °C.
- `occupancy`: binary occupancy state (`1` occupied; `0` unoccupied).
- `T_ref`: EnergyPlus indoor reference temperature in °C.
- `T_out`: outdoor dry-bulb temperature in °C.
- `T_simplified`: indoor temperature predicted by the simplified model in °C.
- `available_authority`: indicator that the span of counterfactual next-state temperatures exceeds 0.10 °C.
- `authority_span_C`: difference between maximum and minimum counterfactual next-state temperatures in °C.
- `realised_effect`: selected-action cooling correction above 0.10 °C.
- `cooling_activations`: number of non-zero simplified cooling corrections.
- `authority-use ratio`: realised-effect hours divided by available-authority hours.
- `proxy_reward`: mean within-benchmark reward; dimensionless and not an energy quantity.
- `Thermal cooling demand (kWh_th/yr)`: annual Ideal Loads zone cooling thermal load.
- `Specific thermal cooling demand (kWh_th/m2·yr)`: annual thermal cooling demand divided by the 80 m2 floor area.
- `Indicative annual electricity use (kWh_el/yr; COP=3)`: thermal load divided by a uniform COP of 3.0.

## Main files

- `data/processed/00_canonical_energyplus_hourly.csv`: processed hourly EnergyPlus variables used for calibration and audit windows.
- `data/processed/01_selected_periods.csv`: start/end indices and metadata for the calibration, holdout, and stress-test windows.
- `data/processed/02_dqn_actions_enriched.csv`: actual seed-specific DQN setpoints over the five evaluation windows.
- `results/tables/table1_thermal_context.csv`: Table 1 heating-plus-cooling thermal context for the initial and occupancy-scheduled Ideal Loads configurations.
- `results/tables/table2_closed_loop_audit.csv`: seven audit cases reported in manuscript Table 2.
- `results/tables/table2_authority_by_window.csv`: separate contribution of each evaluation window to the 209 available-authority hours.
- `results/tables/table3_energyplus_simulation.csv`: annual EnergyPlus cooling results and reductions for both climates.
- `results/tables/table4_proxy_vs_simulated_ranking.csv`: proxy ranking versus Kenitra simulated cooling-demand ranking; the EnergyPlus ranking is identical for Marrakech.

## Interpretation limits

The energy proxy has no physical unit and is not intended to estimate kWh. EnergyPlus values are simulation outputs, not measured building performance. The 27/28 °C DQN-derived schedule is an approximation of average setpoint behaviour, not an exact replay of a trained DQN policy.
