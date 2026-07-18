# Environmental performance assessment of intelligent cooling control benchmarks in Moroccan residential buildings

This repository contains the processed data, source code, reproduction scripts, tables, and figures associated with the revised manuscript submitted to the *Journal of Ecological Engineering*.

The deposited material supports the main results reported in the manuscript:

- Table 2: closed-loop policy-influence audit over five evaluation windows;
- Table 3: annual EnergyPlus thermal cooling demand for four thermostat schedules and two Moroccan climates;
- Table 4: within-benchmark proxy ranking versus simulated cooling-demand ranking;
- Figures 1-4 and supplementary diagnostic figures.

The published numerical results are treated as fixed reference values. The scripts verify their consistency and reproducibility; they do not redefine the reported experiment.

## Repository structure

```text
energyplus-dqn-hvac-benchmark/
├── data/
│   └── processed/
│       ├── 00_canonical_energyplus_hourly.csv
│       ├── 01_selected_periods.csv
│       └── 02_dqn_actions_enriched.csv
├── results/
│   ├── tables/
│   │   ├── table1_thermal_context.csv
│   │   ├── table2_closed_loop_audit.csv
│   │   ├── table2_authority_by_window.csv
│   │   ├── table3_energyplus_simulation.csv
│   │   └── table4_proxy_vs_simulated_ranking.csv
│   └── figures/
├── figures/
│   ├── figure1_workflow.png
│   ├── figure2_openstudio_geometry.png
│   ├── figure3_temperature_comparison.png
│   ├── figure4_energyplus_cooling_demand.png
│   └── supplementary_removed_figures/
├── scripts/
├── src/
├── README.md
├── requirements.txt
├── data_dictionary.md
└── MANIFEST.json
```

## Installation

```bash
pip install -r requirements.txt
```

## Reproducing the main checks

Run the scripts from the repository root:

```bash
python scripts/01_run_closed_loop_audit.py
python scripts/02_compute_proxy_rewards.py
python scripts/03_build_tables.py
python scripts/check_repository_contents.py
```

`01_run_closed_loop_audit.py` reconstructs the 71 evaluable transitions in each of the five 72-state windows. It reproduces 209 available-authority hours, including 41 h from the independent stress-test window, and reports the three seed-specific DQN action sequences separately from the DQN-derived mean setpoint rule.

`02_compute_proxy_rewards.py` verifies the within-benchmark proxy ordering reported in Table 4.

`03_build_tables.py` verifies the annual EnergyPlus conversions, reductions, and cooling-demand ranking reported in Table 3 and regenerates the plotting data for Figure 4.

`run_r11_action_distribution.py` reconstructs the deposited DQN action-distribution, hourly-mean-setpoint, and switching summaries from the seed-specific action file.

## Interpretation

The benchmark energy term is a designed proxy with no physical unit. It is not calibrated against EnergyPlus cooling load, measured HVAC electricity, compressor power, or equipment-level energy use and must not be interpreted as kWh.

The three trained DQN policies correspond to random seeds 0-2. Their actual hourly action sequences are evaluated separately in the closed-loop audit. The `DQN-derived mean setpoint rule (27/28 °C)` is an occupancy-conditioned approximation built from the setpoints selected by those policies. In EnergyPlus, the corresponding `DQN-derived mean setpoint schedule (27/28 °C)` is a prescribed two-level thermostat schedule. It is not an exact hourly replay of any trained DQN policy.

EnergyPlus results report annual zone cooling thermal load supplied by the Ideal Loads Air System. Values in `kWh_th` are thermal demand. Values in `kWh_el` are indicative post-processed estimates using a uniform seasonal COP of 3.0; this common conversion does not affect the schedule ranking.

The EnergyPlus stage is a simulation-based assessment. It is not described as physical validation. The comparison is comfort-constrained at the prescribed occupied-setpoint level and does not establish equivalence of operative temperature, PMV, PPD, or occupant-experienced comfort.

## Weather files

The annual simulations used the following unmodified TMYx EPW files from Climate.OneBuilding.org, constructed from NCEI ISD and ERA5 data for the 2011-2025 period of record:

- Kenitra: `MAR_RK_Kenitra.AP-Port.Lyautey.601200_TMYx.2011-2025.epw`;
- Marrakech: `MAR_MS_Marrakesh-Menara.AP.602300_TMYx.2011-2025.epw`.

Full EnergyPlus/OpenStudio model files are available from the corresponding author upon reasonable request.
