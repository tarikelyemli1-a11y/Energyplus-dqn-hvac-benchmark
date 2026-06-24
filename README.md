# EnergyPlus-informed RL-HVAC benchmark audit

This repository contains the processed data, source code, reproduction scripts, figures, and supplementary material associated with the manuscript:

**Auditing Reinforcement-Learning HVAC Benchmarks: When Reward Improvement Does Not Reflect Real Thermal Control**

The repository supports reproduction and verification of the main quantitative results reported in the manuscript:

- Table 2: closed-loop authority/effect audit;
- Table 3: EnergyPlus/OpenStudio annual cooling validation;
- Table 4: proxy-based ranking versus physical cooling-energy ranking;
- Figure 4: annual cooling demand under the Kenitra and Marrakech climates.

## Repository structure

```text
energyplus-dqn-hvac-benchmark/
├── data/
│   └── processed/
│       ├── 00_canonical_energyplus_hourly.csv
│       └── 01_selected_periods.csv
│
├── results/
│   ├── tables/
│   │   ├── table2_closed_loop_audit.csv
│   │   ├── table3_energyplus_validation.csv
│   │   └── table4_proxy_vs_physical_ranking.csv
│   └── figures/
│       └── figure4_energyplus_cooling.png
│
├── figures/
│   ├── figure1_workflow.png
│   ├── figure2_openstudio_geometry.jpg
│   ├── figure3_temperature_comparison.png
│   ├── figure4_energyplus_cooling_demand.png
│   └── supplementary_removed_figures/
│
├── scripts/
│   ├── check_repository_contents.py
│   ├── train_dqn_v3.py
│   ├── run_r11_action_distribution.py
│   ├── 01_run_closed_loop_audit.py
│   ├── 02_compute_proxy_rewards.py
│   └── 03_build_tables.py
│
├── src/
│   ├── closed_loop_audit.py
│   ├── dqn_agent.py
│   ├── reward_v3.py
│   ├── rule_based_policies.py
│   └── simplified_environment.py
│
├── README.md
├── requirements.txt
├── data_dictionary.md
└── MANIFEST.json
```

## Installation

```bash
pip install -r requirements.txt
```

## Reproducing the main results

Run the following scripts from the repository root:

```bash
python scripts/01_run_closed_loop_audit.py
python scripts/02_compute_proxy_rewards.py
python scripts/03_build_tables.py
```

These scripts are verification scripts. They recompute or verify the values supported by the deposited data, check them against the published tables, and fail loudly if a mismatch is detected.

## What each reproduction script does

- `01_run_closed_loop_audit.py` verifies the closed-loop authority/effect audit and Table 2.
- `02_compute_proxy_rewards.py` verifies the within-benchmark proxy ranking and Table 4.
- `03_build_tables.py` verifies Table 3 conversions, confirms the physical ranking, and regenerates Figure 4.

## Notes on interpretation

The benchmark reward contains a designed setpoint-dependent energy proxy. This proxy has no physical unit, is not calibrated against EnergyPlus electricity consumption, and must not be interpreted as kWh savings.

The EnergyPlus/OpenStudio physical-validation case for the DQN uses the learned policy's mean occupied/unoccupied setpoint profile, approximately 27/28 °C. It should be interpreted as a physical consistency check of the learned policy's mean behaviour, not as a full hourly replay of the trained controller.

Supplementary figures and tables removed from the main manuscript for length reasons are provided in the repository for transparency and reproducibility.

## Data availability

Processed EnergyPlus hourly outputs, calibration and evaluation windows, source-code files, rule-based controller scripts, closed-loop audit outputs, EnergyPlus/OpenStudio physical-validation results, DQN hyperparameters, training curves, action-distribution analyses, and reward-weight sensitivity analyses are included in this repository or in the documented supplementary folders.
