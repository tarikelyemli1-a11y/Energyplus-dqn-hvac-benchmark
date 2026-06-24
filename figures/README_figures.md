# Figures

This folder contains the main figures used in the manuscript and supplementary figures removed from the main text for length reasons.

## Main manuscript figures

- `figure1_workflow.png` — audit-based benchmarking and EnergyPlus/OpenStudio physical-validation workflow.
- `figure2_openstudio_geometry.jpg` — OpenStudio 3D geometry of the modelled 80 m² apartment.
- `figure3_temperature_comparison.png` — EnergyPlus versus calibrated simplified-model indoor-temperature comparison across calibration and holdout windows.
- `figure4_energyplus_cooling_demand.png` — annual cooling demand under Kenitra and Marrakech climates for the four candidate policies.

## Supplementary figures

The folder `supplementary_removed_figures/` contains additional figures supporting the manuscript but removed from the main text to respect the journal page limit. These include calibration diagnostics, conceptual comparisons, DQN learning curves, action-distribution analyses, thermal-authority diagnostics, and reward-decomposition plots.

## Notes

- The EnergyPlus/OpenStudio validation uses the DQN mean setpoint profile (approximately 27/28 °C), not a full hourly replay of the learned controller.
- Supplementary figures are provided for transparency and reproducibility.
