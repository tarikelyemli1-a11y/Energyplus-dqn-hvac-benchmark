# Figures

- `figure1_workflow.png`: audit workflow ending with an EnergyPlus simulation-based assessment.
- `figure2_openstudio_geometry.png`: OpenStudio geometry of the 80 m2 apartment.
- `figure3_temperature_comparison.png`: EnergyPlus and simplified-model trajectories with residual panels for the calibration and holdout windows.
- `figure4_energyplus_cooling_demand.png`: annual specific thermal cooling demand for the four thermostat schedules in Kenitra and Marrakech.

Figure 4 contains no statistical error bars because each bar is one deterministic annual EnergyPlus run. The two climates are shown separately and provide the climate contrast examined in the manuscript.

The DQN-related EnergyPlus case is the DQN-derived 27/28 °C mean setpoint schedule, a rounded occupancy-conditioned approximation. It is not an exact hourly replay of any trained DQN policy.
