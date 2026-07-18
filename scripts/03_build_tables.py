"""Verify manuscript Table 3 and regenerate a reproducible Figure 4 copy."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "results" / "tables" / "table3_energyplus_simulation.csv"
OUTPUT_FIGURE = REPO / "results" / "figures" / "figure4_energyplus_cooling_reproduced.png"
FLOOR_AREA_M2 = 80.0
COP = 3.0

SCHEDULES = [
    "Optimised schedule (27/30 °C)",
    "DQN-derived mean setpoint schedule (27/28 °C)",
    "Occupancy schedule (26/30 °C)",
    "Fixed setpoint schedule (26 °C)",
]
LABELS = [
    "Optimised\n(27/30 °C)",
    "DQN-derived mean\n(27/28 °C)",
    "Occupancy-based\n(26/30 °C)",
    "Fixed\n(26 °C)",
]


def main() -> None:
    frame = pd.read_csv(TABLE)
    thermal = "Thermal cooling demand (kWh_th/yr)"
    specific = "Specific thermal cooling demand (kWh_th/m2·yr)"
    electricity = "Indicative annual electricity use (kWh_el/yr; COP=3)"
    reduction = "Reduction vs fixed 26 (%)"

    failures: list[str] = []
    if not np.allclose(frame[thermal] / FLOOR_AREA_M2, frame[specific], atol=0.06):
        failures.append("Specific thermal demand conversion mismatch")
    if not np.allclose(frame[thermal] / COP, frame[electricity], atol=0.6):
        failures.append("Indicative COP conversion mismatch")

    expected_order = SCHEDULES
    for climate in ("Kenitra", "Marrakech"):
        part = frame[frame["Climate"] == climate]
        order = part.sort_values(specific)["Thermostat schedule"].tolist()
        if order != expected_order:
            failures.append(f"Unexpected cooling-demand ranking for {climate}")

        fixed = float(part.loc[part["Thermostat schedule"] == SCHEDULES[-1], specific].iloc[0])
        calculated = 100.0 * (fixed - part[specific]) / fixed
        if not np.allclose(calculated, part[reduction], atol=0.11):
            failures.append(f"Reduction mismatch for {climate}")

    print(frame.to_string(index=False))
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        raise SystemExit(1)

    kenitra = frame[frame["Climate"] == "Kenitra"].set_index("Thermostat schedule").loc[SCHEDULES]
    marrakech = frame[frame["Climate"] == "Marrakech"].set_index("Thermostat schedule").loc[SCHEDULES]
    x = np.arange(len(SCHEDULES))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    blue = ax.bar(x - width / 2, kenitra[specific], width, color="#2f78d0", label="Kenitra (mild Atlantic)")
    orange = ax.bar(x + width / 2, marrakech[specific], width, color="#e58a17", hatch="//", edgecolor="white", label="Marrakech (hot semi-arid)")
    ax.bar_label(blue, fmt="%.1f", padding=4)
    ax.bar_label(orange, fmt="%.1f", padding=4)
    ax.set_ylabel("Annual specific thermal cooling demand\n(kWh$_{th}$/m²·yr)")
    ax.set_xlabel("Thermostat schedule")
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 70)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FIGURE, dpi=300)
    plt.close(fig)

    print(f"\nReproduced Figure 4: {OUTPUT_FIGURE.relative_to(REPO)}")
    print("All Table 3 consistency checks passed.")


if __name__ == "__main__":
    main()
