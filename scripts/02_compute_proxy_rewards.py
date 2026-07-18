"""Verify the within-benchmark proxy ranking reported in manuscript Table 4."""

from pathlib import Path
import sys

import pandas as pd


REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "results" / "tables" / "table4_proxy_vs_simulated_ranking.csv"

EXPECTED_REWARDS = {
    "Optimised 27/30 °C": -2.501,
    "Occupancy 26/30 °C": -3.159,
    "DQN-derived mean approximation (27/28 °C)": -4.178,
    "Fixed 26 °C": -9.960,
}

EXPECTED_PROXY_ORDER = list(EXPECTED_REWARDS)
EXPECTED_SIMULATED_ORDER = [
    "Optimised 27/30 °C",
    "DQN-derived mean approximation (27/28 °C)",
    "Occupancy 26/30 °C",
    "Fixed 26 °C",
]


def main() -> None:
    frame = pd.read_csv(TABLE)
    reward_col = "Proxy reward (Kenitra)"
    cooling_col = "Simulated cooling Kenitra (kWh_th/m2·yr)"

    failures: list[str] = []
    loaded = dict(zip(frame["Setpoint case"], frame[reward_col]))
    for name, expected in EXPECTED_REWARDS.items():
        if name not in loaded or abs(float(loaded[name]) - expected) > 1e-9:
            failures.append(f"Proxy reward mismatch for {name}")

    proxy_order = frame.sort_values(reward_col, ascending=False)["Setpoint case"].tolist()
    simulated_order = frame.sort_values(cooling_col)["Setpoint case"].tolist()
    if proxy_order != EXPECTED_PROXY_ORDER:
        failures.append("Unexpected proxy ranking")
    if simulated_order != EXPECTED_SIMULATED_ORDER:
        failures.append("Unexpected simulated cooling-demand ranking")

    print(frame.to_string(index=False))
    print("\nProxy order:", " > ".join(proxy_order))
    print("Simulated cooling order:", " < ".join(simulated_order))

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        raise SystemExit(1)

    print("\nAll Table 4 consistency checks passed.")


if __name__ == "__main__":
    main()
