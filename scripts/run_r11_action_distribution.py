
"""
R11 action-distribution analysis.

This script reproduces:
- DQN action distribution by occupancy state,
- DQN mean setpoint by hour of day,
- switching summary by period.

Expected input:
    r11_5f_01_dqn_actions_enriched.csv

The script searches in:
    data/
    results/
    results/extracted_archives/
"""

from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SEARCH_DIRS = [
    ROOT / "data" / "processed",
    ROOT / "data",
    ROOT / "results",
    ROOT / "results" / "extracted_archives",
]

OUT_DIR = ROOT / "results" / "recomputed_r11"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_actions_file():
    candidates = []

    for d in SEARCH_DIRS:
        if d.exists():
            candidates.extend(d.rglob("r11_5f_01_dqn_actions_enriched.csv"))
            candidates.extend(d.rglob("*dqn_actions_enriched*.csv"))

    if not candidates:
        raise FileNotFoundError("Could not find r11_5f_01_dqn_actions_enriched.csv")

    return candidates[0]


def main():
    path = find_actions_file()
    print("Using:", path)

    df = pd.read_csv(path)

    if "hour" not in df.columns:
        df["hour"] = df["step"].astype(int) % 24

    # Action distribution by occupancy
    action_dist = (
        df.groupby(["occupancy_label", "setpoint"])
        .size()
        .reset_index(name="count")
    )

    totals = action_dist.groupby("occupancy_label")["count"].transform("sum")
    action_dist["percentage"] = 100 * action_dist["count"] / totals

    action_dist.to_csv(OUT_DIR / "r11_action_distribution_by_occupancy.csv", index=False)

    # Hourly mean setpoint
    hourly = (
        df.groupby("hour")
        .agg(
            mean_setpoint=("setpoint", "mean"),
            std_setpoint=("setpoint", "std"),
            n_actions=("setpoint", "count"),
        )
        .reset_index()
    )

    hourly.to_csv(OUT_DIR / "r11_hourly_mean_setpoint.csv", index=False)

    # Hour + occupancy
    hourly_occ = (
        df.groupby(["hour", "occupancy_label"])
        .agg(
            mean_setpoint=("setpoint", "mean"),
            n_actions=("setpoint", "count"),
        )
        .reset_index()
    )

    hourly_occ.to_csv(OUT_DIR / "r11_hourly_mean_setpoint_by_occupancy.csv", index=False)

    # Switching by period and seed
    df = df.sort_values(["period_label", "seed", "step"]).copy()
    df["prev_setpoint"] = df.groupby(["period_label", "seed"])["setpoint"].shift(1)
    df["switch"] = (df["setpoint"] != df["prev_setpoint"]) & df["prev_setpoint"].notna()

    switching = (
        df.groupby(["period_label", "seed"])
        .agg(
            actions=("setpoint", "count"),
            switches=("switch", "sum"),
            mean_setpoint=("setpoint", "mean"),
            std_setpoint=("setpoint", "std"),
        )
        .reset_index()
    )

    switching["switch_rate"] = switching["switches"] / (switching["actions"] - 1)

    switching_summary = (
        switching.groupby("period_label")
        .agg(
            mean_actions=("actions", "mean"),
            mean_switches=("switches", "mean"),
            mean_switch_rate=("switch_rate", "mean"),
            mean_setpoint=("mean_setpoint", "mean"),
            std_setpoint=("std_setpoint", "mean"),
        )
        .reset_index()
    )

    switching_summary.to_csv(OUT_DIR / "r11_switching_summary_by_period.csv", index=False)

    print("\nSaved outputs to:", OUT_DIR)
    print("\nHourly mean setpoint:")
    print(hourly)

    print("\nAction distribution:")
    print(action_dist)


if __name__ == "__main__":
    main()
