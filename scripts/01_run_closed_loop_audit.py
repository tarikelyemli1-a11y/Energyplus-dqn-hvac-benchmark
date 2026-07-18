"""
Reproduce the closed-loop policy-influence audit reported in Table 2.

The script implements exactly the simplified thermal dynamics reported in the
manuscript (Eqs. 1-4), evaluates 71 transitions in each of the five 72-state
windows, and audits:

* the actual action sequences selected by DQN seeds 0, 1, and 2;
* the DQN-derived mean setpoint rule (27/28 degC);
* the optimised deterministic rule (27/30 degC);
* the occupancy rule (26/30 degC); and
* the fixed setpoint rule (26 degC).

Required repository inputs
--------------------------
data/processed/00_canonical_energyplus_hourly.csv
data/processed/01_selected_periods.csv
data/processed/02_dqn_actions_enriched.csv

Outputs
-------
results/tables/table2_closed_loop_audit.csv
results/tables/table2_authority_by_window.csv

Usage
-----
python scripts/01_run_closed_loop_audit.py
python scripts/01_run_closed_loop_audit.py --repo /path/to/repository
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


ALPHA = 0.005
DEADBAND_C = 0.5
AUTHORITY_THRESHOLD_C = 0.10
EFFECT_THRESHOLD_C = 0.10

ACTIONS_OCCUPIED = (24.0, 25.0, 26.0, 27.0)
ACTIONS_UNOCCUPIED = (26.0, 27.0, 28.0, 29.0, 30.0)

AUDIT_WINDOWS = (
    "peak_summer",
    "warm_shoulder",
    "early_summer",
    "late_summer",
    "high_demand_stress_test",
)

EXPECTED_SEEDS = (0, 1, 2)
EXPECTED_STATES_PER_WINDOW = 72
EXPECTED_TRANSITIONS_PER_WINDOW = 71


def clip(value: float, lower: float, upper: float) -> float:
    """Return value bounded to the closed interval [lower, upper]."""
    return min(max(float(value), float(lower)), float(upper))


def passive_temperature(
    t_int: float,
    t_out: float,
    alpha: float = ALPHA,
) -> float:
    """Equation (1): passive indoor-temperature drift."""
    return float(t_int + alpha * (t_out - t_int))


def cooling_strength(setpoint: float) -> float:
    """Equation (2): setpoint-dependent maximum cooling correction."""
    return clip(2.0 - 0.4 * (setpoint - 24.0), 0.0, 2.0)


def step_temperature(
    t_int: float,
    t_out: float,
    setpoint: float,
    alpha: float = ALPHA,
    deadband: float = DEADBAND_C,
) -> tuple[float, float, float]:
    """Equations (1)-(4): return (T_next, T_passive, C_t)."""
    t_passive = passive_temperature(t_int, t_out, alpha)

    if t_passive > setpoint + deadband:
        correction = min(
            t_passive - setpoint,
            cooling_strength(setpoint),
        )
    else:
        correction = 0.0

    t_next = t_passive - correction
    return float(t_next), float(t_passive), float(correction)


def valid_actions(occupied: bool) -> tuple[float, ...]:
    """Return the occupancy-constrained valid action set."""
    return ACTIONS_OCCUPIED if occupied else ACTIONS_UNOCCUPIED


def first_existing(candidates: list[Path], description: str) -> Path:
    """Return the first existing candidate path or raise a useful error."""
    for path in candidates:
        if path.exists():
            return path

    formatted = "\n  ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Could not find {description}. Checked:\n  {formatted}"
    )


def require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    """Validate required input columns."""
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def load_inputs(repo: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the canonical hourly data, selected periods, and DQN actions."""
    data = repo / "data"
    processed = data / "processed"

    hourly_path = first_existing(
        [
            processed / "00_canonical_energyplus_hourly.csv",
            data / "00_canonical_energyplus_hourly.csv",
        ],
        "canonical EnergyPlus hourly data",
    )
    periods_path = first_existing(
        [
            processed / "01_selected_periods.csv",
            data / "01_selected_periods.csv",
        ],
        "selected-period metadata",
    )
    actions_path = first_existing(
        [
            processed / "02_dqn_actions_enriched.csv",
            processed / "02_dqn_actions_enriched.csv.csv",
            data / "02_dqn_actions_enriched.csv",
            data / "02_dqn_actions_enriched.csv.csv",
        ],
        "seed-specific DQN action data",
    )

    hourly = pd.read_csv(hourly_path)
    periods = pd.read_csv(periods_path)
    actions = pd.read_csv(actions_path)

    require_columns(
        hourly,
        {"T_ref", "T_out", "occupancy"},
        str(hourly_path),
    )
    require_columns(
        periods,
        {"period_label", "start_index", "end_index", "n_hours"},
        str(periods_path),
    )
    require_columns(
        actions,
        {"seed", "period_label", "step", "setpoint"},
        str(actions_path),
    )

    return hourly, periods, actions


def build_transition_frame(
    hourly: pd.DataFrame,
    periods: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the 355-state-transition audit frame and per-window summary."""
    period_map = periods.set_index("period_label", drop=False)
    missing_windows = sorted(set(AUDIT_WINDOWS) - set(period_map.index))
    if missing_windows:
        raise ValueError(
            f"Selected-period file is missing audit windows: {missing_windows}"
        )

    transition_rows: list[dict] = []
    window_rows: list[dict] = []

    for label in AUDIT_WINDOWS:
        period = period_map.loc[label]
        start = int(period["start_index"])
        end = int(period["end_index"])
        expected_states = int(period["n_hours"])
        window = hourly.iloc[start : end + 1].copy().reset_index(drop=True)

        if expected_states != EXPECTED_STATES_PER_WINDOW:
            raise ValueError(
                f"{label}: n_hours={expected_states}; expected "
                f"{EXPECTED_STATES_PER_WINDOW}."
            )
        if len(window) != expected_states:
            raise ValueError(
                f"{label}: selected {len(window)} states; expected {expected_states}."
            )

        # A 72-state window has 71 evaluable within-window transitions.
        transition_window = window.iloc[:-1].copy().reset_index(drop=True)
        if len(transition_window) != EXPECTED_TRANSITIONS_PER_WINDOW:
            raise AssertionError(f"Unexpected transition count for {label}.")

        authority_hours = 0
        for step, row in transition_window.iterrows():
            occupied = bool(row["occupancy"])
            counterfactual_next = [
                step_temperature(
                    float(row["T_ref"]),
                    float(row["T_out"]),
                    action,
                )[0]
                for action in valid_actions(occupied)
            ]
            authority_span = max(counterfactual_next) - min(counterfactual_next)
            has_authority = authority_span > AUTHORITY_THRESHOLD_C
            authority_hours += int(has_authority)

            transition_rows.append(
                {
                    "period_label": label,
                    "step": int(step),
                    "T_ref": float(row["T_ref"]),
                    "T_out": float(row["T_out"]),
                    "occupancy": int(occupied),
                    "authority_span_C": float(authority_span),
                    "available_authority": int(has_authority),
                }
            )

        window_rows.append(
            {
                "period_label": label,
                "n_states": len(window),
                "n_transitions": len(transition_window),
                "available_authority_h": authority_hours,
            }
        )

    transitions = pd.DataFrame(transition_rows)
    by_window = pd.DataFrame(window_rows)
    return transitions, by_window


def audit_selected_setpoints(
    transitions: pd.DataFrame,
    selected_setpoints: pd.Series,
) -> tuple[int, int]:
    """Return realised-effect hours and cooling activations."""
    if len(selected_setpoints) != len(transitions):
        raise ValueError(
            "Selected-setpoint sequence length does not match transition frame."
        )

    realised = 0
    activations = 0
    for (_, row), setpoint in zip(
        transitions.iterrows(),
        selected_setpoints,
        strict=True,
    ):
        _, _, correction = step_temperature(
            float(row["T_ref"]),
            float(row["T_out"]),
            float(setpoint),
        )
        realised += int(correction > EFFECT_THRESHOLD_C)
        activations += int(correction > 0.0)

    return realised, activations


def deterministic_setpoints(
    transitions: pd.DataFrame,
    occupied_setpoint: float,
    unoccupied_setpoint: float,
) -> pd.Series:
    """Build a two-level occupancy-conditioned setpoint sequence."""
    return transitions["occupancy"].map(
        {1: float(occupied_setpoint), 0: float(unoccupied_setpoint)}
    )


def build_table2(
    transitions: pd.DataFrame,
    actions: pd.DataFrame,
) -> pd.DataFrame:
    """Compute all seven rows reported in manuscript Table 2."""
    authority_hours = int(transitions["available_authority"].sum())
    rows: list[dict] = []

    def add_case(name: str, setpoints: pd.Series) -> None:
        realised, activations = audit_selected_setpoints(transitions, setpoints)
        ratio = realised / authority_hours if authority_hours else 0.0
        rows.append(
            {
                "Audit case": name,
                "Available authority (h)": authority_hours,
                "Realised effect (h)": realised,
                "Cooling activations": activations,
                "Authority-use ratio": round(ratio, 3),
            }
        )

    actions = actions.copy()
    actions["seed"] = pd.to_numeric(actions["seed"], errors="raise").astype(int)
    actions["step"] = pd.to_numeric(actions["step"], errors="raise").astype(int)

    for seed in EXPECTED_SEEDS:
        seed_actions = actions.loc[
            actions["seed"] == seed,
            ["period_label", "step", "setpoint"],
        ].copy()

        duplicated = seed_actions.duplicated(["period_label", "step"])
        if duplicated.any():
            raise ValueError(f"Seed {seed} contains duplicate period/step actions.")

        merged = transitions[["period_label", "step"]].merge(
            seed_actions,
            on=["period_label", "step"],
            how="left",
            validate="one_to_one",
        )
        if merged["setpoint"].isna().any():
            missing = merged.loc[
                merged["setpoint"].isna(), ["period_label", "step"]
            ]
            raise ValueError(
                f"Seed {seed} is missing actions for:\n{missing.to_string(index=False)}"
            )

        add_case(f"DQN seed {seed} action sequence", merged["setpoint"])

    add_case(
        "DQN-derived mean setpoint rule (27/28 °C)",
        deterministic_setpoints(transitions, 27.0, 28.0),
    )
    add_case(
        "Optimised rule (27/30 °C)",
        deterministic_setpoints(transitions, 27.0, 30.0),
    )
    add_case(
        "Occupancy rule (26/30 °C)",
        deterministic_setpoints(transitions, 26.0, 30.0),
    )
    add_case(
        "Fixed setpoint rule (26 °C)",
        deterministic_setpoints(transitions, 26.0, 26.0),
    )

    return pd.DataFrame(rows)


def verify_manuscript_results(
    table2: pd.DataFrame,
    by_window: pd.DataFrame,
) -> None:
    """Fail loudly if regenerated results differ from the revised manuscript."""
    expected_authority_by_window = {
        "peak_summer": 42,
        "warm_shoulder": 42,
        "early_summer": 42,
        "late_summer": 42,
        "high_demand_stress_test": 41,
    }
    observed = dict(
        zip(
            by_window["period_label"],
            by_window["available_authority_h"],
            strict=True,
        )
    )
    if observed != expected_authority_by_window:
        raise AssertionError(
            "Per-window authority differs from the manuscript.\n"
            f"Expected: {expected_authority_by_window}\nObserved: {observed}"
        )

    expected_effects = [1, 4, 0, 0, 0, 0, 0]
    expected_activations = [1, 4, 0, 0, 0, 0, 0]
    expected_ratios = [0.005, 0.019, 0.000, 0.000, 0.000, 0.000, 0.000]

    if table2["Available authority (h)"].tolist() != [209] * 7:
        raise AssertionError("Expected 209 available-authority hours for every case.")
    if table2["Realised effect (h)"].tolist() != expected_effects:
        raise AssertionError("Seed-specific realised-effect results do not match Table 2.")
    if table2["Cooling activations"].tolist() != expected_activations:
        raise AssertionError("Cooling-activation results do not match Table 2.")
    if table2["Authority-use ratio"].tolist() != expected_ratios:
        raise AssertionError("Authority-use ratios do not match Table 2.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the revised closed-loop audit and Table 2."
    )
    inferred_repo = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--repo",
        type=Path,
        default=inferred_repo,
        help="Repository root (default: parent of the script directory).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory (default: results/tables under repo).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo = args.repo.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else repo / "results" / "tables"
    )

    try:
        hourly, periods, actions = load_inputs(repo)
        transitions, by_window = build_transition_frame(hourly, periods)
        table2 = build_table2(transitions, actions)
        verify_manuscript_results(table2, by_window)
    except (FileNotFoundError, ValueError, AssertionError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    table_path = output_dir / "table2_closed_loop_audit.csv"
    window_path = output_dir / "table2_authority_by_window.csv"
    table2.to_csv(table_path, index=False, float_format="%.3f")
    by_window.to_csv(window_path, index=False)

    print("Per-window available thermal authority:")
    print(by_window.to_string(index=False))
    print("\nReproduced Table 2:")
    print(table2.to_string(index=False))
    print(f"\nWrote: {table_path}")
    print(f"Wrote: {window_path}")
    print("\nAll revised-manuscript consistency checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
