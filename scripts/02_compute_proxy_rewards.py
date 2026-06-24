"""
02_compute_proxy_rewards.py

Loads and verifies the within-benchmark proxy rewards (Table 4).

The reward combines an occupied-comfort term, a designed setpoint-dependent
energy proxy (carrying no physical unit), and a setpoint-switching penalty.
Because all evaluated policies share the same indoor-temperature trajectory under
the calibrated environment (alpha = 0.005), the comfort component is identical
across policies (-9.071) and the ranking is driven almost entirely by the energy
proxy.

The exact reward weights are part of the simplified-environment source (see
src/reward_function.py in the full repository) and are not reproduced from the
deposited CSVs alone. This script therefore loads the published proxy rewards,
verifies the ordering and the proxy-vs-physical inversion that the manuscript
relies on, and emits a clean ranking table. It reports rather than overwrites.

Inputs
    results/tables/table4_proxy_vs_physical_ranking.csv

Output
    results/tables/table4_proxy_vs_physical_ranking.csv  (regenerated, verified)

Usage
    python reproduction/02_compute_proxy_rewards.py
"""

from pathlib import Path
import sys
import pandas as pd

REPO = Path(__file__).resolve().parents[1]

# published proxy rewards (mean over the five evaluation windows, Kenitra-calibrated)
PUBLISHED_PROXY = {
    "27/30": -2.501,
    "26/30": -3.159,
    "DQN (\u224827/28)": -4.178,
    "Fixed 26": -9.960,
}
SHARED_COMFORT = -9.071  # identical comfort component across all policies


def main():
    tables = REPO / "results" / "tables"
    df = pd.read_csv(tables / "table4_proxy_vs_physical_ranking.csv")
    df.columns = [c.lstrip("\ufeff") for c in df.columns]

    proxy_col = "Proxy reward (Kenitra)"
    phys_col = [c for c in df.columns if c.startswith("Physical cooling")][0]

    print("Loaded proxy-vs-physical ranking:")
    print(df.to_string(index=False))
    print()

    # verify the loaded rewards match the published values
    loaded = dict(zip(df["Policy"], df[proxy_col].astype(float)))
    checks = []
    for policy, val in PUBLISHED_PROXY.items():
        match = policy in loaded and abs(loaded[policy] - val) < 1e-6
        checks.append((f"Proxy reward for {policy} = {val}", match))

    # proxy ranking: lower reward = worse; best is the highest (least negative)
    proxy_sorted = df.sort_values(proxy_col, ascending=False)["Policy"].tolist()
    expected_proxy_order = ["27/30", "26/30", "DQN (\u224827/28)", "Fixed 26"]
    checks.append(("Proxy order is 27/30 > 26/30 > DQN > Fixed 26",
                   proxy_sorted == expected_proxy_order))

    # physical ranking: lower cooling demand = better
    phys_sorted = df.sort_values(phys_col, ascending=True)["Policy"].tolist()
    expected_phys_order = ["27/30", "DQN (\u224827/28)", "26/30", "Fixed 26"]
    checks.append(("Physical order is 27/30 < DQN < 26/30 < Fixed 26",
                   phys_sorted == expected_phys_order))

    # the central claim: best and worst preserved, two middle policies inverted
    proxy_rank = {p: i for i, p in enumerate(proxy_sorted)}
    phys_rank = {p: i for i, p in enumerate(phys_sorted)}
    checks.append(("Best policy (27/30) preserved across rankings",
                   proxy_rank["27/30"] == 0 and phys_rank["27/30"] == 0))
    checks.append(("Worst policy (Fixed 26) preserved across rankings",
                   proxy_rank["Fixed 26"] == 3 and phys_rank["Fixed 26"] == 3))
    checks.append(("Intermediate policies inverted (DQN vs 26/30)",
                   proxy_rank["DQN (\u224827/28)"] > proxy_rank["26/30"] and
                   phys_rank["DQN (\u224827/28)"] < phys_rank["26/30"]))

    print("Consistency checks:")
    ok = True
    for name, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
        ok = ok and passed

    print(f"\nNote: comfort component is identical across policies "
          f"({SHARED_COMFORT}); the ranking is driven by the energy proxy.")

    out = tables / "table4_proxy_vs_physical_ranking.csv"
    df.to_csv(out, index=False)
    print(f"Verified Table 4 written to {out.relative_to(REPO)}")

    if not ok:
        print("\nWARNING: at least one consistency check failed.", file=sys.stderr)
        sys.exit(1)
    print("\nAll proxy-ranking consistency checks passed.")


if __name__ == "__main__":
    main()
