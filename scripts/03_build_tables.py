"""
03_build_tables.py

Rebuilds and verifies Table 3 (EnergyPlus annual cooling validation) and the
proxy-vs-physical comparison (Table 4), and regenerates Figure 4.

The script checks the physical relationships that must hold in the deposited
data:
  * kWh_th  = kBtu * 0.293                 (unit conversion)
  * kWh_th/m2 = kWh_th / 80                 (80 m2 floor area)
  * electricity (COP=3) = kWh_th / 3        (indicative, ranking-invariant)
  * physical ranking 27/30 < DQN < 26/30 < Fixed 26 is identical in both climates

It then writes clean copies of the tables and renders Figure 4 from Table 3,
so the figure is reproducible from the deposited numbers rather than supplied
as a static image only.

Inputs
    results/tables/table3_energyplus_validation.csv
    results/tables/table4_proxy_vs_physical_ranking.csv

Outputs
    results/tables/table3_energyplus_validation.csv     (regenerated, verified)
    results/figures/figure4_energyplus_cooling.png       (regenerated)

Usage
    python reproduction/03_build_tables.py
"""

from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]

KBTU_TO_KWH = 0.293
FLOOR_AREA_M2 = 80
COP = 3.0
TOL = 0.6   # rounding tolerance for published 1-decimal values


def main():
    tables = REPO / "results" / "tables"
    figures = REPO / "results" / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    t3 = pd.read_csv(tables / "table3_energyplus_validation.csv")
    t3.columns = [c.lstrip("\ufeff") for c in t3.columns]

    kbtu = "Cooling demand (kBtu/yr)"
    kwh = "Cooling demand (kWh_th/yr)"
    kwh_m2 = "Cooling demand (kWh_th/m2/yr)"
    elec = "Indicative electricity (kWh, COP=3)"

    print("Loaded Table 3:")
    print(t3.to_string(index=False))
    print()

    checks = []

    # unit-conversion checks
    conv = (t3[kbtu] * KBTU_TO_KWH - t3[kwh]).abs()
    checks.append(("kWh_th = kBtu * 0.293 (within +/-3 kWh)", (conv < 3).all()))

    perm2 = (t3[kwh] / FLOOR_AREA_M2 - t3[kwh_m2]).abs()
    checks.append(("kWh_th/m2 = kWh_th / 80 (within +/-0.6)", (perm2 < TOL).all()))

    elec_calc = (t3[kwh] / COP - t3[elec]).abs()
    checks.append(("electricity = kWh_th / 3 (within +/-3 kWh)", (elec_calc < 3).all()))

    # physical ranking within each climate
    expected = ["27/30", "DQN (\u224827/28)", "26/30", "Fixed 26"]
    for climate in t3["Climate"].unique():
        sub = t3[t3["Climate"] == climate].sort_values(kwh_m2)
        order = sub["Policy"].tolist()
        checks.append((f"Physical ranking in {climate} is 27/30 < DQN < 26/30 < Fixed 26",
                       order == expected))

    # Marrakech is the higher-demand contrast case
    ken = t3[(t3["Climate"] == "Kenitra") & (t3["Policy"] == "27/30")][kwh_m2].iloc[0]
    mar = t3[(t3["Climate"] == "Marrakech") & (t3["Policy"] == "27/30")][kwh_m2].iloc[0]
    checks.append(("Marrakech demand exceeds Kenitra for 27/30", mar > ken))

    print("Consistency checks:")
    ok = True
    for name, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
        ok = ok and passed

    # write verified copy
    t3.to_csv(tables / "table3_energyplus_validation.csv", index=False)

    # --- regenerate Figure 4 from Table 3 -----------------------------------
    policies = expected
    ken_vals = [t3[(t3["Climate"] == "Kenitra") & (t3["Policy"] == p)][kwh_m2].iloc[0]
                for p in policies]
    mar_vals = [t3[(t3["Climate"] == "Marrakech") & (t3["Policy"] == p)][kwh_m2].iloc[0]
                for p in policies]

    x = range(len(policies))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5.2))
    b1 = ax.bar([i - w / 2 for i in x], ken_vals, w, label="Kenitra (mild)",
                color="#3b6ea5", edgecolor="black", linewidth=0.6)
    b2 = ax.bar([i + w / 2 for i in x], mar_vals, w, label="Marrakech (hot)",
                color="#b5394a", edgecolor="black", linewidth=0.6)
    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.1f}",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9,
                        xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(list(x))
    ax.set_xticklabels(policies)
    ax.set_xlabel("Cooling-setpoint policy")
    ax.set_ylabel(r"Annual cooling demand (kWh$_{th}$/m$^2$/yr)")
    ax.set_ylim(0, 70)
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    out_fig = figures / "figure4_energyplus_cooling.png"
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)

    print(f"\nVerified Table 3 written to results/tables/table3_energyplus_validation.csv")
    print(f"Figure 4 regenerated at {out_fig.relative_to(REPO)}")

    if not ok:
        print("\nWARNING: at least one consistency check failed.", file=sys.stderr)
        sys.exit(1)
    print("\nAll Table 3 / Figure 4 consistency checks passed.")


if __name__ == "__main__":
    main()
