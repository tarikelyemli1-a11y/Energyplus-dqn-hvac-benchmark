
"""
Rule-based policies used in the benchmark.
"""


def valid_actions(occupied: bool):
    """
    V3 occupancy-constrained action space.
    """
    if occupied:
        return [24, 25, 26, 27]
    return [26, 27, 28, 29, 30]


def optimized_rbc_27_30(occupied: bool, T_out=None, hour=None):
    """
    Optimized oracle-style RBC selected by grid-search reward evaluation.

    Occupied: 27 °C
    Unoccupied: 30 °C
    """
    return 27 if occupied else 30


def occupancy_rule_26_30(occupied: bool, T_out=None, hour=None):
    """Occupancy rule reported in the revised manuscript and Tables 2-4."""
    return 26 if occupied else 30


def smart_tout_heuristic(occupied: bool, T_out: float, hour=None):
    """
    Outdoor-temperature-dependent heuristic for R10.

    Occupied:
        26 °C if T_out < 30 °C
        27 °C if T_out >= 30 °C
    Unoccupied:
        30 °C
    """
    if occupied:
        return 27 if T_out >= 30.0 else 26
    return 30


def fixed_26(occupied: bool, T_out=None, hour=None):
    return 26


def fixed_27(occupied: bool, T_out=None, hour=None):
    return 27
