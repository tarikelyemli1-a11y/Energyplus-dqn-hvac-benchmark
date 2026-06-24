
"""
Closed-loop policy-influence audit.

The audit separates:
1. available counterfactual thermal authority,
2. selected-action actual thermal effect,
3. cooling activations.
"""

from simplified_environment import step_temperature
from rule_based_policies import valid_actions


def counterfactual_next_temperatures(
    T_int: float,
    T_out: float,
    occupied: bool,
    alpha: float = 0.005,
    deadband: float = 0.5,
):
    """
    Compute next temperatures for all valid actions.
    """
    out = {}

    for action in valid_actions(occupied):
        T_next, T_passive, C_t = step_temperature(
            T_int=T_int,
            T_out=T_out,
            T_sp=action,
            alpha=alpha,
            deadband=deadband,
        )
        out[action] = {
            "T_next": T_next,
            "T_passive": T_passive,
            "C_t": C_t,
        }

    return out


def thermal_authority_span(counterfactual_results: dict) -> float:
    """
    Span between max and min counterfactual next-state temperatures.
    """
    temps = [v["T_next"] for v in counterfactual_results.values()]
    return float(max(temps) - min(temps))


def selected_action_effect(
    T_int: float,
    T_out: float,
    T_sp: float,
    alpha: float = 0.005,
    deadband: float = 0.5,
):
    """
    Actual selected-action thermal effect relative to passive trajectory.
    """
    T_next, T_passive, C_t = step_temperature(
        T_int=T_int,
        T_out=T_out,
        T_sp=T_sp,
        alpha=alpha,
        deadband=deadband,
    )

    actual_effect = abs(T_next - T_passive)

    return {
        "T_next": float(T_next),
        "T_passive": float(T_passive),
        "C_t": float(C_t),
        "actual_effect": float(actual_effect),
        "cooling_activation": bool(C_t > 0.0),
    }
