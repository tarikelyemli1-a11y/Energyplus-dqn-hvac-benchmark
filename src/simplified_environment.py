
"""
Simplified EnergyPlus-informed first-order thermal environment.

This module implements the lightweight benchmark dynamics used in the manuscript.
The model is intended for policy ranking and closed-loop audit, not for physical
HVAC electricity prediction.
"""

import numpy as np


def passive_temperature(T_int: float, T_out: float, alpha: float = 0.005) -> float:
    """
    Passive indoor-temperature drift toward outdoor temperature.

    T_passive = T_int + alpha * (T_out - T_int)
    """
    return T_int + alpha * (T_out - T_int)


def cooling_strength(T_sp: float) -> float:
    """
    Setpoint-dependent simplified cooling-strength schedule.

    s(T_sp) = clip(2.0 - 0.4 * (T_sp - 24), 0, 2.0)
    """
    return float(np.clip(2.0 - 0.4 * (T_sp - 24.0), 0.0, 2.0))


def step_temperature(
    T_int: float,
    T_out: float,
    T_sp: float,
    alpha: float = 0.005,
    deadband: float = 0.5,
):
    """
    Compute one-hour thermal transition.

    Cooling correction is activated only if:
        T_passive > T_sp + deadband

    Returns
    -------
    T_next : float
        Next indoor temperature.
    T_passive : float
        Passive next temperature before cooling correction.
    C_t : float
        Simplified cooling correction.
    """
    T_passive = passive_temperature(T_int, T_out, alpha)

    if T_passive > T_sp + deadband:
        C_t = min(T_passive - T_sp, cooling_strength(T_sp))
    else:
        C_t = 0.0

    T_next = T_passive - C_t
    return float(T_next), float(T_passive), float(C_t)
