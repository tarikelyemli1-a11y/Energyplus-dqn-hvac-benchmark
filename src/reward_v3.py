
"""
V3 benchmark reward function.

Important:
The energy term is a designed proxy and is not calibrated in kWh.
Reward optimality must not be interpreted as physical HVAC electricity savings.
"""

import numpy as np


def comfort_violation(T_next: float, occupied: bool) -> float:
    """
    Occupied comfort range: 25-27 °C.
    Unoccupied: only overheating above 30 °C is penalized.
    """
    if occupied:
        if T_next < 25.0:
            return 25.0 - T_next
        if T_next > 27.0:
            return T_next - 27.0
        return 0.0

    return max(0.0, T_next - 30.0)


def setpoint_factor(T_sp: float) -> float:
    """
    Lower cooling setpoints receive a larger proxy penalty.
    """
    return float(np.clip((31.0 - T_sp) / 7.0, 0.0, 1.0))


def energy_proxy(T_int: float, T_out: float, T_sp: float) -> float:
    """
    Designed cooling-related benchmark proxy.

    This is not electricity, not compressor power, and not EnergyPlus HVAC kWh.
    """
    f_sp = setpoint_factor(T_sp)
    outdoor_drive = max(0.0, T_out - T_sp)
    indoor_drive = max(0.0, T_int - T_sp)

    return float(f_sp * outdoor_drive + 0.5 * indoor_drive)


def reward_v3(
    T_next: float,
    T_int: float,
    T_out: float,
    T_sp: float,
    T_sp_prev: float,
    occupied: bool,
    comfort_weight: float = 4.0,
    energy_weight: float = 0.35,
    switching_weight: float = 0.02,
):
    """
    Final V3 reward:

    r_t = -4 v_t^2 - 0.35 E_proxy,t - 0.02 |T_sp,t - T_sp,t-1|
    """
    v = comfort_violation(T_next, occupied)
    e = energy_proxy(T_int, T_out, T_sp)
    sw = abs(T_sp - T_sp_prev)

    comfort_component = -comfort_weight * (v ** 2)
    energy_component = -energy_weight * e
    switching_component = -switching_weight * sw

    total_reward = comfort_component + energy_component + switching_component

    return float(total_reward), {
        "comfort_violation": float(v),
        "energy_proxy": float(e),
        "switching": float(sw),
        "comfort_component": float(comfort_component),
        "energy_component": float(energy_component),
        "switching_component": float(switching_component),
    }
