"""
mixi_generator.py
=================

Builds the per-battery constraint matrix pair (Mi, mi) of the Mi·xi <= mi
formulation used throughout the methodology.

    build_battery_matrix(bat_config, n_t, dt) -> (M, m)
        M : [4*n_t, 2*n_t] coefficient matrix
        m : [4*n_t]        right-hand side

Row families, in order:
        0      .. n_t-1    charge power limit      p_in(t)  <= P_charge_max
        n_t    .. 2*n_t-1  discharge power limit   p_out(t) <= P_discharge_max
        2*n_t  .. 3*n_t-1  cumulative SoC lower band
        3*n_t  .. 4*n_t-1  cumulative SoC upper band

The caller (optimizer.py) decides which decision vector each row family acts
on: the power rows are applied to the CAPACITY commitment x_cap (schedule plus
reserve headroom) and the SoC rows to the DELIVERED energy x_energy (schedule
plus expected activation throughput). Keeping that decision outside this module
is what lets the same matrix serve both roles.

NOTE: this module returns plain numpy arrays and adds nothing to a Pyomo model
itself. optimizer.py expands the rows into its own ConstraintList so it can
record the row-family to constraint-key mapping needed for dual extraction.
"""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .configurations import BatteryConfiguration


################################################################################
# Matrix generator
################################################################################

def build_battery_matrix(
    bat_config: "BatteryConfiguration",
    n_t: int,
    dt: float) -> tuple[np.ndarray, np.ndarray]:
    '''
    Create M_i and m_i for battery i.

    Decision variables: x_i = [p_in(0), …, p_in(T-1), p_out(0), …, p_out(T-1)]
    Structure of x_i  : x_i = [p_in(t)        for t in 0 .. n_t-1,
                               p_out(n_t + t) for t in 0 .. n_t-1]'''

    # SoC dynamics parameters from the BatteryConfiguration
    E_0     = bat_config.soc_initial    * bat_config.capacity_kwh
    E_max   = bat_config.soc_max        * bat_config.capacity_kwh
    E_min   = bat_config.soc_min        * bat_config.capacity_kwh

    eta_charge      = bat_config.eta_charge
    eta_discharge   = bat_config.eta_discharge


    # Framework for M·x ≤ m
    rows_M: list[np.ndarray]    = []
    rows_m: list[float]         = []
    n_vars: int                 = 2 * n_t

    # Every constraint family adds one row per time step to M and one entry to m.

    # Power limits
    # Charge power: p_in(t) ≤ P_max_charge
    for t in range(n_t):
        row    = np.zeros(n_vars)
        row[t] = 1.0
        rows_M.append(row)
        rows_m.append(bat_config.max_charge_kw)

    # Discharge power: p_out(t) ≤ P_max_discharge
    for t in range(n_t):
        row                 = np.zeros(n_vars)
        row[n_t + t]        = 1.0
        rows_M.append(row)
        rows_m.append(bat_config.max_discharge_kw)

    # SoC limits:
    # E_min ≤ E(t+1) ≤ E_max
    # SoC lower limit
    for t in range(n_t):
        row                 = np.zeros(n_vars)
        row[:t+1]           = -dt * eta_charge
        row[n_t:n_t+t+1]    =  dt / eta_discharge
        rows_M.append(row)
        rows_m.append(E_0 - E_min)  # ≥ +Σ(p_out(t)·dt/η_dis) − Σ(η_ch·p_in(t)·dt)

    # SoC upper limit
    for t in range(n_t):
        row                 = np.zeros(n_vars)
        row[:t+1]           =  dt * eta_charge
        row[n_t:n_t+t+1]    = -dt / eta_discharge
        rows_M.append(row)
        rows_m.append(E_max - E_0)  # ≥ −Σ(p_out(t)·dt/η_dis) + Σ(η_ch·p_in(t)·dt)

    return np.array(rows_M), np.array(rows_m)
