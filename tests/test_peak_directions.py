"""
Peak shaving and direction exclusivity.

  1. Peak shaving is TWO independent one-sided constraints on the HOUSEHOLD
     flow. Import and export can be switched separately, with separate limits,
     and switching one off leaves the other one binding.
  2. Direction exclusivity is a single binary encoding (b_dir) declared in
     optimizer.py: no SOS sets and no aggregate charge/discharge variables.

Synthetic data, no CSV files. The behavioural tests need a solver; the
structural ones read the source and need none.
"""

from __future__ import annotations

import inspect
import re

import numpy as np
import pytest

from vpp_model import optimizer, solver_backend
from vpp_model.configurations import (BatteryConfiguration, LocalServiceConfiguration,
                                      MarketConfiguration, SolverConfiguration)
from vpp_model.dataclass_collection import EnergySystem, MarketPrices
from vpp_model.optimizer import unified_optimization

N_T, DT = 48, 0.25


def _system(peak_import_toggle, lim_imp, peak_export_toggle, lim_exp):
    """
    One site with BOTH a midday export peak and an evening import peak, so the
    two directions can be constrained separately and observed separately.
    """
    hours = np.arange(N_T) * DT + 8.0
    pv   = np.clip(100 * np.sin(np.pi * (hours - 7) / 11), 0, None)
    load = 10.0 + 60.0 * np.exp(-0.5 * ((hours - 19.0) / 0.8) ** 2)
    sysm = EnergySystem(
        name           = "Site 1",
        load_name      = "P_site1",
        battery_config = BatteryConfiguration(
            capacity_kwh=120.0, max_charge_kw=45.0, max_discharge_kw=45.0,
            soc_initial=0.5, eta_charge=0.96, eta_discharge=0.96),
        local_config   = LocalServiceConfiguration(
            peak_import_toggle   = peak_import_toggle,
            peak_limit_import_kw = lim_imp,
            peak_export_toggle   = peak_export_toggle,
            peak_limit_export_kw = lim_exp),
        pv_profile     = pv,
        load_profile   = load,
        households     = 58)
    return sysm, pv, load


def _solve(solver, peak_import_toggle=True, lim_imp=200.0,
           peak_export_toggle=True, lim_exp=200.0):
    sysm, pv, load = _system(peak_import_toggle, lim_imp,
                             peak_export_toggle, lim_exp)
    prices = MarketPrices(
        FCR              = np.full(N_T, 12.0),
        aFRR_Capacity    = np.full(N_T, 20.0),
        aFRR_Energy_up   = np.full(N_T, 90.0),
        aFRR_Energy_down = np.full(N_T, 10.0),
        aFRR_alpha_up    = np.zeros(N_T),
        aFRR_alpha_down  = np.zeros(N_T),
        Day_Ahead        = np.full(N_T, 60.0),
        Intraday         = np.full(N_T, 60.0),
        Imb_Surplus      = np.full(N_T, 60.0),
        Imb_Shortage     = np.full(N_T, 60.0),
        Regulation_State = np.zeros(N_T, dtype=int),
    )
    #   The import price DIPS during the evening load peak. With a flat tariff
    #   the economic optimum would discharge at full power into the peak anyway,
    #   and the peak constraint could never be observed doing anything. With the
    #   dip, the money says "discharge earlier" and only the peak rule says
    #   "discharge now" -- which is exactly the behaviour under test.
    hours = np.arange(N_T) * DT + 8.0
    price_imp = np.where((hours >= 18.0) & (hours <= 20.0), 0.10, 0.40)

    return unified_optimization(
        systems        = [sysm],
        market_config  = MarketConfiguration(enabled=False),
        market_prices  = prices,
        price_import   = price_imp,
        price_export   = np.full(N_T, 0.05),
        pv_windows     = [pv],
        load_windows   = [load],
        n_t            = N_T,
        dt             = DT,
        objective_mode = "cooperative",
        solver_config  = SolverConfiguration(solver=solver, time_limit=60.0,
                                             mip_gap=0.0),
    )


def _net(res):
    """
    Signed HOUSEHOLD flow: positive = import, negative = export.

    Peak shaving binds the household flow (load, PV, local battery), not the
    physical meter flow -- market dispatch is outside the rule. These runs are
    market-free, so the two coincide here; the household flow is used anyway so
    that a market-enabled extension of this test reads the right quantity.
    """
    return np.asarray(res.house_import) - np.asarray(res.house_export)


@pytest.fixture(scope="module")
def free_peaks(solver_name):
    """The peaks that pure economics produces, with both limits off."""
    free = _net(_solve(solver_name, peak_import_toggle=False,
                       peak_export_toggle=False))
    i0, e0 = free.max(), -free.min()
    assert i0 > 20.0 and e0 > 20.0, "the case must produce peaks in BOTH directions"
    return i0, e0


#   A limit far below anything the battery can reach: the 70 kW evening load
#   minus at most 45 kW of discharge never gets under 25 kW, and the midday PV
#   surplus is far above it. If the switched-off direction were constrained
#   after all, its slack would have to carry the excess and the model would
#   report a violation.
UNREACHABLE_KW = 5.0


def test_export_limit_alone_ignores_the_import_limit(solver_name, free_peaks):
    """
    Switching the import direction off removes its constraint entirely: a
    5 kW import limit is exceeded without a single kWh of violation, while the
    export limit binds.

    NOT asserted: that the import peak stays at its economic level. It need
    not -- the export limit makes the battery store PV it would otherwise have
    exported, and spending that energy in the evening peak is a legitimate
    optimum. Gurobi finds exactly that schedule; asserting the old peak made
    this test depend on which of several optima a solver happens to return.
    """
    i0, e0 = free_peaks
    lim_e = e0 - 15.0
    res = _solve(solver_name, peak_import_toggle=False, lim_imp=UNREACHABLE_KW,
                 peak_export_toggle=True, lim_exp=lim_e)
    n = _net(res)
    assert -n.min() <= lim_e + 1e-3, "export limit not respected"
    assert n.max() > UNREACHABLE_KW + 1.0, "import flow should exceed the ignored limit"
    assert res.cost_peak_viol == pytest.approx(0.0, abs=1e-6), \
        "the switched-off import limit was enforced"


def test_import_limit_alone_ignores_the_export_limit(solver_name, free_peaks):
    """Mirror image: export switched off, a 5 kW export limit is ignored."""
    i0, e0 = free_peaks
    lim_i = i0 - 15.0
    res = _solve(solver_name, peak_import_toggle=True, lim_imp=lim_i,
                 peak_export_toggle=False, lim_exp=UNREACHABLE_KW)
    n = _net(res)
    assert n.max() <= lim_i + 1e-3, "import limit not respected"
    assert -n.min() > UNREACHABLE_KW + 1.0, "export flow should exceed the ignored limit"
    assert res.cost_peak_viol == pytest.approx(0.0, abs=1e-6), \
        "the switched-off export limit was enforced"


def test_a_switched_on_unreachable_limit_is_reported_as_violated(solver_name):
    """The counter-check: the same 5 kW limit, switched ON, cannot be met."""
    res = _solve(solver_name, peak_import_toggle=True, lim_imp=UNREACHABLE_KW,
                 peak_export_toggle=False)
    assert res.cost_peak_viol > 1.0


def test_asymmetric_limits_both_bind(solver_name, free_peaks):
    i0, e0 = free_peaks
    lim_i, lim_e = i0 - 15.0, e0 - 15.0
    n = _net(_solve(solver_name, peak_import_toggle=True, lim_imp=lim_i,
                    peak_export_toggle=True, lim_exp=lim_e))
    assert n.max() <= lim_i + 1e-3 and -n.min() <= lim_e + 1e-3


def test_never_charge_and_discharge_in_the_same_step(solver_name):
    r = _solve(solver_name)
    simultaneous = np.sum((np.asarray(r.p_in) > 1e-6) & (np.asarray(r.p_out) > 1e-6))
    assert simultaneous == 0, "direction exclusivity is not binding"


# ═══════════════════════════════════════════════════════════════════════════
#  STRUCTURAL CHECKS ON THE SOURCE  (no solver)
# ═══════════════════════════════════════════════════════════════════════════
def _code_only(text):
    """The source without comments and docstrings."""
    code = re.sub(r"#.*", "", text)
    return re.sub(r'"""(?:.|\n)*?"""', "", code)


def test_peak_rule_binds_the_household_flow_not_the_meter():
    """
    The behavioural tests above are market-free and cannot tell the two flows
    apart, so the scope of the rule is checked on the source: it must reference
    the household variables and must NOT reference p_grid_net.
    """
    src = inspect.getsource(optimizer)
    parts = src.split("model.peak_con = pyo.ConstraintList()", 1)
    assert len(parts) == 2, "peak_con block not found in optimizer.py"
    body = re.sub(r"#.*", "", parts[1].split("# ═", 1)[0])
    assert "p_house_import" in body and "p_house_export" in body
    assert "p_grid_net" not in body
    #   Dropping the peak rule from the meter flow does not leave the physical
    #   connection unconstrained.
    assert "grid_connection_limit" in src and "p_grid_net" in src


def test_direction_exclusivity_is_one_binary_encoding():
    src = {"optimizer.py": inspect.getsource(optimizer),
           "solver_backend.py": inspect.getsource(solver_backend)}
    assert re.search(r"\bb_dir\b", _code_only(src["optimizer.py"]))
    assert "model.dir_excl" in src["optimizer.py"]
    #   Word-boundary matching, because p_in_total_arr legitimately contains
    #   "p_in_tot" as a substring.
    for gone in ("SOSConstraint", "p_in_tot", "p_out_tot", "dir_sos",
                 "apply_direction_exclusivity", "resolve_direction_mode",
                 "supports_sos", "resolve_backend", "resolve_semicontinuous"):
        for fname, text in src.items():
            assert not re.search(rf"\b{gone}\b", _code_only(text)), \
                f"{gone} still used in {fname}"
