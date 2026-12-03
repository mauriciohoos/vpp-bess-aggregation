"""
Build and solve the full model on tiny SYNTHETIC inputs.

This is a build check, not a correctness check of the numbers: every constraint
block is exercised, every objective mode is solved, and the structural
promises the results depend on are asserted -- the pure-local case really pins
the market to zero, the two ledgers account for every euro of the objective,
the lexicographic floor holds, and a persistent session changes how the
optimum is found but never what it is.

Runs on Gurobi when a full licence is present and on HiGHS otherwise (see
conftest.py). Each solve is a 32-step window with two batteries, so the whole
module takes well under a minute.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from vpp_model.configurations import (BatteryConfiguration, LocalServiceConfiguration,
                                      MarketConfiguration, FCRConfiguration,
                                      aFRRConfiguration, SolverConfiguration)
from vpp_model.dataclass_collection import EnergySystem, MarketPrices
from vpp_model.optimizer import unified_optimization
from vpp_model.solver_backend import open_session

N_T = 32          # 8 hours at 15 min -- two FCR/aFRR blocks
DT  = 0.25


def _systems(n_bat=2, sc="price"):
    """Small sites with a plausible daily PV bump and an evening load peak."""
    rng = np.random.default_rng(7)
    hours = np.arange(N_T) * DT
    systems, pv_w, load_w = [], [], []
    for i in range(n_bat):
        scale = 1.0 + 0.5 * i
        pv = np.clip(60 * scale * np.sin(np.pi * (hours - 6) / 12), 0, None)
        load = 25 * scale + 12 * scale * np.exp(-0.5 * ((hours - 19) / 2) ** 2)
        load = load * (1 + 0.03 * rng.standard_normal(N_T))
        systems.append(EnergySystem(
            name           = f"Site {i+1}",
            load_name      = f"P_site{i+1}",
            battery_config = BatteryConfiguration(
                capacity_kwh=100.0 * scale, max_charge_kw=65.0 * scale,
                max_discharge_kw=65.0 * scale, soc_initial=0.5,
                eta_charge=0.96, eta_discharge=0.96),
            local_config   = LocalServiceConfiguration(
                peak_limit_import_kw = 50.0 * scale,
                peak_limit_export_kw = 50.0 * scale,
                sc_enforcement       = sc),
            pv_profile     = pv,
            load_profile   = load,
            households     = 58 + 20 * i))
        pv_w.append(pv)
        load_w.append(load)
    return systems, pv_w, load_w


def _prices():
    rng = np.random.default_rng(11)
    hours = np.arange(N_T) * DT
    dam = 60 + 45 * np.sin(2 * np.pi * (hours - 4) / 24) + 8 * rng.standard_normal(N_T)
    return MarketPrices(
        FCR              = np.full(N_T, 12.0),
        aFRR_Capacity    = np.full(N_T, 20.0),
        aFRR_Energy_up   = dam + 40,
        aFRR_Energy_down = dam - 40,
        aFRR_alpha_up    = (rng.random(N_T) > 0.6).astype(float),
        aFRR_alpha_down  = (rng.random(N_T) > 0.6).astype(float),
        Day_Ahead        = dam,
        Intraday         = dam + 5 * rng.standard_normal(N_T),
        #   Imbalance: single price in RS -1/0/+1, dual price in RS 2.
        Imb_Surplus      = dam + 10,
        Imb_Shortage     = dam + 10,
        Regulation_State = np.tile([1, 1, -1, 0, 2, -1, 1, 0], N_T // 8),
    )


def _solve(solver, market_cfg, objective_mode="cooperative", epsilon=None,
           extract_duals=False, session=None, tenant_share=0.5,
           local_floor=None, sc="price"):
    systems, pv_w, load_w = _systems(sc=sc)
    return unified_optimization(
        systems        = systems,
        market_config  = market_cfg,
        market_prices  = _prices(),
        price_import   = np.full(N_T, 0.40),
        price_export   = np.full(N_T, 0.05),
        pv_windows     = pv_w,
        load_windows   = load_w,
        n_t            = N_T,
        dt             = DT,
        objective_mode = objective_mode,
        epsilon_market = epsilon,
        extract_duals  = extract_duals,
        session        = session,
        tenant_share   = tenant_share,
        local_floor    = local_floor,
        solver_config  = SolverConfiguration(solver=solver, time_limit=60.0,
                                             mip_gap=0.0),
    )


ALL_ON = MarketConfiguration()


@pytest.fixture(scope="module")
def base(solver_name):
    return _solve(solver_name, ALL_ON)


@pytest.fixture(scope="module")
def local_only(solver_name):
    return _solve(solver_name, MarketConfiguration(enabled=False))


# ═══════════════════════════════════════════════════════════════════════════
#  BUILD AND SOLVE
# ═══════════════════════════════════════════════════════════════════════════
def test_pure_local_pins_every_market_variable_to_zero(local_only):
    mkt = float(np.sum(local_only.p_out_market) + np.sum(local_only.p_in_market))
    assert abs(mkt) < 1e-6, f"market NOT pinned: {mkt}"
    assert abs(local_only.market_revenue) < 1e-9


def test_cooperative_never_worse_than_pure_local(base, local_only):
    """Adding markets can only enlarge the feasible set."""
    assert base.total_objective <= local_only.total_objective + 1e-6


@pytest.mark.parametrize("label, cfg", [
    ("FCR exclusivity strict",
     MarketConfiguration(fcr=FCRConfiguration(exclusivity_hard=True))),
    ("FCR exclusivity market-only",
     MarketConfiguration(fcr=FCRConfiguration(exclusivity_hard=False))),
    ("aFRR contracted (capacity on)",
     MarketConfiguration(afrr=aFRRConfiguration(capacity_toggle=True,
                                                energy_toggle=True))),
    ("relaxed 0.1 MW lots",
     MarketConfiguration(fcr=FCRConfiguration(min_bid_mw=0.1),
                         afrr=aFRRConfiguration(min_bid_cap_mw=0.1,
                                                min_bid_ene_mw=0.1))),
])
def test_every_market_variant_builds_and_solves(solver_name, label, cfg):
    res = _solve(solver_name, cfg)
    assert np.isfinite(res.total_objective), label


def test_epsilon_mode_with_a_zero_floor_is_feasible(solver_name):
    res = _solve(solver_name, ALL_ON, "epsilon", epsilon=0.0)
    assert res.market_revenue >= -1e-6


# ═══════════════════════════════════════════════════════════════════════════
#  THE TWO LEDGERS
# ═══════════════════════════════════════════════════════════════════════════
def test_ledgers_account_for_every_euro(base):
    """
    Every objective mode scalarises the same pair (L, M), and that only holds if
    the ledgers account for every term of the objective.

    With the default tenant_ledger_basis = "bill", the two ledgers are pure
    money flows: L is the tenants' bill saving, M the gross market revenue.
    Wear and the peak-penalty slack steer the dispatch but sit in neither
    ledger, so

        L + M == baseline_window - local_cost + market_revenue
                 + wear + ZETA_PEAK * peak_violation

    where local_cost is the full local objective term (bill + peak penalty +
    wear). If someone adds a cost to the objective and forgets to either assign
    it or declare it a steering term, the modes stop being comparable; this
    catches it.
    """
    from vpp_model.optimizer import ZETA_PEAK
    lhs = base.ledger_local + base.ledger_market
    rhs = (base.baseline_window - base.local_cost + base.market_revenue
           + base.cost_degradation + ZETA_PEAK * base.cost_peak_viol)
    assert lhs == pytest.approx(rhs, abs=1e-4), \
        "a term of the objective is not assigned to either ledger"
    #   The wear split is exhaustive: local + market part = what was charged.
    assert base.wear_local + base.wear_market == pytest.approx(
        base.cost_degradation, abs=1e-4)


def test_share_mode_is_monotone_in_the_target(solver_name):
    lo = _solve(solver_name, ALL_ON, "share", tenant_share=0.2)
    hi = _solve(solver_name, ALL_ON, "share", tenant_share=0.9)
    assert lo.tenant_share_target == 0.2 and hi.tenant_share_target == 0.9
    assert hi.ledger_local >= lo.ledger_local - 1e-6, \
        "asking for a larger tenant share did not give the tenants more"


def test_lexicographic_floor_holds_and_never_beats_the_cooperative_total(
        solver_name):
    """
    Stage 1 finds the tenants' own optimum L* with every market switched off;
    stage 2 maximises the operator ledger subject to L >= L* (minus a numerical
    slack). Two properties follow:

      * the floor holds, measured on the committed prefix;
      * the TOTAL L + M can never exceed the cooperative total, because the
        cooperative mode maximises exactly that sum without any floor.

    Note what does NOT follow: M_lex <= M_coop. When market access lets the
    cooperative optimum raise the tenant ledger above L* (cheap wholesale energy
    discharged locally), stage 2 is free to trade that surplus back down to the
    floor in exchange for market revenue, and the operator ends up BETTER off
    than under cooperation. That is the lexicographic order working as
    specified, not a defect.

    The self-consumption steering terms appear in the objective but in neither
    ledger, so they are reduced to a tie-break here (sc_enforcement="epsilon")
    to make the total comparison exact.
    """
    coop   = _solve(solver_name, ALL_ON, sc="epsilon")
    stage1 = _solve(solver_name, replace(ALL_ON, enabled=False), sc="epsilon")
    l_star = stage1.ledger_local
    floor = l_star - abs(l_star) * 1e-4
    stage2 = _solve(solver_name, ALL_ON, "lexicographic", local_floor=floor,
                    sc="epsilon")
    assert stage2.ledger_local_commit >= floor - 1e-6, \
        "stage 2 pushed the tenants below the floor"
    assert stage2.local_floor_used == floor
    total_lex  = stage2.ledger_local + stage2.ledger_market
    total_coop = coop.ledger_local + coop.ledger_market
    assert total_lex <= total_coop + 1e-3 * max(1.0, abs(total_coop))


def test_an_unreachable_floor_is_never_reported_as_satisfied(solver_name):
    """Either the solve refuses, or what it returns must satisfy the floor."""
    try:
        bad = _solve(solver_name, ALL_ON, "lexicographic", local_floor=1.0e9)
    except Exception:
        return
    assert bad.ledger_local_commit >= 1.0e9 - 1e-3, \
        "an infeasible floor came back as a solution that violates it"


# ═══════════════════════════════════════════════════════════════════════════
#  SHADOW PRICES AND SESSIONS
# ═══════════════════════════════════════════════════════════════════════════
def test_dual_extraction_is_read_only(solver_name, base):
    duals = _solve(solver_name, ALL_ON, extract_duals=True)
    assert duals.shadow_prices is not None, "dual extraction returned nothing"
    assert all(np.all(np.isfinite(v)) for v in duals.shadow_prices.values())
    assert duals.total_objective == pytest.approx(base.total_objective, abs=1e-6), \
        "extract_duals changed the solution"


def test_a_session_changes_how_not_what(solver_name, base):
    """
    Several solves through one session must reproduce the fresh-solver
    objective exactly. For a non-persistent solver the session is inert and
    the test still checks that.
    """
    session = open_session(SolverConfiguration(solver=solver_name, mip_gap=0.0,
                                               time_limit=60.0))
    try:
        for _ in range(3):
            r = _solve(solver_name, ALL_ON, session=session)
            assert r.total_objective == pytest.approx(base.total_objective, abs=1e-6)
    finally:
        session.close()
    session.close()                   # idempotent


# ═══════════════════════════════════════════════════════════════════════════
#  BAD INPUT
# ═══════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize("kw", [dict(objective_mode="nonsense"),
                                dict(objective_mode="epsilon")])
def test_bad_input_fails_loudly(solver_name, kw):
    with pytest.raises(ValueError):
        _solve(solver_name, ALL_ON, **kw)
