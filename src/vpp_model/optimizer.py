"""
optimizer.py
============

Single-stage MILP solving the per-site LOCAL problem (self-consumption, peak
shaving) and COMPOSITE-VPP market participation in one model.

Two levels, one solve
---------------------
LOCAL  is per site: each site has its own load, PV and grid connection, so the
       local charge/discharge variables stay indexed by site i.
MARKET is aggregated: the fleet faces each market as one composite battery, so
       the market-facing variables are fleet-wide:

           p_dam_sell[t]  / p_dam_buy[t]              DAM position   (per step)
           p_idm_sell[t]  / p_idm_buy[t]              IDM position   (per step)
           p_fcr_agg_block[b]                         symmetric FCR bid (block)
           p_afrr_up_block[b] / p_afrr_down_block[b]  aFRR capacity  (block)
           p_afrr_egy_up[t] / p_afrr_egy_down[t]      aFRR energy    (per step)

Allocation onto sites
---------------------
The split follows the nature of the PRODUCT, not the market it belongs to.

RESERVE CAPACITY (FCR, aFRR capacity) can be split either way, and the choice
is now a CONFIGURATION toggle per product:

    MarketConfiguration.fcr.allocation_mode           "free" | "share"
    MarketConfiguration.afrr.capacity_allocation_mode "free" | "share"

"share" is the legacy substitution by fixed, capacity-proportional shares:

    s_i^ch  = P_ch_max,i  / sum_j P_ch_max,j
    s_i^dis = P_dis_max,i / sum_j P_dis_max,j

so p_fcr_up,i(t) = s_i^dis * p_fcr_agg_block(b) and
p_afrr_cap_up,i(t) = s_i^dis * p_afrr_up_block(b). A reservation is read as a
promise about a NAMED unit's availability, so the split is a substitution, not
a decision, and no per-site market variable is needed.

"free" reads the reservation as a promise by the FLEET towards its balancing
service provider: p_fcr_site[i, b] and p_afrr_cap_up_site[i, b] /
p_afrr_cap_down_site[i, b] are free per-battery variables summing to the block
offer, so the model picks which cabinet backs it. FCR additionally carries a
per-site gate z_fcr_site[i, b], because FCR — unlike an aFRR reservation — has
a SoC window and a market exclusivity that must apply to the reserving units
only. aFRR capacity needs no extra binary: its free split is continuous.

The trade-off is the same for both products. "share" costs fewer binaries but
is structurally pessimistic: one fleet-wide bid then commits EVERY site (into
the FCR SoC band and out of DAM/IDM, or into a single direction via b_dir).
"free" removes that coupling at the price of n_bat binaries per block for FCR
and n_bat continuous variables per block for aFRR capacity.

ENERGY (DAM, IDM, aFRR energy) uses a FREE per-battery allocation summing to
the composite position. An energy bid promises the market a fleet-wide MW and
says nothing about which cabinet supplies it, so the allocation is a genuine
dispatch decision. aFRR energy was moved into this family together with DAM and
IDM: under the old share-weighted split, any fleet-wide up-bid forced every
site into discharge mode in the same ISP through the direction exclusivity
b_dir, which made the product unreachable for reasons unrelated to its market
rules.

Where the two families meet — an activated aFRR capacity reservation — the
reservation acts as a per-site FLOOR on that site's energy delivery, and only
the surplus above it is freely allocated. See constraint 2b and the obligation
block.

Integer count: FCR and aFRR are block-indexed, O(B). DAM and IDM carry one
binary pair per step for direction exclusivity (z_sell + z_buy <= 1) and, when
volume_tick_mw > 0, a general-integer pair for the volume tick. See markets.py.

Per-site feasibility stays exact: the M_i x_cap (power) and M_i x_energy (SoC)
rows carry the share-weighted composite reservations, so every site keeps its
own efficiency, power and SoC limits.

Flows at a site
---------------
    p_house_import / p_house_export   household exchange, settled at retail
    p_grid_net                        signed physical meter flow
    p_in_market / p_out_market        market dispatch

related by

    p_grid_net = (p_house_import - p_house_export)
                 + (p_in_market - p_out_market)

The peak-shaving limits bind the HOUSEHOLD bracket only (constraint 4): market
dispatch is not measured against them and is never charged the ZETA_PEAK slack.
The physical rating of the connection is enforced separately, as the
grid_connection_limit bound on p_grid_net, and that bound sees every flow.

Returns a TwoLevelResult (see dataclass_collection.py) holding the solved
dispatch, SoC trajectories, both ledgers and the market positions.
"""


from __future__ import annotations


import numpy as np
import pyomo.environ as pyo

#   Household wash classification (see the bookkeeping after the solve).
#   Below this spread import and export are priced the same for practical
#   purposes — salderen with its token spread — and a wash is expected.
_WASH_FREE_SPREAD_EUR_PER_KWH = 1e-3
#   Above this, a wash at a real spread costs more than a tie-break could
#   explain at a 0.5 % gap on a window worth several hundred euros, and is
#   reported per window instead of only in the run summary.
_WASH_ALARM_EUR_PER_WINDOW = 1.0
from pyomo.opt import SolverFactory

from typing import List
from dataclasses import replace

from .dataclass_collection import TwoLevelResult, EnergySystem, MarketPrices
from .configurations       import MarketConfiguration
from .mixi_generator    import build_battery_matrix
from .markets              import fcr, afrr, dam, idm, imbalance
from .degradation          import build_wear, sub_periods
from .market_reachability   import assess_markets
from .kpi_report            import compute_baseline_tenant_cost
from .solver_backend        import (build_solver, solve_model, extract_solve_stats,
                                   solve_status, diagnose_failed_solve,
                                   WindowSolveFailed, _NO_SOLUTION,
                                   has_incumbent, NO_INCUMBENT, is_highs)


# ═══════════════════════════════════════════════════════════════════════════════
#  PENALTY COEFFICIENTS
# ═══════════════════════════════════════════════════════════════════════════════
#   zeta_peak — price on the peak-shaving slack, per kW of overshoot per step.
#   NOT multiplied by dt: it prices the excess POWER, not excess energy, which is
#   what a capacity tariff and a connection rating actually bind. Its magnitude
#   is a dominance argument rather than an economic one: at 100 EUR/kW it is
#   roughly three orders of magnitude above any retail or wholesale price in the
#   model, so the solver only touches the slack when a violation is physically
#   unavoidable. Violations are reported as counts, not as money.
#
#   Applies to the HOUSEHOLD flow only, so no market position can trigger it.
ZETA_PEAK = 100.0

#   eps_self_consumption — the tie-breaker that orders priority level (2)
#   ahead of level (3): charge the battery from the PV surplus BEFORE
#   exporting it. It is a bonus per kWh charged through the LOCAL channel.
#
#   Its magnitude is the whole design. It has to be
#     * large enough to beat solver tolerance and to break a genuine tie
#       between charging and exporting, and
#     * small enough that it can never outbid a real quantity -- the cheapest
#       real terms in this model are the wear rates, around 0.0135 EUR/kWh for
#       a Woehler site and 0.0278 EUR/kWh flat for the Zebras.
#   At 1e-4 EUR/kWh it is two orders below the smallest real term and ten
#   orders above the MIP gap in absolute euros for a window of this size, so
#   the ordering is decided only where the objective is otherwise indifferent.
#
#   WHY NOT A HARD RULE. Enforcing "export only when the battery is at its
#   charging limit" exactly is a complementarity: it needs one binary per site
#   per step (~1 800 per window here, on top of b_dir), and it would let the
#   local strategy OVERRIDE the market -- the battery would be forced to
#   absorb PV even while holding a committed aFRR band or DAM position. In a
#   study about aggregation that is a conclusion, not a modelling detail. The
#   epsilon delivers "store before exporting whenever nothing real is given up"
#   and leaves the genuine conflicts to be priced, which is also the ordering
#   the lexicographic objective mode already expresses at ledger level.
EPS_SELF_CONSUMPTION = 1e-4

#   eps_curtail — the tie-breaker that orders priority level (3) ahead of level
#   (4): export what the battery could not take, and only CURTAIL what the
#   connection cannot carry.
#
#   It is needed for the same reason as the one above, and it was found the
#   same way -- by testing. Curtailing is free and, at a feed-in tariff of
#   zero, so is exporting: the two are exactly tied, and a solver facing a tie
#   is entitled to shed 17.8 kW through an export limit that still had 10 kW of
#   headroom. That is not the stated strategy, and worse, it is invisible in
#   every euro figure because both branches cost nothing.
#
#   It sits an order of magnitude BELOW eps_self_consumption, which pins the
#   full ordering (2) > (3) > (4) for one marginal kWh of surplus:
#
#       charge  +1e-4                        (plus whatever the kWh is worth later)
#       export  +price_export                (0 at a zero tariff)
#       curtail -1e-5
#
#   and it correctly REVERSES between (3) and (4) as soon as the export tariff
#   turns negative: at -0.15 EUR/kWh curtailing at -1e-5 beats exporting at
#   -0.15 by four orders of magnitude, which is the physically and
#   economically right answer -- an inverter curtails rather than paying to
#   push energy into the grid.
EPS_CURTAIL = 1e-5


# ═══════════════════════════════════════════════════════════════════════════════
#  UNIFIED OPTIMIZER
# ═══════════════════════════════════════════════════════════════════════════════
def _drop_local_role(systems: List[EnergySystem]) -> List[EnergySystem]:
    """
    Switch off the local problem for every battery that has NO LOCAL ROLE AT
    ALL -- no load and no PV.

    Such a site has nothing to self-consume, no retail bill to reduce and no
    peak to shave, so leaving self-consumption and the peak limits on would
    price a household that is not there: its baseline is zero, its tenant cost
    is zero, and the peak slack would be measuring a flow against a limit that
    exists to protect a connection no tenant is using.

    THE TEST IS pure_market, NOT market_only. It used to be market_only ("no
    measured load"), which silently included the PV-ONLY stairwells, and that
    was a bug with a visible symptom: a PV-only site has a real baseline
    ("export the whole array") and a real saving against it once the export
    price is negative, but with self-consumption switched off nothing in the
    objective priced that export, so the solver had no reason to store the
    generation and the site reported exactly zero savings at ANY feed-in
    tariff. See the pv_only branch in the constraint below, which is the other
    half of the same fix.

    Returns a new list with a replaced local_config where needed; the caller's
    objects are not mutated, so the same EnergySystem can be reused across runs
    and windows and still report its configured limits.
    """
    out = []
    for sysm in systems:
        if sysm.pure_market:
            out.append(replace(sysm, local_config=replace(
                sysm.local_config,
                self_consumption_toggle=False,
                peak_import_toggle=False,
                peak_export_toggle=False)))
        else:
            out.append(sysm)
    return out


def unified_optimization(
        systems          : List[EnergySystem],
        market_config    : MarketConfiguration,
        market_prices    : MarketPrices,
        price_import     : np.ndarray,
        price_export     : np.ndarray,
        pv_windows       : List[np.ndarray],     # [n_bat][n_t] PV per system
        load_windows     : List[np.ndarray],     # [n_bat][n_t] load per system
        n_t              : int,
        dt               : float = 0.25,
        solver_config    = None,                 # SolverConfiguration; None = portable defaults
        objective_mode   : str = "cooperative",  # "cooperative" | "epsilon"
        epsilon_market   : float | None = None,  # ε-constraint: € net market revenue
                                                 # required PER WINDOW (epsilon mode)
        afrr_seed        : int = 42,
        warmstart_val    : dict | None = None,
        solver_time_limit: float = 120.0,        # seconds per window
        solver_mip_gap   : float = 0.01,         # relative optimality gap
        solver_threads   : int | None = None,    # HiGHS threads per solve (None=default)
        extract_duals    : bool = False,         # fix-and-solve LP pass → shadow prices
        session          = None,                 # None = solver per window
        tenant_share     : float = 0.5,
        local_floor      : float | None = None,
        ledger_commit_steps : int | None = None,
        #   Terminal SoC floor per battery [kWh], applied at the END of the
        #   committed prefix. See ObjectiveConfiguration.lexicographic_soc_coupling.
        soc_terminal_floor_kwh : list | None = None,
        #   What the tenant ledger measures. See
        #   ObjectiveConfiguration.tenant_ledger_basis.
        tenant_ledger_basis : str = "bill",
        #   Per-site tenant floors (lexicographic, floor scope "site"): one
        #   entry per system, None where the site carries no floor. When given,
        #   local_floor may be None; when both are given, both are imposed.
        local_floor_sites : list | None = None,
        #   MIP start strategy. None: the rolling-horizon warm start only (the
        #   default, and the only behaviour before this option existed).
        #   "market_off": solve THIS model once with every market quantity
        #   pinned to zero, then release the pin and solve again starting
        #   from that solution. See the SOLVE section for why that start is
        #   feasible by construction. Used by the orchestrator only after a
        #   window ended without any incumbent.
        mip_start : str | None = None,
) -> TwoLevelResult:

    n_bat = len(systems)

    # ── Objective mode ───────────────────────────────────────────────────────
    #   Validated here rather than only where the objective is assembled, so a
    #   typo costs a millisecond instead of a full model build.
    _MODES = ("cooperative", "epsilon", "share", "lexicographic")
    if objective_mode not in _MODES:
        raise ValueError(
            f"objective_mode must be one of {_MODES}, got {objective_mode!r}")
    if objective_mode == "epsilon" and epsilon_market is None:
        raise ValueError(
            "objective_mode='epsilon' requires epsilon_market (the € net market "
            "revenue floor per window). Pass 0.0 to start the Pareto sweep.")
    #   Market-only batteries take no part in the local problem.
    systems = _drop_local_role(systems)

    if (objective_mode == "lexicographic" and local_floor is None
            and local_floor_sites is None):
        raise ValueError(
            "objective_mode='lexicographic' requires local_floor or "
            "local_floor_sites (€ of tenant "
            "ledger for this window, from the pure-local stage-1 solve). "
            "run_rolling_horizon computes and supplies it.")
    tenant_ledger_basis = str(tenant_ledger_basis).lower()
    if tenant_ledger_basis not in ("bill", "net_of_wear"):
        raise ValueError(
            f"tenant_ledger_basis must be 'bill' or 'net_of_wear', "
            f"got {tenant_ledger_basis!r}")
    _ledger_net_of_wear = (tenant_ledger_basis == "net_of_wear")
    if local_floor_sites is not None and len(local_floor_sites) != len(systems):
        raise ValueError(
            f"local_floor_sites has {len(local_floor_sites)} entries for "
            f"{len(systems)} systems")
    if mip_start not in (None, "market_off"):
        raise ValueError(
            f"mip_start must be None or 'market_off'; got {mip_start!r}")
    if objective_mode == "share" and not 0.0 <= float(tenant_share) <= 1.0:
        raise ValueError(
            f"tenant_share must be in [0, 1]; got {tenant_share!r}")

    # Market participation master switch. When off, every market variable is
    # pinned to zero further below (the model structure is left intact so the
    # run stays directly comparable to an enabled one).
    markets_enabled = getattr(market_config, "enabled", True)

    # ═════════════════════════════════════════════════════════════════════════
    #  SOLVER: GUROBI (REFERENCE) OR HiGHS (OPTIONAL FALLBACK)
    # ═════════════════════════════════════════════════════════════════════════
    #   solver_backend.py rejects anything but 'gurobi' / 'gurobi_persistent' /
    #   'highs' at build_solver(), and never switches backend on its own.
    #   `persistent` decides whether the semi-continuous domain can be applied
    #   below (that needs the attached gurobipy model, which only the persistent
    #   interface exposes) and which solve_model() call signature to use.
    #   HiGHS has no semi-continuous variables, so for it the minimum-bid rule
    #   takes the binary + big-M branch in markets.afrr instead.
    from .configurations import SolverConfiguration
    solver_config = solver_config or SolverConfiguration(
        threads=solver_threads, mip_gap=solver_mip_gap, time_limit=solver_time_limit)

    persistent = (session.active if session is not None
                  else str(getattr(solver_config, "solver", "gurobi_persistent"))
                       == "gurobi_persistent")
    semicont = (bool(getattr(solver_config, "use_semicontinuous", False))
                and not is_highs(solver_config))

    # ═════════════════════════════════════════════════════════════════════════
    #  MARKET REACHABILITY PRE-CHECK
    # ═════════════════════════════════════════════════════════════════════════
    #   Can this fleet physically bid into each market at all? A minimum lot
    #   larger than the fleet's aggregate power makes every discrete variable of
    #   that market single-valued at zero, and leaving the solver to prove that
    #   by branching costs real time in every window for no information.
    #   Results are unchanged — see market_reachability.py.
    reach = assess_markets(
        market_config, systems,
        prune=bool(getattr(solver_config, "prune_unreachable_markets", True)))

    #   When a market is unreachable its discrete variables are never created,
    #   so every later reference to them — exclusivity, warm start, result
    #   extraction — has to be guarded by these flags rather than by the plain
    #   `active_*` toggles. A market can be switched ON and still be unbiddable.
    fcr_bids      = market_config.fcr.toggle  and reach.is_reachable("FCR")

    # aFRR capacity/energy are DIRECTIONAL products: up-regulation and
    # down-regulation clear independently (see market_reachability.py), so an
    # asymmetric fleet can have one direction reachable and the other pruned.
    # afrr_cap_bids stays as "either direction trades" for the warm-start guard
    # below, which only needs to know whether ANY of z_afrr_up/z_afrr_down
    # might exist; the per-direction flags below decide what actually gets
    # declared and extracted.
    afrr_cap_bids = (market_config.afrr.toggle and market_config.afrr.capacity_toggle
                     and reach.is_reachable("aFRR_capacity"))
    afrr_cap_up_bids   = (market_config.afrr.toggle and market_config.afrr.capacity_toggle
                         and reach.up_reachable("aFRR_capacity"))
    afrr_cap_down_bids = (market_config.afrr.toggle and market_config.afrr.capacity_toggle
                         and reach.down_reachable("aFRR_capacity"))

    # ── Reserve-capacity allocation modes (see the module docstring) ─────────
    #   Read once here so every guard below is a plain boolean, and defaulted
    #   with getattr so an older pickled/hand-built MarketConfiguration without
    #   the fields still loads and behaves as it did before the toggle existed.
    fcr_free_alloc = (str(getattr(market_config.fcr, "allocation_mode", "free"))
                      .lower() != "share")
    afrr_cap_free_alloc = (
        str(getattr(market_config.afrr, "capacity_allocation_mode", "share"))
        .lower() == "free")

    # Active-market flags
    active_fcr  = market_config.fcr.toggle
    active_afrr = market_config.afrr.toggle
    afrr_energy_on     = False
    afrr_capacity_on   = False
    afrr_obligation_on = False
    if active_afrr:
        afrr_energy_on   = market_config.afrr.energy_toggle
        afrr_capacity_on = market_config.afrr.capacity_toggle
        afrr_obligation_on = afrr_capacity_on
    active_dam  = market_config.day_ahead.toggle
    active_idm  = market_config.intraday.toggle
    #   Passive imbalance is gated by BOTH switches: the market toggle and the
    #   contractual precondition. Without a pass-through supply contract the
    #   revenue is unreachable, so the variables are not even declared.
    active_imb  = (market_config.imbalance.toggle
                   and market_config.imbalance.pass_through_contract)

    # Retail tariff arrays
    price_import = np.asarray(price_import, dtype=float)
    price_export = np.asarray(price_export, dtype=float)

    #   THE EXPORT PRICE IS PER SITE. Under the annual netting cap two sites on
    #   the same tariff face different export prices: salderen only nets up to
    #   a connection's own annual offtake, so a net exporter sells the surplus
    #   above it at the ordinary compensation, not at the retail price. The
    #   blend (see NetMeteringPolicy) is a price, so it belongs here rather
    #   than in a constraint.
    #
    #   A 1-D array is broadcast to every site, which is exactly the old
    #   behaviour and the right one whenever the cap does not bind (sigma = 1,
    #   i.e. every net consumer). The import price stays fleet-wide: the cap is
    #   a rule about netting exports, and nothing about it makes a kWh bought
    #   at one connection cost more than at another.
    _pex = np.asarray(price_export, dtype=float)
    if _pex.ndim == 1:
        price_export_site = np.broadcast_to(_pex, (len(systems), n_t)).copy()
    else:
        if _pex.shape != (len(systems), n_t):
            raise ValueError(
                f"price_export as a per-site matrix must be "
                f"({len(systems)}, {n_t}), got {_pex.shape}.")
        price_export_site = _pex.copy()
        #   Diagnostics, headers and anything else that wants one number keep a
        #   fleet series: the mean over sites, which equals the row itself when
        #   every site shares a price.
        price_export = price_export_site.mean(axis=0)

    def prices(attr, size):
        """Return a market-price array, or zeros if that market is inactive."""
        val = getattr(market_prices, attr, None)
        return np.asarray(val, dtype=float) if val is not None else np.zeros(size)

    dam_prices  = prices('Day_Ahead',     n_t)
    fcr_prices  = prices('FCR',           n_t)
    afrr_cap_pr = prices('aFRR_Capacity', n_t)
    afrr_ene_pr = prices('aFRR_Energy',   n_t)
    idm_prices  = prices('Intraday',      n_t)

    # ── Imbalance settlement series + regulation state ───────────────────────
    #   All three come from the same TenneT settlement file that feeds aFRR
    #   energy. The regulation state defaults to 0, which the system-aligned
    #   gate blocks entirely, so a missing series can never open a trading
    #   opportunity — it closes every ISP instead.
    imb_surplus_pr  = prices('Imb_Surplus',  n_t)
    imb_shortage_pr = prices('Imb_Shortage', n_t)
    imb_rs = (np.asarray(market_prices.Regulation_State, dtype=int)
              if getattr(market_prices, 'Regulation_State', None) is not None
              else np.zeros(n_t, dtype=int))

    #   Same guard as the aFRR one below, and for the same reason: a silent
    #   fallback here is a vector of zeros, which prices a deliberately open
    #   position at 0 EUR/MWh in both directions while the reporting layer
    #   settles the same volumes against the real series. Refusing to solve is
    #   cheaper than explaining that result afterwards.
    if active_imb:
        if (getattr(market_prices, 'Imb_Surplus', None) is None
                or getattr(market_prices, 'Imb_Shortage', None) is None):
            raise ValueError(
                "The imbalance market is enabled but Imb_Surplus / Imb_Shortage "
                "did not reach the optimiser, so every ISP would be priced at "
                "0 EUR/MWh. Check the per-window MarketPrices construction in "
                "orchestrator.run_rolling_horizon.")
        if getattr(market_prices, 'Regulation_State', None) is None:
            raise ValueError(
                "The imbalance market is enabled but Regulation_State did not "
                "reach the optimiser. Without it the regulation-state gate "
                "cannot distinguish a system-supporting position from an "
                "aggravating one, which is the entire justification for "
                "modelling passive imbalance at all.")

    # aFRR energy prices: use separate up/down series if the dataset provides
    # them, otherwise fall back to the single aFRR_Energy series for both.
    afrr_egy_up_pr = (prices('aFRR_Energy_up', n_t)
                      if getattr(market_prices, 'aFRR_Energy_up', None) is not None
                      else afrr_ene_pr)
    afrr_egy_down_pr = (prices('aFRR_Energy_down', n_t)
                        if getattr(market_prices, 'aFRR_Energy_down', None) is not None
                        else afrr_ene_pr)

    #   GUARD — the fallback above is silent, and a silent fallback to
    #   prices() with a missing attribute is a vector of ZEROS, not a missing
    #   market. A zero price is a perfectly feasible model: aFRR energy up then
    #   earns nothing (never dispatched, strictly dominated by DAM/IDM) and aFRR
    #   energy down costs nothing (dispatched as a free charging channel), while
    #   the reporting layer prices the same volumes with the REAL series and
    #   books a structural loss. The failure is invisible in the solve and only
    #   shows up as "aFRR always charges, never discharges, always loses money".
    #   It is cheaper to refuse to solve than to explain that result afterwards.
    if active_afrr and afrr_energy_on:
        if all(getattr(market_prices, _a, None) is None
               for _a in ('aFRR_Energy_up', 'aFRR_Energy_down', 'aFRR_Energy')):
            raise ValueError(
                "aFRR energy is enabled but no energy price series reached the "
                "optimiser: aFRR_Energy_up, aFRR_Energy_down and aFRR_Energy are "
                "all None, so both directions would be priced at 0 EUR/MWh. "
                "Check the per-window MarketPrices construction in "
                "orchestrator.run_rolling_horizon — every price series the "
                "optimiser reads must be sliced and passed through there.")

    # aFRR activation indicators γ[t] ∈ {0,1} (exogenous TSO data). A voluntary
    # energy bid can only be placed in a step the TSO actually activated.
    alpha_up   = (np.asarray(market_prices.aFRR_alpha_up,   dtype=float)
                  if market_prices.aFRR_alpha_up   is not None else np.zeros(n_t))
    alpha_down = (np.asarray(market_prices.aFRR_alpha_down, dtype=float)
                  if market_prices.aFRR_alpha_down is not None else np.zeros(n_t))

    # ── Fixed capacity-proportional allocation shares ────────────────────────
    #   s_i^ch  = P_ch_max,i  / Σ P_ch_max ,   s_i^dis = P_dis_max,i / Σ P_dis_max
    #
    #   The split is a substitution, not a decision: battery i carries s_i of
    #   every composite reserve bid, so no per-site market variable is needed.
    total_ch_kw  = sum(s.battery_config.max_charge_kw    for s in systems) or 1.0
    total_dis_kw = sum(s.battery_config.max_discharge_kw for s in systems) or 1.0
    share_ch  = [s.battery_config.max_charge_kw    / total_ch_kw  for s in systems]
    share_dis = [s.battery_config.max_discharge_kw / total_dis_kw for s in systems]

    # ── Tight big-M for the DAM/IDM minimum-bid semi-continuity ──────────────
    #   p_dam_sell ≤ Σ P_dis_max ,  p_dam_buy ≤ Σ P_ch_max  (no loose factor)
    M_sell = total_dis_kw
    M_buy  = total_ch_kw

    # ── Block structure (FCR and aFRR both use 4-hour blocks) ────────────────
    steps_per_block_fcr  = max(1, int(round(4.0 / dt)))
    n_blocks_fcr         = (n_t + steps_per_block_fcr - 1) // steps_per_block_fcr
    def block_of_fcr(t):  return t // steps_per_block_fcr

    steps_per_block_afrr = max(1, int(round(4.0 / dt)))
    n_blocks_afrr        = (n_t + steps_per_block_afrr - 1) // steps_per_block_afrr
    def block_of_afrr(t): return t // steps_per_block_afrr

    # ── Per-site grid-connection bound (derived from hardware + profiles) ────
    grid_connection_limit = [
        max(s.battery_config.max_charge_kw, s.battery_config.max_discharge_kw)
        + float(np.max(pv_windows[i]) + np.max(load_windows[i])) + 100.0
        for i, s in enumerate(systems)
    ]

    # ═════════════════════════════════════════════════════════════════════════
    #  MODEL DECLARATION
    # ═════════════════════════════════════════════════════════════════════════
    model    = pyo.ConcreteModel(name="Unified-Composite-VPP")
    model.T  = pyo.Set(initialize=range(n_t))
    model.T1 = pyo.Set(initialize=range(n_t + 1))   # SoC index (one extra node)
    model.I  = pyo.Set(initialize=range(n_bat))
    model.dt = dt

    # Block sets (only created for active reserve markets)
    if active_fcr:
        model.B_FCR  = pyo.Set(initialize=range(n_blocks_fcr))
    if active_afrr:
        model.B_aFRR = pyo.Set(initialize=range(n_blocks_afrr))
    
    # ═════════════════════════════════════════════════════════════════════════
    #  MODEL VARIABLES DECLARATION
    # ═════════════════════════════════════════════════════════════════════════
    # ── Local dispatch (xᵢ_own) — per site ────────────────────────────────────
    model.p_in_local  = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
    model.p_out_local = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)

    # ── PV curtailment and the self-consumption PRIORITY ORDER ───────────────
    #   The control strategy the toggle is named after, as constraints rather
    #   than as an implicit consequence of prices. With
    #
    #       surplus[t] = max(pv[t] - load[t], 0)
    #       deficit[t] = max(load[t] - pv[t], 0)
    #
    #   the four priority levels are:
    #
    #     (1) PV serves the instantaneous demand first
    #     (2) the surplus charges the battery, within its own limits
    #     (3) what the battery cannot absorb is exported, up to the export limit
    #     (4) what cannot be exported either is CURTAILED at the inverter
    #
    #   and (1)+(2)+(4) are pure DATA BOUNDS -- surplus and deficit are known
    #   arrays, not variables, so this costs no binaries and no solve time:
    #
    #       p_in_local[i,t]  <= surplus[t]
    #       p_out_local[i,t] <= deficit[t]
    #       curtail[i,t]     <= surplus[t]
    #
    #   The first bound is also the "no charging from the grid" rule: the local
    #   channel can only ever take PV that the load did not need. The stated
    #   exception -- charging from the grid when the SoC falls below its lower
    #   operational bound -- is structurally unreachable here, because soc_min
    #   is a HARD constraint on E and the trajectory never goes below it. Note
    #   that this restricts the LOCAL channel only: p_in_market is untouched,
    #   so the battery can still buy on DAM/IDM and charge from the grid
    #   through a market position, which is the entire point of the VPP.
    #
    #   (3) needs no constraint of its own. Curtailment is free and the export
    #   limit is enforced by a slack priced at ZETA_PEAK (100 EUR per kW of
    #   overshoot per step), so
    #   curtailing is always the cheaper way to shed a surplus the connection
    #   cannot take, and the solver reaches for it on its own.
    #
    #   CONSEQUENCE, deliberate: with markets disabled, a battery can no longer
    #   pre-charge from the grid at the night tariff to shave the morning peak.
    #   The no-VPP comparison case therefore shaves on PV alone and its winter
    #   performance drops. That is the strategy as specified, not a side
    #   effect, but it moves a number that the results chapter quotes.
    model.p_pv_curtail = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
    model.sc_priority  = pyo.ConstraintList()
    _sc_on = [bool(getattr(s.local_config, "self_consumption_toggle", False))
              for s in systems]
    for i, system in enumerate(systems):
        pv_i   = np.asarray(pv_windows[i],   dtype=float)
        load_i = np.asarray(load_windows[i], dtype=float)
        surplus_i = np.maximum(pv_i - load_i, 0.0)
        deficit_i = np.maximum(load_i - pv_i, 0.0)
        if not _sc_on[i]:
            #   No priority order to enforce, and no curtailment: a site
            #   without the toggle keeps exactly the behaviour it had before.
            for t in model.T:
                model.sc_priority.add(model.p_pv_curtail[i, t] == 0.0)
            continue
        for t in model.T:
            model.sc_priority.add(
                model.p_pv_curtail[i, t] <= float(surplus_i[t]))
            model.sc_priority.add(
                model.p_in_local[i, t]   <= float(surplus_i[t]))
            model.sc_priority.add(
                model.p_out_local[i, t]  <= float(deficit_i[t]))

    #   Two DIFFERENT restrictions on the local channel, for two different
    #   kinds of battery. They used to be one, applied to both, and that was
    #   the bug that made every PV-only site report exactly zero savings.
    #
    #   PURE MARKET (no load, no PV) has no local channel at all: its local
    #   dispatch is pinned to zero and every kWh it moves must go through a
    #   market position.
    #
    #   Switching self-consumption off is NOT enough on its own. That only drops
    #   the retail cost from the objective; the local variables survive, still
    #   feed p_house_import through the node balance, and are then free — the
    #   solver charges the battery off the grid at a price no term is charging
    #   it for. The reporting layer, which prices the household flow whatever
    #   the objective did, then bills that phantom import back to the tenants as
    #   a with-battery cost against a zero baseline, and the site posts large
    #   negative savings for a household that does not exist.
    #
    #   PV-ONLY (no load, but a real PV field) is NOT that case, and pinning its
    #   local channel to zero forces p_house_export == pv at every step through
    #   the house balance, which makes the with-battery cost identically equal
    #   to the "export everything" baseline and the saving identically zero AT
    #   ANY FEED-IN TARIFF. What these sites need is the dispatch rule their
    #   documentation always stated but nothing enforced:
    #
    #       p_in_local[t] <= pv[t]     charge from OWN PV only; never off the
    #                                  grid outside a market position, which
    #                                  would be energy no objective term pays
    #                                  for
    #       p_out_local[t] == 0        discharge to the MARKET only; there is no
    #                                  household to discharge into
    #
    #   With both in force the house balance gives p_house_export = pv -
    #   p_in_local and p_house_import = 0, so the saving is exactly the export
    #   avoided, priced at the export tariff — zero while that tariff is zero,
    #   real and negative-signed as soon as feeding in costs money.
    model.market_only_local = pyo.ConstraintList()
    for i, system in enumerate(systems):
        if system.pure_market:
            for t in model.T:
                model.market_only_local.add(model.p_in_local[i, t]  == 0.0)
                model.market_only_local.add(model.p_out_local[i, t] == 0.0)
        elif system.pv_only:
            pv_i = np.asarray(pv_windows[i], dtype=float)
            for t in model.T:
                model.market_only_local.add(
                    model.p_in_local[i, t] <= float(pv_i[t]))
                model.market_only_local.add(model.p_out_local[i, t] == 0.0)

    # ── Grid variables ────────────────────────────────────────────────────────
    #   p_house_import / p_house_export : household retail exchange (self-exclusive).
    #                                     This is ALSO the flow the peak-shaving
    #                                     limits bind — see constraint 4.
    #   p_grid_net                      : single signed physical flow at the meter,
    #                                     household + market. Bounded by the
    #                                     physical connection rating below, but NOT
    #                                     by the peak-shaving limits.
    #   p_peak_viol_imp / _exp          : slack above the peak-shaving limit,
    #                                     one per DIRECTION. Import and export
    #                                     are separate contractual events with
    #                                     separate limits, so they get separate
    #                                     slacks and can be switched on
    #                                     independently.
    model.p_house_import  = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
    model.p_house_export  = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
    model.p_grid_net      = pyo.Var(model.I, model.T, within=pyo.Reals)
    model.p_peak_viol_imp = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
    model.p_peak_viol_exp = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)

    for i in model.I:
        for t in model.T:
            model.p_house_import[i, t].setub(grid_connection_limit[i])
            model.p_house_export[i, t].setub(grid_connection_limit[i])
            model.p_grid_net[i, t].setlb(-grid_connection_limit[i])
            model.p_grid_net[i, t].setub( grid_connection_limit[i])

    # ── Explicit SoC variable (for FCR certification & readable results) ──────
    model.E_soc = pyo.Var(model.I, model.T1, within=pyo.NonNegativeReals)
    for i, s in enumerate(systems):
        bat   = s.battery_config
        E_min = bat.soc_min * bat.capacity_kwh
        E_max = bat.soc_max * bat.capacity_kwh
        for t in model.T1:
            model.E_soc[i, t].setlb(E_min)
            model.E_soc[i, t].setub(E_max)

    # ── TERMINAL SoC COUPLING (lexicographic guarantee across windows) ───────
    #   The value floor binds inside this window. This binds the STATE handed to
    #   the next one: each battery must end the committed prefix holding at
    #   least the energy the market-off reference run held at the same point.
    #
    #   Without it, a sale in an early window violates no floor of its own while
    #   quietly removing the stored energy a later window's reference value
    #   assumed. That is how a delta of exactly 0.0 still produced a run-level
    #   concession, and why it was the LAST windows of a run that went
    #   infeasible — the deficit accumulates forward.
    #
    #   Applied at commit_exec, not at n_t: everything past the committed prefix
    #   is discarded and re-planned, so a floor there would constrain a
    #   trajectory that is never executed.
    model.lex_soc_terminal = pyo.ConstraintList()
    _soc_floor_applied = []
    if soc_terminal_floor_kwh is not None:
        _k_term = (n_t if ledger_commit_steps is None
                   else max(1, min(int(ledger_commit_steps), n_t)))
        for i, system in enumerate(systems):
            _f = soc_terminal_floor_kwh[i]
            if _f is None:
                _soc_floor_applied.append(0.0)
                continue
            bat = system.battery_config
            #   Clamped into the battery's own SoC window. The reference value
            #   comes out of a MIP that stopped at a gap, so an unclamped floor
            #   a hair above soc_max would make the window infeasible for a
            #   rounding difference — and that infeasibility would then be read
            #   as "the tenant guarantee is too expensive", which it would not
            #   be.
            _f = float(min(max(float(_f), bat.soc_min * bat.capacity_kwh),
                           bat.soc_max * bat.capacity_kwh))
            model.lex_soc_terminal.add(model.E_soc[i, _k_term] >= _f)
            _soc_floor_applied.append(_f)


    # ═════════════════════════════════════════════════════════════════════════
    #  COMPOSITE-VPP MARKET VARIABLES  (continuous positions only)
    #  Direction binaries / discrete counts are declared inside Markets.py.
    # ═════════════════════════════════════════════════════════════════════════
    model.market_alloc = pyo.ConstraintList()
    if active_fcr:
        # ── FCR: aggregate offer to the BSP + internal allocation ────────────
        #   p_fcr_agg_block[b] is what the VPP offers its balancing service
        #   provider; markets.fcr puts it on the BSP lot grid (min_bid_mw).
        #   This level is identical in both allocation modes.
        model.p_fcr_agg_block   = pyo.Var(model.B_FCR,  within=pyo.NonNegativeReals)

        if fcr_free_alloc:
            #   FREE internal allocation (allocation_mode = "free").
            #
            #   p_fcr_site[i, b] is which asset backs that offer: a free
            #   per-battery variable summing to the aggregate, NOT the fixed
            #   capacity-proportional share. The reasoning is the same one
            #   already applied to aFRR energy below — the fleet owes the BSP a
            #   number of kW for the block, and which cabinet supplies them is
            #   an internal dispatch question. Pinning every site to
            #   share_dis[i] of the offer means that ANY FCR bid drags ALL
            #   systems into the FCR SoC band and out of DAM/IDM, which is
            #   neither a market rule nor physically necessary.
            #
            #   z_fcr_site[i, b] marks the units that actually reserve. It
            #   gates the SoC window (markets.fcr) and the exclusivity below.
            model.p_fcr_site = pyo.Var(model.I, model.B_FCR,
                                       within=pyo.NonNegativeReals)
            model.z_fcr_site = pyo.Var(model.I, model.B_FCR, within=pyo.Binary)

            for i, system in enumerate(systems):
                bat = system.battery_config
                #   Symmetric product: a unit can only promise what it can
                #   sustain in BOTH directions, so the tighter rating binds.
                #   For the ZEBRA cabinets that is the charge side (4.8 kW per
                #   19.2 kWh unit), which is what keeps them out of a 0.10 MW
                #   lot on their own.
                cap_i = min(bat.max_charge_kw, bat.max_discharge_kw)
                for b in model.B_FCR:
                    model.p_fcr_site[i, b].setub(cap_i)
                    model.market_alloc.add(
                        model.p_fcr_site[i, b] <= cap_i * model.z_fcr_site[i, b])

            for b in model.B_FCR:
                model.market_alloc.add(
                    sum(model.p_fcr_site[i, b] for i in model.I)
                    == model.p_fcr_agg_block[b])
        #   SHARE mode (allocation_mode = "share"): no per-site variables at
        #   all. Every site simply carries share_dis[i] / share_ch[i] of the
        #   aggregate offer, and the fleet-wide z_fcr_block[b] declared in
        #   markets.fcr is the only participation gate. See fcr_up_i below.

    if active_afrr:
        # ── CAPACITY product (reservation, block-indexed) ────────────────────
        model.p_afrr_up_block   = pyo.Var(model.B_aFRR, within=pyo.NonNegativeReals)
        model.p_afrr_down_block = pyo.Var(model.B_aFRR, within=pyo.NonNegativeReals)

        if afrr_cap_free_alloc:
            #   FREE internal allocation (capacity_allocation_mode = "free").
            #   Same argument as for FCR: the block MW is owed by the fleet, so
            #   which cabinet backs it is an internal decision. No binary is
            #   needed — an aFRR reservation carries no SoC window and no
            #   exclusivity of its own; the only per-site coupling is the
            #   direction binary b_dir, which the continuous split already
            #   respects. That also lets one unit back the up-reservation while
            #   another backs the down-reservation in the same ISP, which the
            #   share substitution makes structurally impossible.
            model.p_afrr_cap_up_site   = pyo.Var(model.I, model.B_aFRR,
                                                 within=pyo.NonNegativeReals)
            model.p_afrr_cap_down_site = pyo.Var(model.I, model.B_aFRR,
                                                 within=pyo.NonNegativeReals)
            for i, system in enumerate(systems):
                bat = system.battery_config
                for b in model.B_aFRR:
                    model.p_afrr_cap_up_site[i, b].setub(bat.max_discharge_kw)
                    model.p_afrr_cap_down_site[i, b].setub(bat.max_charge_kw)
            for b in model.B_aFRR:
                model.market_alloc.add(
                    sum(model.p_afrr_cap_up_site[i, b] for i in model.I)
                    == model.p_afrr_up_block[b])
                model.market_alloc.add(
                    sum(model.p_afrr_cap_down_site[i, b] for i in model.I)
                    == model.p_afrr_down_block[b])
        #   SHARE mode: allocated to sites by the FIXED capacity-proportional
        #   share. A reservation is read as a promise about a specific unit's
        #   availability, so the allocation is a substitution, not a decision,
        #   and no per-site variable is declared for it.

        # ── ENERGY product (voluntary, activation-gated) ─────────────────────
        #   FREE per-battery allocation summing to the composite position,
        #   exactly as DAM and IDM are treated. A voluntary energy bid carries
        #   no unit-level promise: the BSP owes the TSO a fleet-wide MW, and
        #   which cabinet supplies it is an internal dispatch question.
        #
        #   The previous formulation pinned each site to share_dis[i] of the
        #   composite bid. Combined with the per-site direction exclusivity
        #   b_dir, that made ANY up-bid a commitment to put ALL sites into
        #   discharge mode in the same ISP — impossible whenever a single
        #   PV-coupled unit was charging. aFRR energy was structurally
        #   disadvantaged against DAM/IDM for a reason that has nothing to do
        #   with the aFRR market rules.
        model.p_afrr_egy_out  = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
        model.p_afrr_egy_in   = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
        model.p_afrr_egy_up   = pyo.Var(model.T, within=pyo.NonNegativeReals)
        model.p_afrr_egy_down = pyo.Var(model.T, within=pyo.NonNegativeReals)

        for i, system in enumerate(systems):
            bat = system.battery_config
            for t in model.T:
                model.p_afrr_egy_out[i, t].setub(bat.max_discharge_kw)
                model.p_afrr_egy_in[i, t].setub(bat.max_charge_kw)
        for t in model.T:
            model.market_alloc.add(
                sum(model.p_afrr_egy_out[i, t] for i in model.I)
                == model.p_afrr_egy_up[t])
            model.market_alloc.add(
                sum(model.p_afrr_egy_in[i, t]  for i in model.I)
                == model.p_afrr_egy_down[t])

        #   Variables are always DECLARED (so warm-start, result extraction and
        #   the reporting arrays are unconditional and index-stable), but the
        #   sub-products not in use are pinned to 0. 
        model.afrr_submode_pin = pyo.ConstraintList()
        if not afrr_capacity_on:
            # No APFAS contract → no capacity reservation at all.
            for b in model.B_aFRR:
                model.afrr_submode_pin.add(model.p_afrr_up_block[b]   == 0.0)
                model.afrr_submode_pin.add(model.p_afrr_down_block[b] == 0.0)
        if not afrr_energy_on:
            # Energy sub-product disabled → no voluntary energy delivery.
            #   The composite variables AND their per-site allocation are pinned;
            #   the allocation equalities above would otherwise leave the site
            #   variables free to take equal and opposite values.
            for t in model.T:
                model.afrr_submode_pin.add(model.p_afrr_egy_up[t]   == 0.0)
                model.afrr_submode_pin.add(model.p_afrr_egy_down[t] == 0.0)
                for i in model.I:
                    model.afrr_submode_pin.add(model.p_afrr_egy_out[i, t] == 0.0)
                    model.afrr_submode_pin.add(model.p_afrr_egy_in[i, t]  == 0.0)

        # ── Surplus beyond the same-direction reservation (capacity mode) ────
        #   Only declared when a capacity contract exists. It carries the part
        #   of an activated delivery that is NOT already covered by that site's
        #   own reservation, which is the only part that needs fresh power
        #   headroom — see p_in_cap / p_out_cap below.
        if afrr_capacity_on:
            model.afrr_egy_extra_up   = pyo.Var(model.I, model.T,
                                                within=pyo.NonNegativeReals)
            model.afrr_egy_extra_down = pyo.Var(model.I, model.T,
                                                within=pyo.NonNegativeReals)

        
    if active_dam:
        # Free per-battery allocation summing to the composite DAM position.
        model.p_dam_out  = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
        model.p_dam_in   = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
        model.p_dam_sell = pyo.Var(model.T, within=pyo.NonNegativeReals)
        model.p_dam_buy  = pyo.Var(model.T, within=pyo.NonNegativeReals)
        for t in model.T:
            model.market_alloc.add(
                sum(model.p_dam_out[i, t] for i in model.I) == model.p_dam_sell[t])
            model.market_alloc.add(
                sum(model.p_dam_in[i, t]  for i in model.I) == model.p_dam_buy[t])
    if active_imb:
        # Free per-battery allocation summing to the fleet's OPEN POSITION.
        #   Settlement is portfolio level — the three groups net against each
        #   other before TenneT sees anything — so the exclusivity binaries and
        #   the RS gate live on the fleet aggregate, not per site. That is both
        #   market-conform and |I| times cheaper.
        model.p_imb_out  = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
        model.p_imb_in   = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
        model.p_imb_sell = pyo.Var(model.T, within=pyo.NonNegativeReals)
        model.p_imb_buy  = pyo.Var(model.T, within=pyo.NonNegativeReals)
        for t in model.T:
            model.market_alloc.add(
                sum(model.p_imb_out[i, t] for i in model.I) == model.p_imb_sell[t])
            model.market_alloc.add(
                sum(model.p_imb_in[i, t]  for i in model.I) == model.p_imb_buy[t])

    if active_idm:
        # Free per-battery allocation summing to the composite IDM position.
        model.p_idm_out  = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
        model.p_idm_in   = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
        model.p_idm_sell = pyo.Var(model.T, within=pyo.NonNegativeReals)
        model.p_idm_buy  = pyo.Var(model.T, within=pyo.NonNegativeReals)
        for t in model.T:
            model.market_alloc.add(
                sum(model.p_idm_out[i, t] for i in model.I) == model.p_idm_sell[t])
            model.market_alloc.add(
                sum(model.p_idm_in[i, t]  for i in model.I) == model.p_idm_buy[t])

    # ═════════════════════════════════════════════════════════════════════════
    #  PER-SITE MARKET ACCESS HELPERS
    #  DAM/IDM      : free per-battery variables — guarded, because the Var only
    #                 exists on the model when that market is active.
    #  FCR/aFRR-cap : fixed capacity-proportional share × composite block var.
    #  aFRR-energy  : fixed share × composite step var (real delivery) + a
    #                 per-site "extra headroom" beyond the same-direction
    #                 aFRR-capacity reservation.
    # ═════════════════════════════════════════════════════════════════════════
    def dam_out_i(i, t):   return model.p_dam_out[i, t] if active_dam else 0.0
    def dam_in_i(i, t):    return model.p_dam_in[i, t]  if active_dam else 0.0
    def idm_out_i(i, t):   return model.p_idm_out[i, t] if active_idm else 0.0
    def idm_in_i(i, t):    return model.p_idm_in[i, t]  if active_idm else 0.0
    def imb_out_i(i, t):   return model.p_imb_out[i, t] if active_imb else 0.0
    def imb_in_i(i, t):    return model.p_imb_in[i, t]  if active_imb else 0.0
    #   FCR, free mode: symmetric, so the up- and down-reservation of a site
    #   are the SAME quantity — its own allocation of the aggregate offer, no
    #   share weighting. See the declaration of p_fcr_site above.
    #   FCR, share mode: the fixed capacity-proportional slice of the aggregate,
    #   which is direction-dependent because the two ratings differ.
    def fcr_up_i(i, t):
        if not active_fcr:
            return 0.0
        b = block_of_fcr(t)
        return (model.p_fcr_site[i, b] if fcr_free_alloc
                else share_dis[i] * model.p_fcr_agg_block[b])
    def fcr_down_i(i, t):
        if not active_fcr:
            return 0.0
        b = block_of_fcr(t)
        return (model.p_fcr_site[i, b] if fcr_free_alloc
                else share_ch[i] * model.p_fcr_agg_block[b])

    # aFRR capacity reservation (held for the whole block; not a physical flow).
    # Gated on afrr_capacity_on: in energy-only mode there is NO reservation, so
    # these return 0 and the block vars are pinned to 0 further below.
    def afrr_cap_up_i(i, t):
        if not afrr_capacity_on:
            return 0.0
        b = block_of_afrr(t)
        return (model.p_afrr_cap_up_site[i, b] if afrr_cap_free_alloc
                else share_dis[i] * model.p_afrr_up_block[b])
    def afrr_cap_down_i(i, t):
        if not afrr_capacity_on:
            return 0.0
        b = block_of_afrr(t)
        return (model.p_afrr_cap_down_site[i, b] if afrr_cap_free_alloc
                else share_ch[i] * model.p_afrr_down_block[b])
 
    # aFRR energy delivery (real charge/discharge flow when activated & bid).
    #   FREE per-site variable, like DAM/IDM — NOT a fixed share of the
    #   composite bid. The composite position is recovered by the allocation
    #   equalities declared above, so the market rules in markets.afrr (minimum
    #   bid, activation gate) still see one fleet-wide quantity.
    # Gated on afrr_energy_on (the intended mode for this non-contracted model).
    def afrr_egy_up_i(i, t):
        return (model.p_afrr_egy_out[i, t] if afrr_energy_on else 0.0)
    def afrr_egy_down_i(i, t):
        return (model.p_afrr_egy_in[i, t]  if afrr_energy_on else 0.0)

    #   Surplus beyond that site's own reservation, used ONLY by the headroom
    #   rows. Zero (and undeclared) when there is no capacity contract, because
    #   then the whole delivery is surplus by definition.
    def afrr_egy_extra_up_i(i, t):
        return (model.afrr_egy_extra_up[i, t]
                if (afrr_energy_on and afrr_capacity_on) else 0.0)
    def afrr_egy_extra_down_i(i, t):
        return (model.afrr_egy_extra_down[i, t]
                if (afrr_energy_on and afrr_capacity_on) else 0.0)

    # ═════════════════════════════════════════════════════════════════════════
    #  DISPATCH EXPRESSIONS  (per site)
    # ═════════════════════════════════════════════════════════════════════════
    def p_in_market(i, t):
        """Energy Market charge schedule: DAM, IDM, aFRR-energy down, imbalance
        shortage (excludes local)."""
        expr = dam_in_i(i, t) + idm_in_i(i, t)
        if active_afrr:
            expr = expr + afrr_egy_down_i(i, t)
        #   The open position is a CHANNEL here, not a settlement overlay. This
        #   single line is what makes imbalance non-additive with aFRR energy by
        #   construction: both draw on the same SoC balance, the same power
        #   ratings and the same cycle cap, so a kWh sold one way is unavailable
        #   to the other. Nothing downstream has to enforce that separately.
        if active_imb:
            expr = expr + imb_in_i(i, t)
        return expr

    def p_out_market(i, t):
        """Energy Market discharge schedule: DAM, IDM, aFRR-energy up, imbalance
        surplus (excludes local)."""
        expr = dam_out_i(i, t) + idm_out_i(i, t)
        if active_afrr:
            expr = expr + afrr_egy_up_i(i, t)
        if active_imb:
            expr = expr + imb_out_i(i, t)
        return expr
    
    def p_in_energy(i, t):
        """Physical charge schedule: local + energy markets."""
        expr = model.p_in_local[i, t] + p_in_market(i, t)
        return expr

    def p_out_energy(i, t):
        """Physical discharge schedule: local + energy markets (DAM, IDM, aFRR-energy up)."""
        expr = model.p_out_local[i, t] + p_out_market(i, t)
        return expr

    def p_in_deliv(i, t):
        """Expected charge energy: schedule + α-weighted FCR-down throughput."""
        expr = p_in_energy(i, t)
        if active_fcr:
            expr = expr + float(market_config.fcr.fcr_activation) * fcr_down_i(i, t)
        return expr

    def p_out_deliv(i, t):
        """Expected discharge energy: schedule + α-weighted FCR-up throughput."""
        expr = p_out_energy(i, t)
        if active_fcr:
            expr = expr + float(market_config.fcr.fcr_activation) * fcr_up_i(i, t)
        return expr

    def p_in_cap(i, t):
        """
        Charge capacity commitment (worst-case simultaneous charge headroom).
 
        Built from components (NOT from p_in_energy) to avoid double-counting the
        aFRR-energy delivery. Two aFRR sub-modes:
          capacity ON : an activated down-energy bid may re-use the SAME-
                        direction capacity reservation, so the reservation itself
                        (afrr_cap_down_i) plus only the SURPLUS beyond it
                        (afrr_egy_extra_down_i, defined in constraint 2b)
                        consume headroom.
          energy only : there is no reservation to absorb the delivery, so the
                        FULL activated down-energy (afrr_egy_down_i) consumes
                        fresh headroom directly.
        """
        base = model.p_in_local[i, t] + dam_in_i(i, t) + idm_in_i(i, t)
        if active_fcr:  base = base + fcr_down_i(i, t)
        if afrr_capacity_on:
            base = base + afrr_cap_down_i(i, t) + afrr_egy_extra_down_i(i, t)
        elif afrr_energy_on:
            base = base + afrr_egy_down_i(i, t)   # full delivery needs headroom
        return base
 
    def p_out_cap(i, t):
        """Discharge capacity commitment (see p_in_cap for the aFRR reuse logic)."""
        base = model.p_out_local[i, t] + dam_out_i(i, t) + idm_out_i(i, t)
        if active_fcr:  base = base + fcr_up_i(i, t)
        if afrr_capacity_on:
            base = base + afrr_cap_up_i(i, t) + afrr_egy_extra_up_i(i, t)
        elif afrr_energy_on:
            base = base + afrr_egy_up_i(i, t)     # full delivery needs headroom
        return base

    # ═════════════════════════════════════════════════════════════════════════
    #  CONSTRAINTS — PHYSICS
    # ═════════════════════════════════════════════════════════════════════════

    # ----- 1. SoC dynamics (explicit; mirrors the Mᵢ x_energy rows) ──────────
    model.soc_init     = pyo.ConstraintList()
    model.soc_dynamics = pyo.ConstraintList()
    for i, system in enumerate(systems):
        bat = system.battery_config
        E_0 = bat.soc_initial * bat.capacity_kwh
        model.soc_init.add(model.E_soc[i, 0] == E_0)
        for t in model.T:
            model.soc_dynamics.add(
                model.E_soc[i, t + 1] ==
                model.E_soc[i, t]
                + bat.eta_charge * p_in_deliv(i, t) * dt
                - p_out_deliv(i, t) / bat.eta_discharge * dt)

    # ----- 2. Charge/discharge direction exclusivity ────────────────────────
    #   A site must not charge and discharge within the same 15-min ISP. The
    #   ENERGY family is the right handle: it is the flow that actually moves
    #   through the inverter (local + scheduled market energy), while reserve
    #   CAPACITY is a reservation and is locked separately in 2a below.
    #
    #       p_in_energy(i,t)  <= P_ch_max_i  * (1 - b_dir[i,t])
    #       p_out_energy(i,t) <= P_dis_max_i *      b_dir[i,t]
    #
    #   b_dir[i,t] in {0,1}:  0 = charging mode, 1 = discharging mode.
    #   n_bat x n_t binaries and 2 x n_bat x n_t big-M rows — the largest
    #   discrete block in the model, and load-bearing: dropping the rule was
    #   tested and produced simultaneous charge and discharge at the same site,
    #   which is physically meaningless and inflates measured throughput.
    #
    #   This used to be switchable to an SOS1 encoding via solver_backend.py.
    #   That option was removed rather than kept as an alternative: the aFRR
    #   capacity direction lock (2a) needs b_dir as a 0/1 handle in every case,
    #   so the SOS1 path never replaced the binaries — it declared the aggregate
    #   variables p_in_tot / p_out_tot plus their defining equalities and the SOS
    #   sets ON TOP of the same b_dir big-M rows. Strictly more model for the
    #   same feasible set. The constraint therefore lives here, next to the
    #   battery physics it belongs to, with a single encoding.
    model.b_dir = pyo.Var(model.I, model.T, within=pyo.Binary)

    model.dir_excl = pyo.ConstraintList()
    for i, system in enumerate(systems):
        bat = system.battery_config
        for t in model.T:
            model.dir_excl.add(
                p_in_energy(i, t)  <= bat.max_charge_kw    * (1 - model.b_dir[i, t]))
            model.dir_excl.add(
                p_out_energy(i, t) <= bat.max_discharge_kw *      model.b_dir[i, t])


    # ----- 2a. aFRR capacity direction coupling  ───────────────
    # aFRR capacity reservations are SoC-neutral (they never enter the SoC
    #   dynamics) BUT still directionally binding: reserving up-capacity is a
    #   commitment to DISCHARGE on activation, reserving down-capacity is a
    #   commitment to CHARGE.  Coupling them to b_dir enforces the physics —
    #   you cannot honour an up-activation while simultaneously charging locally
    #   in the same 15-min ISP.
    
    #     afrr_cap_up_i(i,t)   ≤ P_dis_max_i ·      b_dir[i,t]   (up only in discharge mode)
    #     afrr_cap_down_i(i,t) ≤ P_ch_max_i  · (1 - b_dir[i,t])  (down only in charge mode)
    
    if afrr_capacity_on:
        model.afrr_cap_dir = pyo.ConstraintList()
        for i, system in enumerate(systems):
            bat = system.battery_config
            for t in model.T:
                model.afrr_cap_dir.add(
                    afrr_cap_up_i(i, t)
                    <= bat.max_discharge_kw *      model.b_dir[i, t])
                model.afrr_cap_dir.add(
                    afrr_cap_down_i(i, t)
                    <= bat.max_charge_kw    * (1 - model.b_dir[i, t]))

    # ----- 2b. aFRR energy surplus beyond the own reservation ───────────────
    #   Defines the quantity the headroom rows need: how much of this site's
    #   activated delivery is NOT already covered by its own reservation.
    #
    #       extra_up[i,t]   >=  p_afrr_egy_out[i,t] - afrr_cap_up_i(i,t)
    #       extra_down[i,t] >=  p_afrr_egy_in[i,t]  - afrr_cap_down_i(i,t)
    #
    #   A one-sided row is enough: extra only ever appears with a positive sign
    #   in a <= headroom constraint, so the optimum drives it to the smallest
    #   feasible value, which is exactly max(0, delivery - reservation).
    #   Reserved power the site does NOT deliver stays reserved and keeps
    #   occupying headroom — that is the point of a reservation.
    if afrr_capacity_on and afrr_energy_on:
        model.afrr_egy_extra = pyo.ConstraintList()
        for i in model.I:
            for t in model.T:
                model.afrr_egy_extra.add(
                    model.afrr_egy_extra_up[i, t]
                    >= model.p_afrr_egy_out[i, t] - afrr_cap_up_i(i, t))
                model.afrr_egy_extra.add(
                    model.afrr_egy_extra_down[i, t]
                    >= model.p_afrr_egy_in[i, t] - afrr_cap_down_i(i, t))

    # ----- 3. Cycle limit (optional per-battery throughput cap) ────────────
    #   Independent of the wear PRICE below. The cap bounds total throughput;
    #   the price shapes WHERE in the SoC band that throughput is taken. When
    #   the cap binds and the price is flat, the price cannot change dispatch at
    #   all — a constant coefficient on a quantity the cap has already fixed.
    #   That is precisely what the layered price in 3a is there to break.
    window_days = n_t * dt / 24.0
    model.cycle_limit = pyo.ConstraintList()
    for i, system in enumerate(systems):
        bat = system.battery_config
        if getattr(bat, "max_cycles_per_day", None) is not None:
            max_throughput = (bat.max_cycles_per_day * window_days
                              * 2.0 * bat.capacity_kwh)
            model.cycle_limit.add(
                sum((p_in_deliv(i, t) + p_out_deliv(i, t)) * dt
                    for t in model.T) <= max_throughput)

    # ----- 3a. Cycle-depth wear (Wöhler mode only) ─────────────────────────
    #   Measures the SoC EXCURSION in each sub-period and charges a convex,
    #   piecewise-linear cost on it, so a deep cycle costs more than a shallow
    #   one at identical throughput. See degradation.py for the calibration,
    #   for the epigraph argument, and for why the more obvious SoC-LAYER
    #   formulation was implemented, tested and then rejected.
    #
    #   Cost per site per sub-period: 3 continuous variables and n_tangents
    #   inequality rows. NO binaries — E_hi and E_lo need no indicator because
    #   wear grows with the range, so the solver drives both bounds tight on
    #   its own.
    #
    #   Sites not in Wöhler mode get nothing here — wear_models[i] stays None
    #   and the flat term in the objective covers them. A fleet may therefore
    #   mix chemistries and modes freely.
    wear_models = [build_wear(s.battery_config, label=s.name) for s in systems]
    wohler_sites = [i for i, wm in enumerate(wear_models) if wm is not None]
    wear_blocks  = {}      # site → list[range], the sub-periods actually used

    if wohler_sites:
        _ip = []
        for i in wohler_sites:
            blocks = sub_periods(n_t, dt, wear_models[i].sub_period_h)
            wear_blocks[i] = blocks
            _ip += [(i, p) for p in range(len(blocks))]

        model.IP      = pyo.Set(dimen=2, initialize=_ip)
        model.E_hi    = pyo.Var(model.IP, within=pyo.NonNegativeReals)
        model.E_lo    = pyo.Var(model.IP, within=pyo.NonNegativeReals)
        model.depth   = pyo.Var(model.IP, within=pyo.NonNegativeReals)
        model.wear    = pyo.Var(model.IP, within=pyo.NonNegativeReals)

        model.wear_range = pyo.ConstraintList()
        model.wear_depth = pyo.ConstraintList()
        model.wear_epi   = pyo.ConstraintList()

        for i in wohler_sites:
            wm  = wear_models[i]
            bat = systems[i].battery_config
            E_min = bat.soc_min * bat.capacity_kwh
            E_max = bat.soc_max * bat.capacity_kwh

            for p, blk in enumerate(wear_blocks[i]):
                model.E_hi[i, p].setlb(E_min); model.E_hi[i, p].setub(E_max)
                model.E_lo[i, p].setlb(E_min); model.E_lo[i, p].setub(E_max)
                model.depth[i, p].setub(wm.d_max)

                # The excursion brackets every SoC node in the block, INCLUDING
                # the closing node: a discharge in the last step of the block
                # would otherwise escape the depth charge entirely.
                for t in list(blk) + [blk.stop]:
                    model.wear_range.add(model.E_hi[i, p] >= model.E_soc[i, t])
                    model.wear_range.add(model.E_lo[i, p] <= model.E_soc[i, t])

                model.wear_depth.add(
                    model.depth[i, p] * bat.capacity_kwh
                    == model.E_hi[i, p] - model.E_lo[i, p])

                # Convex epigraph: wear >= max_j (a_j·depth + b_j).
                for j in range(wm.n_tangents):
                    model.wear_epi.add(
                        model.wear[i, p]
                        >= float(wm.tangent_a[j]) * model.depth[i, p]
                        + float(wm.tangent_b[j]))

    ###########################################################################
    #                         Mᵢ xᵢ ≤ mᵢ methodology
    #   rows  0    … n_t-1  : p_in  ≤ P_charge_max     → applied to x_cap
    #   rows  n_t  … 2n_t-1 : p_out ≤ P_discharge_max  → applied to x_cap
    #   rows 2n_t  … 3n_t-1 : cumulative SoC lower band → applied to x_energy
    #   rows 3n_t  … 4n_t-1 : cumulative SoC upper band → applied to x_energy
    ###########################################################################
    mixi_row_map: list[dict[int, int]] = []   # per battery; see the loop below
    for i, system in enumerate(systems):
        bat = system.battery_config
        M_i, m_i = build_battery_matrix(bat, n_t, dt)

        x_cap = (
            [p_in_cap(i, t)  for t in range(n_t)] +
            [p_out_cap(i, t) for t in range(n_t)])
        x_energy = (
            [p_in_deliv(i, t)  for t in range(n_t)] +
            [p_out_deliv(i, t) for t in range(n_t)])

        n_rows       = M_i.shape[0]
        bat_mixi_con = pyo.ConstraintList()
        setattr(model, f'bat_mixi_{i}', bat_mixi_con)

        # Row-family → ConstraintList-key map (needed only for dual extraction).
        # All-zero M_i rows are SKIPPED above, so the M_i row index and the
        # ConstraintList key are NOT the same number. Recording the mapping while
        # building is the only reliable way to attribute a shadow price to the
        # physical limit it belongs to.
        row_map: dict[int, int] = {}
        for row in range(n_rows):
            nonzero = np.nonzero(M_i[row])[0]
            if len(nonzero) == 0:
                continue
            # Power rows act on x_cap, SoC rows on x_energy.
            x_vec = x_cap if row < 2 * n_t else x_energy
            Mixi  = sum(float(M_i[row, j]) * x_vec[j] for j in nonzero)
            con   = bat_mixi_con.add(Mixi <= float(m_i[row]))
            row_map[row] = con.index()
        mixi_row_map.append(row_map)

    # ----- 3. Grid balance per system (net metering) ────────────────────────
    #   (a) HOUSE residual (retail-settled, self-exclusive):
    #         p_house_imp − p_house_exp = (load − PV) + p_in_local − p_out_local
    #       This is the household's own grid exchange at the retail tariff, and
    #       the flow the peak-shaving limits bind in constraint 4.
    #   (b) PHYSICAL meter flow (single signed number — the actual netting):
    #         p_grid_net = (load − PV) + p_in_energy − p_out_energy
    #
    #   Subtracting (a) from (b) gives the exact decomposition
    #         p_grid_net = (p_house_imp − p_house_exp)
    #                      + (p_in_market − p_out_market)
    #   because p_in_energy = p_in_local + p_in_market by construction. The
    #   household bracket is therefore already available as a difference of two
    #   declared variables; no third "local-only meter flow" variable is needed
    #   and none is declared, since it would be identically equal to it.
    model.house_balance = pyo.ConstraintList()
    model.node_balance  = pyo.ConstraintList()
    for i in range(n_bat):
        pv_i   = np.asarray(pv_windows[i],   dtype=float)
        load_i = np.asarray(load_windows[i], dtype=float)
        for t in model.T:
            #   Curtailed PV never reaches the node: it is subtracted on the
            #   generation side of BOTH balances, so the household ledger and
            #   the physical meter see the same reduced injection. Pinned to
            #   zero for every site without the self-consumption toggle, so
            #   this term vanishes there and the two balances are unchanged.
            model.house_balance.add(
                float(pv_i[t]) - model.p_pv_curtail[i, t]
                + model.p_out_local[i, t] + model.p_house_import[i, t]
                == float(load_i[t]) + model.p_in_local[i, t] + model.p_house_export[i, t])
            model.node_balance.add(
                model.p_grid_net[i, t]
                == (float(load_i[t]) - float(pv_i[t]) + model.p_pv_curtail[i, t])
                   + p_in_energy(i, t) - p_out_energy(i, t))

    # ----- 4. Peak-shaving soft constraint ──────────────────────────
    #   Peak shaving is a LOCAL service: the limits bind the HOUSEHOLD flow
    #   (load, PV and the site's own local dispatch), not the meter flow.
    #   With p_house(i,t) := p_house_import(i,t) − p_house_export(i,t),
    #
    #        p_house(i,t) <= P_limit_import + p_peak_viol_imp(i,t)
    #       -p_house(i,t) <= P_limit_export + p_peak_viol_exp(i,t)
    #
    #   Two one-sided rules, not |p_house| <= P_limit: an import peak (capacity
    #   tariff) and an export peak (feed-in restriction) are separate contracts
    #   with separate limits and separate toggles. A direction that is switched
    #   off has its slack pinned to zero, which keeps the variable count
    #   constant across scenarios.
    #
    #   Bound on the signed DIFFERENCE, not on the two variables separately:
    #   bounding them individually would let an export limit be satisfied by
    #   inflating both legs at once.
    #
    #   The physical rating is enforced elsewhere, by grid_connection_limit on
    #   p_grid_net. Regression-guarded by check_peak_directions.py.
    model.peak_con = pyo.ConstraintList()
    for i, system in enumerate(systems):
        local = system.local_config
        for t in model.T:
            p_house = model.p_house_import[i, t] - model.p_house_export[i, t]

            if local.peak_import_toggle:
                model.peak_con.add(
                    p_house
                    <= local.peak_limit_import_kw + model.p_peak_viol_imp[i, t])
            else:
                model.peak_con.add(model.p_peak_viol_imp[i, t] == 0.0)

            if local.peak_export_toggle:
                model.peak_con.add(
                    -p_house
                    <= local.peak_limit_export_kw + model.p_peak_viol_exp[i, t])
            else:
                model.peak_con.add(model.p_peak_viol_exp[i, t] == 0.0)

    # ═════════════════════════════════════════════════════════════════════════
    #  CONSTRAINTS — MARKET RULES (composite; declared in Markets.py)
    # ═════════════════════════════════════════════════════════════════════════
    rev_fcr  = fcr (model, market_config, fcr_prices, systems, n_t, dt,
                    block_of_fcr, steps_per_block_fcr,
                    reachable=reach.is_reachable("FCR"),
                    share_ch=share_ch, share_dis=share_dis)

    # ── FCR exclusivity ──────────────────────────────────────────────────────
    #   Free mode : gated on z_fcr_site, so ONLY the units that actually
    #               reserve are locked out; the rest keep trading.
    #   Share mode: gated on the fleet-wide z_fcr_block, which takes every
    #               system off DAM/IDM for the whole 4 h block as soon as any
    #               FCR is offered. That is also the single largest source of
    #               solver difficulty, because one binary then switches the
    #               entire fleet's dispatch at once.
    def _fcr_gate(i, b):
        return (model.z_fcr_site[i, b] if fcr_free_alloc
                else model.z_fcr_block[b])

    if fcr_bids and not market_config.fcr.exclusivity_hard:
        model.fcr_exclusivity = pyo.ConstraintList()
        for i, system in enumerate(systems):
            bat = system.battery_config
            for t in model.T:
                b = block_of_fcr(t)
                model.fcr_exclusivity.add(
                    p_in_market(i, t)  <= bat.max_charge_kw    * (1 - _fcr_gate(i, b)))
                model.fcr_exclusivity.add(
                    p_out_market(i, t) <= bat.max_discharge_kw * (1 - _fcr_gate(i, b)))
    if fcr_bids and market_config.fcr.exclusivity_hard:
        model.fcr_exclusivity = pyo.ConstraintList()
        for i, system in enumerate(systems):
            bat = system.battery_config
            for t in model.T:
                b = block_of_fcr(t)
                model.fcr_exclusivity.add(
                    p_in_energy(i, t)  <= bat.max_charge_kw     * (1 - _fcr_gate(i, b)))
                model.fcr_exclusivity.add(
                    p_out_energy(i, t) <= bat.max_discharge_kw  * (1 - _fcr_gate(i, b)))

    rev_afrr = afrr(model, market_config, afrr_cap_pr,
                    afrr_egy_up_pr, afrr_egy_down_pr, alpha_up, alpha_down,
                    systems, n_t, dt, block_of_afrr, steps_per_block_afrr,
                    cap_up_reachable   = reach.up_reachable("aFRR_capacity"),
                    cap_down_reachable = reach.down_reachable("aFRR_capacity"),
                    egy_up_reachable   = reach.up_reachable("aFRR_energy"),
                    egy_down_reachable = reach.down_reachable("aFRR_energy"),
                    semicontinuous = semicont)
    rev_dam  = dam (model, market_config, dam_prices, n_t, dt, M_sell, M_buy)
    rev_idm  = idm (model, market_config, idm_prices, n_t, dt, M_sell, M_buy)
    rev_imb  = imbalance(model, market_config, imb_surplus_pr, imb_shortage_pr,
                         imb_rs, n_t, dt, M_sell, M_buy)

    # ── aFRR bid obligation (contracted path) — IN-SOLVE, DISABLED BY DEFAULT 
    #   The obligation is PER SITE, at that site's reserved share. This is the
    #   asymmetry between the two aFRR sub-products, and it is deliberate:
    #
    #     CAPACITY  is a promise about a named unit. If the fleet reserved
    #               s_i · Bid_up in block b and the TSO activates, unit i owes
    #               s_i · Bid_up in that ISP — no other unit can discharge it
    #               on its behalf. Hence a per-site floor.
    #     ENERGY    beyond that floor is voluntary. It carries no unit-level
    #               promise, so the free allocation p_afrr_egy_out[i,t] decides
    #               where the SURPLUS comes from, exactly as for DAM/IDM.
    #
    #   A fleet-wide floor would have let a large unit cover a small unit's
    #   reservation, which is not what an APFAS award obliges.
    #
    #   The rows are one-sided (>=): the reservation is a FLOOR on delivery,
    #   not an equality. Delivering more than the reservation in an activated
    #   ISP is a legitimate voluntary bid on top of the contracted one, and
    #   there is no double counting because the surplus is priced by the same
    #   single energy term and consumes headroom through afrr_egy_extra.
    model.afrr_violation_up   = pyo.Var(model.T, within=pyo.NonNegativeReals)
    model.afrr_violation_down = pyo.Var(model.T, within=pyo.NonNegativeReals)
    model.afrr_viol_up_bat    = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
    model.afrr_viol_down_bat  = pyo.Var(model.I, model.T, within=pyo.NonNegativeReals)
    if afrr_obligation_on:
        model.afrr_obligation = pyo.ConstraintList()
        for i in model.I:
            for t in model.T:
                # Delivered ≥ reserved share when activated, minus slack.
                model.afrr_obligation.add(
                    model.p_afrr_egy_out[i, t] + model.afrr_viol_up_bat[i, t]
                    >= afrr_cap_up_i(i, t)   * float(alpha_up[t]))
                model.afrr_obligation.add(
                    model.p_afrr_egy_in[i, t] + model.afrr_viol_down_bat[i, t]
                    >= afrr_cap_down_i(i, t) * float(alpha_down[t]))
        # Fleet-level slack = sum of the site slacks, so the penalty term, the
        # console warning and the result arrays keep their original shape.
        for t in model.T:
            model.afrr_obligation.add(
                model.afrr_violation_up[t]
                == sum(model.afrr_viol_up_bat[i, t] for i in model.I))
            model.afrr_obligation.add(
                model.afrr_violation_down[t]
                == sum(model.afrr_viol_down_bat[i, t] for i in model.I))
    else:
        # Pin slacks to 0 so the reporting arrays are stable and the objective
        # penalty term is a harmless 0 when the obligation path is off.
        model.afrr_violation_pin = pyo.ConstraintList()
        for t in model.T:
            model.afrr_violation_pin.add(model.afrr_violation_up[t]   == 0.0)
            model.afrr_violation_pin.add(model.afrr_violation_down[t] == 0.0)
            for i in model.I:
                model.afrr_violation_pin.add(model.afrr_viol_up_bat[i, t]   == 0.0)
                model.afrr_violation_pin.add(model.afrr_viol_down_bat[i, t] == 0.0)

    # ── PURE-LOCAL REFERENCE: hard-block ALL market participation ────────────
    #   Triggered by market_config.enabled = False, and by nothing else
    
    def _pin_markets_to_zero(component_name):
        """
        Attach a ConstraintList that pins every market quantity to zero.

        Used twice, with the same rows: as the pure-local reference model
        (markets_enabled = False) and as the first phase of the market-off
        MIP start (mip_start = "market_off"). Sharing the rows is what makes
        that start feasible BY CONSTRUCTION — phase one is exactly the model
        the reference pass solves, plus this window's floors.
        """
        _cl = pyo.ConstraintList()
        setattr(model, component_name, _cl)
        if active_dam:
            for t in model.T:
                _cl.add(model.p_dam_sell[t] == 0.0)
                _cl.add(model.p_dam_buy[t]  == 0.0)
        if active_idm:
            for t in model.T:
                _cl.add(model.p_idm_sell[t] == 0.0)
                _cl.add(model.p_idm_buy[t]  == 0.0)
        if active_imb:
            for t in model.T:
                _cl.add(model.p_imb_sell[t] == 0.0)
                _cl.add(model.p_imb_buy[t]  == 0.0)
        if active_fcr:
            for b in model.B_FCR:
                _cl.add(model.p_fcr_agg_block[b] == 0.0)
                # Free mode: z_fcr_site must be pinned as well. The aggregation
                # equality already forces p_fcr_site to 0, but a free z would
                # still hold the site inside the FCR SoC band for no revenue.
                # Share mode: the fleet gate itself must be pinned instead. It
                # carries the SoC window there, and in the lot-less case
                # (min_bid_mw = 0) the big-M row only forces z UP, so a free 1
                # would hold the whole fleet in the FCR band for no revenue.
                if fcr_free_alloc:
                    for i in model.I:
                        _cl.add(model.z_fcr_site[i, b] == 0.0)
                elif hasattr(model, 'z_fcr_block'):
                    _cl.add(model.z_fcr_block[b] == 0.0)
        if active_afrr:
            # Only pin the sub-products that are actually free (the others are
            # already pinned to 0 by afrr_submode_pin above
            if afrr_capacity_on:
                for b in model.B_aFRR:
                    _cl.add(model.p_afrr_up_block[b]   == 0.0)
                    _cl.add(model.p_afrr_down_block[b] == 0.0)
            if afrr_energy_on:
                for t in model.T:
                    _cl.add(model.p_afrr_egy_up[t]   == 0.0)
                    _cl.add(model.p_afrr_egy_down[t] == 0.0)
        return _cl

    if not markets_enabled:
        _pin_markets_to_zero("zero_market")

    # ═════════════════════════════════════════════════════════════════════════
    #  OBJECTIVE
    # ═════════════════════════════════════════════════════════════════════════
    #   local_cost = bill_cost + peak_pen. The two parts are kept apart because
    #   only the bill is money the tenants pay; the peak penalty is a steering
    #   device exactly like wear (see tenant_ledger_basis).
    bill_cost     = 0.0
    peak_pen      = 0.0
    physical_cost = 0.0
    for i, system in enumerate(systems):
        bat   = system.battery_config
        local = system.local_config

        if local.self_consumption_toggle:
            # Household net grid cost at the retail tariff.
            bill_cost += sum(
                price_import[t] * model.p_house_import[i, t] * dt
                - price_export_site[i, t] * model.p_house_export[i, t] * dt
                for t in model.T)
        #   Soft penalty on exceeding a peak limit. Same coefficient in both
        #   directions: zeta_peak is a numerical dominance device, not a tariff,
        #   and giving the two directions different prices would make the solver
        #   trade one violation against the other, which is not the intent.
        if local.peak_import_toggle:
            peak_pen += ZETA_PEAK * sum(model.p_peak_viol_imp[i, t] for t in model.T)
        if local.peak_export_toggle:
            peak_pen += ZETA_PEAK * sum(model.p_peak_viol_exp[i, t] for t in model.T)

        # ── Degradation: full expected throughput (local + market) ───────────
        #   "wohler" : convex depth cost, summed over the sub-period blocks
        #   "linear" : flat price per kWh of throughput
        #   "none"   : no wear term
        _mode = str(getattr(getattr(bat, "degradation", None), "mode", "linear")).lower()
        if wear_models[i] is not None:
            physical_cost += sum(model.wear[i, p]
                                 for p in range(len(wear_blocks[i])))
        elif _mode != "none":
            physical_cost += bat.cycle_cost_eur_per_kwh * sum(
                (p_in_deliv(i, t) + p_out_deliv(i, t)) * dt for t in model.T)

    local_cost      = bill_cost + peak_pen
    local_cost_expr = local_cost + physical_cost
    market_rev_expr = rev_fcr + rev_afrr + rev_dam + rev_idm + rev_imb

    # ── PRIORITY (2) BEFORE (3): store the surplus before exporting it ───────
    #   A vanishing bonus per kWh taken in through the LOCAL channel, so that
    #   where the objective is otherwise indifferent between storing the PV
    #   surplus and exporting it, storing wins. See EPS_SELF_CONSUMPTION above
    #   for the magnitude argument and for why this is a tie-breaker and not a
    #   hard rule.
    #
    #   IT IS DELIBERATELY NOT PART OF local_cost. local_cost feeds
    #   ledger_local_expr, which is the tenant ledger, the lexicographic floor
    #   and the share-mode ray; a tie-breaker inside it would show up as tenant
    #   money that nobody receives and would slacken the floor by exactly its
    #   own size. It is added to the OBJECTIVE of each mode instead, which is
    #   also the only way it reaches dispatch in lexicographic mode: there
    #   ledger_local_expr carries weight TIE = 1e-6, so an epsilon hidden
    #   inside it would be multiplied down to nothing.
    #
    #   CAVEAT worth stating in the methodology: with a relative MIP gap of
    #   0.5 %, branch-and-bound accepts any incumbent inside that gap. The
    #   ordering is therefore exact at optimality and only near-exact at the
    #   gap the run actually stops at — it decides where the solver is
    #   indifferent, it does not override the gap.
    #   ── SELF-CONSUMPTION ENFORCEMENT (per site) ─────────────────────────
    #   The boundary between priority level (2), storing the surplus, and
    #   level (3), exporting it, is the only free one in the merit order, and
    #   local_config.sc_enforcement decides how hard it is drawn. All three
    #   modes are steering only: nothing below reaches a reported ledger.
    #
    #   The marginal comparison a surplus kilowatt-hour faces is
    #
    #       export: -price_export(t)   store: delta_eff_i - eps_sc   curtail: zeta_curt
    #
    #   which makes the reach of each mode readable directly. With the epsilon
    #   weights, storing displaces exporting only once the export tariff falls
    #   below -delta_eff (-0.028 EUR/kWh for the Zebras, -0.021 for the LFPs);
    #   at a tariff of zero the surplus is exported, because exporting costs
    #   nothing and storing costs wear. A curtailment weight NEVER enters that
    #   comparison, so raising it alone cannot change this — it moves (3)
    #   against (4) and nothing else.
    sc_bonus = 0.0
    _strict_sites = []
    for i, system in enumerate(systems):
        local = system.local_config
        if not local.self_consumption_toggle:
            continue
        mode = getattr(local, "sc_enforcement", "epsilon")
        if mode == "price":
            eps_sc    = float(local.sc_charge_incentive_eur_per_kwh)
            zeta_curt = float(local.curtailment_cost_eur_per_kwh)
        elif mode == "strict":
            #   The binaries below carry (2) against (3), so no incentive on
            #   charging is needed or wanted. The curtailment tie-break stays:
            #   the strict rule says nothing about export against curtailment,
            #   and at a zero tariff those two are still exactly tied.
            eps_sc, zeta_curt = 0.0, EPS_CURTAIL
            _strict_sites.append(i)
        else:
            eps_sc, zeta_curt = EPS_SELF_CONSUMPTION, EPS_CURTAIL
        if eps_sc:
            sc_bonus = sc_bonus + eps_sc * sum(
                model.p_in_local[i, t] * dt for t in model.T)
        if zeta_curt:
            sc_bonus = sc_bonus - zeta_curt * sum(
                model.p_pv_curtail[i, t] * dt for t in model.T)

    # ═════════════════════════════════════════════════════════════════════════
    #  THE TWO LEDGERS
    # ═════════════════════════════════════════════════════════════════════════
    #   Baseline = the site WITHOUT a battery, so it is built from the METERED
    #   tenant load. load_windows carries load_total (tenant load + the
    #   battery's standby draw) because the energy balance needs it; a site
    #   with no battery has no standby, so the draw is removed here.
    #
    #   Same function and same flags as the report (orchestrator), so the
    #   ledger the floor is set on and the tenant saving that is reported are
    #   one quantity, not two that differ by a constant.
    def _baseline_cost(i, k):
        system = systems[i]
        local  = system.local_config
        load_i = np.asarray(load_windows[i], dtype=float)[:k]
        load_i = np.maximum(load_i - float(getattr(system, "standby_kw", 0.0)
                                           or 0.0), 0.0)
        return compute_baseline_tenant_cost(
            np.asarray(pv_windows[i], dtype=float)[:k], load_i,
            np.asarray(price_import, dtype=float)[:k],
            #   The site's OWN export price: the no-battery reference exports
            #   under the same netting cap the site itself faces, or the floor
            #   would be set against a baseline nobody could achieve.
            price_export_site[i, :k], dt,
            peak_limit_export_kw   = (local.peak_limit_export_kw
                                      if local.peak_export_toggle else None),
            curtail_negative_price = bool(getattr(
                local, "baseline_curtails_at_negative_price", False)))

    baseline_window = 0.0
    for i, system in enumerate(systems):
        if not system.local_config.self_consumption_toggle:
            continue
        baseline_window += _baseline_cost(i, n_t)

    # ── Splitting wear between the two ledgers ───────────────────────────────
    #   The tenant leg is charged at the FLAT REFERENCE RATE even in Wöhler
    #   mode, and the market ledger absorbs the whole depth-dependent residual.
    #   This is a modelling choice and it needs to be stated as one in the
    #   methodology, so the reasoning is recorded here:
    #
    #   Depth is a property of the SoC TRAJECTORY, not of any one flow. A single
    #   excursion is produced jointly by the local and the market schedule, and
    #   there is no non-arbitrary way to say which of them "caused" the last
    #   10 % of it. Pro-rata by throughput is the honest rule and it is
    #   bilinear (a variable cost times a variable share). Splitting the wear
    #   variable itself would be worse than arbitrary — it would be GAMEABLE:
    #   in "share" and "lexicographic" mode the solver would book the depth
    #   charge to whichever ledger the objective is not currently rewarding, so
    #   the split would become an artefact of the objective mode rather than of
    #   the dispatch. The flat reference rate is the linear, non-gameable
    #   stand-in, and it keeps the ledger semantics identical to the flat runs.
    #
    #   Consequence to check in the results: deg_market is a RESIDUAL and is not
    #   sign-constrained. A site whose local flows dominate and sit in the cheap
    #   middle of the band can push it below zero, which would flatter the
    #   operator ledger. res_deg_market_negative below reports when that happens.
    #   The attribution RATE is the site's own wear price, not a fixed
    #   coefficient: for a Wöhler site that is the DERIVED reference rate
    #   (from b, m and the replacement cost), for a flat site the configured
    #   one. Using cycle_cost_eur_per_kwh for both would charge the tenant leg
    #   at a level the Wöhler cost was never scaled to, and since deg_market
    #   is the residual, it would be driven negative whenever the two
    #   disagree — which they now do by roughly an order of magnitude.
    deg_local = 0.0
    for i, system in enumerate(systems):
        _bat  = system.battery_config
        _mode = str(getattr(getattr(_bat, "degradation", None), "mode", "linear")).lower()
        if _mode == "none":
            continue
        _rate = (wear_models[i].reference_rate if wear_models[i] is not None
                 else _bat.cycle_cost_eur_per_kwh)
        deg_local = deg_local + _rate * sum(
            (model.p_in_local[i, t] + model.p_out_local[i, t]) * dt
            for t in model.T)
    deg_market = physical_cost - deg_local

    if _ledger_net_of_wear:
        # Legacy (thesis): net of attributed wear, peak penalty inside L.
        ledger_local_expr  = baseline_window - local_cost - deg_local
        ledger_market_expr = market_rev_expr - deg_market
    else:
        # Pure money flows. Wear and the peak penalty steer the dispatch
        # through the objectives below and appear in no ledger.
        ledger_local_expr  = baseline_window - bill_cost
        ledger_market_expr = market_rev_expr
    #   What stage 2 / share mode maximise on the operator side. Always carries
    #   the FULL physical wear (local + market) and the peak penalty, so the
    #   battery stays wear-steered whatever the ledgers report.
    if _ledger_net_of_wear:
        market_obj_expr = ledger_market_expr          # legacy objective, unchanged
    else:
        market_obj_expr = market_rev_expr - physical_cost - peak_pen
    
    # ── Tenant ledger restricted to the COMMITTED prefix ─────────────────────
    #   Only the first `ledger_commit_steps` of a window are ever executed; the
    #   tail is discarded and replanned by the next window.
    
    #   None (or a value >= n_t) reproduces the full-window quantity exactly,
    #   so every existing caller keeps its current behaviour.
    if ledger_commit_steps is None or int(ledger_commit_steps) >= n_t:
        ledger_local_commit_expr = ledger_local_expr
    else:
        _k = max(1, int(ledger_commit_steps))
        _base_c = 0.0
        for i, system in enumerate(systems):
            if not system.local_config.self_consumption_toggle:
                continue
            _base_c += _baseline_cost(i, _k)
        _cost_c = 0.0      # bill on the committed prefix
        _peak_c = 0.0      # peak penalty on the committed prefix
        _deg_c  = 0.0
        for i, system in enumerate(systems):
            local = system.local_config
            bat   = system.battery_config
            if local.self_consumption_toggle:
                _cost_c += sum(price_import[t] * model.p_house_import[i, t] * dt
                               - price_export_site[i, t] * model.p_house_export[i, t] * dt
                               for t in range(_k))
            if local.peak_import_toggle:
                _peak_c += ZETA_PEAK * sum(
                    model.p_peak_viol_imp[i, t] for t in range(_k))
            if local.peak_export_toggle:
                _peak_c += ZETA_PEAK * sum(
                    model.p_peak_viol_exp[i, t] for t in range(_k))
            # BUGFIX: this used to sit INSIDE the peak_export_toggle branch, so
            # the committed tenant ledger silently dropped local wear at every
            # site with export peak-shaving switched off — and double-counted
            # nothing, so it never showed up as an imbalance. Same flat
            # reference rate as deg_local above, for the same reason.
            _mode_c = str(getattr(getattr(bat, "degradation", None),
                                  "mode", "linear")).lower()
            if _mode_c != "none":
                _rate_c = (wear_models[i].reference_rate
                           if wear_models[i] is not None
                           else bat.cycle_cost_eur_per_kwh)
                _deg_c += _rate_c * sum(
                    (model.p_in_local[i, t] + model.p_out_local[i, t]) * dt
                    for t in range(_k))
        if _ledger_net_of_wear:
            ledger_local_commit_expr = _base_c - _cost_c - _peak_c - _deg_c
        else:
            ledger_local_commit_expr = _base_c - _cost_c

    # ── The same tenant ledger, PER SITE, on the same interval ───────────────
    #   Only sites with a local ledger get an entry (pure-market batteries have
    #   none). Summed over the sites these are the fleet quantity above; kept
    #   apart so the guarantee can be imposed for every tenant community
    #   rather than for the fleet as a whole.
    _k_site = (n_t if (ledger_commit_steps is None
                       or int(ledger_commit_steps) >= n_t)
               else max(1, int(ledger_commit_steps)))
    ledger_local_commit_site: dict = {}
    for i, system in enumerate(systems):
        local = system.local_config
        if not local.self_consumption_toggle:
            continue
        _e = _baseline_cost(i, _k_site) - sum(
            price_import[t] * model.p_house_import[i, t] * dt
            - price_export_site[i, t] * model.p_house_export[i, t] * dt
            for t in range(_k_site))
        if _ledger_net_of_wear:
            if local.peak_import_toggle:
                _e = _e - ZETA_PEAK * sum(
                    model.p_peak_viol_imp[i, t] for t in range(_k_site))
            if local.peak_export_toggle:
                _e = _e - ZETA_PEAK * sum(
                    model.p_peak_viol_exp[i, t] for t in range(_k_site))
            _bat_s = system.battery_config
            _mode_s = str(getattr(getattr(_bat_s, "degradation", None),
                                  "mode", "linear")).lower()
            if _mode_s != "none":
                _rate_s = (wear_models[i].reference_rate
                           if wear_models[i] is not None
                           else _bat_s.cycle_cost_eur_per_kwh)
                _e = _e - _rate_s * sum(
                    (model.p_in_local[i, t] + model.p_out_local[i, t]) * dt
                    for t in range(_k_site))
        ledger_local_commit_site[i] = _e
    
    # Market PURCHASE cost (DAM/IDM buy side) at TRUE value — see objective note.
    market_buy_cost = 0.0
    if active_dam:
        market_buy_cost += sum((dam_prices[t] / 1000.0) * model.p_dam_buy[t] * dt
                               for t in model.T)
    if active_idm:
        market_buy_cost += sum((idm_prices[t] / 1000.0) * model.p_idm_buy[t] * dt
                               for t in model.T)

    # ── Objective (single-entity / cooperative model) ────────────────────────
    TIE = 1.0e-6

    # aFRR bid-obligation violation penalty (contracted path only; 0 otherwise
    # because the slacks are pinned to 0 when afrr_obligation_on is False)
    AFRR_VIOLATION_PENALTY = 1.0e4   # €/kW-equivalent; dominates any trade gain
    afrr_violation_pen = AFRR_VIOLATION_PENALTY * sum(
        model.afrr_violation_up[t] + model.afrr_violation_down[t]
        for t in model.T)

    # ── STRICT SELF-CONSUMPTION: the surplus must be taken, not offered ─────
    #   Priority (2) ahead of (3) and (4) as an exact rule instead of a price.
    #   The natural formulation is not a permission on exporting but a LOWER
    #   BOUND on charging: whatever the array produces beyond the load must go
    #   into the battery, unless the battery is full.
    #
    #       p_in_local[i,t] >= min( s_i(t), P_ch_max_i ) - M u_E[i,t]
    #       E_soc[i,t+1]    >= E_max_i - M ( 1 - u_E[i,t] )
    #
    #   One binary per site and timestep, and it closes by itself: releasing
    #   the bound requires u_E = 1, which the second row only permits if the
    #   battery genuinely ends the step at its energy ceiling. A partly-full
    #   battery therefore charges to full and no further, which is exactly the
    #   greedy rule, and s_i is data so the bound is a constant.
    #
    #   WHY NOT THE OBVIOUS FORM. Writing the rule as a permission —
    #   "export > 0 only if the battery is saturated or full or discharging" —
    #   needs an indicator for each disjunct, and the discharge one cannot be
    #   built from b_dir: b_dir = 1 means discharging is ALLOWED, not that it
    #   happens, so an idle site sets it for free and unlocks the export it was
    #   supposed to be denied. Measured here rather than reasoned about: that
    #   version produced dispatch identical to the epsilon mode, i.e. it did
    #   nothing at all. Any threshold repair ("b_dir only if discharging at
    #   least x kW") stays gameable, because unlocking the export is worth far
    #   more than the wear on a token discharge.
    #
    #   THIS IS WHERE THE MARKET IS OVERRIDDEN, and the mechanism is visible:
    #   a positive lower bound on p_in_local forces b_dir = 0 through the
    #   direction exclusivity rows, so a site cannot sell, deliver aFRR up or
    #   hold up-capacity in any timestep that has a PV surplus and a battery
    #   with room. Nothing in the model forces discharge, so this is binding,
    #   not infeasible — the solver simply stops reserving up-capacity in
    #   surplus hours, and that lost reserve revenue IS the price of the mode.
    #
    #   The order between (3) and (4) stays priced. Once the battery is full,
    #   export against curtailment is decided by the weights above, which is
    #   the economically correct answer anyway: below an export tariff of
    #   -zeta_curt, shedding is genuinely cheaper than paying to inject.
    if _strict_sites:
        model.U_full = pyo.Var(_strict_sites, model.T, within=pyo.Binary)
        model.sc_strict = pyo.ConstraintList()
        for i in _strict_sites:
            bat     = systems[i].battery_config
            E_max   = bat.soc_max * bat.capacity_kwh
            pv_i    = np.asarray(pv_windows[i],   dtype=float)
            load_i  = np.asarray(load_windows[i], dtype=float)
            surplus = np.maximum(pv_i - load_i, 0.0)
            for t in model.T:
                take = float(min(surplus[t], bat.max_charge_kw))
                if take <= 0.0:
                    continue
                model.sc_strict.add(
                    model.p_in_local[i, t]
                    >= take - take * model.U_full[i, t])
                model.sc_strict.add(
                    model.E_soc[i, t + 1]
                    >= E_max - E_max * (1 - model.U_full[i, t]))

    if objective_mode == "cooperative":
        market_obj_term = -market_rev_expr
        obj_func = (local_cost + physical_cost
                    + market_obj_term + afrr_violation_pen - sc_bonus)

    elif objective_mode == "epsilon":
        market_obj_term = market_buy_cost
        obj_func = (local_cost + physical_cost
                    + market_obj_term + afrr_violation_pen - sc_bonus)

    elif objective_mode == "share":
        # ═════════════════════════════════════════════════════════════════════
        #  SHARE MODE — max  t   s.t.   L >= a*t ,   M >= (1−a)*t
        # ═════════════════════════════════════════════════════════════════════
        #   tenant_share = a in [0, 1]
        
        a = float(tenant_share)
        if not 0.0 <= a <= 1.0:
            raise ValueError(
                f"tenant_share must be in [0, 1] (0 = all to the operator, "
                f"1 = all to the tenants); got {tenant_share!r}")
        model.ray_t = pyo.Var(domain=pyo.Reals)
        model.ray_local  = pyo.Constraint(
            expr=ledger_local_expr  >= a * model.ray_t)
        model.ray_market = pyo.Constraint(
            expr=ledger_market_expr >= (1.0 - a) * model.ray_t)
        obj_func = (-model.ray_t
                    - TIE * (ledger_local_expr + ledger_market_expr)
                    + afrr_violation_pen - sc_bonus)
        if not _ledger_net_of_wear:
            #   The ledgers no longer carry wear or the peak penalty, so they
            #   have to steer the dispatch from here.
            obj_func = obj_func + physical_cost + peak_pen

    elif objective_mode == "lexicographic":
        # ═════════════════════════════════════════════════════════════════════
        #  LEXICOGRAPHIC — stage 2 - max  M   s.t.  L >= local_floor
        # ═════════════════════════════════════════════════════════════════════
        if local_floor is None and local_floor_sites is None:
            raise ValueError(
                "objective_mode='lexicographic' needs local_floor (€ of tenant "
                "ledger for THIS window, from the pure-local stage-1 solve). "
                "run_rolling_horizon supplies it; a direct caller must too.")
        #   The floor binds the COMMITTED prefix, not the full planning window.
        #   With ledger_commit_steps = None this is literally the old expression
        #   (see the guard where ledger_local_commit_expr is built), so callers
        #   that do not roll a horizon are unaffected.
        #
        #   Why this matters: only the first C steps of a window are ever
        #   executed; the tail is discarded and replanned. Constraining the
        #   FULL-window ledger let stage 2 satisfy the guarantee with tenant
        #   value booked into the discarded tail while conceding tenant value in
        #   the committed prefix that is actually dispatched. The concession was
        #   real, the compensation was not, and the gap accumulated over the run
        #   as an unintended tenant concession invisible in the per-window
        #   diagnostics.
        if local_floor is not None:
            model.local_floor_con = pyo.Constraint(
                expr=ledger_local_commit_expr >= float(local_floor))
        if local_floor_sites is not None:
            #   One guarantee per tenant community. A site with a floor but no
            #   ledger is a caller error, not something to skip silently.
            model.local_floor_site_con = pyo.ConstraintList()
            for i, _f in enumerate(local_floor_sites):
                if _f is None or not np.isfinite(float(_f)):
                    continue
                if i not in ledger_local_commit_site:
                    raise ValueError(
                        f"local_floor_sites[{i}] is set, but site "
                        f"{systems[i].name!r} has no local ledger")
                model.local_floor_site_con.add(
                    ledger_local_commit_site[i] >= float(_f))
        #   market_obj_expr = revenue − ALL wear − peak penalty ("bill"), or
        #   the legacy net market ledger ("net_of_wear"). Local dispatch is free
        #   to change as long as the tenant bill holds the floor; its wear is
        #   priced here at full weight.
        obj_func = (-market_obj_expr
                    - TIE * ledger_local_expr
                    + afrr_violation_pen - sc_bonus)

    else:
        raise ValueError(
            f"objective_mode must be 'cooperative', 'epsilon', 'share' or "
            f"'lexicographic'; got {objective_mode!r}")

    model.objective = pyo.Objective(expr=obj_func, sense=pyo.minimize)
    # ═════════════════════════════════════════════════════════════════════════
    #  ε-CONSTRAINT  (Pareto-front generator)
    # ═════════════════════════════════════════════════════════════════════════

    if objective_mode == "epsilon":
        model.eps_market = pyo.Constraint(
            expr=market_rev_expr >= float(epsilon_market))

    # ═════════════════════════════════════════════════════════════════════════
    #  WARM START  (MIP start from the previous rolling-horizon window)
    # ═════════════════════════════════════════════════════════════════════════
    warm_started = False
    if warmstart_val is not None:
        ws   = warmstart_val
        n_ws = min(int(ws.get('n', 0)), n_t)
        if n_ws > 0:
            warm_started = True
            for i in range(n_bat):
                for t in range(n_ws):
                    if 'p_in_local' in ws:
                        model.p_in_local[i, t].set_value(
                            max(0.0, float(ws['p_in_local'][i, t])))
                    if 'p_out_local' in ws:
                        model.p_out_local[i, t].set_value(
                            max(0.0, float(ws['p_out_local'][i, t])))
            # Binaries/integers are rounded
            if active_dam and 'z_dam_sell' in ws:
                for t in range(n_ws):
                    model.z_dam_sell[t].set_value(round(float(ws['z_dam_sell'][t])))
                    model.z_dam_buy [t].set_value(round(float(ws['z_dam_buy'] [t])))
            if active_idm and 'z_idm_sell' in ws:
                for t in range(n_ws):
                    model.z_idm_sell[t].set_value(round(float(ws['z_idm_sell'][t])))
                    model.z_idm_buy [t].set_value(round(float(ws['z_idm_buy'] [t])))
            if (fcr_bids and 'z_fcr_block' in ws
                    and ws['z_fcr_block'] is not None
                    and hasattr(model, 'z_fcr_block')):
                n_blocks_ws = min(len(ws['z_fcr_block']), len(model.B_FCR))
                _has_n = (hasattr(model, 'n_fcr_block')
                          and ws.get('n_fcr_block') is not None)
                for b in range(n_blocks_ws):
                    model.z_fcr_block[b].set_value(round(float(ws['z_fcr_block'][b])))
                    if _has_n:
                        model.n_fcr_block[b].set_value(round(float(ws['n_fcr_block'][b])))
            #   Per-site FCR gate. Shape is (n_bat, n_blocks); a window whose
            #   fleet size changed is skipped rather than mis-indexed.
            if (fcr_bids and ws.get('z_fcr_site') is not None
                    and hasattr(model, 'z_fcr_site')):
                zs = np.asarray(ws['z_fcr_site'])
                if zs.ndim == 2 and zs.shape[0] == n_bat:
                    n_blocks_ws = min(zs.shape[1], len(model.B_FCR))
                    for i in range(n_bat):
                        for b in range(n_blocks_ws):
                            model.z_fcr_site[i, b].set_value(
                                round(float(zs[i, b])))
            # aFRR capacity: guarded PER DIRECTION and by hasattr. n_afrr_up /
            # n_afrr_down do not exist when the fleet bid with no lot
            # (min_bid_cap_mw = 0, a continuous bid — see markets.afrr), so z
            # is warm-started on its own there rather than being skipped
            # entirely for lack of a matching n.
            if hasattr(model, 'z_afrr_up') and ws.get('z_afrr_up') is not None:
                n_blocks_ws = min(len(ws['z_afrr_up']), len(model.B_aFRR))
                _has_n = (hasattr(model, 'n_afrr_up')
                          and ws.get('n_afrr_up') is not None)
                for b in range(n_blocks_ws):
                    model.z_afrr_up[b].set_value(round(float(ws['z_afrr_up'][b])))
                    if _has_n:
                        model.n_afrr_up[b].set_value(round(float(ws['n_afrr_up'][b])))
            if hasattr(model, 'z_afrr_down') and ws.get('z_afrr_down') is not None:
                n_blocks_ws = min(len(ws['z_afrr_down']), len(model.B_aFRR))
                _has_n = (hasattr(model, 'n_afrr_down')
                          and ws.get('n_afrr_down') is not None)
                for b in range(n_blocks_ws):
                    model.z_afrr_down[b].set_value(round(float(ws['z_afrr_down'][b])))
                    if _has_n:
                        model.n_afrr_down[b].set_value(round(float(ws['n_afrr_down'][b])))
            if hasattr(model, 'z_afrr_egy_up') and 'z_afrr_egy_up' in ws:
                for t in range(n_ws):
                    model.z_afrr_egy_up[t].set_value(round(float(ws['z_afrr_egy_up'][t])))
            if hasattr(model, 'z_afrr_egy_down') and 'z_afrr_egy_down' in ws:
                for t in range(n_ws):
                    model.z_afrr_egy_down[t].set_value(round(float(ws['z_afrr_egy_down'][t])))

    # ═════════════════════════════════════════════════════════════════════════
    #  SOLVE
    # ═════════════════════════════════════════════════════════════════════════
    solver = (session.milp_solver(model) if session is not None
              else build_solver(solver_config, model=model))

    # Semi-continuous domains
    if semicont and hasattr(model, "afrr_egy_semicont") and persistent:
        try:
            import gurobipy as gp
            spec = model.afrr_egy_semicont
            for var, key in ((model.p_afrr_egy_up, "up"),
                             (model.p_afrr_egy_down, "down")):
                lo, hi = spec[key]
                for t in model.T:
                    _g = solver._pyomo_var_to_solver_var_map[var[t]]
                    _g.VType = gp.GRB.SEMICONT
                    _g.LB, _g.UB = lo, hi
            solver._solver_model.update()
        except Exception as _e:
            print(f"  ⚠ semi-continuous domains could not be applied "
                  f"({type(_e).__name__}) — the bid keeps its continuous domain, "
                  f"so the MINIMUM-BID rule is NOT enforced this run. Treat the "
                  f"aFRR energy result as relaxed.")

    # ── MARKET-OFF MIP START  (mip_start = "market_off") ──────────────────────
    #   Two solves of the SAME model object:
    #
    #     phase 1   every market quantity pinned to zero (the rows the
    #               pure-local reference uses). This window's tenant floors and
    #               terminal SoC floor stay in. Phase 1 is therefore exactly the
    #               problem of fallback rung 3 — it is feasible whenever rung 3
    #               is, and it is small once presolve removes the pinned market.
    #     phase 2   pin removed, solved again with phase 1's values as MIP start.
    #
    #   Phase 1's solution satisfies every constraint of phase 2: the pin rows
    #   are the only difference, and they are being removed. So phase 2 starts
    #   from a FEASIBLE incumbent at second 0 and can only improve on it —
    #   "no market" is always a candidate. Without this, a large window (full
    #   foresight: one 672-step window) can spend its whole time limit without
    #   finding the first feasible market schedule.
    #
    #   Phase 1 gets the same solver options as phase 2, including TimeLimit;
    #   the window can therefore take up to twice the limit.
    _start_pin = None
    if mip_start == "market_off" and markets_enabled:
        _start_pin = _pin_markets_to_zero("zero_market_start")
        #   The persistent solver was attached before the pin existed.
        if persistent:
            for _c in _start_pin.values():
                solver.add_constraint(_c)
        _res0 = solve_model(solver, model, persistent, warmstart=warm_started)
        _term0 = solve_status(_res0)
        if (_term0 in _NO_SOLUTION
                or has_incumbent(solver, _res0, persistent) is False):
            raise WindowSolveFailed(
                f"market-off MIP start: phase 1 returned {_term0!r} without a "
                f"solution — no start could be built for this window.",
                status=(NO_INCUMBENT if _term0 not in _NO_SOLUTION
                        else _term0))
        if persistent:
            for _c in _start_pin.values():
                solver.remove_constraint(_c)
        _start_pin.deactivate()
        warm_started = True

    result = solve_model(solver, model, persistent, warmstart=warm_started)

    # ═════════════════════════════════════════════════════════════════════════
    #  DID IT ACTUALLY SOLVE?
    # ─────────────────────────────────────────────────────────────────────────
    #   Checked HERE, before anything reads a variable. Previously nothing did,
    #   so a failed window announced itself further down as
    #       ERROR: evaluating object as numeric value: p_dam_in[0,0]
    #       No value for uninitialized VarData object p_dam_in[0,0]
    #   which is an artefact of the value lookup, not a diagnosis. The caller's
    #   `except Exception` then caught a lookup error and inferred "the floor was
    #   too tight" — an inference it had no evidence for.
    #
    #   The status is resolved first, and only then is the failure raised.
    _term = solve_status(result)
    if _term in _NO_SOLUTION:
        _status, _iis = (_term, None)
        if _term == "infeasibleOrUnbounded":
            #   Ambiguous by construction: Gurobi's presolve proved there is no
            #   optimal solution without establishing which reason applies.
            #   One re-solve with DualReductions=0 forces the answer.
            _status, _iis = diagnose_failed_solve(
                solver, model, persistent, solver_config,
                label=f"window ({n_t} steps)")
        raise WindowSolveFailed(
            f"solver returned {_term!r} (resolved: {_status!r}) — no solution "
            f"was loaded, so this window has no dispatch.",
            status=_status, iis=_iis)

    #   A LIMIT without an incumbent. The termination condition is the same as
    #   for a time-limited solve that DID find a schedule (maxTimeLimit /
    #   aborted), so it has to be asked separately — see has_incumbent().
    #   Raised with its own status so the caller does not mistake it for an
    #   infeasible tenant floor: nothing here says the floor was too tight.
    if has_incumbent(solver, result, persistent) is False:
        raise WindowSolveFailed(
            f"solver stopped with {_term!r} before finding ANY feasible "
            f"solution (window of {n_t} steps) — this is a search-budget "
            f"problem, not an infeasibility. Raise SolverConfiguration."
            f"time_limit or use a market-off MIP start.",
            status=NO_INCUMBENT)

    #   Solve QUALITY
    solve_stats = extract_solve_stats(solver, result)

    # ═════════════════════════════════════════════════════════════════════════
    #  SHADOW PRICES  (fix-and-solve LP pass)  —  only when extract_duals=True
    # ═════════════════════════════════════════════════════════════════════════
    #  Three solver mechanics, all handled below:
    #    1. Declaring model.dual BEFORE the MILP solve makes HiGHS refuse duals.
    #       The Suffix is attached only for the LP pass.
    #    2. Fixing a Binary is NOT enough — HiGHS still classifies the problem as
    #       a MIP. The domain must additionally be relaxed to Reals.
    #    3. The LP pass needs a FRESH SolverFactory instance.
    shadow = None
    if extract_duals:
        _val_cache = [(_v, _v.value)
                      for _v in model.component_data_objects(pyo.Var, active=True)]

        _int_cache = []     # (var_data, original_domain, was_fixed)
        for _v in model.component_data_objects(pyo.Var, active=True):
            if _v.is_integer() or _v.is_binary():
                _val = _v.value
                _int_cache.append((_v, _v.domain, _v.fixed))
                _v.domain = pyo.Reals                       # mechanic (2)
                _v.fix(0.0 if _val is None else round(float(_val)))

        model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)  # mechanic (1)
        model.rc   = pyo.Suffix(direction=pyo.Suffix.IMPORT)

        # Break the SoC redundancy for the LP pass (see the note above)
        _deact = []
        for _i in range(n_bat):
            _cl  = getattr(model, f'bat_mixi_{_i}')
            _map = mixi_row_map[_i]
            for _row, _key in _map.items():
                if _row >= 2 * n_t:
                    _cl[_key].deactivate()
                    _deact.append(_cl[_key])

        # ── LP pass solver ───────────────────────────────────────────────────
        _lp_cfg = replace(solver_config, mip_gap=0.0)
        _lp_solver = (session.lp_solver(_lp_cfg, model) if session is not None
                      else build_solver(_lp_cfg, model=model))

        # Mirror the executable path of the main solver — on Windows the LP pass
        # would otherwise fail to find the binary.
        try:
            if getattr(solver, 'executable', None):
                _lp_solver.executable = solver.executable
        except Exception:
            pass

        try:
            solve_model(_lp_solver, model, persistent)

            def _dual_of(con):
                try:    return float(model.dual[con])
                except Exception: return 0.0

            def _rc_of(var):
                try:    return float(model.rc[var])
                except Exception: return 0.0

            # (a) WATER VALUE — dual of the SoC balance equality. €/kWh
            mu_soc = np.zeros((n_bat, n_t))
            for i in range(n_bat):
                for t in range(n_t):
                    mu_soc[i, t] = _dual_of(model.soc_dynamics[i * n_t + t + 1])

            # (b) POWER LIMITS per location — €/kW
            mu_pwr_ch  = np.zeros((n_bat, n_t))
            mu_pwr_dis = np.zeros((n_bat, n_t))
            for i in range(n_bat):
                _cl  = getattr(model, f'bat_mixi_{i}')
                _map = mixi_row_map[i]
                for t in range(n_t):
                    if t       in _map: mu_pwr_ch [i, t] = _dual_of(_cl[_map[t]])
                    if n_t + t in _map: mu_pwr_dis[i, t] = _dual_of(_cl[_map[n_t + t]])

            # (c) SoC BAND — reduced cost on the E_soc bounds
            mu_soc_min = np.zeros((n_bat, n_t))
            mu_soc_max = np.zeros((n_bat, n_t))
            for i, s_ in enumerate(systems):
                bat   = s_.battery_config
                E_min = bat.soc_min * bat.capacity_kwh
                E_max = bat.soc_max * bat.capacity_kwh
                for t in range(n_t):
                    _rc  = _rc_of(model.E_soc[i, t + 1])
                    _val = float(pyo.value(model.E_soc[i, t + 1]))
                    if _rc > 0.0 and abs(_val - E_min) < 1e-6:
                        mu_soc_min[i, t] = _rc
                    elif _rc < 0.0 and abs(_val - E_max) < 1e-6:
                        mu_soc_max[i, t] = -_rc

            # Magnitudes reported so that "higher = scarcer" reads naturally in
            # the heat maps. HiGHS returns duals of "≤" rows as ≤ 0 in a
            # minimisation (relaxing the rhs lowers the objective).
            shadow = {
                'mu_soc'    : np.abs(mu_soc),        # €/kWh  water value
                'mu_pwr_ch' : np.abs(mu_pwr_ch),     # €/kW   charge cap
                'mu_pwr_dis': np.abs(mu_pwr_dis),    # €/kW   discharge cap
                'mu_soc_min': mu_soc_min,            # €/kWh  SoC floor
                'mu_soc_max': mu_soc_max,            # €/kWh  SoC ceiling
            }
        except Exception as _e:
            print(f"  ⚠  dual extraction failed: {type(_e).__name__}: {_e}")
            shadow = None
        finally:
            # Restore the model so result extraction, the warm-start cache and the
            # rolling-horizon SoC hand-over all see the ORIGINAL MILP solution.
            for _c in _deact:               # re-arm the redundant Mᵢ SoC rows
                _c.activate()
            for _sfx in ('dual', 'rc'):
                if hasattr(model, _sfx):
                    model.del_component(getattr(model, _sfx))
            for _v, _dom, _was_fixed in _int_cache:
                _v.domain = _dom
                if not _was_fixed:
                    _v.unfix()
            for _v, _val in _val_cache:      # undo LP-vertex drift (see note above)
                _v.set_value(_val, skip_validation=True)

    # ── Post-solve exclusivity check (should be clean with b_dir active) ─────
    _eps, _wash_count, _wash_max = 1e-4, 0, 0.0
    for i in range(n_bat):
        for t in range(n_t):
            _ov = min(float(pyo.value(p_in_energy(i, t))),
                      float(pyo.value(p_out_energy(i, t))))
            if _ov > _eps:
                _wash_count += 1
                _wash_max = max(_wash_max, _ov)
    if _wash_count > 0:
        print(f"  ⚠  exclusivity: {_wash_count} step(s) with simultaneous "
              f"charge/discharge (max overlap {_wash_max:.3f} kW)")

    # ═════════════════════════════════════════════════════════════════════════
    #  EXTRACT RESULTS
    # ═════════════════════════════════════════════════════════════════════════
    def v(var):
        return float(pyo.value(var))

    # ── Per-site local dispatch (xᵢ_own) ─────────────────────────────────────
    p_in_local_arr  = np.array([[v(model.p_in_local[i, t])  for t in model.T]
                                for i in model.I])
    p_out_local_arr = np.array([[v(model.p_out_local[i, t]) for t in model.T]
                                for i in model.I])

    # ── Per-site market dispatch (DAM + IDM + aFRR-energy + imbalance) ───────
    #   Must mirror p_in_market() / p_out_market() above EXACTLY. Until
    #   2026-09-22 the imbalance channel was missing here, so with passive
    #   imbalance on, the reported per-site market flow (and p_in / p_out,
    #   x_flex, p_vpp_sell / p_vpp_buy) understated what the battery actually
    #   moved, and grid_net = house + (p_in_market - p_out_market) no longer
    #   closed. The SoC trajectory was always right; only the extraction was.
    p_in_market_arr  = np.array([[v(dam_in_i(i, t))  + v(idm_in_i(i, t))
                                  + v(afrr_egy_down_i(i, t))
                                  + v(imb_in_i(i, t))
                                  for t in model.T] for i in model.I])
    p_out_market_arr = np.array([[v(dam_out_i(i, t)) + v(idm_out_i(i, t))
                                  + v(afrr_egy_up_i(i, t))
                                  + v(imb_out_i(i, t))
                                  for t in model.T] for i in model.I])

    #   Per-site passive-imbalance position, kept separately so the local plot
    #   can tell it apart from DAM/IDM. in = shortage (battery charges),
    #   out = surplus (battery discharges).
    if active_imb:
        p_imb_in_bat  = np.array([[v(imb_in_i(i, t))  for t in model.T]
                                  for i in model.I])
        p_imb_out_bat = np.array([[v(imb_out_i(i, t)) for t in model.T]
                                  for i in model.I])
    else:
        p_imb_in_bat  = np.zeros((n_bat, n_t))
        p_imb_out_bat = np.zeros((n_bat, n_t))

    # ── Per-site FCR reservation (share × composite; capacity, not energy) ───
    if active_fcr:
        p_fcr_up_bat   = np.array([[v(fcr_up_i(i, t))   for t in model.T]
                                   for i in model.I])
        p_fcr_down_bat = np.array([[v(fcr_down_i(i, t)) for t in model.T]
                                   for i in model.I])
    else:
        p_fcr_up_bat   = np.zeros((n_bat, n_t))
        p_fcr_down_bat = np.zeros((n_bat, n_t))

    # Per-battery aFRR capacity reservation + energy delivery (for local plot)
    if active_afrr:
        p_afrr_cap_up_bat   = np.array([[v(afrr_cap_up_i(i, t))   for t in model.T]
                                        for i in model.I])
        p_afrr_cap_down_bat = np.array([[v(afrr_cap_down_i(i, t)) for t in model.T]
                                        for i in model.I])
        p_afrr_egy_up_bat   = np.array([[v(afrr_egy_up_i(i, t))   for t in model.T]
                                        for i in model.I])
        p_afrr_egy_down_bat = np.array([[v(afrr_egy_down_i(i, t)) for t in model.T]
                                        for i in model.I])
    else:
        p_afrr_cap_up_bat   = np.zeros((n_bat, n_t))
        p_afrr_cap_down_bat = np.zeros((n_bat, n_t))
        p_afrr_egy_up_bat   = np.zeros((n_bat, n_t))
        p_afrr_egy_down_bat = np.zeros((n_bat, n_t))

    p_in_total_arr  = p_in_local_arr  + p_in_market_arr
    p_out_total_arr = p_out_local_arr + p_out_market_arr

    # ── SoC trajectories ─────────────────────────────────────────────────────
    #   How much room was left above the terminal SoC floor, per battery.
    #   0 means the coupling BOUND — the market would have drained the battery
    #   further and the guarantee stopped it. That count is the price of the
    #   guarantee and belongs in the results chapter next to the revenue.
    _soc_term_slack = None
    if _soc_floor_applied:
        _k_term = (n_t if ledger_commit_steps is None
                   else max(1, min(int(ledger_commit_steps), n_t)))
        _soc_term_slack = [
            (None if _f == 0.0 else float(v(model.E_soc[i, _k_term]) - _f))
            for i, _f in enumerate(_soc_floor_applied)]

    E_traj = np.array([[v(model.E_soc[i, t]) for t in range(n_t + 1)]
                       for i in range(n_bat)])

    # ── Grid (split signed net flow into import / export) ────────────────────
    grid_net_arr    = np.array([[v(model.p_grid_net[i, t]) for t in model.T]
                                for i in model.I])
    grid_import_arr = np.maximum(grid_net_arr,  0.0)
    grid_export_arr = np.maximum(-grid_net_arr, 0.0)

    # ── Household retail exchange (local dispatch only; excludes market flows)
    #   SPLIT FROM THE NET, exactly as the grid pair above, and for the same
    #   reason: the model constrains only the DIFFERENCE of the two legs
    #   (constraint 3a), so the difference is the only part of the pair that
    #   carries information. The legs themselves are pinned to one direction at
    #   a time by economics — price_import > price_export makes any
    #   simultaneous import+export strictly costly — and NOT by a constraint.
    #   Where that spread collapses to zero (net metering with an equal price
    #   pair) the wash becomes free, the LP optimum is a family rather than a
    #   point, and the solver may return legs of arbitrary size that cancel in
    #   the net. That leaves every euro figure correct and every gross-flow KPI
    #   (SCR, SSR, PV exported, peak-violation counts) wrong.
    #
    #   Re-deriving here fixes the reporting for good, independently of which
    #   vertex the solver picked and independently of the tariff. It is a
    #   no-op on any run where the legs were already exclusive.
    _house_imp_raw = np.array([[v(model.p_house_import[i, t]) for t in model.T]
                               for i in model.I])
    _house_exp_raw = np.array([[v(model.p_house_export[i, t]) for t in model.T]
                               for i in model.I])
    _house_net_arr   = _house_imp_raw - _house_exp_raw
    house_import_arr = np.maximum(_house_net_arr,  0.0)
    house_export_arr = np.maximum(-_house_net_arr, 0.0)

    #   WASH BOOKKEEPING. The legs above are already clean; what remains is to
    #   record whether the solver washed, and whether it had a reason not to.
    #
    #   EXPECTED: where import and export are priced (almost) the same —
    #   salderen, where only a token spread separates them — a wash costs a
    #   fraction of a cent per step and sits well inside the MIP gap. The
    #   solver stops once it is within tolerance and has no incentive to clean
    #   it up. Harmless, and summarised once at the end of the run rather than
    #   printed every window.
    #
    #   SUSPICIOUS: where the spread is real, a wash costs real money, and a
    #   wash that costs more than the gap could plausibly absorb is not a
    #   tie-breaker artefact but a sign that something in the model makes both
    #   legs attractive at once. That case is printed here, per window, loudly.
    _house_wash   = np.minimum(_house_imp_raw, _house_exp_raw)
    _house_spread = (price_import[np.newaxis, :] - price_export_site)
    _real_spread  = _house_spread >= _WASH_FREE_SPREAD_EUR_PER_KWH
    _wash_cost    = float(np.sum(np.where(_real_spread & (_house_wash > 1e-4),
                                          _house_wash * _house_spread * dt,
                                          0.0)))
    if _wash_cost > _WASH_ALARM_EUR_PER_WINDOW:
        _n_bad = int((_real_spread & (_house_wash > 1e-4)).sum())
        print(f"  ⚠  household wash at a REAL price spread: {_n_bad} site-step(s), "
              f"{_wash_cost:.2f} EUR thrown away in this window. Not a tie-break "
              f"artefact — something makes importing and exporting attractive "
              f"at once. Net and ledger are unaffected (legs re-derived).")

    #   PV curtailed at the inverter -- priority level (4). Clipped at zero:
    #   the variable is non-negative by declaration and a -1e-12 from the
    #   solver would otherwise travel all the way into an energy total.
    pv_curtail_arr = np.maximum(
        np.array([[v(model.p_pv_curtail[i, t]) for t in model.T]
                  for i in model.I]), 0.0)

    # ── VPP aggregated ───────────────────────────────────────────────────────
    p_vpp_sell = np.sum(p_out_market_arr, axis=0)
    p_vpp_buy  = np.sum(p_in_market_arr,  axis=0)
    p_net_flex = p_vpp_sell - p_vpp_buy
    vpp_sell_max = np.full(n_t, total_dis_kw)
    vpp_buy_max  = np.full(n_t, total_ch_kw)

    # ── Mᵢ residual per battery (post-solve diagnostic: mᵢ − Mᵢ·xᵢ_own*) ─────
    m_residuals, x_owns, x_flexes = [], [], []
    for i, system in enumerate(systems):
        bat      = system.battery_config
        M_i, m_i = build_battery_matrix(bat, n_t, dt)
        x_own_i  = np.concatenate([p_in_local_arr[i],  p_out_local_arr[i]])
        x_flex_i = np.concatenate([p_in_market_arr[i], p_out_market_arr[i]])
        m_residuals.append(m_i - M_i @ x_own_i)
        x_owns.append(x_own_i)
        x_flexes.append(x_flex_i)

    # ── Market dispatch at VPP level (per step) ──────────────────────────────
    def block_series(attr, block_of):
        if hasattr(model, attr):
            return np.array([v(getattr(model, attr)[block_of(t)]) for t in model.T])
        return None
    def step_series(attr):
        if hasattr(model, attr):
            return np.array([v(getattr(model, attr)[t]) for t in model.T])
        return None

    p_fcr_up_arr    = block_series('p_fcr_agg_block',   block_of_fcr)
    p_fcr_down_arr  = p_fcr_up_arr.copy() if p_fcr_up_arr is not None else None  # symmetric
    p_afrr_up_arr   = block_series('p_afrr_up_block',   block_of_afrr)
    p_afrr_down_arr = block_series('p_afrr_down_block', block_of_afrr)
    p_afrr_egy_up_arr   = step_series('p_afrr_egy_up')
    p_afrr_egy_down_arr = step_series('p_afrr_egy_down')
    p_dam_sell_arr  = step_series('p_dam_sell')
    p_dam_buy_arr   = step_series('p_dam_buy')
    p_idm_sell_arr  = step_series('p_idm_sell')
    p_idm_buy_arr   = step_series('p_idm_buy')
    p_imb_sell_arr  = step_series('p_imb_sell')
    p_imb_buy_arr   = step_series('p_imb_buy')

    # aFRR binaries (for warm-start caching)
    if hasattr(model, 'z_afrr_up'):
        z_afrr_up_arr = np.array([v(model.z_afrr_up[b]) for b in model.B_aFRR])
        n_afrr_up_arr = np.array([v(model.n_afrr_up[b]) for b in model.B_aFRR])
    else:
        z_afrr_up_arr = n_afrr_up_arr = None
    if hasattr(model, 'z_afrr_down'):
        z_afrr_down_arr = np.array([v(model.z_afrr_down[b]) for b in model.B_aFRR])
        n_afrr_down_arr = np.array([v(model.n_afrr_down[b]) for b in model.B_aFRR])
    else:
        z_afrr_down_arr = n_afrr_down_arr = None
    z_afrr_egy_up_arr   = step_series('z_afrr_egy_up')    # None if min-bid inactive
    z_afrr_egy_down_arr = step_series('z_afrr_egy_down')  # None if min-bid inactive
    
    # ── aFRR bid-obligation violation (contracted path) ──────────────────────
    afrr_viol_up_arr   = step_series('afrr_violation_up')
    afrr_viol_down_arr = step_series('afrr_violation_down')
    _viol_total = 0.0
    if afrr_viol_up_arr is not None:
        _viol_total += float(np.sum(afrr_viol_up_arr))
    if afrr_viol_down_arr is not None:
        _viol_total += float(np.sum(afrr_viol_down_arr))
    if afrr_obligation_on and _viol_total > 1e-6:
        _n_up   = int(np.sum(afrr_viol_up_arr   > 1e-6)) if afrr_viol_up_arr   is not None else 0
        _n_down = int(np.sum(afrr_viol_down_arr > 1e-6)) if afrr_viol_down_arr is not None else 0
        print(f"  ⚠  aFRR energy bid violated: {_n_up} up-step(s), "
              f"{_n_down} down-step(s), total shortfall {_viol_total:.3f} kW "
              f"(delivery obligation could not be met even after DAM/IDM re-trade)")

    # ── Warm-start cache (VPP binaries for the next window) ──────────────────
    z_dam_sell_arr = step_series('z_dam_sell') if active_dam else None
    z_dam_buy_arr  = step_series('z_dam_buy')  if active_dam else None
    z_idm_sell_arr = step_series('z_idm_sell') if active_idm else None
    z_idm_buy_arr  = step_series('z_idm_buy')  if active_idm else None
    #   n_fcr_block is the whole-lot COUNT and only exists when a lot size is
    #   enforced. Bidding through a BSP (min_bid_mw = 0) makes the bid
    #   continuous, so there is no count to report — z_fcr_block still exists,
    #   because the SoC-window rules gate on it.
    if fcr_bids and hasattr(model, 'z_fcr_block'):
        z_fcr_block_arr = np.array([v(model.z_fcr_block[b]) for b in model.B_FCR])
        n_fcr_block_arr = (
            np.array([v(model.n_fcr_block[b]) for b in model.B_FCR])
            if hasattr(model, 'n_fcr_block') else None)
        #   Which assets backed the offer, per block. In free mode this is the
        #   interesting output: it shows the internal allocation the VPP chose,
        #   e.g. a utility-scale battery carrying the lot while the ZEBRA cabinets keep
        #   trading on DAM/IDM. In share mode the arrays are reconstructed from
        #   the fixed shares and the fleet gate, so the shape and meaning of
        #   the result object do not depend on the allocation mode — the
        #   reporting layer and the warm-start cache work unchanged.
        if fcr_free_alloc:
            z_fcr_site_arr = np.array(
                [[v(model.z_fcr_site[i, b]) for b in model.B_FCR]
                 for i in range(n_bat)])
            p_fcr_site_arr = np.array(
                [[v(model.p_fcr_site[i, b]) for b in model.B_FCR]
                 for i in range(n_bat)])
        else:
            _agg = np.array([v(model.p_fcr_agg_block[b]) for b in model.B_FCR])
            z_fcr_site_arr = np.tile(z_fcr_block_arr, (n_bat, 1))
            p_fcr_site_arr = np.array([share_dis[i] * _agg
                                       for i in range(n_bat)])
    else:
        z_fcr_site_arr  = None
        p_fcr_site_arr  = None
        z_fcr_block_arr = None
        n_fcr_block_arr = None

    # ── Cost / revenue breakdown ─────────────────────────────────────────────
    res_total  = v(model.objective)
    res_local  = float(pyo.value(local_cost_expr))
    res_market = 0.0 if not markets_enabled else float(pyo.value(market_rev_expr))

    res_energy, res_peak, res_deg = 0.0, 0.0, 0.0
    res_deg_by_site   = np.zeros(n_bat)
    res_deg_flat_ref  = np.zeros(n_bat)  # what the flat model would have charged
    res_depth_by_site = np.zeros(n_bat)  # mean sub-period cycle depth [fraction]
    for i, system in enumerate(systems):
        bat   = system.battery_config
        local = system.local_config
        if local.self_consumption_toggle:
            res_energy += float(np.sum(
                price_import * house_import_arr[i] * dt
                - price_export_site[i] * house_export_arr[i] * dt))
        if local.peak_import_toggle:
            res_peak += float(np.sum([v(model.p_peak_viol_imp[i, t]) for t in model.T]))
        if local.peak_export_toggle:
            res_peak += float(np.sum([v(model.p_peak_viol_exp[i, t]) for t in model.T]))

        # NOTE — the flat reference below is costed on p_in/p_out, which are the
        # ENERGY-market flows and exclude the α-weighted FCR pass-through that
        # the objective actually charges. It matches the objective exactly only
        # while FCR clears nothing. Pre-existing behaviour, kept so the number
        # stays comparable across runs; the Wöhler branch does not share it,
        # because it is read off the layer variables the objective priced.
        _mode = str(getattr(getattr(bat, "degradation", None), "mode", "linear")).lower()
        _ref_rate_i = (wear_models[i].reference_rate
                       if wear_models[i] is not None
                       else bat.cycle_cost_eur_per_kwh)
        res_deg_flat_ref[i] = _ref_rate_i * float(np.sum(
            (p_in_total_arr[i] + p_out_total_arr[i]) * dt))

        if wear_models[i] is not None:
            res_deg_by_site[i] = float(sum(v(model.wear[i, p])
                                           for p in range(len(wear_blocks[i]))))
            res_depth_by_site[i] = float(np.mean(
                [v(model.depth[i, p]) for p in range(len(wear_blocks[i]))]))
        elif _mode != "none":
            res_deg_by_site[i] = res_deg_flat_ref[i]
        res_deg += res_deg_by_site[i]

    #   The two ledgers, evaluated on the solved model
    res_ledger_local  = float(pyo.value(ledger_local_expr))
    res_ledger_local_commit = float(pyo.value(ledger_local_commit_expr))
    res_ledger_local_commit_sites = [
        (float(pyo.value(ledger_local_commit_site[i]))
         if i in ledger_local_commit_site else None)
        for i in range(len(systems))]
    res_ledger_market = float(pyo.value(ledger_market_expr))
    #   The wear attribution (flat-rate local leg, depth residual on the market
    #   side). Reported on the result in BOTH ledger bases, so the split can be
    #   read even where the ledgers themselves are wear-free ("bill").
    res_wear_local    = float(pyo.value(deg_local))
    res_wear_market   = float(pyo.value(deg_market))
    res_baseline_win  = float(baseline_window)
    res_share_actual  = (res_ledger_local
                         / (res_ledger_local + res_ledger_market)
                         if abs(res_ledger_local + res_ledger_market) > 1e-9
                         else float('nan'))

    return TwoLevelResult(
        # Per-battery dispatch
        p_in          = p_in_total_arr,
        p_out         = p_out_total_arr,
        p_in_local    = p_in_local_arr,
        p_out_local   = p_out_local_arr,
        p_in_market   = p_in_market_arr,
        p_out_market  = p_out_market_arr,
        p_fcr_up_bat  = p_fcr_up_bat,
        p_fcr_down_bat= p_fcr_down_bat,
        E_trajectory  = E_traj,
        soc_terminal_slack = _soc_term_slack,
        grid_import   = grid_import_arr,
        grid_export   = grid_export_arr,
        house_import  = house_import_arr,
        house_export  = house_export_arr,
        house_wash        = _house_wash,
        house_wash_spread = _house_spread,
        p_pv_curtail  = pv_curtail_arr,
        # VPP
        p_vpp_sell    = p_vpp_sell,
        p_vpp_buy     = p_vpp_buy,
        p_net_flex    = p_net_flex,
        vpp_sell_max  = vpp_sell_max,
        vpp_buy_max   = vpp_buy_max,
        # Objectives
        total_objective  = res_total,
        local_cost       = res_local,
        market_revenue   = res_market,
        cost_energy_net  = res_energy,
        cost_peak_viol   = res_peak,
        cost_degradation = res_deg,
        cost_degradation_by_site  = res_deg_by_site,
        cost_degradation_flat_ref = res_deg_flat_ref,
        mean_cycle_depth_by_site  = res_depth_by_site,
        degradation_modes = [
            str(getattr(getattr(s.battery_config, "degradation", None),
                        "mode", "linear")).lower() for s in systems],
        ledger_local     = res_ledger_local,
        ledger_local_commit = res_ledger_local_commit,
        ledger_local_commit_sites = res_ledger_local_commit_sites,
        ledger_market    = res_ledger_market,
        wear_local       = res_wear_local,
        wear_market      = res_wear_market,
        baseline_window  = res_baseline_win,
        tenant_share_actual = res_share_actual,
        tenant_share_target = (float(tenant_share)
                               if objective_mode == "share" else None),
        local_floor_used = (
            None if objective_mode != "lexicographic"
            else float(local_floor) if local_floor is not None
            else float(sum(float(f) for f in local_floor_sites
                           if f is not None and np.isfinite(float(f))))),
        objective_mode   = objective_mode,
        epsilon_market   = epsilon_market,
        # Market dispatch (VPP level)
        p_dam_sell  = p_dam_sell_arr,
        p_dam_buy   = p_dam_buy_arr,
        p_fcr_up    = p_fcr_up_arr,
        p_fcr_down  = p_fcr_down_arr,
        p_afrr_up   = p_afrr_up_arr,
        p_afrr_down = p_afrr_down_arr,
        p_afrr_sell = p_afrr_egy_up_arr,    # aFRR energy up   = discharge delivery
        p_afrr_buy  = p_afrr_egy_down_arr,  # aFRR energy down = charge delivery
        p_afrr_egy_up   = p_afrr_egy_up_arr,
        p_afrr_egy_down = p_afrr_egy_down_arr,
        p_idm_sell  = p_idm_sell_arr,
        p_idm_buy   = p_idm_buy_arr,
        p_imb_sell  = p_imb_sell_arr,
        p_imb_buy   = p_imb_buy_arr,
        # Mᵢ residuals
        m_residuals = m_residuals,
        x_owns      = x_owns,
        x_flexes    = x_flexes,
        # Warm-start cache
        z_dam_sell  = z_dam_sell_arr,
        z_dam_buy   = z_dam_buy_arr,
        z_idm_sell  = z_idm_sell_arr,
        z_idm_buy   = z_idm_buy_arr,
        z_fcr_block = z_fcr_block_arr,
        n_fcr_block = n_fcr_block_arr,
        z_fcr_site  = z_fcr_site_arr,
        p_fcr_site  = p_fcr_site_arr,
        p_afrr_cap_up_bat   = p_afrr_cap_up_bat,
        p_afrr_cap_down_bat = p_afrr_cap_down_bat,
        p_afrr_egy_up_bat   = p_afrr_egy_up_bat,
        p_afrr_egy_down_bat = p_afrr_egy_down_bat,
        p_imb_in_bat        = p_imb_in_bat,
        p_imb_out_bat       = p_imb_out_bat,
        z_afrr_up       = z_afrr_up_arr,
        z_afrr_down     = z_afrr_down_arr,
        n_afrr_up       = n_afrr_up_arr,
        n_afrr_down     = n_afrr_down_arr,
        z_afrr_egy_up   = z_afrr_egy_up_arr,
        z_afrr_egy_down = z_afrr_egy_down_arr,
        shadow_prices   = shadow,
        solve_stats     = solve_stats,
    )
