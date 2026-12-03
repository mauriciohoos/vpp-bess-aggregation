"""
orchestrator.py
===============

Rolling-horizon driver.

run_rolling_horizon() steps through the run in windows: each window solves
HORIZON steps ahead, commits the first COMMITMENT of them, carries the SoC and
the warm start forward, and moves on. Committed steps are stitched into
full-length arrays, which everything downstream reads.

    run_rolling_horizon(...)  solve the run and return the stitched results

After the loop it computes the whole-run KPIs (tenant cost and savings,
self-consumption, peak activity, degradation, market revenue by product),
prints the console blocks, and calls the plotting and reporting layers
according to OutputConfiguration.

Peak diagnostics are evaluated on the household flow, matching the constraint
the optimiser imposes; the meter flow is carried alongside for the grid-side
figures. Degradation is read off the stitched SoC trajectory, so the run-level
wear cost needs no per-window accumulator.
"""

import time

import numpy as np
import pandas as pd

from dataclasses import replace
from functools import partial
from typing      import List

from .dataclass_collection import EnergySystem, MarketPrices, TwoLevelResult
from .configurations       import (MarketConfiguration,
                                 RetailConfiguration,
                                 ObjectiveConfiguration,
                                 OutputConfiguration)
from .optimizer            import unified_optimization
from .solver_backend       import (open_session, format_solve_stats,
                                  WindowSolveFailed)

from .plots import plot_local, plot_vpp
from . import reporting
from . import kpi_report
#   Re-exported: these four are the canonical metric definitions and now live in
#   kpi_report.py so the period tables and this summary cannot drift apart.
from .kpi_report import (compute_baseline_tenant_cost,
                        baseline_import_cost,
                        count_peak_violations,
                        compute_self_consumption,
                        compute_peak_shaving_activity)

def _fmt_duration(seconds):
    """Seconds below a minute, minutes below an hour, hours below a day,
    and days beyond that.
    """
    s = float(seconds)
    if s < 60.0:
        return f"{s:,.1f} s"
    if s < 3600.0:
        return f"{s/60.0:,.1f} min"
    if s < 86400.0:
        return f"{s/3600.0:,.2f} h"
    return f"{s/86400.0:,.2f} days"

def fmt2(units):
    """Hours below 48h, days above 48h"""
    u = float(units)
    if u > 192.0:
        return f"{u/96.0:,.2f} days"
    else:
        return f"{u/4.0:,.1f} h"



# ═══════════════════════════════════════════════════════════════════════
#  Electricity tariff profile
# ═══════════════════════════════════════════════════════════════════════
def retail_prices(retail_cfg: RetailConfiguration,
                  n_t: int,
                  dt: float,
                  dam_prices: np.ndarray | None = None,
                  timestamps=None):
    """
    Returns
        (price_import, price_export), length n_t.

    Scenarios
        "dual_tariff"    : high tariff on weekdays within the day window,
                           low tariff at all other times + flat feed-in.
                           With net_metering=True the export price is the
                           import price of the same register minus the token
                           net_metering_spread (salderen), and feed_in is
                           ignored.
        "dynamic_tariff" : DAM-linked buy (DAM + markup) and sell
                           (DAM − markdown, floored).

    `timestamps` is needed for "dual_tariff" to tell a weekday from a weekend.
    Without it the split falls back to hour-of-day and warns.
    """
    valid = ("dual_tariff", "dynamic_tariff")

    if retail_cfg.scenario == "dual_tariff":
        p_high = retail_cfg.price_high
        p_low  = retail_cfg.price_low
        start_high = retail_cfg.high_start
        start_low  = retail_cfg.low_start

        if timestamps is not None and len(timestamps) >= n_t:
            ts = pd.DatetimeIndex(pd.to_datetime(list(timestamps)[:n_t]))
            high = ((ts.day_of_week < 5)
                    & (ts.hour >= start_high) & (ts.hour < start_low))
            high = np.asarray(high)
        else:
            print("  ! retail_prices: no timestamps for 'dual_tariff'; using an "
                  "hour-of-day split, so weekends are charged at the high rate.")
            hours = (np.arange(n_t) * dt) % 24
            high = (hours >= start_high) & (hours < start_low)

        price_import = np.where(high, p_high, p_low).astype(float)

        #   POLICY LAYER first, when one is configured: it derives the export
        #   price from the tariff decomposition (kale leveringsprijs, energy
        #   tax, VAT, the statutory share, terugleverkosten) instead of taking
        #   it as given. That is what makes the policy parameters sweepable —
        #   a hard-coded feed-in number has nothing to be sensitive to.
        #
        #   The two older switches below stay as they were, so every run
        #   without a policy reproduces exactly.
        _policy = getattr(retail_cfg, "policy", None)
        if _policy is not None:
            price_export = _policy.export_price(
                price_import, feed_in_fallback=retail_cfg.feed_in)
            print(f"  {_policy.describe(price_import)}")
            return price_import, price_export

        if getattr(retail_cfg, "net_metering", False):
            #   Salderen: export settled at the import price of its register,
            #   minus a token spread. A copy, so a later change to one array
            #   cannot move the other.
            #
            #   The spread is a TIE-BREAKER, not a tariff: with an exactly
            #   equal pair the household import/export legs are economically
            #   undetermined (only their difference is constrained) and the
            #   solver is free to return an arbitrary simultaneous wash of both
            #   directions. See RetailConfiguration.net_metering_spread for the
            #   full argument and for the second, independent guard in
            #   optimizer.py.
            _spread = float(getattr(retail_cfg, "net_metering_spread", 0.0) or 0.0)
            price_export = price_import.copy() - _spread
        else:
            price_export = np.full(n_t, retail_cfg.feed_in)

        return price_import, price_export
    
    if retail_cfg.scenario == "dynamic_tariff":
        # DAM-linked buy/sell. DAM comes in €/MWh; retail_tariff in €/kWh
        if dam_prices is None:
            raise ValueError(
                "RetailScenario.DYNAMIC_SPOT_LINKED requires DAM prices, but "
                "market_prices.Day_Ahead is None. Independent of market toggle")
        dam_arr = np.asarray(dam_prices, dtype=float)
        if len(dam_arr) != n_t:
            raise ValueError(
                    f"dam_prices length ({len(dam_arr)}) does not match n_t "
                    f"({n_t}); check the loading window.")
        
        dam_eur_per_kwh = dam_arr / 1000.0
        price_import = dam_eur_per_kwh + retail_cfg.markup_buy
        price_export = np.maximum(retail_cfg.sell_floor,
                                  dam_eur_per_kwh - retail_cfg.markdown_sell)
        return price_import, price_export

    raise ValueError(
        f"Unknown retail scenario {retail_cfg.scenario!r}. "
        f"Expected one of {valid}. Note the underscore: 'dual tariff' with a "
        f"space is not recognised.")

def _export_window(price_export, t_start, t_end):
    """
    Slice an export price on its TIME axis, whether it is one fleet-wide series
    or one row per site.

    The export price became per-site with the annual netting cap (salderen nets
    only up to a connection's own annual offtake, so a net exporter faces a
    lower price for the surplus above it). A 1-D array still means "the same
    price everywhere", which is correct whenever the cap does not bind, so both
    shapes stay valid and every older caller keeps working.
    """
    pe = np.asarray(price_export, dtype=float)
    return pe[t_start:t_end] if pe.ndim == 1 else pe[:, t_start:t_end]


# ═══════════════════════════════════════════════════════════════════════
#  aFRR activation array — generated ONCE over the full horizon
# ═══════════════════════════════════════════════════════════════════════
def build_historic_activation(market_prices, n_t):
    """
    Extract the historical aFRR activation indicators γ[t] ∈ {0,1} from the
    loaded TenneT market data
    """
    alpha_up_full = np.asarray(market_prices.aFRR_alpha_up, dtype=float)
    alpha_down_full = np.asarray(market_prices.aFRR_alpha_down, dtype=float)

    if len(alpha_up_full) != n_t or len(alpha_down_full) != n_t:
        raise ValueError(
            f"aFRR_alpha_up/down length ({len(alpha_up_full)}/"
            f"{len(alpha_down_full)}) does not match n_t ({n_t}); "
            f"check the TenneT file window matches the simulation window."
        )

    return alpha_up_full, alpha_down_full

def build_random_activation(n_t: int, afrr_seed: int = 42):
    """
    Exogenous TSO activation indicators γ[t] ∈ {0,1} for the FULL horizon.
    Seed convention:  up uses afrr_seed, down uses afrr_seed + 1.
    """
    rng_up   = np.random.default_rng(afrr_seed)
    rng_down = np.random.default_rng(afrr_seed + 1)
    alpha_up_full   = rng_up.integers(0, 2, size=n_t).astype(float)
    alpha_down_full = rng_down.integers(0, 2, size=n_t).astype(float)
    return alpha_up_full, alpha_down_full


# ═════════════════════════════════════════════════════════════════════════════
#  SANITY GUARD — PV against the connection it feeds
# ═════════════════════════════════════════════════════════════════════════════
def check_pv_against_connection(energysystems, n_t, dt, *,
                                notice_frac=0.02, warn_frac=0.10,
                                error_ratio=3.0):
    """
    Flag PV profiles that do not fit the connection they are wired to.

    THIS IS A DATA GUARD, NOT A MODELLING RULE. Nothing here changes a
    constraint or a result; it reads the profiles and says what it sees, early
    enough that a scaling mistake is caught before an eight-hour run.

    Why it is worth having: the no-battery baseline is clipped to the export
    rating (see compute_baseline_tenant_cost), so PV that cannot leave the site
    is simply shed by the reference. A profile accidentally entered a factor
    too large therefore does not crash and does not look obviously wrong -- it
    quietly produces a reference that sheds most of its generation, and every
    saving measured against it moves. The effect even changes sign with the
    tariff: at a POSITIVE feed-in the clipped reference loses income and can
    turn from a net earner into a net payer, at a NEGATIVE feed-in it loses a
    cost and the battery's saving shrinks. Neither surfaces as an error
    anywhere downstream, which is exactly why it is printed here.

    Three levels, because they mean three different things:

      notice   any clipping at all. NORMAL, not a defect: arrays are routinely
               sized above their inverter and their connection, and a few per
               cent shed around noon in June is good design.
      warn     more than warn_frac of generation shed. Real, and worth a
               sentence in the text -- either the array is oversized for the
               connection or the connection undersized for the array, and which
               of the two it is, is a finding.
      error    peak PV above error_ratio x the export rating. At three times
               the connection this is no longer a design choice; it is the
               signature of a unit slip (W vs kW), a profile scaled by the
               wrong factor, or a battery wired to the wrong site's PV.

    Returns the per-site rows so a caller can assert on them; printing is a
    side effect, not the product.
    """
    rows = []
    for system in energysystems:
        local = system.local_config
        if not getattr(local, "peak_export_toggle", False):
            continue
        lim = float(getattr(local, "peak_limit_export_kw", np.inf))
        if not np.isfinite(lim) or lim <= 0.0:
            continue
        pv   = np.asarray(system.pv_profile,   dtype=float)[:n_t]
        load = np.asarray(system.load_profile, dtype=float)[:n_t]
        if pv.size == 0 or not np.any(pv > 0.0):
            continue
        surplus = np.maximum(pv - load, 0.0)
        shed    = float(np.sum(np.maximum(surplus - lim, 0.0)) * dt)
        gen     = float(np.sum(pv) * dt)
        rows.append({"name": system.name, "pv_peak_kw": float(pv.max()),
                     "export_limit_kw": lim, "pv_generated_kwh": gen,
                     "baseline_shed_kwh": shed,
                     "baseline_shed_frac": shed / gen if gen > 1e-9 else 0.0,
                     "peak_ratio": float(pv.max()) / lim})

    flagged = [r for r in rows if r["baseline_shed_frac"] >= notice_frac
               or r["peak_ratio"] >= error_ratio]
    if not flagged:
        return rows

    print("\n" + "-" * 65)
    print(" PV vs. CONNECTION — what the no-battery reference has to shed")
    print("-" * 65)
    for r in sorted(flagged, key=lambda x: -x["baseline_shed_frac"]):
        if r["peak_ratio"] >= error_ratio:
            tag = " ‼ CHECK THE PROFILE"
        elif r["baseline_shed_frac"] >= warn_frac:
            tag = " ⚠"
        else:
            tag = "  "
        print(f"{tag} {r['name']}")
        print(f"      peak PV {r['pv_peak_kw']:8.1f} kW against an export limit "
              f"of {r['export_limit_kw']:.1f} kW ({r['peak_ratio']:.1f}x)")
        print(f"      the reference sheds {r['baseline_shed_kwh']:,.0f} kWh "
              f"= {100.0 * r['baseline_shed_frac']:.1f} % of its generation")
        if r["peak_ratio"] >= error_ratio:
            print(f"      at {r['peak_ratio']:.1f}x the connection this is more "
                  f"likely a scaling or unit error in the profile than a design "
                  f"choice — verify before trusting any saving from this site")
    print("-" * 65)
    return rows


# ═════════════════════════════════════════════════════════════════════════════
#  UNIFIED ROLLING HORIZON
#  One call to unified_optimization() per window — no sequential L1/L2.
# ═════════════════════════════════════════════════════════════════════════════
class ReferenceSeries(list):
    """
    The market-off reference: per-window tenant values, PLUS the trajectory.

    A plain list of floats for every existing caller — len(), indexing and
    iteration are unchanged — with the per-window terminal state carried
    alongside as an attribute:

        .terminal_kwh[w][i]   battery i's energy at the end of window w's
                              committed prefix, in kWh

    Kept on the same object rather than returned separately because the two are
    the SAME reference and must not be able to drift apart: a value floor taken
    from one run and a state floor taken from another would guarantee nothing.
    """

    def __init__(self, values=(), terminal_kwh=None, site_values=None):
        super().__init__(values)
        self.terminal_kwh = terminal_kwh if terminal_kwh is not None else []
        #   .site_values[w][i]  site i's tenant value in window w (NaN: no
        #                       local ledger). Σ_i equals values[w].
        self.site_values = site_values if site_values is not None else []


def reference_local_pass(
        *,
        energysystems, market_config_pinned, market_prices,
        alpha_up_full, alpha_down_full, price_import, price_export,
        n_t: int, horizon: int, commitment: int, dt: float,
        solver_config=None, solver_time_limit=None, solver_mip_gap=None,
        solver_threads=None, session=None,
        verbose: bool = True, progress: bool = True,
        solve=None,
        tenant_ledger_basis: str = "bill",
) -> list[float]:
    """
    One complete MARKET-OFF rolling horizon, run BEFORE the delta run.

    Returns the per-window committed-prefix tenant ledger, in window order.
    That series becomes the frozen reference for
    ObjectiveConfiguration.lexicographic_reference = "run".

    Why this exists
    ---------------
    With reference = "window", L* is recomputed each window from the state the
    MARKET run left behind, so the yardstick moves with the thing it is meant
    to measure. Every window can satisfy its floor while the run as a whole
    delivers far less tenant value than a plain `markets = 0` run — which is
    exactly the comparison a delta sweep needs delta = 0 to reproduce.
    Freezing the series removes that feedback.

    What it does NOT fix
    --------------------
    The reference trajectory and the delta trajectory diverge in SoC after the
    first window, so a reference value can become unreachable from where the
    delta run actually sits. The caller handles that with an explicit fallback
    ladder and reports the euro shortfall; it is never absorbed silently.

    This walks the SAME window grid and steps the SoC the SAME way as the main
    loop, so the pass IS a `markets = 0` run rather than an approximation of
    one. `solve` is injectable for testing.
    """
    if solve is None:
        #   The reference value and the floor it becomes MUST be measured on
        #   the same basis, so the basis is bound here once.
        solve = partial(unified_optimization,
                        tenant_ledger_basis=tenant_ledger_basis)

    if verbose:
        print(f"\n{'─'*65}")
        print(" LEXICOGRAPHIC REFERENCE PASS — market off, full horizon")
        print(f"{'─'*65}")

    ref_windows: list[float] = []

    ref_site_values: list = []
    #   One row per window: the committed-prefix terminal energy of every
    #   battery, in kWh. This is the STATE the market run will be held to.
    ref_terminal_kwh: list[list[float]] = []
    soc_state = {s.name: s.battery_config.soc_initial for s in energysystems}
    t_start   = 0
    iteration = 0
    t0        = time.perf_counter()

    def _slice(arr, a, b):
        return arr[a:b] if arr is not None else None

    while t_start < n_t:
        t_end       = min(t_start + horizon, n_t)
        window      = t_end - t_start
        commit_exec = min(commitment, window)

        ref_systems = [
            replace(s, battery_config=replace(s.battery_config,
                                              soc_initial=soc_state[s.name]))
            for s in energysystems]

        #   The market config is pinned, so only the retail series actually
        #   matter here. The market series are sliced through unchanged anyway,
        #   so both passes see identical inputs and nothing can differ because
        #   of what was handed in.
        ref_prices = MarketPrices(
            FCR              = _slice(market_prices.FCR, t_start, t_end),
            aFRR_alpha_up    = alpha_up_full  [t_start:t_end],
            aFRR_alpha_down  = alpha_down_full[t_start:t_end],
            aFRR_Capacity    = _slice(market_prices.aFRR_Capacity, t_start, t_end),
            aFRR_Energy      = _slice(market_prices.aFRR_Energy, t_start, t_end),
            aFRR_Energy_up   = _slice(market_prices.aFRR_Energy_up, t_start, t_end),
            aFRR_Energy_down = _slice(market_prices.aFRR_Energy_down, t_start, t_end),
            Day_Ahead        = _slice(market_prices.Day_Ahead, t_start, t_end),
            Intraday         = _slice(market_prices.Intraday, t_start, t_end),
            Imb_Surplus      = _slice(market_prices.Imb_Surplus, t_start, t_end),
            Imb_Shortage     = _slice(market_prices.Imb_Shortage, t_start, t_end),
            Regulation_State = _slice(market_prices.Regulation_State, t_start, t_end))

        res = solve(
            systems       = ref_systems,
            market_config = market_config_pinned,
            market_prices = ref_prices,
            price_import  = price_import[t_start:t_end],
            price_export  = _export_window(price_export, t_start, t_end),
            pv_windows    = [s.pv_profile[t_start:t_end] for s in energysystems],
            load_windows  = [s.load_total[t_start:t_end] for s in energysystems],
            n_t           = window,
            dt            = dt,
            ledger_commit_steps = commit_exec,
            solver_config  = solver_config,
            objective_mode = "cooperative",
            solver_time_limit = solver_time_limit,
            solver_mip_gap    = solver_mip_gap,
            solver_threads    = solver_threads,
            session           = session)

        ref_windows.append(float(res.ledger_local_commit))
        ref_site_values.append(_site_vector(res, len(energysystems)))
        ref_terminal_kwh.append(
            [float(res.E_trajectory[i, commit_exec])
             for i in range(len(energysystems))])

        #   Step the state exactly as the main loop does.
        for i, s in enumerate(energysystems):
            bat  = s.battery_config
            _soc = res.E_trajectory[i, commit_exec] / bat.capacity_kwh
            soc_state[s.name] = float(min(max(_soc, bat.soc_min), bat.soc_max))

        t_start   += commit_exec
        iteration += 1
        if progress:
            print(f"   reference window {iteration:02d}: "
                  f"L_ref = {ref_windows[-1]:,.2f} €")

    if verbose:
        print(f" reference total: {float(np.sum(ref_windows)):,.2f} € "
              f"over {len(ref_windows)} window(s)  "
              f"[{_fmt_duration(time.perf_counter() - t0)}]")
        print(f"{'─'*65}\n")

    return ReferenceSeries(ref_windows, ref_terminal_kwh, ref_site_values)


def _site_vector(res, n_sys: int) -> np.ndarray:
    """Per-site committed tenant ledger of a window result; NaN = no ledger."""
    vals = getattr(res, "ledger_local_commit_sites", None)
    if vals is None:
        return np.full(n_sys, np.nan)
    return np.array([np.nan if v is None else float(v) for v in vals],
                    dtype=float)


def _floor_arg(floor):
    """Split a floor into (fleet scalar, per-site list) solver arguments."""
    if isinstance(floor, np.ndarray):
        return None, [None if not np.isfinite(v) else float(v) for v in floor]
    return floor, None


def _floor_total(floor) -> float:
    """A floor as one fleet figure, for bookkeeping and messages."""
    if isinstance(floor, np.ndarray):
        return float(np.nansum(floor))
    return float(floor)


def _floor_eps(floor, rel: float, site_abs: float = 1e-4):
    """
    A floor loosened by a relative tolerance. Per site an absolute cent-fraction
    is added: a site whose reference is ~0 in a window would otherwise get a
    tolerance of ~0 and fail on rounding alone.
    """
    if isinstance(floor, np.ndarray):
        return floor - np.abs(floor) * rel - site_abs
    return floor - abs(floor) * rel


def lexicographic_floor(l_star: float, *, delta: float, slack: float,
                        carryover: bool = False,
                        ref_cum: float = 0.0, real_cum: float = 0.0):
    """
    Tenant floor for one window, and the updated reference tally.

    l_star    reference tenant value for THIS window (committed prefix)
    delta     concession allowed, as a fraction of the reference
    slack     numerical slack on top of delta
    carryover apply the floor to the RUNNING TOTAL instead of this window alone
    ref_cum   Σ reference values of the windows already done
    real_cum  Σ realised committed ledgers of the windows already done

    Returns (floor, ref_cum_after).

    Without carryover the floor is the window's own discounted reference, and
    ref_cum is still advanced so a later switch of the flag stays consistent.
    With carryover the run-so-far target is discounted as a whole and what has
    already been banked is netted off, so surplus earned early can be spent
    later and the guarantee binds over the run rather than window by window.
    """
    ref_cum_after = ref_cum + l_star
    if not carryover:
        return l_star - abs(l_star) * (delta + slack), ref_cum_after
    target_cum = ref_cum_after - abs(ref_cum_after) * (delta + slack)
    return target_cum - real_cum, ref_cum_after


def _savings_pct(savings, baseline, eps=1e-9):
    """
    Savings as a share of what the tenants would have paid without the battery.

        savings achieved = tenant savings / baseline cost

    Returned as a formatted string because the interesting cases are the ones a
    bare float would misreport:

      baseline ~ 0   a PV-only stairwell at a zero export tariff has nothing to
                     save against. The ratio is undefined, not 0 % and not
                     infinite — printing "n/a (baseline ~ 0)" says so.
      baseline < 0   the site EARNS money without a battery (net exporter at a
                     positive export price). A percentage of a negative
                     denominator flips sign and reads backwards, so the absolute
                     figure is shown instead.
      savings  < 0   the battery made the tenants worse off. Shown as a negative
                     percentage rather than clipped, because clipping it would
                     hide the one result that matters most.
    """
    b = float(baseline)
    v = float(savings)
    if abs(b) < eps:
        return "n/a (baseline ~ 0)"
    if b < 0.0:
        return f"n/a (baseline is income: {b:,.2f} €, saving {v:,.2f} €)"
    return f"{100.0 * v / b:.1f} % of baseline"


def run_rolling_horizon(
        energysystems : List[EnergySystem],
        timestamps    : list,
        n_t           : int,
        market_config : MarketConfiguration,
        market_prices : MarketPrices,
        retail_config : RetailConfiguration,
        horizon       : int = 96,
        commitment    : int = 48,
        objective_config : ObjectiveConfiguration | None = None,
        output_config    : OutputConfiguration    | None = None,
        data_quality     = None,
        solver_config    = None,   # SolverConfiguration; None = portable defaults
        afrr_seed     : int = 42,
        solver_time_limit: float = 120.0,
        solver_mip_gap   : float = 0.01,
        solver_threads   : int | None = None,
):
    """
    Rolling-horizon wrapper for unified_optimization()

    objective_config (ObjectiveConfiguration)
        How local and market objectives combine.
            mode = "cooperative"  single netted ledger, both sides full weight
            mode = "epsilon"      min tenant cost s.t. market revenue ≥ ε

    output_config (OutputConfiguration)
        Which plots and reports this run produces, and whether shadow prices are
        extracted.

    data_quality (DataQualityReport | None)
        The input-data audit produced by the loader.
    """
    objective_config = objective_config or ObjectiveConfiguration()
    output_config    = output_config    or OutputConfiguration()

    # Convenience aliases used throughout the function body.
    verbose        = output_config.report_console
    want_duals     = bool(getattr(output_config, "extract_duals", False))
    duals_every    = max(1, int(getattr(output_config, "extract_duals_every", 1)))
    progress       = output_config.progress
    generate_plots = output_config.plots_timeseries

    # Global
    dt    = 0.25
    n_bat = len(energysystems)
    
    # loading retail prices
    price_import, price_export = retail_prices(
        retail_config, n_t, dt,
        market_prices.Day_Ahead,
        timestamps=timestamps)

    #   ── THE EXPORT PRICE, PER SITE ───────────────────────────────────────
    #   Salderen nets only up to a connection's own annual offtake. A site that
    #   is a net CONSUMER over the year nets everything it exports (sigma = 1)
    #   and sees exactly the fleet price; a net EXPORTER sells the surplus
    #   above its offtake at the ordinary compensation instead, and a site with
    #   no offtake at all nets nothing (sigma = 0), which makes salderen worth
    #   nothing to it. That is a price difference between sites on the same
    #   tariff, so it is carried as one row per site.
    #
    #   Without a policy, or with every sigma at 1, every row is the fleet
    #   series and the run is bit-identical to one built before this existed.
    _policy = getattr(retail_config, "policy", None)
    price_export_site = np.broadcast_to(price_export, (n_bat, n_t)).copy()
    #   Same rows, keyed by name, for the finalising loops that iterate over
    #   systems and results rather than over an index.
    price_export_by_name: dict = {}
    if _policy is not None:
        for _i, _sys in enumerate(energysystems):
            price_export_site[_i] = _policy.export_price(
                price_import, feed_in_fallback=retail_config.feed_in,
                site_name=_sys.name)
        #   A PV-only site here is a DATA GAP, not a physical fact: the array
        #   is real, the facility load behind it is real, and only the metered
        #   series is missing, so the site was built with load = 0. That makes
        #   its netting share genuinely unknown rather than zero — a site with
        #   offtake nets against it, and the model simply cannot see how much.
        #
        #   So the check is about whether the question was ANSWERED, not about
        #   which answer was given: an explicit entry in netting_share_by_site
        #   is a documented assumption and passes silently, while falling
        #   through to the fleet default means nobody decided. Both 0.0 ("no
        #   offtake behind the meter") and 1.0 ("a net consumer like every
        #   other facility site") are defensible; the honest treatment is to
        #   run both and report the band, because the truth lies between them
        #   and the gap is not closable from the data that exists.
        _by_site = (_policy.netting_share_by_site or {})
        _unset = [s.name for s in energysystems
                  if getattr(s, "pv_only", False)
                  and s.name not in _by_site
                  and _policy.regime == "salderen"]
        if _unset:
            print(f"  ! netting share not set for PV-only site(s) "
                  f"{', '.join(_unset)} — defaulting to "
                  f"{_policy.share_for(_unset[0]):.2f}. These sites carry no "
                  f"metered load (a missing series, not a zero one), so their "
                  f"share is an assumption: set netting_share_by_site "
                  f"explicitly and bound it by running 0.0 and 1.0.")
        if verbose:
            _rows = {s.name: float(np.mean(price_export_site[i]))
                     for i, s in enumerate(energysystems)}
            _spread_sites = max(_rows.values()) - min(_rows.values())
            if _spread_sites > 1e-6:
                print(f"  export price differs across sites by "
                      f"{_spread_sites:.4f} €/kWh (annual netting cap): "
                      + ", ".join(f"{k} {v:.4f}" for k, v in _rows.items()
                                  if abs(v - max(_rows.values())) > 1e-9))
    price_export_by_name = {s_.name: price_export_site[i_]
                            for i_, s_ in enumerate(energysystems)}

    if verbose:
        spread = float(np.mean(price_import - price_export))
        _nm = " (net metering)" if getattr(retail_config, "net_metering", False) else ""
        print(f"\n Retail scenario: {retail_config.scenario}{_nm}"
              f"  |  average buy: {price_import.mean():.3f} €/kWh"
              f"  |  average sell: {price_export.mean():.3f} €/kWh"
              f"  |  average spread: {spread:.3f} €/kWh")

    #   Under net metering storing own PV always loses (round-trip losses and
    #   wear against an export worth the full import price). "strict" forces
    #   it anyway and would report that loss as a tenant cost; warn instead of
    #   refusing, so the run stays possible as a deliberate comparison.
    if getattr(retail_config, "net_metering", False):
        _strict = [s.name for s in energysystems
                   if getattr(s.local_config, "self_consumption_toggle", False)
                   and getattr(s.local_config, "sc_enforcement", "") == "strict"]
        if _strict:
            print(f"  ! net_metering=True with sc_enforcement='strict' at: "
                  f"{', '.join(_strict)}. Storing is uneconomic under "
                  f"salderen; the forced self-consumption shows as a tenant loss.")

    # aFRR activation indicators (full horizon)
    if market_prices.aFRR_alpha_up is not None and market_prices.aFRR_alpha_down is not None:
        alpha_up_full, alpha_down_full = build_historic_activation(market_prices, n_t)
    else:
        alpha_up_full, alpha_down_full = build_random_activation(n_t, afrr_seed)

    # ── Helper: per-battery FCR reservation for the committed slice, with a ──
    #    fallback to an equal split of the aggregated reservation.
    def _fcr_bat(result, attr_bat, attr_agg, commit_exec):
        val = getattr(result, attr_bat, None)
        if val is not None:
            return np.asarray(val)[:, :commit_exec]
        agg = getattr(result, attr_agg, None)
        if agg is not None and n_bat > 0:
            return np.tile(np.asarray(agg)[:commit_exec] / n_bat, (n_bat, 1))
        return np.zeros((n_bat, commit_exec))

    # ── Batteries without a household ────────────────────────────────────────
    #   Two different cases hide behind "no load profile", and collapsing them
    #   loses a real quantity.
    #
    #   PURE MARKET (no load AND no PV) has nothing to compare against: no
    #   demand to serve, no generation to store instead of exporting. Its local
    #   channel is pinned to zero in the optimiser and all three baseline
    #   figures are structurally zero.
    #
    #   PV-ONLY (no load, but a real PV field) DOES have a baseline: without a
    #   battery the whole array is exported. Under net metering that was
    #   academic; with salderen abolished the feed-in tariff is 0 and congestion
    #   pricing may take it NEGATIVE, at which point exporting costs money and
    #   storing the generation instead is a genuine saving against a genuine
    #   reference. At a feed-in tariff of 0 both sides collapse to 0 on their
    #   own — which is the correct answer for the current tariff rather than a
    #   special case, and is why it must be COMPUTED and not forced.
    _pure_market = [s.name for s in energysystems if s.pure_market]
    _pv_only     = [s.name for s in energysystems if s.pv_only]
    if _pure_market:
        print(f"\n Pure-market batteries (no load, no PV — outside the local "
              f"problem entirely): {', '.join(_pure_market)}")
    if _pv_only:
        #   The tariff is REPORTED, not assumed. This message used to state
        #   "worth 0 at a feed-in tariff of 0" unconditionally, which was
        #   wrong as soon as the tariff was set to anything else and actively
        #   misleading while the local channel of these sites was pinned shut:
        #   it explained a zero that had a completely different cause.
        _fi = float(np.mean(price_export))
        _fi_txt = ("worth 0 at a feed-in tariff of 0"
                   if abs(_fi) < 1e-9 else
                   f"priced at a mean export tariff of {_fi:+.3f} €/kWh, so "
                   f"exporting {'costs money' if _fi < 0 else 'earns money'} "
                   f"and storing instead is a real saving")
        print(f"\n PV-only sites (no metered load, but a real PV field — local "
              f"baseline is 'export everything', {_fi_txt}): "
              f"{', '.join(_pv_only)}")

    #   Read the profiles against the connections BEFORE the first solve, so a
    #   mis-scaled PV series is caught in the first seconds of a run rather
    #   than inferred from an odd saving hours later. Prints nothing when every
    #   array fits its connection.
    check_pv_against_connection(energysystems, n_t, dt)

    # ── Per-system result accumulators ───────────────────────────────────────
    results_by_system = {}
    for system in energysystems:
        bat = system.battery_config
        results_by_system[system.name] = {
            "p_in_final"          : np.zeros(n_t),
            "p_out_final"         : np.zeros(n_t),
            "p_in_local_final"    : np.zeros(n_t),
            "p_out_local_final"   : np.zeros(n_t),
            "p_in_market_final"   : np.zeros(n_t),
            "p_out_market_final"  : np.zeros(n_t),
            "p_fcr_up_bat_final"  : np.zeros(n_t),
            "p_fcr_down_bat_final": np.zeros(n_t),
            "p_afrr_cap_up_final" : np.zeros(n_t),
            "p_afrr_cap_down_final": np.zeros(n_t),
            "p_afrr_egy_up_final" : np.zeros(n_t),
            "p_afrr_egy_down_final": np.zeros(n_t),
            "p_imb_in_final"      : np.zeros(n_t),
            "p_imb_out_final"     : np.zeros(n_t),
            "e_traj_final"        : np.zeros(n_t + 1),
            "grid_import_final"   : np.zeros(n_t),
            "grid_export_final"   : np.zeros(n_t),
            "house_import_final"  : np.zeros(n_t),
            "house_export_final"  : np.zeros(n_t),
            #   Household wash over the COMMITTED steps only (the look-ahead
            #   tail is re-solved and never executed). Bookkeeping for the run
            #   summary; the legs above are already re-derived from the net.
            "house_wash_final"    : np.zeros(n_t),
            "house_wash_spread_final": np.zeros(n_t),
            #   PV shed at the inverter, priority level (4) of the
            #   self-consumption strategy. Kept as its own series rather than
            #   netted into the PV profile, because the PROFILE is measurement
            #   and this is a dispatch decision; the difference between the two
            #   is the number the curtailment column reports.
            "pv_curtail_final"    : np.zeros(n_t),
            "soc_current"         : bat.soc_initial,
        }
        results_by_system[system.name]["e_traj_final"][0] = bat.soc_initial * bat.capacity_kwh

    # ── VPP / market accumulators ────────────────────────────────────────────
    p_in_flex    = [np.zeros(n_t) for _ in range(n_bat)]
    p_out_flex   = [np.zeros(n_t) for _ in range(n_bat)]
    p_net_flex   = np.zeros(n_t)
    p_vpp_sell   = np.zeros(n_t)
    p_vpp_buy    = np.zeros(n_t)
    vpp_sell_max = np.zeros(n_t)
    vpp_buy_max  = np.zeros(n_t)

    p_fcr_up    = np.zeros(n_t) if market_config.fcr.toggle       else None
    p_fcr_down  = np.zeros(n_t) if market_config.fcr.toggle       else None
    p_afrr_up   = np.zeros(n_t) if market_config.afrr.toggle      else None
    p_afrr_down = np.zeros(n_t) if market_config.afrr.toggle      else None
    p_afrr_sell = np.zeros(n_t) if market_config.afrr.toggle      else None
    p_afrr_buy  = np.zeros(n_t) if market_config.afrr.toggle      else None
    p_afrr_egy_up   = np.zeros(n_t) if market_config.afrr.toggle  else None
    p_afrr_egy_down = np.zeros(n_t) if market_config.afrr.toggle  else None
    p_dam_sell  = np.zeros(n_t) if market_config.day_ahead.toggle else None
    p_dam_buy   = np.zeros(n_t) if market_config.day_ahead.toggle else None
    p_idm_sell  = np.zeros(n_t) if market_config.intraday.toggle  else None
    _imb_on     = (market_config.imbalance.toggle
                   and market_config.imbalance.pass_through_contract)
    p_imb_sell  = np.zeros(n_t) if _imb_on else None
    p_imb_buy   = np.zeros(n_t) if _imb_on else None
    p_idm_buy   = np.zeros(n_t) if market_config.intraday.toggle  else None

    vpp_revenue_total = 0.0

    # ── Tenant ledger basis, bound ONCE for every solver call of this run ────
    #   Reference pass, stage 1, the reachable-floor probe and stage 2 all go
    #   through _solve, so the floor and the value it is compared against can
    #   never be measured on different bases.
    _ledger_basis = str(getattr(objective_config, "tenant_ledger_basis",
                                "bill")).lower()
    _solve = partial(unified_optimization, tenant_ledger_basis=_ledger_basis)

    # ── Startup summary ──────────────────────────────────────────────────────
    if verbose:
        print(f"\n{'═'*65}")
        print(f" Unified Rolling Horizon — {len(energysystems)} system(s)")
        print(f" Horizon: {n_t} steps  ({n_t * dt / 24:.1f} day(s))")
        print(f" Planning window: {horizon}  ({fmt2(horizon)})  |  Commitment: {commitment}  ({fmt2(commitment)})")
        _obj = objective_config.mode
        if _obj == "epsilon":
            _obj += f" (floor {objective_config.epsilon_market_eur:,.2f} €/window)"
        if _obj in ("lexicographic", "share"):
            _obj += f"  |  tenant ledger: {_ledger_basis}"
        print(f" Objective: {_obj}")
        print(f" Market participation: "
              f"{'ENABLED' if getattr(market_config, 'enabled', True) else 'DISABLED (pure local)'}")
        active = [m for m, tog in [
            ("FCR",       market_config.fcr.toggle),
            ("aFRR",      market_config.afrr.toggle),
            ("Day-Ahead", market_config.day_ahead.toggle),
            ("Intraday",  market_config.intraday.toggle),
            #   Imbalance counts as active only with the pass-through contract
            #   as well; the toggle alone settles nothing (see _imb_on above).
            ("Imbalance (passive)", _imb_on),
        ] if tog]
        print(f" Active markets: {', '.join(active) if active else '—'}")
        print(f"{'═'*65}")

    # ═════════════════════════════════════════════════════════════════════════
    #  SOLVER SESSION
    # ═════════════════════════════════════════════════════════════════════════
    #   Opened ONCE for the whole horizon and handed to every window with
    #   "gurobi_persistent"
    session = open_session(solver_config)
    if verbose:
        print(f" Solver: {session}")

    # ═════════════════════════════════════════════════════════════════════════
    #  ROLLING-HORIZON LOOP
    # ═════════════════════════════════════════════════════════════════════════
    t_start   = 0
    iteration = 0

    # Warm-start cache
    prev_solution    : dict | None = None
    prev_window_start: int = -1
    prev_window_end   : int = -1

    # Per-window solve time
    window_seconds: list[float] = []

    # Per-window MIP gap at abort
    window_gaps: list[float] = []

    # ── Two-ledger bookkeeping, one entry per window ─────────────────────────
    ledger_local_windows : list[float] = []
    #   Same quantity restricted to the committed prefix. This is the one the
    #   lexicographic floor actually constrains, so it is the one the binding
    #   diagnostic below must be read against.
    ledger_local_commit_windows: list[float] = []
    ledger_market_windows: list[float] = []
    lex_stage1_local     : list[float] = []
    lex_floor_used       : list[float] = []

    #   Market pinned off, for the lexicographic stage-1 reference
    market_config_pinned = (replace(market_config, enabled=False)
                            if objective_config.mode == "lexicographic" else None)

    #   Terminal SoC coupling: only meaningful with a lexicographic objective
    #   AND a whole-run reference trajectory to couple to.
    _soc_coupling = (objective_config.mode == "lexicographic"
                     and str(getattr(objective_config,
                                     "lexicographic_reference", "window")) == "run"
                     and bool(getattr(objective_config,
                                      "lexicographic_soc_coupling", False)))

    n_windows = max(1, -(-n_t // commitment))

    # ═════════════════════════════════════════════════════════════════════════
    #  LEXICOGRAPHIC REFERENCE PASS  (lexicographic_reference = "run")
    # ═════════════════════════════════════════════════════════════════════════
    #   One complete market-off rolling horizon, executed BEFORE the delta run,
    #   from the same initial SoC and with the same horizon/commitment grid.
    #   Its per-window committed-prefix ledgers become a fixed reference series.
    #
    #   Why this exists: with reference = "window", L* is recomputed each window
    #   from the state the MARKET run left behind, so the yardstick moves with
    #   the thing it is supposed to measure. Every window can satisfy its floor
    #   while the run as a whole delivers far less tenant value than a plain
    #   `markets = 0` run — which is precisely the comparison a delta sweep
    #   needs delta = 0 to reproduce. Freezing the series removes that feedback.
    #
    #   What it does NOT remove: the reference trajectory and the delta
    #   trajectory diverge in SoC after window 1, so a reference value can
    #   become unreachable from where the delta run actually sits. That is
    #   handled by the attempt ladder below and REPORTED as a shortfall rather
    #   than absorbed silently.
    lex_ref_windows: list[float] | None = None
    if (objective_config.mode == "lexicographic"
            and objective_config.lexicographic_reference == "run"):
        lex_ref_windows = reference_local_pass(
            energysystems        = energysystems,
            market_config_pinned = market_config_pinned,
            market_prices        = market_prices,
            alpha_up_full        = alpha_up_full,
            alpha_down_full      = alpha_down_full,
            price_import         = price_import,
            price_export         = price_export_site,
            n_t                  = n_t,
            horizon              = horizon,
            commitment           = commitment,
            dt                   = dt,
            solver_config        = solver_config,
            solver_time_limit    = solver_time_limit,
            solver_mip_gap       = solver_mip_gap,
            solver_threads       = solver_threads,
            session              = session,
            verbose              = verbose,
            progress             = progress,
            tenant_ledger_basis  = _ledger_basis)

    lex_ref_cum      = 0.0   # Σ reference ledgers up to and including window w
    lex_real_cum     = 0.0   # Σ realised committed ledgers over the same windows
    #   Floor scope "site": the same bookkeeping, one entry per system.
    _site_scope = (objective_config.mode == "lexicographic"
                   and str(getattr(objective_config,
                                   "lexicographic_floor_scope", "fleet")) == "site")
    _n_sys = len(energysystems)
    lex_ref_cum_site  = np.zeros(_n_sys)
    lex_real_cum_site = np.zeros(_n_sys)
    lex_ref_site      : list[np.ndarray] = []   # reference per window, per site
    lex_real_site     : list[np.ndarray] = []   # realised per window, per site
    lex_used_site     : list[np.ndarray] = []   # floor imposed, per site
    lex_site_binding  : list[int]        = []   # windows with ≥1 binding site
    lex_site_short    : list[np.ndarray] = []   # target − imposed, per site
    lex_floor_target : list[float] = []   # what the reference demanded
    lex_shortfall    : list[float] = []   # target − floor actually imposed
    #   Windows that held the tenant floor by giving up market access entirely.
    #   Not a shortfall: the tenants got everything the reference promised. It
    #   is a MARKET cost, and it belongs in the results chapter as such.
    lex_market_off   : list[int]   = []
    #   Windows where the terminal SoC coupling was binding (the guarantee
    #   actively held trading back) and, separately, where it had to be
    #   released (the guarantee failed).
    lex_soc_binding  : list[int]   = []
    lex_soc_released : list[int]   = []

    while t_start < n_t:
        t_end       = min(t_start + horizon, n_t)
        window      = t_end - t_start
        commit_exec = min(commitment, window)
        sl          = slice(t_start, t_start + commit_exec)

        if verbose:
            print(f"Iteration  {iteration:02d}: steps [{t_start} - {t_start + commit_exec - 1}]")

        # Carry SoC forward into each system's soc_initial for this window.
        updated_systems = [
            replace(system,
                    battery_config=replace(system.battery_config,
                                           soc_initial=results_by_system[system.name]["soc_current"]))
            for system in energysystems]

        # Slice site data (PV / load)
        #   load_total, not load_profile: the balance has to serve the battery's
        #   own standby draw as well as the tenants. The two differ by a
        #   constant, so the dispatch is unchanged relative to folding the draw
        #   into the profile — what changes is that every REFERENCE quantity
        #   below can now be built from the metered load alone.
        pv_window   = [system.pv_profile[t_start:t_end] for system in energysystems]
        load_window = [system.load_total[t_start:t_end] for system in energysystems]

        # Slice market data
        market_price_window = MarketPrices(
            FCR             = (market_prices.FCR[t_start:t_end]
                               if market_prices.FCR           is not None else None),
            aFRR_alpha_up   = alpha_up_full  [t_start:t_end],
            aFRR_alpha_down = alpha_down_full[t_start:t_end],
            aFRR_Capacity   = (market_prices.aFRR_Capacity[t_start:t_end]
                               if market_prices.aFRR_Capacity is not None else None),
            aFRR_Energy     = (market_prices.aFRR_Energy[t_start:t_end]
                               if market_prices.aFRR_Energy   is not None else None),
            #   The DIRECTIONAL energy series must be sliced through as well.
            #   Omitting them does not disable the aFRR energy market — the
            #   optimiser falls back to the single aFRR_Energy series, which
            #   run_simulation never populates, and that fallback resolves to a
            #   vector of zeros. The solve then sees aFRR energy priced at
            #   0 EUR/MWh in both directions while the settlement below prices
            #   the delivered volumes with the real TenneT series. Symptom: the
            #   fleet never sells aFRR up (0 EUR/MWh is dominated by DAM/IDM),
            #   always buys aFRR down (free charging), and books a structural
            #   loss whose volume-weighted price is WORSE than the market
            #   average — the fingerprint of a price-blind optimum.
            aFRR_Energy_up  = (market_prices.aFRR_Energy_up[t_start:t_end]
                               if market_prices.aFRR_Energy_up   is not None else None),
            aFRR_Energy_down= (market_prices.aFRR_Energy_down[t_start:t_end]
                               if market_prices.aFRR_Energy_down is not None else None),
            Day_Ahead       = (market_prices.Day_Ahead[t_start:t_end]
                               if market_prices.Day_Ahead     is not None else None),
            Intraday        = (market_prices.Intraday[t_start:t_end]
                               if market_prices.Intraday      is not None else None),
            #   The imbalance series must be sliced through for the same
            #   reason as the directional aFRR ones above: the optimiser's
            #   fallback is a vector of zeros, not a disabled market. Here the
            #   guard in optimizer.py raises instead of solving, but the
            #   regulation state is the more dangerous of the three — a missing
            #   state defaults to RS 0, which silently closes every ISP and
            #   reports imbalance as structurally worthless.
            Imb_Surplus     = (market_prices.Imb_Surplus[t_start:t_end]
                               if market_prices.Imb_Surplus   is not None else None),
            Imb_Shortage    = (market_prices.Imb_Shortage[t_start:t_end]
                               if market_prices.Imb_Shortage  is not None else None),
            Regulation_State= (market_prices.Regulation_State[t_start:t_end]
                               if market_prices.Regulation_State is not None else None),
        )

        # Warm-start from the previous window's overlap (the non-committed part).
        warmstart_pkg = None
        if prev_solution is not None and prev_window_end > t_start:
            n_overlap = min(prev_window_end - t_start, window)
            ofs       = t_start - prev_window_start   # offset into previous window
            if 0 <= ofs and ofs + n_overlap <= (prev_window_end - prev_window_start):
                warmstart_pkg = {
                    'n'          : n_overlap,
                    'p_in_local' : prev_solution['p_in_local'][:, ofs:ofs + n_overlap],
                    'p_out_local': prev_solution['p_out_local'][:, ofs:ofs + n_overlap]}
                # Market step binaries
                for key in ('z_dam_sell', 'z_dam_buy', 'z_idm_sell', 'z_idm_buy',
                            'z_afrr_egy_up', 'z_afrr_egy_down'):
                    if key in prev_solution:
                        warmstart_pkg[key] = prev_solution[key][ofs:ofs + n_overlap]
                # FCR block binaries. n_fcr_block does not exist when the fleet
                # bid FCR with no lot (min_bid_mw = 0, a continuous bid — see
                # markets.fcr): only z_fcr_block is declared there, so it is
                # cached and warm-started on its own, never assumed to come
                # with a matching n_fcr_block.
                if 'z_fcr_block' in prev_solution:
                    B_local = max(1, int(round(4.0 / dt)))
                    b_ofs   = ofs // B_local
                    b_n     = (n_overlap + B_local - 1) // B_local
                    warmstart_pkg['z_fcr_block'] = prev_solution['z_fcr_block'][b_ofs:b_ofs + b_n]
                    # Per-site FCR gate: [n_bat, n_blocks], so the block window
                    # is sliced on axis 1 and every battery is carried over.
                    if 'z_fcr_site' in prev_solution:
                        warmstart_pkg['z_fcr_site'] = \
                            prev_solution['z_fcr_site'][:, b_ofs:b_ofs + b_n]
                    if 'n_fcr_block' in prev_solution:
                        warmstart_pkg['n_fcr_block'] = prev_solution['n_fcr_block'][b_ofs:b_ofs + b_n]
                # aFRR capacity block binaries (same 4h block grid as FCR).
                # Same lotless case as FCR: n_afrr_up / n_afrr_down do not exist
                # when min_bid_cap_mw = 0.
                if 'z_afrr_up' in prev_solution:
                    B_local = max(1, int(round(4.0 / dt)))
                    b_ofs   = ofs // B_local
                    b_n     = (n_overlap + B_local - 1) // B_local
                    warmstart_pkg['z_afrr_up']   = prev_solution['z_afrr_up']  [b_ofs:b_ofs + b_n]
                    warmstart_pkg['z_afrr_down'] = prev_solution['z_afrr_down'][b_ofs:b_ofs + b_n]
                    if 'n_afrr_up' in prev_solution:
                        warmstart_pkg['n_afrr_up']   = prev_solution['n_afrr_up']  [b_ofs:b_ofs + b_n]
                    if 'n_afrr_down' in prev_solution:
                        warmstart_pkg['n_afrr_down'] = prev_solution['n_afrr_down'][b_ofs:b_ofs + b_n]

        # Run unified (local + market) optimisation for this window.
        _t0 = time.perf_counter()

        # ── LEXICOGRAPHIC STAGE 1 ────────────────────────────────────────────
        #   The same window with the market pinned off
        #   far smaller MILP than stage 2
        local_floor_window = None
        if objective_config.mode == "lexicographic":
            delta  = float(getattr(objective_config, "lexicographic_delta", 0.0))
            slack  = float(getattr(objective_config,
                                   "lexicographic_numeric_slack", 1e-4))
            use_run_ref = (lex_ref_windows is not None
                           and iteration < len(lex_ref_windows))

            if use_run_ref:
                #   FROZEN reference: this window's value comes from the
                #   market-off pass, not from a stage-1 solve on the current
                #   (market-influenced) state. No stage-1 solve is needed at
                #   all, which is what pays for the reference pass.
                l_star = float(lex_ref_windows[iteration])
            else:
                try:
                    stage1: TwoLevelResult = _solve(
                        systems       = updated_systems,
                        market_config = market_config_pinned,
                        market_prices = market_price_window,
                        price_import  = price_import[t_start:t_end],
                        price_export  = _export_window(price_export, t_start, t_end),
                        pv_windows    = pv_window,
                        load_windows  = load_window,
                        n_t           = window,
                        dt            = dt,
                        #   Stage 1 still PLANS over the full window (it needs the
                        #   lookahead to place SoC sensibly), but the reference
                        #   value L* it hands to stage 2 is read off the committed
                        #   prefix only — the part that is actually dispatched.
                        ledger_commit_steps = commit_exec,
                        solver_config  = solver_config,
                        objective_mode = "cooperative",
                        solver_time_limit = (None if solver_time_limit is None
                                             else max(10.0, 0.4 * solver_time_limit)),
                        solver_mip_gap    = solver_mip_gap,
                        solver_threads    = solver_threads,
                        session           = session,
                    )
                except Exception:
                    session.close()
                    raise
                #   ledger_local_commit, NOT ledger_local: the floor and the value
                #   it is compared against must live on the same time interval, or
                #   the guarantee can be satisfied on steps that never happen.
                l_star = float(stage1.ledger_local_commit)

            #   The plain per-window floor, or the running-total floor when
            #   carryover is on. See lexicographic_floor above.
            _carry_on = bool(getattr(objective_config,
                                     "lexicographic_carryover", False))
            local_floor_window, lex_ref_cum = lexicographic_floor(
                l_star, delta=delta, slack=slack,
                carryover=_carry_on,
                ref_cum=lex_ref_cum, real_cum=lex_real_cum)

            if _site_scope:
                #   Same rule, applied to every site on its own. The function
                #   is plain arithmetic, so it takes the vectors unchanged; NaN
                #   (no local ledger) stays NaN and carries no floor.
                if use_run_ref:
                    _ls = np.asarray(
                        lex_ref_windows.site_values[iteration], dtype=float)
                else:
                    _ls = _site_vector(stage1, _n_sys)
                _fs, lex_ref_cum_site = lexicographic_floor(
                    _ls, delta=delta, slack=slack, carryover=_carry_on,
                    ref_cum=lex_ref_cum_site, real_cum=lex_real_cum_site)
                local_floor_window = _fs - 1e-4 * np.isfinite(_fs)
                lex_ref_site.append(_ls)
                l_star = float(np.nansum(_ls))

            lex_stage1_local.append(l_star)
            lex_floor_target.append(local_floor_window)
            lex_floor_used.append(local_floor_window)

        #   Stage 2 as a closure. The market configuration is a PARAMETER, not
        #   a capture, so the retry ladder below can concede market access
        #   instead of conceding the tenant floor.
        #   Terminal state floor for THIS window, or None when the coupling is
        #   off, the reference is per-window, or this window has no reference
        #   row (a run longer than the reference pass).
        _soc_floor = None
        if (_soc_coupling
                and lex_ref_windows is not None
                and iteration < len(getattr(lex_ref_windows, "terminal_kwh", []))):
            _tol = float(getattr(objective_config,
                                 "lexicographic_soc_tolerance", 1e-4))
            _soc_floor = [
                max(0.0, _e - abs(_e) * _tol)
                for _e in lex_ref_windows.terminal_kwh[iteration]]

        def _solve_window(_floor, _mcfg=None, _socf="keep"):
            return _solve(
                systems       = updated_systems,
                market_config = (market_config if _mcfg is None else _mcfg),
                soc_terminal_floor_kwh = (_soc_floor if _socf == "keep"
                                          else None),
                market_prices = market_price_window,
                price_import  = price_import[t_start:t_end],
                price_export  = _export_window(price_export, t_start, t_end),
                pv_windows    = pv_window,
                load_windows  = load_window,
                n_t           = window,
                dt            = dt,
                #   Same interval as stage 1. The solver keeps the full-window
                #   lookahead; only the ledger quantity carrying the tenant
                #   guarantee is restricted to the committed prefix.
                ledger_commit_steps = commit_exec,
                solver_config  = solver_config,
                objective_mode = objective_config.mode,
                epsilon_market = objective_config.epsilon_market_eur,
                tenant_share   = float(getattr(objective_config,
                                               "tenant_share", 0.5)),
                local_floor       = _floor_arg(_floor)[0],
                local_floor_sites = _floor_arg(_floor)[1],
                afrr_seed      = afrr_seed,
                warmstart_val = warmstart_pkg,
                solver_time_limit = solver_time_limit,
                solver_mip_gap    = solver_mip_gap,
                solver_threads    = solver_threads,
                session           = session,
                extract_duals     = want_duals and (iteration % duals_every == 0),
            )

        # ── LEXICOGRAPHIC RETRY ──────────────────────────────────────────────
        #   The floor came out of a MIP that stopped at a gap, so stage 2 can be
        #   infeasible for reasons that are numerical rather than economic.
        #
        #   With a FROZEN run reference there is a second, economic reason: the
        #   reference trajectory and this run's trajectory have diverged in SoC,
        #   so the reference value may simply not be reachable from where this
        #   run sits. The rungs below are therefore ordered from "what the
        #   reference demanded" down to "what is reachable at all", and every
        #   step down is recorded as a shortfall rather than absorbed.
        def _reachable_floor():
            """Local optimum from the CURRENT state — the most any floor can ask."""
            try:
                _s1 = _solve(
                    systems       = updated_systems,
                    market_config = market_config_pinned,
                    market_prices = market_price_window,
                    price_import  = price_import[t_start:t_end],
                    price_export  = _export_window(price_export, t_start, t_end),
                    pv_windows    = pv_window,
                    load_windows  = load_window,
                    n_t           = window,
                    dt            = dt,
                    ledger_commit_steps = commit_exec,
                    solver_config  = solver_config,
                    objective_mode = "cooperative",
                    solver_time_limit = (None if solver_time_limit is None
                                         else max(10.0, 0.4 * solver_time_limit)),
                    solver_mip_gap    = solver_mip_gap,
                    solver_threads    = solver_threads,
                    session           = session)
            except Exception:
                return None
            if _site_scope:
                _v = _site_vector(_s1, _n_sys)
                _v = _v - np.abs(_v) * (float(getattr(
                    objective_config, "lexicographic_delta", 0.0))
                    + float(getattr(objective_config,
                                    "lexicographic_numeric_slack", 1e-4)))
                return _v - 1e-4
            _v = float(_s1.ledger_local_commit)
            return _v - abs(_v) * (float(getattr(objective_config,
                                                 "lexicographic_delta", 0.0))
                                   + float(getattr(objective_config,
                                                   "lexicographic_numeric_slack", 1e-4)))

        #   The ladder is ordered by WHAT IS GIVEN UP, not by what is easiest to
        #   solve. Under a lexicographic objective the tenant ledger is the
        #   first priority level, so market access is conceded before tenant
        #   value is. Each rung is (floor, market configuration):
        #
        #     1  target floor, markets ON      what the reference demanded
        #     2  reachable floor, markets ON   frozen-reference mode only: the
        #                                      reference value may not be
        #                                      reachable from this run's SoC
        #     3  target floor, markets OFF     ← tenants kept whole, this window
        #                                      simply does not trade
        #     4  target floor − numeric slack, markets OFF
        #
        #   Rung 3 is the change that makes the lexicographic promise literal.
        #   It is also all but guaranteed feasible: it is the stage-1 problem
        #   that PRODUCED the floor, solved from the same state. Rung 4 exists
        #   only because that floor came out of a MIP that stopped at a gap, so
        #   it is a TOLERANCE (1e-4 relative), not an economic concession — the
        #   old 1 % rung was large enough to hide a real tenant loss inside it.
        _num_slack = float(getattr(objective_config,
                                   "lexicographic_numeric_slack", 1e-4))
        #   Each rung is (value floor, market configuration, state floor).
        #   The state floor rides on every rung but the last: releasing it is
        #   the one thing that breaks the run-level guarantee, so it goes after
        #   giving up market access entirely and is counted when it happens.
        if objective_config.mode != "lexicographic":
            _lex_attempts = [(None, None, "keep")]
        else:
            _lex_attempts = [(local_floor_window, None, "keep")]
            if lex_ref_windows is not None:
                _fallback = _reachable_floor()
                if _fallback is not None:
                    if _site_scope:
                        #   Only the sites that cannot reach their target step
                        #   down; every other site keeps its full floor.
                        _fb = np.minimum(local_floor_window, _fallback)
                        if np.any(_fb < local_floor_window - 1e-9):
                            _lex_attempts.append((_fb, None, "keep"))
                    elif _fallback < local_floor_window:
                        _lex_attempts.append((_fallback, None, "keep"))
            _lex_attempts.append((local_floor_window, market_config_pinned,
                                  "keep"))
            _lex_attempts.append((_floor_eps(local_floor_window, _num_slack),
                                  market_config_pinned, "keep"))
            if _soc_floor is not None:
                #   Last resort only. A window that gets here has broken the
                #   cross-window state guarantee, which is a stronger admission
                #   than any euro figure, so it is recorded separately.
                _lex_attempts.append((_floor_eps(local_floor_window, _num_slack),
                                      market_config_pinned, "release"))

        result = None
        for _attempt, (_floor, _mcfg, _socf) in enumerate(_lex_attempts):
            try:
                result = _solve_window(_floor, _mcfg, _socf)
                break
            except WindowSolveFailed as _fail:
                #   UNBOUNDED is never a reason to fall back. It means a
                #   variable is missing an upper bound and the objective runs
                #   away along it — a formulation bug that every other window in
                #   this run shares. Relaxing the tenant floor would "fix" the
                #   symptom and silently keep producing wrong numbers, so the
                #   run stops here instead.
                if getattr(_fail, "status", None) == "unbounded":
                    session.close()
                    raise RuntimeError(
                        f"window {iteration}: the model is UNBOUNDED, not "
                        f"over-constrained. This is a formulation bug and the "
                        f"fallback ladder must not mask it — every window of "
                        f"this run came out of the same formulation. Look for a "
                        f"decision variable without an upper bound.") from _fail
                if _attempt == len(_lex_attempts) - 1:
                    session.close()
                    raise
            except Exception:
                if _attempt == len(_lex_attempts) - 1:
                    session.close()
                    raise
                _next = _lex_attempts[_attempt + 1]
                if _next[2] == "release" and _socf == "keep":
                    _why = ("RELEASING the terminal SoC coupling — the "
                            "cross-window guarantee is broken for this window")
                elif _next[1] is not None and _mcfg is None:
                    _why = "the same floor WITHOUT market participation"
                else:
                    _why = (f"{_floor_total(_next[0]):,.2f} €"
                            + (" (Σ site floors)" if _site_scope else ""))
                print(f"  ⚠  window {iteration}: stage 2 failed at the tenant "
                      f"floor {_floor_total(_floor):,.2f} € — falling back to "
                      f"{_why}")
        if objective_config.mode == "lexicographic":
            _used, _used_mcfg, _used_socf = _lex_attempts[
                min(_attempt, len(_lex_attempts) - 1)]
            if _used_socf == "release":
                lex_soc_released.append(iteration)
            elif result is not None and result.soc_terminal_slack is not None:
                #   Binding = zero headroom above the reference state on at
                #   least one battery. That is the market being held back by
                #   the guarantee, which is what the coupling exists to do.
                _sl = [x for x in result.soc_terminal_slack if x is not None]
                if _sl and min(_sl) <= 1e-3:
                    lex_soc_binding.append(iteration)
            #   Positive = tenant value the reference asked for and this window
            #   could not be held to. Summed over the run this is the ONLY
            #   channel besides delta through which tenant value is conceded,
            #   and it is reported as such at the end. A window that fell back
            #   to rung 3 contributes ZERO here: it kept the floor and paid for
            #   it in market revenue, which is the whole point.
            if _site_scope:
                _tgt = lex_floor_target[-1]
                #   The numerical rung is a tolerance, not a concession.
                _short_s = np.where(np.isfinite(_tgt),
                                    np.maximum(0.0, _tgt - _used), 0.0)
                _short_s = np.where(_short_s > np.abs(_tgt) * _num_slack
                                    + 1e-4 + 1e-9, _short_s, 0.0)
                lex_site_short.append(_short_s)
                lex_shortfall.append(float(np.sum(_short_s)))
                lex_used_site.append(np.asarray(_used, dtype=float))
                _real_s = _site_vector(result, _n_sys)
                lex_real_site.append(_real_s)
                lex_real_cum_site = lex_real_cum_site + _real_s
                _bind = np.isfinite(_used) & (_real_s <= _used + 1e-4 + 1e-6)
                if np.any(_bind):
                    lex_site_binding.append(iteration)
                lex_floor_target[-1] = _floor_total(_tgt)
                lex_floor_used[-1]   = _floor_total(_used)
            else:
                lex_floor_used[-1] = _used
                lex_shortfall.append(max(0.0, lex_floor_target[-1] - _used))
            if _used_mcfg is not None:
                lex_market_off.append(iteration)

        window_seconds.append(time.perf_counter() - _t0)
        ledger_local_windows.append(float(result.ledger_local))
        ledger_local_commit_windows.append(float(result.ledger_local_commit))
        #   Bank this window's realised tenant value so a later window's
        #   carryover floor can be netted against it.
        lex_real_cum += float(result.ledger_local_commit)
        ledger_market_windows.append(float(result.ledger_market))
        _st = getattr(result, "solve_stats", None) or {}
        if _st.get("gap") is not None:
            window_gaps.append(float(_st["gap"]))
        if progress:
            _done = len(window_seconds)
            _el   = float(np.sum(window_seconds))
            _eta  = _el / _done * (n_windows - _done)
            _q = format_solve_stats(getattr(result, "solve_stats", None))
            print(f"    window {_done}/{n_windows}  "
                  f"solved in {window_seconds[-1]:7.1f} s   "
                  f"elapsed {_el/60:6.1f} min   ETA {_eta/60:6.1f} min",
                  flush=True)
            if _q:
                # The gap is the number that says whether this window's dispatch
                # is the optimum or merely A feasible schedule. Printed on its
                # own line so it is impossible to miss in a long run log.
                print(f"                {_q}", flush=True)

        # ── Commit VPP-level series ──────────────────────────────────────────
        p_net_flex[sl]   = result.p_net_flex[:commit_exec]
        p_vpp_sell[sl]   = result.p_vpp_sell[:commit_exec]
        p_vpp_buy [sl]   = result.p_vpp_buy [:commit_exec]
        vpp_sell_max[sl] = result.vpp_sell_max[:commit_exec]
        vpp_buy_max[sl]  = result.vpp_buy_max[:commit_exec]

        if p_fcr_up is not None and result.p_fcr_up is not None:
            p_fcr_up[sl]   = result.p_fcr_up[:commit_exec]
            p_fcr_down[sl] = result.p_fcr_down[:commit_exec]
        if p_afrr_up is not None and result.p_afrr_up is not None:
            p_afrr_up[sl]   = result.p_afrr_up[:commit_exec]
            p_afrr_down[sl] = result.p_afrr_down[:commit_exec]
        # aFRR energy delivery (voluntary, activation-gated real flow)
        if market_config.afrr.toggle and result.p_afrr_egy_up is not None:
            p_afrr_egy_up[sl]  = result.p_afrr_egy_up[:commit_exec]
            p_afrr_egy_down[sl] = result.p_afrr_egy_down[:commit_exec]
            p_afrr_sell[sl] = result.p_afrr_egy_up[:commit_exec]
            p_afrr_buy[sl]  = result.p_afrr_egy_down[:commit_exec]
        if p_dam_sell is not None and result.p_dam_sell is not None:
            p_dam_sell[sl] = result.p_dam_sell[:commit_exec]
            p_dam_buy[sl]  = result.p_dam_buy[:commit_exec]
        if p_imb_sell is not None and result.p_imb_sell is not None:
            p_imb_sell[sl] = result.p_imb_sell[:commit_exec]
            p_imb_buy[sl]  = result.p_imb_buy[:commit_exec]
        if p_idm_sell is not None and result.p_idm_sell is not None:
            p_idm_sell[sl] = result.p_idm_sell[:commit_exec]
            p_idm_buy[sl]  = result.p_idm_buy[:commit_exec]

        # Per-battery FCR reservation (for the local plot's headroom band)
        if market_config.fcr.toggle:
            fcr_up_bat   = _fcr_bat(result, 'p_fcr_up_bat',   'p_fcr_up',   commit_exec)
            fcr_down_bat = _fcr_bat(result, 'p_fcr_down_bat', 'p_fcr_down', commit_exec)

        # ── Commit per-battery series and roll SoC forward ───────────────────
        for i, system in enumerate(energysystems):
            bat = system.battery_config
            acc = results_by_system[system.name]

            acc["p_in_final"][sl]         = result.p_in[i, :commit_exec]
            acc["p_out_final"][sl]        = result.p_out[i, :commit_exec]
            acc["p_in_local_final"][sl]   = result.p_in_local[i, :commit_exec]
            acc["p_out_local_final"][sl]  = result.p_out_local[i, :commit_exec]
            acc["p_in_market_final"][sl]  = result.p_in_market[i, :commit_exec]
            acc["p_out_market_final"][sl] = result.p_out_market[i, :commit_exec]
            if market_config.fcr.toggle:
                acc["p_fcr_up_bat_final"][sl]   = fcr_up_bat[i]
                acc["p_fcr_down_bat_final"][sl] = fcr_down_bat[i]
            if market_config.afrr.toggle:
                if result.p_afrr_cap_up_bat is not None:
                    acc["p_afrr_cap_up_final"][sl]   = result.p_afrr_cap_up_bat[i, :commit_exec]
                    acc["p_afrr_cap_down_final"][sl] = result.p_afrr_cap_down_bat[i, :commit_exec]
                    acc["p_afrr_egy_up_final"][sl]   = result.p_afrr_egy_up_bat[i, :commit_exec]
                    acc["p_afrr_egy_down_final"][sl] = result.p_afrr_egy_down_bat[i, :commit_exec]
            if getattr(result, "p_imb_in_bat", None) is not None:
                acc["p_imb_in_final"][sl]  = result.p_imb_in_bat[i, :commit_exec]
                acc["p_imb_out_final"][sl] = result.p_imb_out_bat[i, :commit_exec]
            acc["grid_import_final"][sl] = result.grid_import[i, :commit_exec]
            acc["grid_export_final"][sl] = result.grid_export[i, :commit_exec]
            acc["house_import_final"][sl] = result.house_import[i, :commit_exec]
            acc["house_export_final"][sl] = result.house_export[i, :commit_exec]
            if getattr(result, "house_wash", None) is not None:
                acc["house_wash_final"][sl] = result.house_wash[i, :commit_exec]
                acc["house_wash_spread_final"][sl] = \
                    result.house_wash_spread[i, :commit_exec]
            if getattr(result, "p_pv_curtail", None) is not None:
                acc["pv_curtail_final"][sl] = result.p_pv_curtail[i, :commit_exec]

            # Per-battery market flexibility
            p_in_flex[i][sl]  = result.p_in_market[i, :commit_exec]
            p_out_flex[i][sl] = result.p_out_market[i, :commit_exec]

            # SoC trajectory + carry-forward
            for t_commit in range(commit_exec):
                acc["e_traj_final"][t_start + t_commit + 1] = result.E_trajectory[i, t_commit + 1]
            #   Carried into the NEXT window as that battery's soc_initial, and
            #   BatteryConfiguration.__post_init__ validates soc_min <=
            #   soc_initial <= soc_max on every replace(). The solver only
            #   respects those bounds to its feasibility tolerance, so an
            #   end-of-window SoC sitting exactly on a bound can come back as
            #   soc_min - 1e-9 and abort a multi-hour run on a rounding error.
            #   Clipped here, where the deviation is provably numerical: the
            #   energy bounds themselves are hard constraints in the model.
            _soc = result.E_trajectory[i, commit_exec] / bat.capacity_kwh
            acc["soc_current"] = float(min(max(_soc, bat.soc_min), bat.soc_max))

        # ── Cache warm-start for the next window ─────────────────────────────
        prev_solution = {
            'p_in_local' : np.asarray(result.p_in_local),
            'p_out_local': np.asarray(result.p_out_local)}
        for key in ('z_dam_sell', 'z_dam_buy',
                    'z_idm_sell', 'z_idm_buy',
                    'z_fcr_block', 'n_fcr_block', 'z_fcr_site',
                    'z_afrr_up', 'z_afrr_down', 'n_afrr_up', 'n_afrr_down',
                    'z_afrr_egy_up', 'z_afrr_egy_down'):
            val = getattr(result, key, None)
            if val is not None:
                prev_solution[key] = np.asarray(val)
        prev_window_start = t_start
        prev_window_end   = t_end

        t_start   += commit_exec
        iteration += 1

    # Horizon finished
    if verbose and session.active:
        print(f" {session}")
    session.close()

    # ═════════════════════════════════════════════════════════════════════════
    #  FINALISE PER-SYSTEM RESULTS  (+ baseline & peak diagnostics)
    # ═════════════════════════════════════════════════════════════════════════
    final_result_local_l1 = []
    peak_stats            = {}     # per system: violation counts / overshoots
    scr_stats             = {}     # per system: self-consumption / self-sufficiency
    shave_stats           = {}     # per system: peak-shaving activity
    tenant_savings_total  = 0.0    # Σ (baseline_cost − with_battery_cost)
    baseline_cost_total   = 0.0
    with_battery_cost_total = 0.0
    #   Σ parasitic standby, in euros, transferred out of ledger L and into
    #   ledger M below. See the block in the per-system loop for the argument.
    standby_cost_total    = 0.0

    for system in energysystems:
        acc   = results_by_system[system.name]
        local = system.local_config

        #   TWO LOAD SERIES, AND THE DISTINCTION IS LOAD-BEARING.
        #
        #     load_ref    metered tenant load. What the site would consume with
        #                 NO battery installed. Every reference quantity is
        #                 built from this one.
        #     load_phys   load_ref + the battery's standby draw. What the
        #                 dispatch actually served, so every metric evaluated
        #                 against realised household flows uses this one.
        #
        #   Using load_phys as the reference is what produced the error this
        #   split exists to fix: the baseline was charged for the battery's own
        #   heater, energy a battery-less site would never have drawn, and the
        #   battery was then credited with supplying it. The effect was largest
        #   exactly where the metered load is zero — at the PV-only stairwells,
        #   whose entire "consumption" was standby.
        load_ref  = np.asarray(system.load_profile, dtype=float)[:n_t]
        load_phys = np.asarray(system.load_total,   dtype=float)[:n_t]
        standby_kwh = float(system.standby_kw) * n_t * dt

        #   The site's OWN export price: under the annual netting cap a net
        #   exporter does not sell its surplus at the retail price, and the
        #   baseline beside it has to be priced the same way or the saving is
        #   measured against a reference the site could not have achieved.
        _pex_site = price_export_by_name.get(system.name, price_export)

        # With-battery tenant energy cost on the HOUSEHOLD flow (retail).
        cost_energy_net = float(np.sum(
            price_import   * acc["house_import_final"] * dt
            - _pex_site * acc["house_export_final"] * dt))

        # Baseline (no-battery) net grid cost over the same horizon.
        #   Clipped to the connection's export rating where one is configured:
        #   a reference that pushes more through the cable than it can carry is
        #   not a reference, and at a negative feed-in tariff it inflates every
        #   saving measured against it. Curtailment beyond the limit costs and
        #   earns nothing, exactly as at the inverter.
        _base_lim_exp = (local.peak_limit_export_kw if local.peak_export_toggle
                         else None)
        #   The reference also sheds surplus at a NEGATIVE export price when the
        #   site is configured for it: an inverter under a market-indexed
        #   feed-in contract does not pay to export, and crediting the battery
        #   with avoiding that loss would overstate every saving in exactly the
        #   hours the Dutch market produces most of them.
        baseline_cost = compute_baseline_tenant_cost(
            system.pv_profile[:n_t], load_ref,
            price_import, _pex_site, dt,
            peak_limit_export_kw   = _base_lim_exp,
            curtail_negative_price = bool(getattr(
                local, "baseline_curtails_at_negative_price", False)))

        #   PURE MARKET only. No load and no PV means no household, no
        #   generation, and therefore nothing to compare against: the local
        #   channel is pinned to zero in the optimiser and all three figures are
        #   structurally zero. Forced rather than computed, so a stray numerical
        #   residue cannot leak into the fleet tenant totals.
        #
        #   DO NOT widen this to market_only. A PV-ONLY site has no household
        #   but does have a baseline — without a battery its whole array is
        #   exported — and forcing that baseline to zero would suppress a real
        #   saving the moment the export price goes negative, which is exactly
        #   the scenario this perimeter exists to be able to answer. At a
        #   feed-in tariff of 0 the computed value is 0 anyway, so nothing is
        #   lost by computing it.
        if system.pure_market:
            cost_energy_net = 0.0
            baseline_cost   = 0.0

        #   ── STANDBY: A POST-SOLVE TRANSFER OUT OF LEDGER L ──────────────────
        #   The parasitic draw (Na-NiCl2 heaters + inverter idle) is a cost OF
        #   THE ASSET, not a tenant demand. The tenants neither own the battery
        #   nor chose its chemistry, and a site without a battery has no heater
        #   — which is exactly why the baseline is built on load_ref. Leaving
        #   the draw in the with-battery bill therefore compared two different
        #   things and made the tenant ledger NEGATIVE at every ZEBRA site:
        #   0.271 kW x 2,016 h x 0.209 EUR/kWh = 114 EUR per unit over a
        #   12-week run, against a local benefit of order 2 EUR. The
        #   lexicographic floor then protected a negative number, and "a
        #   concession of zero means the tenants are no worse off than with no
        #   battery" stopped being true as stated.
        #
        #   It is a TRANSFER, not a deduction: the same euros move to ledger M,
        #   which is where the wear already sits, and the sum of the two
        #   ledgers is unchanged to the cent. Nothing is created and nothing
        #   disappears — see the standby line under LEDGER M below, where it is
        #   named rather than netted away.
        #
        #   POST-SOLVE, deliberately. The draw stays in load_total, so the
        #   dispatch still has to serve it and every physical flow, constraint
        #   and market position is untouched; only the accounting split moves.
        #   Putting it in the objective instead would remove the solver's
        #   incentive to cover the heater locally and would change the dispatch
        #   — a different intervention with a different burden of proof.
        #
        #   PRICED AT THE REALISED MARGINAL RATE of each step: the import price
        #   where the site draws from the grid, the export price where it is
        #   feeding in (there the heater does not cost an import, it costs a
        #   forgone export). Under salderen the two are equal and the charge is
        #   an exact constant; from 2027 the distinction is the whole point,
        #   since a heater fed from surplus PV is far cheaper than one fed from
        #   the grid.
        _house_net_site = (np.asarray(acc["house_import_final"], dtype=float)
                           - np.asarray(acc["house_export_final"], dtype=float))
        _standby_price  = np.where(_house_net_site >= 0.0,
                                   price_import, _pex_site)
        standby_cost = float(np.sum(_standby_price
                                    * float(system.standby_kw) * dt))
        if system.pure_market:
            #   No local ledger to transfer out of: the figure above is forced
            #   to zero alongside cost_energy_net, so the fleet totals cannot
            #   pick up a charge that was never in ledger L in the first place.
            standby_cost = 0.0

        cost_energy_gross = cost_energy_net          # bill incl. the heater
        cost_energy_net   = cost_energy_net - standby_cost

        tenant_savings           = baseline_cost - cost_energy_net
        tenant_savings_total    += tenant_savings
        baseline_cost_total     += baseline_cost
        with_battery_cost_total += cost_energy_net
        standby_cost_total      += standby_cost

        # Self-consumption / self-sufficiency (household flow)
        #   Curtailment is passed in, not netted out of the PV profile: SCR is
        #   reported against the METERED generation, so that self-consumed +
        #   exported + curtailed adds back up to 1 and the shed energy is
        #   visible instead of quietly leaving the denominator.
        #   load_phys here, not load_ref: SSR divides realised household import
        #   by the load that import actually served. Mixing the metered load
        #   into a ratio whose numerator includes standby energy would report a
        #   self-sufficiency the site does not have — and at a PV-only site,
        #   whose metered load is zero, it would divide by zero.
        scr_stats[system.name] = compute_self_consumption(
            system.pv_profile[:n_t], load_phys,
            acc["house_import_final"], acc["house_export_final"], dt,
            pv_curtailed=acc["pv_curtail_final"])

        # Peak-limit violation + shaving-activity diagnostics (HOUSEHOLD flow)
        #   Measured on the household flow because that is what the optimiser
        #   constrains: peak shaving is a local service, and market dispatch
        #   (DAM, IDM, aFRR energy) is outside the peak rule entirely. Reading
        #   these off the physical meter flow instead would report violations
        #   against a limit the model never imposed — every aFRR up-delivery
        #   would surface here as a phantom export breach.
        #
        #   The physical flow is not unmonitored: it stays bounded by
        #   grid_connection_limit inside the optimiser, and grid_import/
        #   grid_export are still carried into the results below for the
        #   grid-side figures.
        #
        #   Import and export are limited independently, so a direction that is
        #   switched off is evaluated against an infinite limit rather than
        #   being counted against a rule the optimiser never imposed.
        lim_imp = (local.peak_limit_import_kw if local.peak_import_toggle
                   else float("inf"))
        lim_exp = (local.peak_limit_export_kw if local.peak_export_toggle
                   else float("inf"))
        if local.peak_import_toggle or local.peak_export_toggle:
            peak_stats[system.name] = count_peak_violations(
                acc["house_import_final"], acc["house_export_final"],
                lim_imp, lim_exp, dt)
            #   load_ref: the "would have exceeded" side of this comparison is
            #   the no-battery flow, and a no-battery site has no standby draw.
            shave_stats[system.name] = compute_peak_shaving_activity(
                system.pv_profile[:n_t], load_ref,
                acc["house_import_final"], acc["house_export_final"],
                lim_imp, dt, lim_exp)
        else:
            peak_stats[system.name]  = None
            shave_stats[system.name] = None

        # Plot-only diagnostic (see degradation.run_cycle_depth): total
        # absolute SoC movement over each uninterrupted dispatch run, held
        # flat across that run and 0 on idle steps. Computed for EVERY site
        # regardless of degradation mode -- it is a property of the SoC path,
        # not of how wear is priced, so a 'linear' or 'none' site's actual
        # cycling behaviour is worth seeing too. Kept completely separate
        # from the billing depth the Wöhler loop below computes; nothing here
        # feeds cost_degradation.
        from .degradation import run_cycle_depth as _run_cycle_depth
        cycle_depth_diag = _run_cycle_depth(
            acc["e_traj_final"], system.battery_config.capacity_kwh)

        final_result_local_l1.append({
            "name"          : system.name,
            "battery_config": system.battery_config,
            "local_config"  : system.local_config,
            "load_name"     : system.load_name,
            "pv"            : system.pv_profile,
            #   "load" stays the PHYSICAL series, so every downstream consumer
            #   that pairs it with a realised flow keeps working unchanged.
            #   "load_metered" is the reference series; consumers that build a
            #   no-battery quantity read that one and fall back to "load" when
            #   it is absent (an older result payload).
            "load"          : system.load_total,
            "load_metered"  : system.load_profile,
            "standby_kw"    : float(system.standby_kw),
            "standby_kwh"   : standby_kwh,
            #   Euro value of that draw, charged to the housing association rather
            #   than to the tenants. `cost_energy` is already net of it;
            #   `cost_energy_gross` is the bill the meter would show.
            "standby_cost"      : standby_cost,
            "cost_energy_gross" : cost_energy_gross,
            "p_in"          : acc["p_in_final"],
            "p_out"         : acc["p_out_final"],
            "p_in_local"    : acc["p_in_local_final"],
            "p_out_local"   : acc["p_out_local_final"],
            "p_in_market"   : acc["p_in_market_final"],
            "p_out_market"  : acc["p_out_market_final"],
            "p_fcr_up_bat"  : acc["p_fcr_up_bat_final"],
            "p_fcr_down_bat": acc["p_fcr_down_bat_final"],
            "p_afrr_cap_up" : acc["p_afrr_cap_up_final"],
            "p_afrr_cap_down": acc["p_afrr_cap_down_final"],
            "p_afrr_egy_up" : acc["p_afrr_egy_up_final"],
            "p_afrr_egy_down": acc["p_afrr_egy_down_final"],
            "p_imb_in"      : acc["p_imb_in_final"],
            "p_imb_out"     : acc["p_imb_out_final"],
            "e_traj"        : acc["e_traj_final"],
            "grid_import"   : acc["grid_import_final"],
            "grid_export"   : acc["grid_export_final"],
            "house_import"  : acc["house_import_final"],
            "house_export"  : acc["house_export_final"],
            "pv_curtail"    : acc["pv_curtail_final"],
            "cost_energy"   : cost_energy_net,
            "baseline_cost" : baseline_cost,
            #   Carried so the per-step baseline series and the KPI tables use
            #   the SAME reference definition as the run total.
            "baseline_curtails_at_negative_price": bool(getattr(
                local, "baseline_curtails_at_negative_price", False)),
            "tenant_savings": tenant_savings,
            "soc_end"       : acc["soc_current"],
            "cycle_depth_series": cycle_depth_diag,   # plot-only, see above
        })
        if verbose:
            if system.pure_market:
                print(f"→ {system.name}  |  pure market, no local ledger")
            elif system.pv_only:
                print(f"→ {system.name}  |  PV-only  |  export baseline: "
                      f"{baseline_cost:.2f} €  |  with battery: "
                      f"{cost_energy_net:.2f} €  |  saving: {tenant_savings:.2f} €"
                      f"  |  standby: {standby_kwh:,.0f} kWh")
            else:
                print(f"→ {system.name}  |  tenant cost: {cost_energy_net:.2f} €"
                      f"  |  baseline: {baseline_cost:.2f} €"
                      f"  |  tenant savings: {tenant_savings:.2f} €"
                      f"  |  achieved: "
                      f"{_savings_pct(tenant_savings, baseline_cost)}")

    final_result_local_l2 = [{
        "name"      : system.name,
        "bat_cfg"   : system.battery_config,
        "p_in_flex" : p_in_flex[i],
        "p_out_flex": p_out_flex[i],
        } for i, system in enumerate(energysystems)]

    final_result_vpp = {
        "p_agg_flex"  : p_net_flex,  "p_vpp_sell"  : p_vpp_sell,
        "p_vpp_buy"   : p_vpp_buy,   "vpp_sell_max": vpp_sell_max,
        "vpp_buy_max" : vpp_buy_max,
        "p_fcr_up"    : p_fcr_up,    "p_fcr_down"  : p_fcr_down,
        "p_afrr_up"   : p_afrr_up,   "p_afrr_down" : p_afrr_down,
        "p_afrr_sell" : p_afrr_sell, "p_afrr_buy"  : p_afrr_buy,
        "p_afrr_egy_up": p_afrr_egy_up, "p_afrr_egy_down": p_afrr_egy_down,
        "alpha_up"    : alpha_up_full, "alpha_down": alpha_down_full,
        "p_dam_sell"  : p_dam_sell,  "p_dam_buy"   : p_dam_buy,
        "p_idm_sell"  : p_idm_sell,  "p_idm_buy"   : p_idm_buy,
        "p_imb_sell"  : p_imb_sell,  "p_imb_buy"   : p_imb_buy,
        "vpp_revenue" : vpp_revenue_total}

    # ═════════════════════════════════════════════════════════════════════════
    #  MARKET REVENUE / COST BREAKDOWN
    # ═════════════════════════════════════════════════════════════════════════
    fcr_rev = 0.0
    if (market_config.fcr.toggle and p_fcr_up is not None
            and getattr(market_prices, 'FCR', None) is not None):
        fcr_rev = float(np.sum((market_prices.FCR[:n_t] / 16000) * p_fcr_up))

    def _arr_or_zero(attr):
        val = getattr(market_prices, attr, None)
        return np.asarray(val, dtype=float) if val is not None else np.zeros(n_t)

    afrr_cap_rev = afrr_egy_up_rev = afrr_egy_down_rev = 0.0
    if market_config.afrr.toggle and p_afrr_up is not None:
        afrr_c = _arr_or_zero('aFRR_Capacity')[:n_t]
        # Up/down energy prices with fallback to the single aFRR_Energy series.
        afrr_e_up = (_arr_or_zero('aFRR_Energy_up')[:n_t]
                     if getattr(market_prices, 'aFRR_Energy_up', None) is not None
                     else _arr_or_zero('aFRR_Energy')[:n_t])
        afrr_e_down = (_arr_or_zero('aFRR_Energy_down')[:n_t]
                       if getattr(market_prices, 'aFRR_Energy_down', None) is not None
                       else _arr_or_zero('aFRR_Energy')[:n_t])
        # Capacity: reserved power × capacity price (independent of activation).
        afrr_cap_rev = float(np.sum(
            (afrr_c / 1000.0) * (p_afrr_up + p_afrr_down) * dt))
        # Energy revenue CONTRIBUTIONS (matches the optimiser objective):
        #   up   earns  + price_up · e_up
        #   down earns  − price_down · e_down   (native TenneT down-price sign:
        #               negative price → paid to absorb → positive contribution)
        afrr_egy_up_rev   = float(np.sum((afrr_e_up   / 1000.0) * p_afrr_egy_up   * dt))
        afrr_egy_down_rev = float(np.sum(-(afrr_e_down / 1000.0) * p_afrr_egy_down * dt))
    afrr_energy_net = afrr_egy_up_rev + afrr_egy_down_rev
    afrr_total      = afrr_cap_rev + afrr_energy_net

    dam_rev = dam_cost = 0.0
    if (market_config.day_ahead.toggle and p_dam_sell is not None
            and getattr(market_prices, 'Day_Ahead', None) is not None):
        dam_price = np.asarray(market_prices.Day_Ahead[:n_t], dtype=float)
        dam_rev   = float(np.sum((dam_price / 1000.0) * p_dam_sell * dt))
        dam_cost  = float(np.sum((dam_price / 1000.0) * p_dam_buy  * dt))

    idm_rev = idm_cost = 0.0
    if (market_config.intraday.toggle and p_idm_sell is not None
            and getattr(market_prices, 'Intraday', None) is not None):
        idm_price = np.asarray(market_prices.Intraday[:n_t], dtype=float)
        idm_rev   = float(np.sum((idm_price / 1000.0) * p_idm_sell * dt))
        idm_cost  = float(np.sum((idm_price / 1000.0) * p_idm_buy  * dt))

    #   Imbalance: settled against the TWO price series, never one. The
    #   surplus term is revenue, the shortage term is what the position costs —
    #   and a NEGATIVE shortage price flips that into income, which is the
    #   RS -1 case where the fleet is paid to absorb. Same expression as the
    #   optimiser objective in markets.imbalance, deliberately.
    imb_rev = imb_cost = 0.0
    if (_imb_on and p_imb_sell is not None
            and getattr(market_prices, 'Imb_Surplus', None) is not None):
        imb_sur = np.asarray(market_prices.Imb_Surplus[:n_t],  dtype=float)
        imb_sho = np.asarray(market_prices.Imb_Shortage[:n_t], dtype=float)
        imb_rev  = float(np.sum((imb_sur / 1000.0) * p_imb_sell * dt))
        imb_cost = float(np.sum((imb_sho / 1000.0) * p_imb_buy  * dt))

    market_revenue_net = (fcr_rev
                          + afrr_total
                          + dam_rev - dam_cost
                          + idm_rev - idm_cost
                          + imb_rev - imb_cost)

    # ── Grid tariff actually charged on the COMMITTED market imports ─────────
    final_result_vpp["vpp_revenue"] = market_revenue_net

    # ── Per-step series (for daily/weekly/monthly KPI aggregation) ───────────
    tenant_cost_step   = np.zeros(n_t)
    baseline_cost_step = np.zeros(n_t)
    for res in final_result_local_l1:
        _pex_r = price_export_by_name.get(res["name"], price_export)
        tenant_cost_step += (price_import * res["house_import"]
                             - _pex_r * res["house_export"]) * dt
        #   Metered load, for the same reason as the whole-run baseline above:
        #   the reference site has no battery and therefore no standby draw.
        _ref = res.get("load_metered", res["load"])
        b_net = np.asarray(_ref[:n_t]) - np.asarray(res["pv"][:n_t])
        _b_exp = np.maximum(-b_net, 0.0)
        #   Same price-driven shedding as the whole-run baseline above, so the
        #   daily/weekly/monthly aggregation sums to the run total instead of
        #   drifting away from it in negative-price hours.
        if bool(res.get("baseline_curtails_at_negative_price", False)):
            _b_exp = np.where(np.asarray(_pex_r, float) < 0.0, 0.0, _b_exp)
        baseline_cost_step += (price_import * np.maximum(b_net, 0.0)
                               - _pex_r * _b_exp) * dt

    def _p(attr, length=n_t):
        val = getattr(market_prices, attr, None)
        return np.asarray(val, float)[:length] if val is not None else np.zeros(length)

    fcr_step = np.zeros(n_t)
    if market_config.fcr.toggle and p_fcr_up is not None:
        fcr_step = (_p('FCR') / 16000.0) * np.asarray(p_fcr_up)
    afrr_cap_step = np.zeros(n_t)
    afrr_egy_step = np.zeros(n_t)
    if market_config.afrr.toggle and p_afrr_up is not None:
        afrr_cap_step = (_p('aFRR_Capacity') / 1000.0) * (np.asarray(p_afrr_up)
                        + np.asarray(p_afrr_down)) * dt
        e_up   = (_p('aFRR_Energy_up')   if getattr(market_prices,'aFRR_Energy_up',None)   is not None else _p('aFRR_Energy'))
        e_down = (_p('aFRR_Energy_down') if getattr(market_prices,'aFRR_Energy_down',None) is not None else _p('aFRR_Energy'))
        afrr_egy_step = ((e_up / 1000.0) * np.asarray(p_afrr_egy_up)
                         - (e_down / 1000.0) * np.asarray(p_afrr_egy_down)) * dt
    dam_step = np.zeros(n_t)
    if market_config.day_ahead.toggle and p_dam_sell is not None:
        dam_step = (_p('Day_Ahead') / 1000.0) * (np.asarray(p_dam_sell)
                    - np.asarray(p_dam_buy)) * dt
    idm_step = np.zeros(n_t)
    imb_step = np.zeros(n_t)
    if _imb_on and p_imb_sell is not None:
        imb_step = ((_p('Imb_Surplus')  / 1000.0) * np.asarray(p_imb_sell)
                    - (_p('Imb_Shortage') / 1000.0) * np.asarray(p_imb_buy)) * dt
    if market_config.intraday.toggle and p_idm_sell is not None:
        idm_step = (_p('Intraday') / 1000.0) * (np.asarray(p_idm_sell)
                    - np.asarray(p_idm_buy)) * dt
    market_rev_step = (fcr_step + afrr_cap_step + afrr_egy_step
                       + dam_step + idm_step + imb_step)

    series_per_step = {
        "tenant_cost"   : tenant_cost_step,
        "baseline_cost" : baseline_cost_step,
        "tenant_savings": baseline_cost_step - tenant_cost_step,
        "market_fcr"    : fcr_step,
        "market_afrr_cap": afrr_cap_step,
        "market_afrr_egy": afrr_egy_step,
        "market_dam"    : dam_step,
        "market_idm"    : idm_step,
        "market_imbalance": imb_step,
        "market_total"  : market_rev_step,
    }

    # ═════════════════════════════════════════════════════════════════════════
    #  PERIOD KPI TABLES
    # ═════════════════════════════════════════════════════════════════════════
    #   Per-market counts, volumes, achieved prices and capture rates; per-site
    #   economics, self-consumption and the decomposed peak picture; the VPP
    #   ledger — each at every resolution asked for in report_periods.
    kpi_tables : dict = {}
    if getattr(output_config, "report_kpi", True):
        try:
            kpi_tables = kpi_report.build_kpi_report(
                timestamps   = timestamps,
                n_t          = n_t,
                dt           = dt,
                commitment   = commitment,
                energysystems = energysystems,
                site_results = final_result_local_l1,
                price_import = price_import,
                price_export = price_export,
                price_export_by_site = price_export_by_name,
                market_config = market_config,
                market_prices = market_prices,
                vpp_series    = final_result_vpp,
                alpha_up      = alpha_up_full,
                alpha_down    = alpha_down_full,
                retail_markup = float(getattr(retail_config, "markup_buy", 0.0)),
                periods = tuple(getattr(output_config, "report_periods",
                                        ("ISO_WEEK", "MONTH", "ALL"))),
                season  = bool(getattr(output_config,
                                       "report_season_column", True)))
        except Exception as _e:
            print(f"  ⚠  period KPI report skipped: {type(_e).__name__}: {_e}")
            kpi_tables = {}

    # ═════════════════════════════════════════════════════════════════════════
    #  CONSOLE REPORT   (suppressed when verbose=False, e.g. batch/KPI runs)
    # ═════════════════════════════════════════════════════════════════════════
    import sys as _sys, os as _os
    _rep_stdout = _sys.stdout
    
    _run_dir = reporting.make_run_dir(output_config)
    reporting.start_capture()
    # ── Solve-time budget — printed under `progress`, NOT `report_console`.
    if progress and window_seconds:
        _ws  = np.asarray(window_seconds, dtype=float)
        _yr  = int(round(365 * 24 / (commitment * dt)))
        print(f"\n{'-'*65}")
        print(f" SOLVE TIME: {len(_ws)} window(s)  |  total {_fmt_duration(_ws.sum())}")
        print(f"   per window median {_fmt_duration(np.median(_ws)):>10}   "
              f"mean {_fmt_duration(_ws.mean()):>10}   "
              f"min {_ws.min():7.1f} s   max {_ws.max():7.1f} s")
        print(f"   EXTRAPOLATED TO ONE YEAR ({_yr} windows at commitment={commitment}):")
        print(f"     at the median {_fmt_duration(_yr*np.median(_ws)):>10}"
              f"     at the max {_fmt_duration(_yr*_ws.max()):>10}")

        # ── Solve QUALITY. Read this before the timing above. ────────────────
        if window_gaps:
            _g = np.asarray(window_gaps, dtype=float) * 100.0
            print(f"   MIP GAP     median {np.median(_g):6.2f} %   "
                  f"max {_g.max():6.2f} %   "
                  f"({len(_g)}/{len(_ws)} window(s) reported)")
            if _g.max() > 5.0:
                print( "   WARNING: at least one window stopped at a gap above 5 %.")
                print( "            Those windows report the best schedule FOUND, not")
                print( "            the optimum. Totals in EUR are usually robust, but")
                print( "            per-market volumes and dispatch patterns are NOT —")
                print( "            different schedules of near-identical cost exist.")
                print( "            Tighten the formulation or raise time_limit before")
                print( "            drawing conclusions about WHICH market was used.")
        if _ws.max() > 5 * max(np.median(_ws), 1e-9):
            print("   note: worst window is >5x the median — the total is driven by a")
            print("         few hard windows, not by uniform slowness. Tightening the")
            print("         formulation on those pays far more than a faster solver.")
        if _ws.max() >= 0.95 * solver_time_limit:
            print(f"   WARNING: at least one window hit the {solver_time_limit:.0f} s")
            print( "            time limit. Those windows returned the best solution")
            print( "            found so far, NOT a proven optimum — the mip_gap you")
            print( "            asked for was NOT achieved there, and the reported")
            print( "            numbers are upper bounds of unknown quality.")
        print(f"{'-'*65}\n")

    if not verbose:
        _sys.stdout = open(_os.devnull, "w", encoding="utf-8")
    print(f"\n{'═'*65}")
    print("              VPP ROLLING HORIZON SUMMARY REPORT")
    print(f"{'═'*65}")

    # ── Solve-time budget ────────────────────────────────────────────────────
    if window_seconds:
        _ws  = np.asarray(window_seconds, dtype=float)
        _yr  = int(round(365 * 24 / (commitment * dt)))   # windows in a full year
        print(f" SOLVE TIME: {len(_ws)} window(s)  |  total {_fmt_duration(_ws.sum())}")
        print(f"   per window  median {_fmt_duration(np.median(_ws)):>10}   "
              f"mean {_fmt_duration(_ws.mean()):>10}   "
              f"min {_ws.min():7.1f} s   max {_ws.max():7.1f} s")
        print(f"   EXTRAPOLATED TO ONE YEAR ({_yr} windows at commitment="
              f"{commitment}):")
        print(f"     at the median {_fmt_duration(_yr*np.median(_ws)):>10}"
              f"     at the max {_fmt_duration(_yr*_ws.max()):>10}")
        if _ws.max() > 5 * max(np.median(_ws), 1e-9):
            print("   note: worst window is >5x the median — the total is driven by a")
            print("         few hard windows, not by uniform slowness. Tightening the")
            print("         formulation on those will pay far more than a faster solver.")
        print("-" * 65)

    # ── Market revenue (housing association) ───────────────────────────────────
    # ── Market revenue (housing association) ───────────────────────────────────
    _fleet_charge_kw = sum(
        float(getattr(res.get("battery_config"), "max_charge_kw", 0.0) or 0.0)
        for res in final_result_local_l1)
    _fleet_discharge_kw = sum(
        float(getattr(res.get("battery_config"), "max_discharge_kw", 0.0) or 0.0)
        for res in final_result_local_l1)
    print(f" VPP FLEET POWER: charge {_fleet_charge_kw/1000.0:,.3f} MW "
          f"  |  "
          f"discharge {_fleet_discharge_kw/1000.0:,.3f} MW "
          f"  |  {len(final_result_local_l1)} site(s)")
    print("-" * 65)
    print(f" MARKET REVENUE (housing association):   {market_revenue_net:,.2f} €")
    print("-" * 65)
    print("💡 FCR:")
    if market_config.fcr.toggle:
        print(f"  Capacity:    {fcr_rev:,.2f} €")
    else:
        print("  🔴 DISABLED")
    print("-" * 65)
    print("⚡ aFRR:")
    if market_config.afrr.toggle:
        print(f"  Capacity:    {afrr_cap_rev:,.2f} €")
        print(f"  Energy up:   {afrr_egy_up_rev:,.2f} €  |  Energy down: "
              f"{afrr_egy_down_rev:,.2f} €  |  Net energy: {afrr_energy_net:,.2f} €")
        print(f"  aFRR total:  {afrr_total:,.2f} €")
    else:
        print("  🔴 DISABLED")
    print("-" * 65)
    print("📅 DAY-AHEAD:")
    if market_config.day_ahead.toggle:
        print(f"  Sell:        {dam_rev:,.2f} €  |  Buy: {dam_cost:,.2f} €  "
              f"|  Net: {dam_rev - dam_cost:,.2f} €")
    else:
        print("  🔴 DISABLED")
    print("-" * 65)
    print("⏱️  INTRADAY:")
    if market_config.intraday.toggle:
        print(f"  Sell:        {idm_rev:,.2f} €  |  Buy: {idm_cost:,.2f} €  "
              f"|  Net: {idm_rev - idm_cost:,.2f} €")
    else:
        print("  🔴 DISABLED")
    print("-" * 65)
    print("⚖️  PASSIVE IMBALANCE:")
    if not market_config.imbalance.toggle:
        print("  🔴 DISABLED")
    elif not market_config.imbalance.pass_through_contract:
        print("  🔴 no pass-through supply contract — revenue unreachable")
    else:
        _rs_used = (np.asarray(market_prices.Regulation_State[:n_t], dtype=int)
                    if getattr(market_prices, 'Regulation_State', None) is not None
                    else np.zeros(n_t, dtype=int))
        _open = ((np.asarray(p_imb_sell) > 1e-6)
                 | (np.asarray(p_imb_buy) > 1e-6))
        print(f"  Surplus:     {imb_rev:,.2f} €  |  Shortage: {imb_cost:,.2f} €  "
              f"|  Net: {imb_rev - imb_cost:,.2f} €")
        print(f"  Policy: {market_config.imbalance.rs_policy}  |  open position "
              f"in {int(_open.sum()):,} of {n_t:,} ISPs "
              f"({100.0 * _open.mean():.1f} %)")
        #   The number the defence turns on: a deliberate position in a
        #   dual-priced ISP is an AGGRAVATING one under the system-aligned
        #   policy, and must be exactly zero there. Printed rather than
        #   asserted, so a policy change stays visible instead of crashing.
        _rs2 = int((_open & (_rs_used == 2)).sum())
        print(f"  RS 2 ISPs touched: {_rs2:,}  "
              f"(must be 0 under 'system_aligned')")

    # ── Tenant savings vs. no-battery baseline ───────────────────────────────
    print("═" * 65)
    print("          BASELINE COMPARISON (battery vs. no battery)")
    print("═" * 65)
    print(" Reference: grid supplies all load, no peak shaving, no markets.")
    _fi_mean = float(np.mean(price_export))
    print(f" PV-only sites: the reference is 'export the whole array', priced")
    print(f" at a mean export tariff of {_fi_mean:+.3f} €/kWh. The saving is")
    print(f" worth 0 only while that tariff is 0; at a negative tariff every")
    print(f" kWh kept out of the grid is money not spent.")
    print("-" * 65)
    #   THREE site types, three lines. Only pure market (no load AND no PV) has
    #   nothing to compare against; a PV-only site has a real baseline that is
    #   simply worth zero at the current feed-in tariff.
    _pure_names = {s.name for s in energysystems if s.pure_market}
    _pv_names   = {s.name for s in energysystems if s.pv_only}
    for res in final_result_local_l1:
        _cap = float(getattr(res.get("battery_config"), "capacity_kwh", 0.0) or 0.0)
        if res["name"] in _pure_names:
            #   Listed rather than hidden, so the fleet is still complete on
            #   screen and the reader can see why the row carries no figures.
            print(f" {res['name']} ({_cap:,.1f} kWh)")
            print(f"   pure market — no local ledger, no baseline")
            continue
        _tag = "  [PV-only]" if res["name"] in _pv_names else ""
        print(f" {res['name']} ({_cap:,.1f} kWh){_tag}")
        print(f"   Baseline tenant cost:   {res['baseline_cost']:,.2f} €")
        print(f"   With-battery cost:      {res['cost_energy']:,.2f} €")
        print(f"   Tenant savings:         {res['tenant_savings']:,.2f} €")
        print(f"   Savings achieved:       "
              f"{_savings_pct(res['tenant_savings'], res['baseline_cost'])}")
    print("-" * 65)
    #   Parasitic consumption is stated separately rather than buried in the
    #   tenant load. It is real energy and it is paid for, but it is a cost OF
    #   THE BATTERY, not a tenant demand, so it belongs neither in the baseline
    #   nor in the savings — only on its own line, where it can be read as the
    #   standing cost of keeping a Na-NiCl2 fleet at temperature.
    _standby_kwh_total = sum(float(r.get("standby_kwh", 0.0))
                             for r in final_result_local_l1)
    if _standby_kwh_total > 0.0:
        print(f" BATTERY STANDBY (parasitic): {_standby_kwh_total:,.1f} kWh"
              f"  =  {standby_cost_total:,.2f} €")
        print(f"   excluded from the baseline AND from the tenant bill above;")
        print(f"   charged to the housing association (ledger M) like the wear.")
    _baseline_total = sum(float(r.get("baseline_cost", 0.0))
                          for r in final_result_local_l1
                          if r["name"] not in _pure_names)
    print(f" TENANT SAVINGS (all sites): {tenant_savings_total:,.2f} €")
    print(f" BASELINE COST  (all sites): {_baseline_total:,.2f} €")
    #   The fraction of what the tenants WOULD have paid that the battery
    #   actually removed. Absolute savings scale with the window length and with
    #   the price level, so they say nothing on their own; this ratio is what
    #   survives a change of period and is comparable across sites of different
    #   size. It is a LOCAL figure only — market revenue is not in it, by
    #   construction, because it never reaches the tenant ledger.
    print(f" SAVINGS ACHIEVED (local):   "
          f"{_savings_pct(tenant_savings_total, _baseline_total)}")
    print(f" MARKET REVENUE (assoc.):    {market_revenue_net:,.2f} €")
    #   Gross market revenue MINUS the standby the association now carries.
    #   Written out rather than folded into market_revenue_net, which stays the
    #   market figure the market sheets report. The total is unchanged by the
    #   transfer: whatever ledger L gained, ledger M gave up.
    print(f" TOTAL BENEFIT OF BATTERY:   "
          f"{tenant_savings_total + market_revenue_net - standby_cost_total:,.2f} €")

    # ── THE TWO LEDGERS ──────────────────────────────────────────────────────
    #   Recomputed from the STITCHED committed arrays, not accumulated per
    #   window, so it covers exactly the steps that were executed.
    #
    #   In Wöhler mode the total is read off the SoC PATH rather than off the
    #   dispatch arrays. Two reasons, both in degradation.cost_from_trajectory:
    #   the path carries the α-weighted FCR pass-through that the objective
    #   charges and the dispatch arrays omit, and the path is what the layer
    #   prices are defined against. The tenant leg stays at the flat reference
    #   rate — see the attribution note in optimizer.py.
    from .degradation import build_wear as _build_wear, cost_from_trajectory

    deg_local_run = deg_market_run = 0.0
    deg_wohler_diag = {}            # site → (premium, mean depth, reference dod)
    for system, res in zip(energysystems, final_result_local_l1):
        bat  = system.battery_config
        mode = str(getattr(getattr(bat, "degradation", None),
                           "mode", "linear")).lower()
        loc  = float(np.sum(res["p_in_local"] + res["p_out_local"]) * dt)
        tot  = float(np.sum(res["p_in"] + res["p_out"]) * dt)

        #   Attribution rate: the site's OWN wear price. For a Wöhler site
        #   that is derived from b, m and the replacement cost, not from
        #   cycle_cost_eur_per_kwh — see the note in optimizer.py. Built here
        #   once so the run-level ledger, the reported flat-equivalent and the
        #   console block below can never drift apart.
        _wm_rate = _build_wear(bat, label=system.name)
        cyc  = (_wm_rate.reference_rate if _wm_rate is not None
                else float(bat.cycle_cost_eur_per_kwh))

        # ── Written onto res so reporting.py's site_results (= this very list)
        #    can build a degradation sheet without re-deriving any of this. See
        #    build_degradation_table in reporting.py.
        res["degradation_mode"]           = mode
        #   Effective wear rate actually used for the ledger split and for
        #   the flat-equivalent comparison. For a Wöhler site this is the
        #   DERIVED reference rate, not the configured flat coefficient.
        res["cycle_cost_eur_per_kwh"]     = cyc
        res["cost_degradation_flat_ref"]  = cyc * tot
        res["cost_degradation"]           = 0.0
        res["degradation_flat_part"]      = 0.0
        res["degradation_depth_part"]     = 0.0
        res["mean_cycle_depth"]           = None
        res["max_cycle_depth"]            = None
        res["depth_alignment"]            = None
        res["wohler_exponent"]            = None
        res["reference_dod"]              = None
        res["sub_period_h"]               = None
        # NOTE: res["cycle_depth_series"] is NOT touched here -- it is the
        # plot-only diagnostic set once, for every site, at construction time
        # (see run_cycle_depth above). This loop only ever adds BILLING
        # figures; keeping the two fully separate is what stops a future edit
        # here from silently changing what the wear panel plots.

        if mode == "none":
            continue

        wm = _wm_rate
        if wm is not None:
            e_traj = results_by_system[system.name]["e_traj_final"]
            split  = cost_from_trajectory(e_traj, res["p_in"], res["p_out"],
                                          wm, dt)
            deg_total  = split["total"]
            flat_equiv = cyc * tot
            deg_wohler_diag[system.name] = (
                deg_total / flat_equiv if flat_equiv > 1e-9 else float('nan'),
                split["mean_depth"], wm.reference_dod, split["alignment"],
                wm.sub_period_h)

            res["cost_degradation"]       = deg_total
            #   Woehler cost is entirely depth-based; the flat part exists in
            #   this dict only so linear-mode sites can report their cost in
            #   the same column.
            res["degradation_flat_part"]  = 0.0
            res["degradation_depth_part"] = split["depth"]
            res["mean_cycle_depth"]       = split["mean_depth"]
            res["max_cycle_depth"]        = split["max_depth"]
            res["depth_alignment"]        = split["alignment"]
            res["wohler_exponent"]        = wm.k_p
            res["reference_dod"]          = wm.reference_dod
            res["sub_period_h"]           = wm.sub_period_h
        else:
            deg_total = cyc * tot
            res["cost_degradation"]      = deg_total
            res["degradation_flat_part"] = deg_total

        deg_local_run  += cyc * loc
        deg_market_run += max(0.0, deg_total - cyc * loc)

    #   The soft peak penalty AS THE OBJECTIVE CHARGED IT — a shadow figure.
    #
    #   ZETA_PEAK (optimizer.py, 100 EUR per kW of overshoot per step) is a
    #   numerical dominance device:
    #   set high enough that respecting a connection limit always beats paying
    #   for breaking it, which makes a soft constraint behave like a hard one
    #   while keeping the model feasible. It is not a tariff, and no euro of it
    #   is ever invoiced to a tenant or to the housing association.
    #
    #   It is therefore NOT deducted from ledger L. Mixing it into a column of
    #   real euros lets one violating step outweigh a month of genuine savings,
    #   which makes the ledger unreadable and any comparison across
    #   configurations meaningless. The limit behaviour is reported instead as
    #   what it physically is — how often, when, by how much — below and on the
    #   "Peak & Grid Limits" sheet of local_results.xlsx.
    #
    #   NOTE: it still steers the optimisation. The dispatch is unchanged by
    #   this; only the counting changed. In `share` and `lexicographic` modes
    #   the optimiser's own tenant-ledger expression still contains it (it is
    #   the only channel penalising violations in those two modes), so when
    #   violations are non-zero the L printed here is slightly higher than the L
    #   the solver constrained. The violation counts below are what tell you
    #   whether that gap is zero for this run.
    peak_penalty_shadow = 0.0
    for system in energysystems:
        st = peak_stats.get(system.name)
        if st:
            peak_penalty_shadow += 100.0 * (st["kwh_import"] + st["kwh_export"]) / dt

    #   Ledger M carries the standby: it is the operating cost of the housing
    #   company's own asset, transferred out of the tenant bill in the
    #   per-system loop above. The transfer is value-neutral by construction —
    #   ledger_L gained exactly what ledger_M gives up — so ledger_sum is
    #   identical to what it would have been without it, which is the check to
    #   run first if this number ever looks surprising.
    if _ledger_basis == "net_of_wear":
        ledger_L = tenant_savings_total - deg_local_run
        ledger_M = market_revenue_net - deg_market_run - standby_cost_total
    else:
        ledger_L = tenant_savings_total
        ledger_M = market_revenue_net - standby_cost_total
    ledger_sum = ledger_L + ledger_M
    share_L = (100.0 * ledger_L / ledger_sum) if abs(ledger_sum) > 1e-9 else float('nan')

    print("─" * 65)
    _share_txt = f"   ({share_L:.1f} % of total)" if share_L == share_L else ""
    print(f" LEDGER L — TENANTS:         {ledger_L:,.2f} €{_share_txt}")
    if _ledger_basis == "net_of_wear":
        print(f"   tenant savings {tenant_savings_total:,.2f}"
              f"  − local wear {deg_local_run:,.2f}"
              f"  (net of standby, transferred to M)")
        print(f" LEDGER M — HOUSING ASSOCIATION: {ledger_M:,.2f} €")
        print(f"   market revenue {market_revenue_net:,.2f}"
              f"  − market wear {deg_market_run:,.2f}"
              f"  − standby {standby_cost_total:,.2f}")
        print(f" SUM (= cooperative value):  {ledger_sum:,.2f} €")
    else:
        print(f"   = electricity bill saving "
              f"({_savings_pct(tenant_savings_total, baseline_cost_total)})"
              f"  [net of standby, transferred to M]")
        print(f" LEDGER M — HOUSING ASSOCIATION: {ledger_M:,.2f} €")
        print(f"   = gross market revenue {market_revenue_net:,.2f} €"
              f"  − battery standby {standby_cost_total:,.2f} €"
              f"  (before battery wear)")
        print(f" SUM (= total benefit):      {ledger_sum:,.2f} €")
        print(f" wear — steering only, in no ledger: "
              f"local {deg_local_run:,.2f} €  |  market {deg_market_run:,.2f} €")

    # ── Realised depth premium (Wöhler mode only) ────────────────────────────
    #   Layered wear cost ÷ what the flat coefficient would have charged for the
    #   SAME dispatch. 1.00 means the site cycled at exactly reference_dod;
    #   above 1.00 it went deeper than the calibration point, below 1.00
    #   shallower. A fleet-wide value pinned at 1.00 means the DoD term found
    #   nothing to reshape and the cycle cap is doing all the work.
    if deg_wohler_diag:
        print("─" * 65)
        print(" WEAR — WÖHLER vs FLAT (same dispatch)")
        print(f"   {'site':<26} {'premium':>8} {'mean DoD':>9} {'ref DoD':>8}"
              f" {'align':>6}")
        _misaligned = []
        for _name, (_prem, _dpt, _ref, _al, _sp) in deg_wohler_diag.items():
            _tag = ("deeper" if _dpt > _ref * 1.02 else
                    "shallower" if _dpt < _ref * 0.98 else "at reference")
            print(f"   {_name:<26} {_prem:7.2f}× {_dpt:8.1%} {_ref:7.1%}"
                  f" {_al:6.2f}   ({_tag})")
            if _al == _al and not 0.85 <= _al <= 1.15:
                _misaligned.append((_name, _al, _sp))
        print("   premium = Wöhler wear ÷ what the flat rate would have charged;")
        print("   the two are equal by construction at the reference depth.")
        if _misaligned:
            print("   ⚠  sub-period misaligned — the depth term charges ONE")
            print("      excursion per block, so align it with the cycling rhythm:")
            for _name, _al, _sp in _misaligned:
                _fix = ("shorten" if _al < 1.0 else "lengthen")
                _why = ("several cycles per block, only the deepest charged"
                        if _al < 1.0 else
                        "cycles straddle a boundary; both legs charged")
                print(f"      {_name}: align {_al:.2f} at sub_period_h="
                      f"{_sp:.0f} h → {_fix} it ({_why})")

    # ── HOUSEHOLD WASH — one summary instead of one warning per window ───────
    #   Simultaneous import and export at the same site-step, cancelling in the
    #   net. Every reported flow has already been re-derived from the net, so
    #   this block says only whether it happened and whether it matters.
    #   Split by the price spread at the step: below _WASH_FREE_SPREAD the two
    #   legs are priced alike (salderen) and a wash costs less than the MIP
    #   gap could ever notice — expected. Above it, a wash costs real money
    #   and is reported loudly; the optimiser has already flagged any window
    #   where that cost exceeded its alarm threshold.
    _w_all, _s_all = [], []
    #   Loop variable deliberately NOT `_sys`: that name is the sys module
    #   alias of this block, and shadowing it broke the stdout restore below
    #   whenever report_console was False.
    for _es in energysystems:
        _a = results_by_system[_es.name]
        _w_all.append(np.asarray(_a["house_wash_final"], dtype=float))
        _s_all.append(np.asarray(_a["house_wash_spread_final"], dtype=float))
    if _w_all:
        _W = np.vstack(_w_all); _S = np.vstack(_s_all)
        _washed   = _W > 1e-4
        _free     = _washed & (_S <  1e-3)
        _real     = _washed & (_S >= 1e-3)
        if _washed.any():
            print("─" * 65)
            print(" HOUSEHOLD WASH (simultaneous import/export, cancels in the net)")
            if _free.any():
                print(f"   at ~zero spread (salderen): {int(_free.sum()):,} site-step(s), "
                      f"max {float(_W[_free].max()):.1f} kW, cost "
                      f"{float(np.sum(_W[_free] * _S[_free] * dt)):.2f} EUR")
                print(f"     expected: import and export priced alike, the wash "
                      f"sits inside the MIP gap. Harmless.")
            if _real.any():
                print(f"   ⚠ at a REAL spread: {int(_real.sum()):,} site-step(s), "
                      f"max {float(_W[_real].max()):.1f} kW, cost "
                      f"{float(np.sum(_W[_real] * _S[_real] * dt)):.2f} EUR")
                print(f"     not a tie-break artefact if the cost is material — "
                      f"worth a look.")
            print(f"   all reported flows, KPIs and ledgers use the net-derived "
                  f"legs; none of this reaches a result.")

    # ── GRID LIMITS — counts and kWh, deliberately not converted to euros ─────
    _n_viol = _n_would = _n_shaved = 0
    _kwh_over = _kwh_shaved = 0.0
    for system in energysystems:
        st = peak_stats.get(system.name)
        sh = shave_stats.get(system.name)
        if st:
            _n_viol   += int(st["n_import"] + st["n_export"])
            _kwh_over += float(st["kwh_import"] + st["kwh_export"])
        if sh:
            _n_would   += int(sh["n_would_exceed"])
            _n_shaved  += int(sh["n_shaved"])
            _kwh_shaved += float(sh["kwh_shaved"])
    print("─" * 65)
    print(" GRID LIMITS (not part of the ledger — see note in the code)")
    print("   household flow only; market dispatch is outside the peak rule")
    print(f"   steps over limit WITHOUT battery: {_n_would:,}")
    print(f"   of those, shaved back inside:     {_n_shaved:,}"
          + (f"   ({100.0*_n_shaved/_n_would:.1f} %)" if _n_would else ""))
    print(f"   still violating:                  {_n_viol:,} step(s)"
          f"   excess {_kwh_over:,.1f} kWh")
    print(f"   energy shaved:                    {_kwh_shaved:,.1f} kWh")
    if peak_penalty_shadow > 0.0:
        print(f"   [shadow] the objective charged {peak_penalty_shadow:,.2f} € "
              f"for these violations — NOT deducted from ledger L")
    print("   when they occurred: see 'Peak & Grid Limits' in local_results.xlsx"
          " and figures peak_03..peak_06")

    if objective_config.mode == "lexicographic" and lex_stage1_local:
        l_star_sum = float(np.sum(lex_stage1_local))
        print("─" * 65)
        print(" LEXICOGRAPHIC — tenants first")
        _ref_mode = str(getattr(objective_config,
                                "lexicographic_reference", "window"))
        _carry    = bool(getattr(objective_config,
                                 "lexicographic_carryover", False))
        if _ref_mode == "run":
            print("   reference: FROZEN market-off run "
                  f"({'carryover' if _carry else 'per window'})")
        else:
            print("   reference: per-window stage 1, re-based on the market "
                  f"state ({'carryover' if _carry else 'per window'})")
            print("     ⚠  this is a PER-WINDOW guarantee. It does not compose")
            print("        into a run-level one — the yardstick moves with the")
            print("        dispatch it measures. Use lexicographic_reference")
            print("        = 'run' if delta = 0 must reproduce markets = 0.")
        #   The committed prefixes tile the run without overlap, so this sum is
        #   now directly comparable to the realised tenant figures. Summing the
        #   old full-window reference double-counted every window tail.
        print(f"   tenant ledger basis: {_ledger_basis}"
              + ("  (electricity bill saving)" if _ledger_basis == "bill"
                 else "  (bill saving − local wear, legacy)"))
        if standby_cost_total > 0.0:
            #   The two figures below come from inside the rolling loop and are
            #   therefore GROSS of the standby transfer, which is applied
            #   post-solve. Both sides carry the same charge, so the concession
            #   Δ — the only quantity the guarantee is about — is unaffected;
            #   only the level differs from the headline ledger L. Said out
            #   loud, because a reader comparing the two numbers across the
            #   report would otherwise be right to think one of them is wrong.
            print(f"   basis note: gross of the {standby_cost_total:,.2f} € "
                  f"standby transfer (both sides), so Δ is unaffected")
        print(f"   reference tenant value (Σ over committed prefixes): "
              f"{l_star_sum:,.2f} €")
        _real_sum = float(np.sum(ledger_local_commit_windows))
        print(f"   realised tenant value (same intervals):            "
              f"{_real_sum:,.2f} €")
        _gap = l_star_sum - _real_sum
        _gap_pct = (100.0 * _gap / abs(l_star_sum)) if abs(l_star_sum) > 1e-9 else float('nan')
        print(f"   conceded vs reference:                             "
              f"{_gap:,.2f} €  ({_gap_pct:.2f} %)")
        print(f"   concession allowed: "
              f"{100*float(getattr(objective_config, 'lexicographic_delta', 0.0)):.2f} %"
              f"  (+{100*float(getattr(objective_config, 'lexicographic_numeric_slack', 0.0)):.3f} % numerical)")
        print(f"   floor scope: "
              + ("PER SITE — every tenant community is held to its own "
                 "reference" if _site_scope else
                 "FLEET — tenant value may move between sites"))
        if _site_scope and lex_ref_site:
            _ref_s  = np.nansum(np.vstack(lex_ref_site),  axis=0)
            _real_s = np.nansum(np.vstack(lex_real_site), axis=0)
            _has    = np.any(np.isfinite(np.vstack(lex_ref_site)), axis=0)
            _short_s = (np.sum(np.vstack(lex_site_short), axis=0)
                        if lex_site_short else np.zeros(_n_sys))
            print("   per site (Σ over committed prefixes):")
            print(f"     {'site':<28}{'reference':>11}{'realised':>11}"
                  f"{'Δ':>9}{'relaxed':>9}")
            for i, s_ in enumerate(energysystems):
                if not _has[i]:
                    print(f"     {s_.name[:27]:<28}{'— no local ledger (pure market)':>40}")
                    continue
                _tag = "  [PV-only]" if s_.pv_only else ""
                print(f"     {s_.name[:27]:<28}{_ref_s[i]:>11,.2f}"
                      f"{_real_s[i]:>11,.2f}{_real_s[i]-_ref_s[i]:>+9,.2f}"
                      f"{_short_s[i]:>9,.2f}{_tag}")
            _worst = min((float(_real_s[i] - _ref_s[i]), s_.name)
                         for i, s_ in enumerate(energysystems) if _has[i])
            print(f"   largest per-site concession: {-min(0.0, _worst[0]):,.2f} € "
                  f"({_worst[1]})")
        #   Any euro here was conceded WITHOUT being asked for by delta: the
        #   floor the reference demanded could not be imposed and a lower rung
        #   of the ladder was used instead. It belongs in the write-up next to
        #   delta, not hidden inside it.
        #   Windows that kept the floor and dropped out of the markets. Printed
        #   BEFORE the shortfall so the two are not read as the same event: this
        #   one costs market revenue, the next one costs tenant value.
        if _soc_coupling:
            print(f"   terminal SoC coupling: ON  (per battery, at each "
                  f"committed prefix)")
            print(f"     binding in {len(lex_soc_binding)} of "
                  f"{len(lex_floor_used)} window(s) — trading held back by the "
                  f"state guarantee")
            if lex_soc_released:
                print(f"     ⚠  RELEASED in {len(lex_soc_released)} window(s): "
                      f"{', '.join(str(w) for w in lex_soc_released[:12])}"
                      + (" …" if len(lex_soc_released) > 12 else ""))
                print("        the cross-window guarantee does NOT hold for "
                      "those windows — say so with the result.")
            else:
                print("     held in every window — the run-level guarantee is "
                      "intact")
        if lex_market_off:
            print(f"   ⚠  market participation DROPPED in "
                  f"{len(lex_market_off)} of {len(lex_floor_used)} windows to "
                  f"hold the tenant floor")
            print(f"      windows: "
                  f"{', '.join(str(w) for w in lex_market_off[:12])}"
                  + (" …" if len(lex_market_off) > 12 else ""))
            print("      tenant value in these windows is intact — the cost "
                  "lands entirely in the market ledger")
        _short = float(np.sum(lex_shortfall)) if lex_shortfall else 0.0
        _n_short = sum(1 for s in lex_shortfall if s > 1e-6)
        if _n_short:
            print(f"   ⚠  floor RELAXED in {_n_short} of {len(lex_floor_used)} "
                  f"window(s); unrequested concession {_short:,.2f} €")
        else:
            print("   floor was imposed as demanded in every window "
                  "(no unrequested concession)")
        #   Compared on the committed prefix, because that is the interval the
        #   floor constrains. Reading it against the full-window ledger would
        #   report almost nothing as binding — the window tail always carries
        #   extra tenant value that the constraint never asked for.
        if _site_scope:
            #   Per site: a window binds when at least one community sits on
            #   its floor. The fleet sum can have slack while a site does not.
            binding = len(lex_site_binding)
        else:
            binding = sum(1 for lm, fl in zip(ledger_local_commit_windows,
                                              lex_floor_used)
                          if lm <= fl + 1e-6)
        print(f"   windows where the tenant floor was BINDING"
              + (" (≥ 1 site)" if _site_scope else "") + ": "
              f"{binding} of {len(lex_floor_used)}"
              f"  ({100.0*binding/max(1,len(lex_floor_used)):.1f} %)")
        print("   (binding = the VPP was held back by the tenant guarantee;")
        print("    slack = trading did not compete with local supply there)")
    elif objective_config.mode == "share":
        target = 100.0 * float(getattr(objective_config, "tenant_share", 0.5))
        print("─" * 65)
        print(f" SHARE MODE — target {target:.0f} % tenants / "
              f"{100-target:.0f} % housing association")
        if share_L == share_L:
            print(f"   realised: {share_L:.1f} % / {100-share_L:.1f} %")
        else:
            print("   realised: n/a (total ≈ 0)")
        print("   (a gap means the ray missed the front in some windows — the")
        print("    requested split was not attainable there; see the xlsx)")

    #   Set output_config.console_kpi_sections = True to get them show in console
    if getattr(output_config, "console_kpi_sections", False):
        print("═" * 65)
        print("          SELF-CONSUMPTION (household flow)")
        print("═" * 65)
        for system in energysystems:
            s_ = scr_stats[system.name]
            scr = "n/a" if s_["scr"] != s_["scr"] else f"{100*s_['scr']:.1f}%"
            ssr = "n/a" if s_["ssr"] != s_["ssr"] else f"{100*s_['ssr']:.1f}%"
            print(f" {system.name}")
            print(f"   PV generated: {s_['pv_gen']:.1f} kWh  |  PV exported: "
                  f"{s_['pv_exported']:.1f} kWh  |  grid import: "
                  f"{s_['imported']:.1f} kWh")
            print(f"   Self-consumption ratio (SCR): {scr}  |  "
                  f"Self-sufficiency ratio (SSR): {ssr}")

        print("═" * 65)
        print("          PEAK SHAVING (activity + violations, per system)")
        print("          measured on the HOUSEHOLD flow — market dispatch")
        print("          is outside the peak rule")
        print("═" * 65)
        for system in energysystems:
            stats = peak_stats[system.name]
            shave = shave_stats[system.name]
            lc = system.local_config
            lim_i = (f"{lc.peak_limit_import_kw:.1f} kW"
                     if lc.peak_import_toggle else "off")
            lim_e = (f"{lc.peak_limit_export_kw:.1f} kW"
                     if lc.peak_export_toggle else "off")
            print(f" {system.name}  (import {lim_i}  |  export {lim_e})")
            if stats is None:
                print("   peak shaving disabled — not evaluated")
                continue
            print(f"   Steps over limit WITHOUT battery: {shave['n_would_exceed']:4d}")
            print(f"   Successfully shaved:              {shave['n_shaved']:4d} step(s)  "
                  f"|  {shave['kwh_shaved']:.1f} kWh trimmed")
            print(f"   Still violated (with battery):    {shave['n_violations']:4d} step(s)")
            print(f"     · import-side: {stats['n_import']:4d} step(s)  "
                  f"mean {stats['mean_import']:6.2f} kW  max {stats['max_import']:6.2f} kW  "
                  f"excess {stats['kwh_import']:8.1f} kWh")
            print(f"     · export-side: {stats['n_export']:4d} step(s)  "
                  f"mean {stats['mean_export']:6.2f} kW  max {stats['max_export']:6.2f} kW  "
                  f"excess {stats['kwh_export']:8.1f} kWh")
        print("═" * 65 + "\n")

        if kpi_tables:
            try:
                kpi_report.print_kpi_report(
                    kpi_tables,
                    freqs = tuple(getattr(output_config, "report_periods_console",
                                          ("month", "run"))),
                    totals = {"tenant_savings": tenant_savings_total,
                              "baseline_cost" : baseline_cost_total,
                              "tenant_cost"   : with_battery_cost_total,
                              "market_revenue": market_revenue_net})
            except Exception as _e:
                print(f"  ⚠  period KPI report not printed: "
                      f"{type(_e).__name__}: {_e}")
    else:
        print()

    if not verbose:
        _sys.stdout.close()
        _sys.stdout = _rep_stdout

    _console_text = reporting.stop_capture()
    # ═════════════════════════════════════════════════════════════════════════
    #  RUN REPORT FILES  (moved before PLOTS: report.xlsx/report.html must be
    #  safely on disk before plot_vpp runs, since that step can hang for a
    #  long time on a full-year run — see the OneDrive I/O note below)
    # ═════════════════════════════════════════════════════════════════════════
    if _run_dir is not None:
        try:
            _payload = reporting.build_payload(
                market_config    = market_config,
                objective_config = objective_config,
                solver_config    = solver_config,
                retail_config    = retail_config,
                n_t = n_t, dt = dt, horizon = horizon, commitment = commitment,
                window_seconds = window_seconds,
                window_gaps    = window_gaps,
                site_results   = final_result_local_l1,
                scr_by_name    = scr_stats,
                shave_by_name  = shave_stats,
                kpi_tables     = kpi_tables,
                timestamps     = timestamps,
                totals = {
                    "tenant_savings": tenant_savings_total,
                    "baseline_cost" : baseline_cost_total,
                    "tenant_cost"   : with_battery_cost_total,
                    "market_revenue": market_revenue_net,
                    "ledger_local"  : ledger_L,
                    "ledger_market" : ledger_M,
                    "tenant_share_pct": share_L,
                    "standby_cost"  : standby_cost_total,
                    "total_benefit" : (tenant_savings_total + market_revenue_net
                                       - standby_cost_total),
                    "wear_local"    : deg_local_run,
                    "wear_market"   : deg_market_run,
                    "tenant_ledger_basis": _ledger_basis,
                })
            _written = reporting.write_run_report(
                _run_dir, output_config, _console_text, _payload)
            if verbose and _written:
                print(f"  → run folder: {_run_dir}")
                for _p in _written:
                    print(f"      {_p.name}")
        except Exception as _e:
            print(f"  ⚠  report file not written: {type(_e).__name__}: {_e}")

    # ═════════════════════════════════════════════════════════════════════════
    #  PLOTS  (skipped for batch/KPI runs)
    # ═════════════════════════════════════════════════════════════════════════
    if generate_plots:
        try:
            #   out_dir keeps the figures next to the report they belong to. Passing
            #   None reproduces the old behaviour (bare filename in the CWD), which
            #   is why plots still appear for callers that never set output_dir.
            _auto_open = bool(getattr(output_config, "plots_auto_open", False))
            plot_local(
                all_results = final_result_local_l1, n_t = n_t, dt = dt,
                price_import = price_import, price_export = price_export,
                horizon = horizon, commitment = commitment, timestamps = timestamps,
                out_dir = _run_dir, auto_open = _auto_open)

            plot_vpp(
                all_l1 = final_result_local_l1, all_l2 = final_result_local_l2,
                l2_summary = final_result_vpp, market_prices = market_prices,
                market_config = market_config, n_t = n_t, dt = dt,
                timestamps = timestamps, out_dir = _run_dir,
                auto_open = _auto_open)
        except Exception as _e:
            print(f"  ⚠  plots not written: {type(_e).__name__}: {_e}")

    # ═════════════════════════════════════════════════════════════════════════
    #  STRUCTURED RETURN
    # ═════════════════════════════════════════════════════════════════════════
    system_by_name = {s.name: s for s in energysystems}

    detail = getattr(output_config, "return_detail", "full")
    if detail not in ("summary", "full", "none"):
        raise ValueError(
            f"return_detail must be 'summary', 'full' or 'none', got {detail!r}")

    if detail == "none":
        return None

    # ── Run metadata: present at every detail level ──────────────────────────
    meta = {
        "objective_mode" : objective_config.mode,
        "epsilon_market" : objective_config.epsilon_market_eur,
        "markets_enabled": bool(getattr(market_config, "enabled", True)),
        "solve_seconds"  : np.asarray(window_seconds, dtype=float),
        "n_t"            : n_t,
        "dt"             : dt,
    }

    # ── SUMMARY: scalars and small dicts only ────────────────────────────────
    if detail == "summary":
        return {
            **meta,
            "totals": {
                "tenant_savings": tenant_savings_total,
                "baseline_cost" : baseline_cost_total,
                "tenant_cost"   : with_battery_cost_total,
                "market_revenue": market_revenue_net,
                "ledger_local"  : ledger_L,
                "ledger_market" : ledger_M,
                "tenant_share_pct": share_L,
                "standby_cost"  : standby_cost_total,
                "total_benefit" : (tenant_savings_total + market_revenue_net
                                   - standby_cost_total),
                "wear_local"    : deg_local_run,
                "wear_market"   : deg_market_run,
                "tenant_ledger_basis": _ledger_basis,
            },
            "market_revenue": {
                "fcr"             : fcr_rev,
                "afrr_capacity"   : afrr_cap_rev,
                "afrr_energy_up"  : afrr_egy_up_rev,
                "afrr_energy_down": afrr_egy_down_rev,
                "afrr_total"      : afrr_total,
                "dam_net"         : dam_rev - dam_cost,
                "idm_net"         : idm_rev - idm_cost,
                "imbalance_net"   : imb_rev - imb_cost,
                "total"           : market_revenue_net,
            },
            # Per-site KPIs WITHOUT the time series. These are the numbers a
            # results table is built from; the arrays behind them live in "full".
            "systems": {
                res["name"]: {
                    "baseline_cost" : res["baseline_cost"],
                    "tenant_cost"   : res["cost_energy"],
                    "tenant_savings": res["tenant_savings"],
                    "capacity_kwh"  : res["battery_config"].capacity_kwh,
                    "max_charge_kw" : res["battery_config"].max_charge_kw,
                    "max_discharge_kw": res["battery_config"].max_discharge_kw,
                    "peak_limit_import_kw": system_by_name[res["name"]].local_config.peak_limit_import_kw,
                    "peak_limit_export_kw": system_by_name[res["name"]].local_config.peak_limit_export_kw,
                    "households"    : getattr(system_by_name[res["name"]], "households", None),
                    "scr"           : scr_stats[res["name"]],
                    "peak"          : peak_stats[res["name"]],
                    "shave"         : shave_stats[res["name"]],
                } for res in final_result_local_l1
            },
            # Kept: it is a compact dataclass, and a result should never be read
            # without the quality of the data that produced it.
            "data_quality": data_quality,
        }

    # ── FULL ─────────────────────────────────────────────────────────────────
    return {
        "timestamps": timestamps,
        "price_import": price_import,
        "price_export": price_export,
        # per-system time series + stats
        "systems": {
            res["name"]: {
                "pv"            : np.asarray(res["pv"][:n_t]),
                "load"          : np.asarray(res["load"][:n_t]),
                "p_in"          : res["p_in"],
                "p_out"         : res["p_out"],
                "p_in_local"    : res["p_in_local"],
                "p_out_local"   : res["p_out_local"],
                "p_in_market"   : res["p_in_market"],
                "p_out_market"  : res["p_out_market"],
                "e_traj"        : res["e_traj"],
                "grid_import"   : res["grid_import"],
                "grid_export"   : res["grid_export"],
                "house_import"  : res["house_import"],
                "house_export"  : res["house_export"],
                "baseline_cost" : res["baseline_cost"],
                "tenant_cost"   : res["cost_energy"],
                "tenant_savings": res["tenant_savings"],
                "capacity_kwh"  : res["battery_config"].capacity_kwh,
                "max_charge_kw" : res["battery_config"].max_charge_kw,
                "max_discharge_kw": res["battery_config"].max_discharge_kw,
                "soc_min"       : res["battery_config"].soc_min,
                "soc_max"       : res["battery_config"].soc_max,
                "peak_limit_import_kw": system_by_name[res["name"]].local_config.peak_limit_import_kw,
                "peak_limit_export_kw": system_by_name[res["name"]].local_config.peak_limit_export_kw,
                "peak_import_toggle"  : system_by_name[res["name"]].local_config.peak_import_toggle,
                "peak_export_toggle"  : system_by_name[res["name"]].local_config.peak_export_toggle,
                "scr"           : scr_stats[res["name"]],
                "peak"          : peak_stats[res["name"]],
                "shave"         : shave_stats[res["name"]],
            } for res in final_result_local_l1
        },
        # market revenue breakdown (housing association)
        "market_revenue": {
            "fcr"           : fcr_rev,
            "afrr_capacity" : afrr_cap_rev,
            "afrr_energy_up": afrr_egy_up_rev,
            "afrr_energy_down": afrr_egy_down_rev,
            "afrr_total"    : afrr_total,
            "dam_net"       : dam_rev - dam_cost,
            "idm_net"       : idm_rev - idm_cost,
            "imbalance_net"   : imb_rev - imb_cost,
            "total"         : market_revenue_net,
        },
        # market dispatch series (VPP level) for participation KPIs
        "market_series": final_result_vpp,
        "series_per_step": series_per_step,
        "market_config": market_config,
        #   The period tables, for analysis in the console without re-opening the
        #   workbook. DataFrames are invisible to regression_check's numeric-leaf
        #   walker, so adding them here cannot disturb a stored snapshot.
        "kpi_tables": kpi_tables,
        # aggregate totals
        "totals": {
            "tenant_savings": tenant_savings_total,
            "baseline_cost" : baseline_cost_total,
            "tenant_cost"   : with_battery_cost_total,
            "market_revenue": market_revenue_net,
            "ledger_local"  : ledger_L,
            "ledger_market" : ledger_M,
            "tenant_share_pct": share_L,
            "standby_cost"  : standby_cost_total,
            "total_benefit" : (tenant_savings_total + market_revenue_net
                               - standby_cost_total),
            "wear_local"    : deg_local_run,
            "wear_market"   : deg_market_run,
            "tenant_ledger_basis": _ledger_basis,
        },
        "data_quality"   : data_quality,
        **meta,
    }
