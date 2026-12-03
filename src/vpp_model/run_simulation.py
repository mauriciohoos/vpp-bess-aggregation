"""
run_simulation.py
=================

Entry point for one simulation run on the synthetic demo fleet. Edit the
configuration block below, then call run_sim(), or run

    vpp-run --start 2025-06-02 --end 2025-06-09
    python -m vpp_model.run_simulation --help

It loads the PV and load profiles and the market price series, builds one
EnergySystem per connection, and hands the fleet to
orchestrator.run_rolling_horizon.

THE DEMO FLEET
--------------
Six batteries at two residential blocks and one stand-alone site, chosen so
that every model feature has something to act on:

    Block A / Stairwell 1..3    ZEBRA (Na-NiCl2) unit per stairwell, apartments
                                behind a 3x35 A connection whose evening peaks
                                occasionally exceed the 24.15 kW limit
                                -> self-consumption, peak shaving, standby draw,
                                   linear wear pricing
    Block A / Stairwell 4       PV and a battery, but no metered load
                                -> the pv_only dispatch rules
    Block B / Facilities        two LFP units behind a large PV array whose
                                midday output exceeds the export limit
                                -> export peak shaving, curtailment,
                                   Woehler (depth-dependent) wear pricing
    Community battery           neither load nor PV
                                -> a pure market asset

All profiles and prices are SYNTHETIC (scripts/generate_demo_data.py). They are
shaped after Dutch conditions so the dispatch looks familiar, but no number in
this dataset is a measurement and no result computed from it is a finding.

The " / " in a system name is meaningful: the figure set groups connections that
share the part before it into one location (see reporting._base_location).

THE DEMO BASE CASE
------------------
    * Tenants first with ZERO concession: the lexicographic objective at
      delta = 0, held per site and over the whole run. Every tenant community
      ends the run with at least the electricity-bill saving it would have had
      from its own battery WITHOUT the VPP; the market only gets what is left.
      The console block "LEXICOGRAPHIC -- tenants first" shows the reference,
      the realised value and the concession per site, so the claim can be
      checked rather than taken on trust.
    * After the end of Dutch net metering ("salderen", abolished on
      1 January 2027) with NO feed-in compensation: exported PV earns
      0 EUR/kWh, so every kWh a battery keeps in the building is worth the
      full retail price.
    * Rolling horizon of 28 h with 24 h committed per window.

The configuration below mirrors the settings of the thesis model (rolling
horizon, objective options, minimum bids, retail tariff); only the fleet and
the data are the demo's own.
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from .orchestrator import run_rolling_horizon
from .configurations import (BatteryConfiguration,
                             NetMeteringPolicy,
                             LocalServiceConfiguration,
                             RetailConfiguration,
                             MarketConfiguration,
                             ObjectiveConfiguration,
                             OutputConfiguration,
                             SolverConfiguration,
                             ZEBRA_STANDBY_KW,
                             ZEBRA_INVERTER_CHARGE_KW)
from .dataclass_collection import EnergySystem
from .loading_data import load_site_profiles, load_market_prices
from .solver_backend import choose_solver


# ═══════════════════════════════════════════════════════════════════════
#  CONFIGURATION -- edit here
# ═══════════════════════════════════════════════════════════════════════
#   The demo dataset covers the calendar year 2025. One week in early summer
#   shows negative midday prices, PV curtailment and export peak shaving; a
#   January week shows import peaks and the winter price spread instead.
START_DATE = "2025-06-02"
END_DATE   = "2025-06-09"         # EXCLUSIVE

HORIZON    = 112     # look-ahead per window [steps] = 28 h
COMMITMENT = 96      # committed per window  [steps] = 24 h = SIX 4-h blocks
#   KEEP THE COMMITMENT A MULTIPLE OF 16 STEPS (= 4 h, the FCR product length),
#   otherwise a window boundary can re-plan a reserve block mid-delivery. The
#   look-ahead beyond the committed day is HORIZON - COMMITMENT = 16 steps,
#   i.e. one further 4-h block.

#   MarketConfiguration(enabled=False): the same batteries WITHOUT the VPP,
#   for comparison (or run_sim(markets=False)).
MARKETS = MarketConfiguration()

#   Objective: "cooperative" | "epsilon" | "share" | "lexicographic"
#
#   lexicographic = tenants first, the market second. lexicographic_delta is
#   the concession on the tenants' market-off value the market stage may take,
#   as a FRACTION of it (0.0 = the tenants are never worse off than without
#   the VPP; 0.05 = at most 5 % worse off).
#
#   ZERO CONCESSION, AND WHY IT TAKES FIVE SETTINGS. delta = 0 alone only
#   guarantees "not worse than local-only FROM THIS WINDOW'S STATE": a market
#   sale can empty a battery that a later window's local value depended on,
#   and value can move between buildings as long as the fleet total holds.
#   The settings below close each of those gaps, so delta = 0 means what it
#   says for every site over the whole run:
#     lexicographic_reference    "run"   one market-off pass first; its value
#                                        per committed day is the fixed target
#     lexicographic_carryover    True    the target applies to the running
#                                        total, not to each window alone
#     lexicographic_soc_coupling True    at the end of every committed day each
#                                        battery holds at least the energy it
#                                        held in the reference run
#     lexicographic_floor_scope  "site"  one target per tenant community, not
#                                        one for the fleet sum
#     tenant_ledger_basis        "bill"  the target is the electricity bill,
#                                        not a figure net of modelled wear
#
#   tenant_ledger_basis
#     "bill"         L = electricity bill saving, M = gross market revenue.
#                    Wear steers the dispatch but is in no ledger or report
#                    total. delta = 0 -> the tenant bill is as in the
#                    markets = 0 run.
#     "net_of_wear"  legacy definition (both ledgers net of attributed wear).
#   Details on every switch: ObjectiveConfiguration in configurations.py.
#
#   lexicographic_numeric_slack = 1e-4 (0.01 %): a numerical tolerance on the
#   floor, not a concession. The reference value comes out of a MIP solved to
#   a finite gap, so a floor set to it exactly can fail on solver tolerances
#   alone. 0.01 % of the reference is the value used for the thesis results.
OBJECTIVE = ObjectiveConfiguration(
    mode                       = "lexicographic",
    lexicographic_delta        = 0.0,
    lexicographic_numeric_slack = 1e-4,
    lexicographic_reference    = "run",
    lexicographic_carryover    = True,
    lexicographic_soc_coupling = True,
    tenant_ledger_basis        = "bill",
    #   "site": every tenant community keeps its own markets = 0 saving
    #   "fleet": only the sum over all sites is guaranteed
    lexicographic_floor_scope  = "site")

#   return_detail: "summary" | "full" | "none"
#   run_tag: name of the results sub-folder
OUTPUT = OutputConfiguration(
    plots_timeseries = True,
    plots_auto_open  = False,
    plots_report     = True,
    return_detail    = "summary",
    report_file      = True,
    run_tag          = "demo")

#   solver: "auto" | "gurobi_persistent" | "gurobi" | "highs"
#   "auto" uses Gurobi when a full licence is available and falls back to the
#   open-source HiGHS solver otherwise. The choice is made once, before the
#   first solve, and printed. extra_options are Gurobi parameters; for HiGHS
#   the ones without a counterpart are dropped (see solver_backend.py).
SOLVER = SolverConfiguration(
    solver        = "auto",
    mip_gap       = 0.005,
    time_limit    = 330.0,            # seconds per window
    extra_options = {"Method": 2, "Cuts": 1, "Presolve": 2,
                     "Symmetry": 2, "MIPFocus": 3})

#   Retail tariff and feed-in of the base case: a dual tariff (day / night and
#   weekend) after the end of net metering, with NO feed-in compensation.
#   run_sim(feed_in=..., net_metering=..., policy=...) overrides either.
RETAIL_SCENARIO = "dual_tariff"
FEED_IN         = 0.0           # EUR/kWh paid for exported PV
NET_METERING    = False         # False = no salderen (from 1 January 2027)

#   Named feed-in regimes for run_sim(policy=...) and `vpp-run --policy`.
POLICIES = {
    "salderen_2026": NetMeteringPolicy.salderen_2026,   # S0, net metering
    "floor_2027"   : NetMeteringPolicy.floor_2027,      # S1, 50 % floor
    "market_2027"  : NetMeteringPolicy.market_2027,     # S2, floor - feed-in costs
    "post_2030"    : NetMeteringPolicy.post_2030,       # S3, flat feed_in
}


# ═══════════════════════════════════════════════════════════════════════
#  GRID CONNECTION RATINGS  [kW, three-phase at 230 V]
# ═══════════════════════════════════════════════════════════════════════
C_3x80A = 55.2
C_3x63A = 43.5
C_3x50A = 34.5
C_3x35A = 24.15
C_3x25A = 17.25


def zebra_battery(units: float = 1.0,
                  charge_kw_per_unit: float | None = None,
                  discharge_kw_per_unit: float | None = None
                  ) -> BatteryConfiguration:
    """
    One stairwell's ZEBRA battery, optionally resized.

    ONE UNIT = two 48TL200 modules behind ONE inverter. The unit is therefore
    the natural scaling step for everything: capacity, charge power, discharge
    power and standby all multiply by the unit count, because a second unit
    brings its own modules, its own heaters and its own inverter. That is also
    exactly what the preset C-rates do, so a doubled unit with no power
    override is already physically right.

    The per-unit powers override the preset for a sensitivity (the preset
    4.8 kW charge is the modules' datasheet maximum recharge current). The
    one ceiling that does exist is the inverter's charge rating, enforced here
    so a run cannot quietly model a charge rate the hardware cannot take.
    """
    kw = {}
    if charge_kw_per_unit is not None:
        c = float(charge_kw_per_unit)
        if c > ZEBRA_INVERTER_CHARGE_KW:
            raise ValueError(
                f"charge_kw_per_unit={c} exceeds the inverter's charge rating "
                f"of {ZEBRA_INVERTER_CHARGE_KW} kW per unit.")
        kw["max_charge_kw"] = c * units
    if discharge_kw_per_unit is not None:
        kw["max_discharge_kw"] = float(discharge_kw_per_unit) * units
    return BatteryConfiguration(chemistry="ZEBRA", units=units, **kw)


def build_fleet(sites: dict, n_t: int, *,
                zebra_units: float = 1.0,
                zebra_charge_kw_per_unit: float | None = None,
                zebra_discharge_kw_per_unit: float | None = None
                ) -> list[EnergySystem]:
    """
    The demo fleet, built from the loaded profiles.

    `sites` maps a site key to (pv_kw, load_kw); see loading_data.py. A key the
    data does not contain is read as zero PV and zero load. The zebra_* options
    resize every stairwell battery (see zebra_battery).
    """
    zeros = np.zeros(n_t)

    def profile(key):
        pv, load = sites.get(key, (zeros, zeros))
        return np.asarray(pv, dtype=float), np.asarray(load, dtype=float)

    def stairwell(label, key, households, *, pv_only=False):
        """
        One stairwell: one ZEBRA unit behind one 3x35 A connection.

        pv_only=True is a stairwell with PV and a battery but no metered load.
        The import limit is off (there is no household to limit); the export
        limit stays on, so the array cannot push past the connection rating.
        """
        pv, load = profile(key)
        return EnergySystem(
            name           = f"Block A / {label}",
            load_name      = f"P_{key}",
            battery_config = zebra_battery(zebra_units,
                                           zebra_charge_kw_per_unit,
                                           zebra_discharge_kw_per_unit),
            local_config   = LocalServiceConfiguration(
                peak_import_toggle   = not pv_only,
                peak_limit_import_kw = C_3x35A,
                peak_export_toggle   = True,
                peak_limit_export_kw = C_3x35A),
            households     = None if pv_only else households,
            residential    = not pv_only,
            pv_profile     = pv,
            load_profile   = load,
            #   The cell heaters and inverter idle draw of the ZEBRA units. Kept
            #   apart from the metered load: it exists only because the battery
            #   does (see EnergySystem.standby_kw). Per unit, because every unit
            #   carries its own heaters.
            standby_kw     = zebra_units * ZEBRA_STANDBY_KW)

    block_a = [
        stairwell("Stairwell 1", "block_a_sw1", households=20),
        stairwell("Stairwell 2", "block_a_sw2", households=18),
        stairwell("Stairwell 3", "block_a_sw3", households=24),
        stairwell("Stairwell 4 (PV only)", "block_a_sw4", households=0,
                  pv_only=True),
    ]

    #   Two LFP units behind two 3x35 A connections. The array is sized so that
    #   on a clear summer noon the surplus exceeds the export limit: the battery
    #   absorbs what it can and the rest is curtailed.
    pv_b, load_b = profile("block_b_fac")
    block_b = EnergySystem(
        name           = "Block B / Facilities",
        load_name      = "P_block_b_fac",
        battery_config = BatteryConfiguration(chemistry="LFP", units=2),
        local_config   = LocalServiceConfiguration(
            peak_import_toggle   = True, peak_limit_import_kw = 2 * C_3x35A,
            peak_export_toggle   = True, peak_limit_export_kw = 2 * C_3x35A),
        households     = None,
        residential    = False,
        pv_profile     = pv_b,
        load_profile   = load_b)

    #   A stand-alone LFP battery with no household and no PV: every kWh it
    #   moves enters and leaves through a market position. Nameplate, power and
    #   efficiency are stated explicitly rather than scaled from the
    #   residential unit.
    community = EnergySystem(
        name           = "Community battery",
        load_name      = "P_community (market only)",
        battery_config = BatteryConfiguration(
            chemistry        = "LFP",
            capacity_kwh     = 430.0,
            max_charge_kw    = 250.0,
            max_discharge_kw = 250.0,
            eta_charge       = 0.94,          # round trip ~ 88 %
            eta_discharge    = 0.94),
        local_config   = LocalServiceConfiguration(
            peak_import_toggle = False,
            peak_export_toggle = False),
        households     = None,
        residential    = False,
        pv_profile     = zeros.copy(),
        load_profile   = zeros.copy())

    return block_a + [block_b, community]


def run_sim(retail = None,
            *,
            begin               = None,
            end                 = None,
            run_tag             = None,
            lexicographic_delta = None,
            feed_in             = None,
            net_metering        = None,
            policy              = None,
            price_high          = None,
            price_low           = None,
            # ── quick settings: None = the configured default ──────────
            markets             = None,
            fcr                 = None,
            afrr                = None,
            day_ahead           = None,
            intraday            = None,
            imbalance           = None,
            zebra_units         = None,
            zebra_charge_kw_per_unit    = None,
            zebra_discharge_kw_per_unit = None,
            sc_enforcement      = None,
            solver              = None,
            data_dir            = None):
    """
    run_sim() with no arguments reproduces the configured base case exactly.

        retail              "dual_tariff" | "dynamic_tariff"
                            [default RETAIL_SCENARIO]
        begin, end          simulation window, `end` exclusive
                            [default START_DATE, END_DATE]
        run_tag             output folder name for this run       [OUTPUT]
        lexicographic_delta local concession as a FRACTION of the  [OBJECTIVE]
                            tenants' market-off value
                            (0.02 = tenants may end up 2 % worse off)
        feed_in             flat export tariff            [EUR/kWh]  [RETAIL]
                            (ignored when net_metering is True)
                            [default FEED_IN = 0, no compensation]
        net_metering        True = Dutch net metering ("salderen"):  [RETAIL]
                            export at the import price of the same
                            register; False = flat feed_in
                            [default NET_METERING = False]
        policy              NetMeteringPolicy, or one of the names   [RETAIL]
                            in POLICIES ("salderen_2026",
                            "floor_2027", "market_2027", "post_2030").
                            Derives the export price from the tariff
                            decomposition (bare supply price, energy
                            tax, VAT, the statutory share, feed-in
                            charges) instead of assuming it. REPLACES
                            feed_in and net_metering when given.
        price_high          day-hour import tariff        [EUR/kWh]  [RETAIL]
        price_low           night/weekend import tariff   [EUR/kWh]  [RETAIL]
        solver              "auto" | "gurobi_persistent" | "gurobi" | "highs"
                                                                     [SOLVER]
        data_dir            folder holding site_profiles.csv and
                            market_prices.csv [default: data/demo]

      QUICK SETTINGS -- every one of these defaults to None, which means
      "leave the configuration above exactly as it is". They exist so that a
      scenario campaign is ONE block of calls instead of a series of hand edits
      to the configuration, each of which has to be remembered and reverted.

        markets             False = the batteries WITHOUT the VPP   [MARKET]
        fcr, afrr, day_ahead,
        intraday, imbalance per-product on/off, for decomposing     [MARKET]
                            market revenue by product
        zebra_units         ZEBRA units per stairwell (1 = 19.2 kWh) [BATTERY]
        zebra_charge_kw_per_unit,
        zebra_discharge_kw_per_unit
                            power PER UNIT; None = the preset        [BATTERY]
                            (4.8 kW charge, 6 kW discharge). Charge is
                            capped at ZEBRA_INVERTER_CHARGE_KW per unit.
        sc_enforcement      "epsilon" | "price" | "strict", applied   [LOCAL]
                            to every site
    """
    begin = begin or START_DATE
    end   = end   or END_DATE

    # -- Per-run configuration ---------------------------------------------
    #   Built from the module-level presets with replace(), so nothing is
    #   mutated in place -- a preset changed by one run would otherwise leak
    #   into every later run in the same session.
    market_config = MARKETS
    if markets is not None:
        market_config = replace(market_config, enabled=bool(markets))
    for _prod, _val in (("fcr", fcr), ("afrr", afrr), ("day_ahead", day_ahead),
                        ("intraday", intraday), ("imbalance", imbalance)):
        if _val is not None:
            market_config = replace(
                market_config,
                **{_prod: replace(getattr(market_config, _prod),
                                  toggle=bool(_val))})

    objective_config = (OBJECTIVE if lexicographic_delta is None
                        else replace(OBJECTIVE,
                                     lexicographic_delta=lexicographic_delta))

    output_config = (OUTPUT if run_tag is None
                     else replace(OUTPUT, run_tag=run_tag))

    #   The solver is resolved ONCE, here, before any data is loaded: a run
    #   that would fall back to HiGHS says so before it starts, not after.
    solver_config = replace(SOLVER,
                            solver=choose_solver(solver or SOLVER.solver))

    if isinstance(policy, str):
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}; "
                             f"expected one of {list(POLICIES)}")
        policy = POLICIES[policy]()
    retail_overrides = {k: v for k, v in (("policy",     policy),
                                          ("price_high", price_high),
                                          ("price_low",  price_low))
                        if v is not None}
    retail_config = RetailConfiguration(
        scenario     = retail or RETAIL_SCENARIO,
        feed_in      = FEED_IN if feed_in is None else float(feed_in),
        net_metering = (NET_METERING if net_metering is None
                        else bool(net_metering)),
        **retail_overrides)

    # -- Input data ----------------------------------------------------------
    sites, n_t, timestamps, quality = load_site_profiles(begin, end, data_dir)
    market_prices = load_market_prices(begin, end, data_dir, market_config)

    # -- Fleet ---------------------------------------------------------------
    fleet = build_fleet(
        sites, n_t,
        zebra_units = 1.0 if zebra_units is None else float(zebra_units),
        zebra_charge_kw_per_unit    = zebra_charge_kw_per_unit,
        zebra_discharge_kw_per_unit = zebra_discharge_kw_per_unit)

    #   sc_enforcement for every site. The local config is replaced, not
    #   mutated: replace() re-runs its validation, so an invalid mode fails
    #   here, loudly, before any solve.
    if sc_enforcement is not None:
        for _sys in fleet:
            _sys.local_config = replace(_sys.local_config,
                                        sc_enforcement=sc_enforcement)

    #   Say what this run changed. A tag names a scenario; this line proves it,
    #   and it is the first thing to check when two runs that should differ do
    #   not -- or two that should agree do not.
    _quick = {k: v for k, v in (
        ("markets", markets), ("fcr", fcr), ("afrr", afrr),
        ("day_ahead", day_ahead), ("intraday", intraday),
        ("imbalance", imbalance), ("zebra_units", zebra_units),
        ("zebra_charge_kw_per_unit", zebra_charge_kw_per_unit),
        ("zebra_discharge_kw_per_unit", zebra_discharge_kw_per_unit),
        ("sc_enforcement", sc_enforcement),
        ("lexicographic_delta", lexicographic_delta),
        ("feed_in", feed_in), ("net_metering", net_metering),
        ("policy", getattr(policy, "regime", None))) if v is not None}
    print(f"\n  > {output_config.run_tag}  |  "
          + (", ".join(f"{k}={v}" for k, v in _quick.items())
             if _quick else "configured defaults"))

    # -- Optimisation, plots and report --------------------------------------
    return run_rolling_horizon(
        energysystems    = fleet,
        timestamps       = timestamps,
        n_t              = n_t,
        market_config    = market_config,
        market_prices    = market_prices,
        retail_config    = retail_config,
        horizon          = HORIZON,
        commitment       = COMMITMENT,
        objective_config = objective_config,
        output_config    = output_config,
        data_quality     = quality,
        solver_config    = solver_config,
        #   Single run (no scenario parallelism), so the solver gets every
        #   thread it was configured with.
        solver_threads    = solver_config.threads,
        solver_mip_gap    = solver_config.mip_gap,
        solver_time_limit = solver_config.time_limit,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="vpp-run",
        description="Run the VPP rolling-horizon model on the demo fleet.")
    ap.add_argument("--start", default=START_DATE)
    ap.add_argument("--end", default=END_DATE, help="EXCLUSIVE end date")
    ap.add_argument("--retail", default=RETAIL_SCENARIO,
                    choices=["dual_tariff", "dynamic_tariff"])
    ap.add_argument("--solver", default=SOLVER.solver,
                    choices=["auto", "gurobi_persistent", "gurobi", "highs"])
    ap.add_argument("--tag", default=None, help="results sub-folder name")
    ap.add_argument("--delta", type=float, default=None,
                    help="lexicographic concession as a fraction of the "
                         "tenants' market-off value")
    ap.add_argument("--no-markets", action="store_true",
                    help="the same batteries without the VPP")
    ap.add_argument("--feed-in", type=float, default=None,
                    help=f"flat export tariff [EUR/kWh] (default {FEED_IN})")
    ap.add_argument("--net-metering", action="store_true",
                    help="Dutch net metering (salderen) instead of a flat "
                         "feed-in tariff")
    ap.add_argument("--policy", default=None, choices=sorted(POLICIES),
                    help="named feed-in regime (replaces --feed-in)")
    ap.add_argument("--data-dir", default=None,
                    help="folder with site_profiles.csv and market_prices.csv")
    args = ap.parse_args(argv)
    run_sim(args.retail, begin=args.start, end=args.end, run_tag=args.tag,
            lexicographic_delta=args.delta, solver=args.solver,
            markets=(False if args.no_markets else None),
            feed_in=args.feed_in, policy=args.policy,
            net_metering=(True if args.net_metering else None),
            data_dir=args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
