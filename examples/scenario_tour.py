"""
scenario_tour.py
================

A short guided tour of what the model can be asked, on the demo fleet. Each
scenario changes ONE thing against the base case and the tour prints the two
ledgers and the market mix side by side:

    base            tenants first with zero concession (lexicographic, delta
                    = 0, held per site and over the whole run), every market
                    on, after net metering with no feed-in compensation
    local_only      the same batteries without the VPP (markets disabled):
                    what self-consumption and peak shaving alone are worth
    delta_10        the tenants concede up to 10 % of their market-off value
    cooperative     one netted ledger: the housing association as ONE entity
    tenant_share    a fixed 80/20 split of the total benefit (ray scalarisation)
    no_afrr         aFRR switched off: the fleet falls back to the other markets
    no_imbalance    passive imbalance switched off
    salderen_2026   net metering as it stood until 2026 instead of a zero
                    feed-in tariff: exported PV is worth the retail price
    floor_2027      the 2027-2029 feed-in regime (50 % statutory minimum)
                    instead of a zero feed-in tariff
    dynamic_tariff  tenants on a DAM-linked retail tariff instead of a
                    day/night tariff
    winter          the base case in a January week: import peaks instead of
                    PV surplus

    python examples/scenario_tour.py                 # 4-day windows, auto solver
    python examples/scenario_tour.py --days 7 --solver highs
    python examples/scenario_tour.py --only base no_afrr

The table is also written to results/scenario_tour.csv. Plots and workbooks are
switched off, and each window is capped at --time-limit seconds and a 1 % MIP
gap, for speed; run examples/run_demo.py for the full output of one scenario.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from vpp_model import run_simulation as rs
from vpp_model.configurations import ObjectiveConfiguration
from vpp_model.solver_backend import choose_solver

SUMMER = "2025-06-02"
WINTER = "2025-01-13"


def _scenarios(days: int):
    end = lambda start: str((pd.Timestamp(start) + pd.Timedelta(days=days)).date())
    base = dict(begin=SUMMER, end=end(SUMMER))
    return {
        "base":           (base, {}),
        "local_only":     ({**base, "markets": False}, {}),
        "delta_10":       ({**base, "lexicographic_delta": 0.10}, {}),
        "cooperative":    (base, {"OBJECTIVE": ObjectiveConfiguration(mode="cooperative")}),
        "tenant_share":   (base, {"OBJECTIVE": ObjectiveConfiguration(
                                      mode="share", tenant_share=0.8)}),
        "no_afrr":        ({**base, "afrr": False}, {}),
        "no_imbalance":   ({**base, "imbalance": False}, {}),
        "salderen_2026":  ({**base, "policy": "salderen_2026"}, {}),
        "floor_2027":     ({**base, "policy": "floor_2027"}, {}),
        "dynamic_tariff": ({**base, "retail": "dynamic_tariff"}, {}),
        "winter":         (dict(begin=WINTER, end=end(WINTER)), {}),
    }


def run_one(name, run_kwargs, overrides, solver, time_limit=60.0):
    saved = {k: getattr(rs, k) for k in ("MARKETS", "OBJECTIVE", "OUTPUT",
                                         "SOLVER")}
    try:
        for k, v in overrides.items():
            setattr(rs, k, v)
        rs.OUTPUT = replace(rs.OUTPUT, plots_timeseries=False,
                            plots_report=False, report_file=False,
                            return_detail="summary", run_tag=name)
        rs.SOLVER = replace(rs.SOLVER, time_limit=time_limit, mip_gap=0.01)
        kwargs = dict(run_kwargs)
        retail = kwargs.pop("retail", "dual_tariff")
        buf = io.StringIO()
        t0 = time.time()
        with contextlib.redirect_stdout(buf):
            res = rs.run_sim(retail, solver=solver, **kwargs)
        seconds = time.time() - t0
    finally:
        for k, v in saved.items():
            setattr(rs, k, v)

    t, m = res["totals"], res["market_revenue"]
    shave = [s.get("shave", {}) or {} for s in res["systems"].values()]
    return {
        "scenario"          : name,
        "window"            : f"{run_kwargs['begin']} → {run_kwargs['end']}",
        "tenant savings €"  : t["tenant_savings"],
        "market revenue €"  : t["market_revenue"],
        "ledger L (tenants) €": t["ledger_local"],
        "ledger M (assoc.) €": t["ledger_market"],
        "tenant share %"    : t["tenant_share_pct"],
        "FCR €"             : m["fcr"],
        "aFRR €"            : m["afrr_total"],
        "DAM €"             : m["dam_net"],
        "IDM €"             : m["idm_net"],
        "imbalance €"       : m.get("imbalance_net", 0.0),
        "peak steps left"   : sum(int(s.get("n_violations", 0) or 0) for s in shave),
        "solve s"           : seconds,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=4)
    ap.add_argument("--solver", default="auto",
                    choices=["auto", "gurobi_persistent", "gurobi", "highs"])
    ap.add_argument("--time-limit", type=float, default=60.0,
                    help="seconds per window")
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only these scenarios")
    args = ap.parse_args(argv)

    solver = choose_solver(args.solver)
    scen = _scenarios(args.days)
    names = args.only or list(scen)
    rows = []
    for name in names:
        print(f"  running {name:<15} ...", end="", flush=True)
        row = run_one(name, *scen[name], solver=solver,
                      time_limit=args.time_limit)
        rows.append(row)
        print(f" {row['solve s']:6.0f} s")

    table = pd.DataFrame(rows).set_index("scenario")
    out = Path(rs.OUTPUT.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "scenario_tour.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", lambda v: f"{v:,.1f}"):
        print()
        print(table.drop(columns=["window"]).to_string())
    print(f"\n  solver: {solver} · table written to {out / 'scenario_tour.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
