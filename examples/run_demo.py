"""
run_demo.py
===========

Run the model on the synthetic demo fleet and, optionally, refresh the figures
shown in the README.

    python examples/run_demo.py                          # one week in June
    python examples/run_demo.py --start 2025-01-13 --end 2025-01-20
    python examples/run_demo.py --solver highs           # no Gurobi licence
    python examples/run_demo.py --export-figures         # refresh docs/figures

Everything a run produces lands in results/<tag>/: two interactive Plotly pages,
three Excel workbooks, the console report as HTML, and a folder of PNG/PDF
figures (see docs/outputs.md).

--export-figures copies a curated subset of those figures into docs/figures/
and draws one extra dispatch snapshot from the per-step result: Block B over
the whole run, and the fleet's market position by product against the
imbalance price on the two busiest days. Every exported
image is stamped with the solver that produced it, so a preview made with the
open-source fallback can never be mistaken for a reference result. The figures
in the published README are meant to come from a Gurobi run.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from vpp_model import run_simulation as rs
from vpp_model.loading_data import load_market_prices
from vpp_model.solver_backend import choose_solver

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"

#   Report figures copied into the README, in reading order.
CURATED = [
    "market_01_revenue_by_market",
    "local_12_ledger_split",
    "local_04b_pv_fate_by_site",
    "peak_02b_peak_level_by_site",
    "local_14_degradation_cost_by_site",
]


def _stamp(src: Path, dst: Path, text: str) -> None:
    """Copy a PNG and write a provenance line along its bottom edge."""
    import matplotlib.image as mpimg
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    img = mpimg.imread(src)
    h, w = img.shape[:2]
    dpi = 100
    fig = Figure(figsize=(w / dpi, (h + 40) / dpi), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 40 / (h + 40), 1, h / (h + 40)])
    ax.imshow(img)
    ax.axis("off")
    fig.text(0.005, 0.012, text, fontsize=11, color="#6b6b68", ha="left",
             va="bottom")
    fig.savefig(dst, dpi=dpi, facecolor="white")


def _busiest_window(activity: np.ndarray, steps: int) -> slice:
    """The `steps`-long, day-aligned stretch with the most market activity."""
    n = len(activity)
    if n <= steps:
        return slice(0, n)
    day = 96
    best, best_start = -1.0, 0
    for start in range(0, n - steps + 1, day):
        a = float(np.sum(activity[start:start + steps]))
        if a > best:
            best, best_start = a, start
    return slice(best_start, best_start + steps)


def dispatch_snapshot(result: dict, prices, path: Path, solver: str,
                      zoom_days: int = 2) -> None:
    """
    One figure that shows the model at work, drawn from the per-step result:

      (a) Block B, the whole run: PV, load and the household grid flow with
          and without the battery, against the export limit -- export peak
          shaving and curtailment in one picture
      (b) on the two busiest days: the imbalance price and TenneT's
          regulation state -- the signal the fleet trades on
      (c) the fleet's market position BY PRODUCT on the same days; with the
          system-aligned rule, imbalance positions appear only where they
          help the system (inject in +1, withdraw in -1)
      (d) the state of charge of the community battery and of Block B
    """
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import matplotlib.dates as mdates
    from matplotlib.patches import Patch

    ts = np.asarray(result["timestamps"])
    sysd = result["systems"]
    b = sysd["Block B / Facilities"]
    c = sysd["Community battery"]
    m = result.get("market_series", {}) or {}

    def _s(key):
        v = m.get(key)
        return np.zeros(len(ts)) if v is None else np.asarray(v, dtype=float)

    #   Net position per product, kW: + = sell / inject, - = buy / withdraw.
    products = [
        ("passive imbalance", _s("p_imb_sell") - _s("p_imb_buy"), "#4c72b0"),
        ("aFRR energy", _s("p_afrr_egy_up") - _s("p_afrr_egy_down"), "#dd8452"),
        ("intraday", _s("p_idm_sell") - _s("p_idm_buy"), "#55a868"),
        ("day-ahead", _s("p_dam_sell") - _s("p_dam_buy"), "#8172b3"),
    ]
    products = [p for p in products if np.any(np.abs(p[1]) > 1e-6)]

    activity = sum(np.abs(p[1]) for p in products) if products else np.zeros(len(ts))
    z = _busiest_window(np.asarray(activity), zoom_days * 96)

    fig = Figure(figsize=(11, 12.0), dpi=150)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(4, 1, height_ratios=[1.0, 0.55, 1.0, 0.55])
    ax1 = fig.add_subplot(gs[0])
    axp = fig.add_subplot(gs[1])
    ax2 = fig.add_subplot(gs[2], sharex=axp)
    ax5 = fig.add_subplot(gs[3], sharex=axp)

    # -- (a) Block B over the whole run -----------------------------------------
    pv, load = np.asarray(b["pv"]), np.asarray(b["load"])
    house = np.asarray(b["house_import"]) - np.asarray(b["house_export"])
    lim = float(b["peak_limit_export_kw"])
    ax1.fill_between(ts, 0, pv, step="post", color="#f2c14e", alpha=0.45,
                     label="PV available")
    ax1.step(ts, load, where="post", color="#4c72b0", lw=1.0, label="load")
    ax1.step(ts, load - pv, where="post", color="#8c8c8c", lw=1.0, ls=":",
             label="grid flow without battery")
    ax1.step(ts, house, where="post", color="#141413", lw=1.3,
             label="grid flow with battery")
    ax1.axhline(-lim, color="#c44e52", ls="--", lw=1.2,
                label=f"export limit ({lim:.1f} kW)")
    ax1.axhline(0, color="#333333", lw=0.6)
    ax1.set_ylabel("kW  (import +, export −)")
    ax1.set_title("(a) Block B / Facilities — the battery keeps the export "
                  "inside the connection limit", loc="left", fontsize=11)
    ax1.legend(ncol=3, fontsize=8, frameon=False, loc="upper left")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    #   The two days that panels (b)-(d) show in detail, marked and labelled
    #   so the shading cannot be read as anything else (a weekend, a gap).
    tz = ts[z]
    zoom_txt = (f"{pd.Timestamp(tz[0]):%a %d %b} – "
                f"{pd.Timestamp(tz[-1]):%a %d %b}")
    ax1.axvspan(tz[0], tz[-1], color="#1a365d", alpha=0.07, lw=0, zorder=0)
    ax1.text(tz[0], 0.03, f"  shown in detail in (b)–(d): {zoom_txt}",
             transform=ax1.get_xaxis_transform(), fontsize=8,
             color="#1a365d", va="bottom")

    def _shade_rs(ax):
        """Regulation state as background: +1 system short, -1 system long."""
        rs_state = getattr(prices, "Regulation_State", None)
        if rs_state is None or len(rs_state) != len(ts):
            return []
        rsz = np.asarray(rs_state)[z]
        step = (tz[1] - tz[0]) if len(tz) > 1 else np.timedelta64(15, "m")
        #   One span per run of equal state. Drawn as spans rather than with
        #   fill_between, which leaves a single-step run with no width.
        for state, color in ((1, "#4c72b0"), (-1, "#c44e52")):
            on = np.concatenate([[False], rsz == state, [False]])
            edges = np.flatnonzero(np.diff(on.astype(int)))
            for a, b_ in zip(edges[::2], edges[1::2]):
                ax.axvspan(tz[a], tz[b_ - 1] + step, color=color, alpha=0.16,
                           lw=0, zorder=0)
        return [Patch(color="#4c72b0", alpha=0.3), Patch(color="#c44e52", alpha=0.3)]

    rs_labels = ["regulation state +1: system short (inject helps)",
                 "regulation state −1: system long (withdraw helps)"]

    # -- (b) the price signal ------------------------------------------------------
    rs_handles = _shade_rs(axp)
    imb = getattr(prices, "Imb_Shortage", None)
    if imb is not None and len(imb) == len(ts):
        axp.step(tz, np.asarray(imb, dtype=float)[z], where="post",
                 color="#141413", lw=1.0, label="imbalance price")
    axp.axhline(0, color="#333333", lw=0.6)
    if imb is not None and len(imb) == len(ts):
        lo, hi = float(np.min(np.asarray(imb)[z])), float(np.max(np.asarray(imb)[z]))
        axp.set_ylim(min(lo, 0) - 0.08 * (hi - lo), hi + 0.45 * (hi - lo))
    axp.set_ylabel("EUR/MWh")
    axp.set_title(f"(b) {zoom_txt} — the signal: imbalance price and TenneT "
                  f"regulation state", loc="left", fontsize=11)
    h, l = axp.get_legend_handles_labels()
    axp.legend(h + rs_handles, l + (rs_labels if rs_handles else []),
               fontsize=8, frameon=False, ncol=3, loc="upper left")

    # -- (c) market position by product ----------------------------------------
    _shade_rs(ax2)
    width = 0.25 / 24
    pos_bottom = np.zeros(len(tz))
    neg_bottom = np.zeros(len(tz))
    for name, series, color in products:
        v = series[z]
        up, dn = np.clip(v, 0, None), np.clip(v, None, 0)
        ax2.bar(tz, up, width=width, align="edge", bottom=pos_bottom,
                color=color, label=name, lw=0)
        ax2.bar(tz, dn, width=width, align="edge", bottom=neg_bottom,
                color=color, lw=0)
        pos_bottom += up
        neg_bottom += dn
    ax2.axhline(0, color="#333333", lw=0.6)
    _top = float(pos_bottom.max()) if len(tz) else 1.0
    _bot = float(neg_bottom.min()) if len(tz) else -1.0
    _rng = max(_top - _bot, 1.0)
    ax2.set_ylim(_bot - 0.06 * _rng, _top + 0.25 * _rng)
    ax2.set_ylabel("kW\n(sell / inject +, buy / withdraw −)")
    ax2.set_title(f"(c) {zoom_txt} — the response: the fleet's market "
                  f"position by product", loc="left", fontsize=11)
    ax2.legend(fontsize=8, frameon=False, ncol=4, loc="upper left")

    # -- (c) state of charge on the same days -----------------------------------
    for sysr, name, color in ((c, "Community battery", "#1a365d"),
                              (b, "Block B / Facilities", "#55a868")):
        soc = np.asarray(sysr["e_traj"])[1:] / float(sysr["capacity_kwh"])
        ax5.plot(tz, 100 * soc[z], color=color, lw=1.4, label=name)
    ax5.set_ylabel("state of charge [%]")
    ax5.set_ylim(0, 100)
    ax5.set_title(f"(d) {zoom_txt} — state of charge", loc="left",
                  fontsize=11)
    ax5.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    ax5.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b %H:%M"))
    ax5.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))

    for ax in (axp, ax2):
        ax.tick_params(labelbottom=False)
    for ax in (ax1, axp, ax2, ax5):
        ax.grid(axis="y", color="#e0e0e0", lw=0.7)
        ax.spines["top"].set_visible(False)
    fig.text(0.005, 0.005, f"synthetic demo data · solver: {solver}",
             fontsize=9, color="#6b6b68")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, facecolor="white")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=rs.START_DATE)
    ap.add_argument("--end", default=rs.END_DATE, help="EXCLUSIVE end date")
    ap.add_argument("--solver", default="auto",
                    choices=["auto", "gurobi_persistent", "gurobi", "highs"])
    ap.add_argument("--tag", default="demo")
    ap.add_argument("--export-figures", action="store_true",
                    help="refresh docs/figures from this run")
    ap.add_argument("--no-browser", action="store_true",
                    help="do not open the interactive plots")
    args = ap.parse_args(argv)

    solver = choose_solver(args.solver)
    rs.OUTPUT = replace(rs.OUTPUT, run_tag=args.tag,
                        plots_auto_open=not args.no_browser,
                        return_detail="full" if args.export_figures else "summary")
    result = rs.run_sim(begin=args.start, end=args.end, solver=solver)

    run_dir = Path(rs.OUTPUT.output_dir) / args.tag
    print(f"\n  Results written to {run_dir.resolve()}")

    if args.export_figures:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = (f"synthetic demo data · {args.start} to {args.end} · "
                 f"solver: {solver}")
        for stem in CURATED:
            src = run_dir / "figures" / f"{stem}.png"
            if src.exists():
                _stamp(src, FIG_DIR / f"{stem}.png", stamp)
            else:
                #   Never leave an older figure in place silently: the README
                #   would show a picture from a different run.
                print(f"  WARNING: {stem}.png was not produced by this run; "
                      f"docs/figures/{stem}.png is NOT refreshed.")
        prices = load_market_prices(args.start, args.end, print_quality=False)
        dispatch_snapshot(result, prices, FIG_DIR / "dispatch_snapshot.png",
                          solver)
        (FIG_DIR / "PROVENANCE.txt").write_text(
            f"Figures in this folder were produced by examples/run_demo.py\n"
            f"window : {args.start} to {args.end} (end exclusive)\n"
            f"solver : {solver}\n"
            f"data   : synthetic demo dataset (scripts/generate_demo_data.py)\n",
            encoding="utf-8")
        print(f"  README figures refreshed in {FIG_DIR}")
        if solver == "highs":
            print("  NOTE: these are HiGHS previews. Re-run with "
                  "--solver gurobi_persistent before publishing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
