"""
reporting.py
============

Turn one finished run into the workbooks and figures the results chapter uses.

    write_xlsx_report(...)  the workbooks, the HTML console mirror and the
                            figure set, into results/<run_tag or timestamp>/

A run folder holds:

    report.html            the console report, verbatim
    market_results.xlsx    Overall / Monthly / Weekly / Seasonal market results,
                           per-side detail, run setup, method
    local_results.xlsx     the same resolutions for local results, plus battery
                           utilisation, the ledger and the method sheet
    report.xlsx            the raw kpi_report frames, one sheet each, as the
                           audit trail behind the two curated workbooks
    figures/*.png|*.pdf    every chart, raster and vector
    Optimization_Result(LOCAL).html, Optimization_Result(VPP).html

This module selects, arranges, cross-checks and renders. Metric definitions live
in kpi_report.py; the few derived here are documented on the "Method &
Definitions" sheet.

Three conventions worth knowing:

Market and local results are kept in separate workbooks. They are read by
different chapters and reconcile through exactly two numbers, tenant savings and
market revenue, which meet on the "Ledger & Objective" sheet. There is no
per-site market P&L, because the model has no such split.

Every figure is reconstructable from a sheet. No chart is drawn from an array
that is not also written to Excel, and the "Figure Index" sheet names the sheet
and columns behind each PNG.

Derived cells are written as Excel formulas with their value cached, so a reader
clicking a cell sees the arithmetic rather than a number to be taken on trust.

pandas and numpy are required. xlsxwriter is strongly preferred; without it the
workbooks lose embedded charts, formulas and number formats. matplotlib is
optional and only the figure set depends on it. Nothing here may raise into the
optimisation path: a run that produced valid results must not fail while being
written down.
"""

from __future__ import annotations

import io
import sys
import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd
import re


# ==============================================================================
#  SHEET NAMES  --  edit here, nowhere else
# ==============================================================================
#   Excel refuses sheet names over 31 characters and refuses []:*?/\ in them.
#   Change a value here and the workbook, the figure index and the cross
#   references on the definitions sheet all follow.
SHEET = {
    "market_overall": "Overall Market Results",
    "market_month"  : "Monthly Market Results",
    "market_week"   : "Weekly Market Results",
    "market_season" : "Seasonal Market Results",
    "market_detail" : "Market Detail (per side)",

    "local_overall" : "Overall Local Result",
    "local_month"   : "Monthly Local Results",
    "local_week"    : "Weekly Local Results",
    "local_season"  : "Seasonal Local Results",
    "battery"       : "Battery Utilisation",
    "degradation"   : "Degradation (Wear)",
    "peak"          : "Peak & Grid Limits",
    "ledger"        : "Ledger & Objective",

    "setup"         : "Run Setup",
    "defs"          : "Method & Definitions",
    "figures"       : "Figure Index",
}

FILE_MARKET = "market_results.xlsx"
FILE_LOCAL  = "local_results.xlsx"
FILE_RAW    = "report.xlsx"
FIGURE_DIR  = "figures"

#   Row order and labelling of the market tables. The left value is what the
#   thesis calls the market; the middle value is the name kpi_report gives the
#   product; the right value is the product family, which decides whether the row
#   carries an ENERGY volume [kWh] or a RESERVED CAPACITY volume [MW.h]. The two
#   are never given a column in common -- see kpi_report's module docstring.
MARKET_ROWS = [
    ("FCR",        "FCR",      "block"),
    ("aFRR (Cap)", "aFRR-cap", "block"),
    ("aFRR (Ene)", "aFRR-egy", "step"),
    ("DAM",        "DAM",      "step"),
    ("IDM",        "IDM",      "step"),
    ("Imbalance",  "Imbalance", "step"),   # passive imbalance, surplus + shortage
]

#   Which side of a product is money going OUT to buy energy. Everything not
#   listed here is a delivery/remuneration side.
BUY_SIDES = ("buy",)

#   Product-specific override. aFRR energy DOWN is an energy PURCHASE: the fleet
#   absorbs kWh and, at a positive down price, pays TenneT for them (aFRR manual
#   for BSPs, sec. 7.1 fn. 17). Booking it on the sell side -- which the earlier
#   version did, because the side is labelled "down" rather than "buy" -- put a
#   negative number in the Sell column, counted charged kWh as "Energy sold",
#   and left the capture-rate columns comparing a purchase against a sale.
#
#   The net revenue is unaffected either way: sell - buy is identically the sum
#   of the per-side settlements. What changes is that the aFRR row now reads
#   like the DAM and IDM rows, which is the whole point of putting them in one
#   table. Read it that way and the "aFRR always loses money" impression
#   dissolves: the down leg is a PROCUREMENT channel whose value is realised
#   when the same energy leaves again through DAM, IDM or the tenant ledger.
#   The figure to judge it by is the spread against the resale price, not the
#   sign of the buy column -- exactly as for a negative-price DAM purchase.
BUY_SIDES_BY_MARKET = {
    "aFRR-egy": ("buy", "down"),
    #   Passive imbalance: the SHORT position is the purchase leg. At a negative
    #   shortage price its buy column is negative, i.e. income -- same reading
    #   as a negative-price DAM purchase.
    "Imbalance": ("shortage",),
}


def buy_sides_for(market_key: str) -> tuple:
    """Purchase-side labels for one product, falling back to the generic set."""
    return BUY_SIDES_BY_MARKET.get(market_key, BUY_SIDES)

_SEASON_OF_MONTH = {12: "DJF", 1: "DJF", 2: "DJF",
                    3: "MAM", 4: "MAM", 5: "MAM",
                    6: "JJA", 7: "JJA", 8: "JJA",
                    9: "SON", 10: "SON", 11: "SON"}
_SEASON_NAME = {"DJF": "Winter", "MAM": "Spring",
                "JJA": "Summer", "SON": "Autumn"}

EUR = "\u20ac"          # currency sign, used in every column header
MWH = "MW\u00b7h"       # MW-hour of reserved capacity, never an energy


# ==============================================================================
#  CONSOLE MIRROR
# ==============================================================================
class ConsoleCapture:
    """
    Mirror everything written to stdout into a buffer, without changing what
    the user sees.

    Deliberately NOT a context manager. run_rolling_horizon() already swaps
    sys.stdout itself for the non-verbose path, and it has several return
    branches; a `with` block would mean indenting most of a 1200-line function.
    start()/stop() slot into the existing style instead.

    stop() is safe to call twice and safe to call when start() never ran, so it
    can sit in a finally: without a guard.
    """

    def __init__(self, stream):
        self._stream = stream
        self.buffer = io.StringIO()

    # -- file protocol, enough for print() and for Pyomo's tee machinery -------
    def write(self, data):
        self.buffer.write(data)
        return self._stream.write(data)

    def flush(self):
        try:
            self._stream.flush()
        except Exception:
            pass

    def isatty(self):
        try:
            return self._stream.isatty()
        except Exception:
            return False

    @property
    def encoding(self):
        return getattr(self._stream, "encoding", "utf-8")

    def fileno(self):
        # Pyomo's tee looks for a real file descriptor. Forward it so solver
        # output still works; if the underlying stream has none, let the
        # AttributeError propagate exactly as it would without the mirror.
        return self._stream.fileno()


_active: ConsoleCapture | None = None


def start_capture():
    """Install the mirror. Returns the object, or None if it was already on."""
    global _active
    if _active is not None:
        return None
    _active = ConsoleCapture(sys.stdout)
    sys.stdout = _active
    return _active


def stop_capture() -> str:
    """Remove the mirror and return everything that was printed."""
    global _active
    if _active is None:
        return ""
    text = _active.buffer.getvalue()
    # Only restore if nothing else has taken over in the meantime -- the
    # orchestrator swaps stdout for its own reasons and must win.
    if sys.stdout is _active:
        sys.stdout = _active._stream
    _active = None
    return text


# ==============================================================================
#  RUN FOLDER
# ==============================================================================
def make_run_dir(output_config) -> Path | None:
    """
    Create (and return) the folder for this run, or None when file output is off.

    run_tag = None gives a UTC timestamp, which sorts chronologically and never
    collides. A tag is better when a run belongs to a named experiment
    ("tick_on", "epsilon_233") -- the folder name then says what the run WAS,
    not only when it happened.
    """
    if not getattr(output_config, "report_file", False):
        return None

    root = Path(getattr(output_config, "output_dir", "results") or "results")
    tag  = getattr(output_config, "run_tag", None)
    if not tag:
        tag = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")

    run_dir = root / str(tag)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


# ==============================================================================
#  HTML
# ==============================================================================
_HTML = """<!DOCTYPE html>
<meta charset="utf-8">
<title>VPP run &mdash; {tag}</title>
<style>
  body {{ background:#fbfbfa; color:#141413; margin:0; padding:2rem 2.5rem;
          font-family:"IBM Plex Sans",system-ui,sans-serif; }}
  h1   {{ font-family:"EB Garamond",Georgia,serif; font-weight:600;
          font-size:1.6rem; margin:0 0 .25rem; color:#1a365d; }}
  .sub {{ color:#6b6b68; font-size:.85rem; margin-bottom:1.75rem; }}
  pre  {{ background:#fff; border:1px solid #e8e8e6; border-radius:6px;
          padding:1.25rem 1.5rem; overflow-x:auto; line-height:1.45;
          font-family:"IBM Plex Mono",ui-monospace,monospace; font-size:.8rem; }}
</style>
<h1>VPP Rolling Horizon &mdash; run report</h1>
<div class="sub">{tag} &middot; generated {stamp}</div>
<pre>{body}</pre>
"""


def write_html_report(run_dir: Path, console_text: str) -> Path:
    """The console report, verbatim, in a file that survives the session."""
    import html
    path = run_dir / "report.html"
    path.write_text(
        _HTML.format(
            tag   = run_dir.name,
            stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            body  = html.escape(console_text or "(no console output captured)")),
        encoding="utf-8")
    return path


# ==============================================================================
#  SMALL NUMERIC HELPERS
# ==============================================================================
def _f(x, default=np.nan) -> float:
    """float() that never raises and never returns None or an infinity."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def _sum(series) -> float:
    """Sum that treats an empty or missing selection as 0.0 rather than NaN."""
    if series is None or len(series) == 0:
        return 0.0
    return float(pd.to_numeric(pd.Series(series), errors="coerce")
                 .fillna(0.0).sum())


def _wavg(values, weights) -> float:
    """
    Weight-average, ignoring rows where either side is missing or the weight is
    non-positive. Returns NaN rather than 0.0 when nothing is left: a price that
    was never achieved is unknown, not zero, and a chart must show a gap there
    instead of a bar at the origin.
    """
    if values is None or weights is None:
        return np.nan
    v = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(float)
    w = pd.to_numeric(pd.Series(list(weights)), errors="coerce").to_numpy(float)
    n = min(v.size, w.size)
    if n == 0:
        return np.nan
    v, w = v[:n], w[:n]
    m = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not m.any() or float(w[m].sum()) <= 0.0:
        return np.nan
    return float(np.sum(v[m] * w[m]) / np.sum(w[m]))


def _nz(v: float) -> float:
    """
    Collapse negative zero. -_sum(empty) is -0.0, which Excel renders as
    "-0.00" in a Buy column and reads as a tiny negative cost that is not there.
    """
    return 0.0 if v == 0 else v


def _div(num, den, scale=1.0) -> float:
    """num/den*scale, NaN on a zero or missing denominator."""
    n, d = _f(num), _f(den)
    if not np.isfinite(n) or not np.isfinite(d) or abs(d) < 1e-12:
        return np.nan
    return n / d * scale


def _season_of_month_label(label) -> str:
    """
    "2024-09" -> "2024-SON". Same convention as kpi_report._season_label:
    December belongs to the FOLLOWING year's winter, so a DJF row is never split
    across two calendar years. Derived from the label rather than from a
    timestamp so the seasonal tables can be built by aggregating the monthly
    table -- each month lies in exactly one season, which makes the aggregation
    exact for every additive quantity.
    """
    try:
        year, month = int(str(label)[:4]), int(str(label)[5:7])
        season = _SEASON_OF_MONTH[month]
    except (ValueError, IndexError, KeyError):
        return "unknown"
    return "%d-%s" % (year + (1 if month == 12 else 0), season)


def _period_positions(periods_frame, n_t: int) -> dict:
    """
    Reconstruct, for each period label, the slice of the 0..n_t-1 step axis it
    covers -- WITHOUT needing the timestamps.

    A run is one contiguous stretch of time and kpi_report sorts its period frame
    by label, which is chronological for "YYYY-MM" and for "YYYY-Www". So the
    periods tile the step axis in order and the k-th period starts where the
    (k-1)-th ended. That is checked, not assumed: if the step counts do not add
    up to n_t the function returns {} and every metric that depends on it is
    reported as missing rather than as a wrong number.

    This is what lets reporting.py compute per-period quantities that kpi_report
    does not carry (battery throughput, cycles, the no-battery self-consumption
    reference) without changing the orchestrator's call signature.
    """
    if (periods_frame is None or getattr(periods_frame, "empty", True)
            or "n_steps" not in periods_frame or "period" not in periods_frame):
        return {}
    counts = [int(v) for v in periods_frame["n_steps"].tolist()]
    labels = list(periods_frame["period"])
    if sum(counts) != int(n_t):
        return {}
    out, start = {}, 0
    for label, n in zip(labels, counts):
        out[label] = slice(start, start + n)
        start += n
    return out


# ==============================================================================
#  MARKET AGGREGATION  (per period x market, sides folded together)
# ==============================================================================
def market_by_period(steps, blocks) -> pd.DataFrame:
    """
    Fold kpi_report's per-SIDE rows into one row per period x market.

    kpi_report reports DAM/sell and DAM/buy separately, which is right for
    auditing and wrong for a results table: the thesis speaks of "the day-ahead
    market", and the reader wants the net alongside both gross legs. This is the
    only aggregation step in the module, and every rule it applies is stated here
    so it can be quoted in the methodology.

    MONEY
        sell_eur    sum of revenue_eur over every side that is not a purchase:
                    DAM sell, IDM sell, aFRR energy UP, and every reserve
                    capacity remuneration.
        buy_eur     sum of -revenue_eur over the purchase sides, i.e. a positive
                    number = money paid out. The purchase sides are DAM buy,
                    IDM buy and aFRR energy DOWN -- see BUY_SIDES_BY_MARKET.
                    A NEGATIVE buy_eur is not an error: it means the fleet was
                    paid to absorb, which happens on DAM/IDM at negative prices
                    and on aFRR down at a negative down price.
        revenue_eur sell_eur - buy_eur, identically the sum of revenue_eur over
                    all sides. This is the figure that reconciles to the
                    orchestrator's market_revenue_net.

    VOLUME
        energy_kwh      step products only: sell + buy, i.e. THROUGHPUT, not net.
                        A day that sells 100 kWh and buys 100 kWh traded 200 kWh
                        and moved 0 kWh; both facts are reported, the second as
                        energy_net_kwh.
        capacity_mwh    block products only: reserved MW integrated over time.
                        Never added to an energy column.

    PRICE
        vwap_sell/buy   volume-weighted across the sides of that leg, using each
                        side's own energy as the weight. Identical to computing
                        it from the per-step arrays, because both are the same
                        weighted mean regrouped.
        market_avg      the benchmark, weighted by traded volume across sides.
                        For DAM/IDM both sides share one price series so the
                        weighting is inert; for aFRR energy, up and down have
                        genuinely different benchmarks and the weight decides
                        which dominates. The per-side values are on the detail
                        sheet, untouched.

    ACTIVITY
        dispatch_pct    step products: active steps / AVAILABLE steps. Sides that
                        share an availability rule (DAM sell and DAM buy are both
                        "all steps", and are mutually exclusive by the direction
                        constraint) count that availability ONCE; sides with
                        different gates (aFRR energy up under gamma_up, down
                        under gamma_down) are two separate products and their
                        availabilities add. Anything else either halves the
                        day-ahead figure or invents activation windows that never
                        happened.
                        block products: blocks won / blocks available.
    """
    rows = []
    steps  = steps  if steps  is not None else pd.DataFrame()
    blocks = blocks if blocks is not None else pd.DataFrame()

    for label, key, family in MARKET_ROWS:
        src = steps if family == "step" else blocks
        if src is None or src.empty or "market" not in src.columns:
            continue
        sub = src[src["market"] == key]
        if sub.empty:
            continue

        for period, grp in sub.groupby("period", sort=False):
            is_buy = grp["side"].isin(buy_sides_for(key))
            sell_rows, buy_rows = grp[~is_buy], grp[is_buy]

            sell_eur = _nz(_sum(sell_rows["revenue_eur"]))
            buy_eur  = _nz(-_sum(buy_rows["revenue_eur"]))
            net_eur  = _nz(sell_eur - buy_eur)

            row = {
                "period"     : period,
                "market"     : label,
                "market_key" : key,
                "family"     : family,
                "sell_eur"   : sell_eur,
                "buy_eur"    : buy_eur,
                "revenue_eur": net_eur,
                "capture_definition": (str(grp["capture_definition"].iloc[0])
                                       if "capture_definition" in grp else ""),
            }

            if family == "step":
                e_sell = _sum(sell_rows["energy_kwh"])
                e_buy  = _sum(buy_rows["energy_kwh"])
                #   One shared denominator when every side is gated the same way,
                #   otherwise the sum over genuinely distinct products.
                gates = set(zip(grp.get("availability", pd.Series(dtype=object)),
                                grp.get("steps_available", pd.Series(dtype=float))))
                avail  = (_f(grp["steps_available"].iloc[0], 0.0) if len(gates) <= 1
                          else _sum(grp["steps_available"]))
                active = _sum(grp["steps_active"])
                row.update({
                    "energy_kwh"      : e_sell + e_buy,
                    "energy_sell_kwh" : e_sell,
                    "energy_buy_kwh"  : e_buy,
                    "energy_net_kwh"  : e_sell - e_buy,
                    "capacity_mwh"    : np.nan,
                    "steps_active"    : active,
                    "steps_available" : avail,
                    "dispatch_pct"    : _div(active, avail, 100.0),
                    "blocks_won"      : np.nan,
                    "blocks_available": np.nan,
                    "blocks_split"    : np.nan,
                    "max_position_kw" : _f(grp["max_position_kw"].max(), 0.0),
                    "vwap_sell"    : _wavg(sell_rows.get("vwap_eur_per_mwh"),
                                           sell_rows.get("energy_kwh")),
                    "vwap_buy"     : _wavg(buy_rows.get("vwap_eur_per_mwh"),
                                           buy_rows.get("energy_kwh")),
                    "market_avg"   : _wavg(grp.get("market_avg_eur_per_mwh"),
                                           grp.get("energy_kwh")),
                    "capture_sell" : _wavg(sell_rows.get("capture_pct"),
                                           sell_rows.get("energy_kwh")),
                    "capture_buy"  : _wavg(buy_rows.get("capture_pct"),
                                           buy_rows.get("energy_kwh")),
                    "best_sell_price": (_f(sell_rows["best_price_eur_per_mwh"].max())
                                        if not sell_rows.empty else np.nan),
                    "best_buy_price" : (_f(buy_rows["best_price_eur_per_mwh"].min())
                                        if not buy_rows.empty else np.nan),
                    "price_unit"  : "EUR/MWh",
                    "unit_value"  : _div(net_eur, (e_sell + e_buy) / 1000.0),
                })
            else:
                cap = _sum(grp["capacity_mwh"])
                won, av = _sum(grp["blocks_won"]), _sum(grp["blocks_available"])
                row.update({
                    "energy_kwh"      : np.nan,
                    "energy_sell_kwh" : np.nan,
                    "energy_buy_kwh"  : np.nan,
                    "energy_net_kwh"  : np.nan,
                    "capacity_mwh"    : cap,
                    "steps_active"    : np.nan,
                    "steps_available" : np.nan,
                    "dispatch_pct"    : _div(won, av, 100.0),
                    "blocks_won"      : won,
                    "blocks_available": av,
                    "blocks_split"    : _sum(grp.get("blocks_split")),
                    "max_position_kw" : 1000.0 * _f(grp["max_awarded_mw"].max(), 0.0),
                    "vwap_sell"    : _wavg(grp.get("vw_price"),
                                           grp.get("capacity_mwh")),
                    "vwap_buy"     : np.nan,
                    "market_avg"   : _wavg(grp.get("market_avg_price"),
                                           grp.get("capacity_mwh")),
                    "capture_sell" : _wavg(grp.get("capture_pct"),
                                           grp.get("capacity_mwh")),
                    "capture_buy"  : np.nan,
                    "best_sell_price": _f(grp["best_price"].max()),
                    "best_buy_price" : np.nan,
                    "price_unit"  : (str(grp["price_unit"].iloc[0])
                                     if "price_unit" in grp else ""),
                    "unit_value"  : _div(net_eur, cap),
                })
            rows.append(row)

    return pd.DataFrame(rows)


# ==============================================================================
#  SHEET -- OVERALL MARKET RESULTS
# ==============================================================================
#   Columns A..L are exactly the ones specified for the thesis layout, in that
#   order. Everything from M onwards is added here, because a results chapter
#   that quotes a revenue without the volume, the benchmark and the sample size
#   behind it cannot be defended.
MARKET_OVERALL_COLS = [
    "Market",                                    # A
    "Buy [" + EUR + "]",                         # B
    "Sell [" + EUR + "]",                        # C
    "Revenue [" + EUR + "]",                     # D
    "Dispatch [%]",                              # E
    "Market average [" + EUR + "/MWh]",          # F
    "VW average buy price [" + EUR + "/MWh]",    # G
    "VW average sell price [" + EUR + "/MWh]",   # H
    "Capture rate [%]",                          # I
    "Best price achieved [" + EUR + "/MWh]",     # J
    "Energy (DAM/IDM) [kWh]",                    # K
    "Capacity-hours [" + MWH + "]",              # L
    # -- added -----------------------------------------------------------------
    "Revenue share [%]",
    "Revenue [" + EUR + "/day]",
    "Revenue [" + EUR + "/apartment]",
    "Unit value [" + EUR + "/MWh]",
    "Energy sold [kWh]",
    "Energy bought [kWh]",
    "Net energy [kWh]",
    "Steps active",
    "Steps available",
    "Blocks won",
    "Blocks available",
    "Blocks split",
    "Max position [kW]",
    "Capture rate buy [%]",
    "Best buy price [" + EUR + "/MWh]",
    "Price unit",
    "Capture definition",
]


def build_market_overall(run_market, *, days, apartments) -> pd.DataFrame:
    """
    The headline market table: one row per ACTIVE market, one TOTAL row.

    `days` normalises revenue so that a three-week study and a full year can sit
    in the same table without the reader mentally rescaling; `apartments` divides
    the fleet total by the dwellings of the RESIDENTIAL sites, which is a
    division and not an attribution (see kpi_report).

    A market that is switched off produces NO ROW rather than a row of zeros.
    "0.00 EUR" invites the reader to conclude the fleet chose not to trade there,
    which is a different statement from "not modelled" -- and with the fleet
    sitting below the 1 MW reserve lot size, the difference between the two is
    itself one of the findings.
    """
    rows = []
    if run_market is None or run_market.empty:
        return pd.DataFrame(columns=MARKET_OVERALL_COLS)

    total_rev = _sum(run_market.get("revenue_eur"))
    for label, _key, _family in MARKET_ROWS:
        sub = run_market[run_market["market"] == label]
        if sub.empty:
            continue
        r = sub.iloc[0]
        rows.append({
            "Market"                                  : label,
            "Buy [" + EUR + "]"                       : _f(r["buy_eur"], 0.0),
            "Sell [" + EUR + "]"                      : _f(r["sell_eur"], 0.0),
            "Revenue [" + EUR + "]"                   : _f(r["revenue_eur"], 0.0),
            "Dispatch [%]"                            : _f(r["dispatch_pct"]),
            "Market average [" + EUR + "/MWh]"        : _f(r["market_avg"]),
            "VW average buy price [" + EUR + "/MWh]"  : _f(r["vwap_buy"]),
            "VW average sell price [" + EUR + "/MWh]" : _f(r["vwap_sell"]),
            "Capture rate [%]"                        : _f(r["capture_sell"]),
            "Best price achieved [" + EUR + "/MWh]"   : _f(r["best_sell_price"]),
            "Energy (DAM/IDM) [kWh]"                  : _f(r["energy_kwh"]),
            "Capacity-hours [" + MWH + "]"            : _f(r["capacity_mwh"]),
            "Revenue share [%]"          : _div(r["revenue_eur"], total_rev, 100.0),
            "Revenue [" + EUR + "/day]"  : _div(r["revenue_eur"], days),
            "Revenue [" + EUR + "/apartment]": _div(r["revenue_eur"], apartments),
            "Unit value [" + EUR + "/MWh]": _f(r["unit_value"]),
            "Energy sold [kWh]"          : _f(r["energy_sell_kwh"]),
            "Energy bought [kWh]"        : _f(r["energy_buy_kwh"]),
            "Net energy [kWh]"           : _f(r["energy_net_kwh"]),
            "Steps active"               : _f(r["steps_active"]),
            "Steps available"            : _f(r["steps_available"]),
            "Blocks won"                 : _f(r["blocks_won"]),
            "Blocks available"           : _f(r["blocks_available"]),
            "Blocks split"               : _f(r["blocks_split"]),
            "Max position [kW]"          : _f(r["max_position_kw"]),
            "Capture rate buy [%]"       : _f(r["capture_buy"]),
            "Best buy price [" + EUR + "/MWh]": _f(r["best_buy_price"]),
            "Price unit"                 : r.get("price_unit", ""),
            "Capture definition"         : r.get("capture_definition", ""),
        })

    df = pd.DataFrame(rows, columns=MARKET_OVERALL_COLS)
    if df.empty:
        return df

    #   TOTAL row. Only additive quantities are summed. A mean price or a capture
    #   rate across markets with different products, different units and
    #   different benchmarks would be a number with no referent, so those cells
    #   stay empty. Energy and capacity-hours are summed within their own column
    #   and never across the two.
    total = {c: np.nan for c in MARKET_OVERALL_COLS}
    total["Market"] = "TOTAL"
    for c in ("Buy [" + EUR + "]", "Sell [" + EUR + "]", "Revenue [" + EUR + "]",
              "Energy (DAM/IDM) [kWh]", "Capacity-hours [" + MWH + "]",
              "Revenue share [%]", "Revenue [" + EUR + "/day]",
              "Revenue [" + EUR + "/apartment]", "Energy sold [kWh]",
              "Energy bought [kWh]", "Net energy [kWh]", "Steps active",
              "Blocks won", "Blocks available", "Blocks split"):
        #   An all-empty column stays empty. A market family that was not
        #   modelled at all must not acquire a "0.0" total that reads as a
        #   result -- see the note on blank cells in the definitions sheet.
        total[c] = np.nan if df[c].isna().all() else _sum(df[c])
    total["Price unit"] = ""
    total["Capture definition"] = ""
    return pd.concat([df, pd.DataFrame([total])], ignore_index=True)


# ==============================================================================
#  SHEETS -- MONTHLY / WEEKLY MARKET RESULTS
# ==============================================================================
def build_market_periodic(per_market, periods, vpp, *, tag) -> pd.DataFrame:
    """
    One row per period, markets as columns.

    The leading columns are the ones the thesis layout asks for -- period,
    revenue, energy per energy market, capacity-hours per reserve market --
    because that is the block a bar chart is built from. The revenue is then
    decomposed per market, and the period's coverage and day count follow
    immediately: a partial first or last week otherwise reads as a collapse in
    performance rather than as five days instead of seven.

    `tag` is "month" or "week"; it names the label column and decides whether an
    integer week number is emitted, because an ISO label like "2024-W36" does not
    sort as a number on a chart axis and the thesis figures use 1..52.
    """
    if periods is None or periods.empty:
        return pd.DataFrame()

    label_col = {"month": "Month", "week": "Week"}.get(tag, "Period")
    pm = per_market if per_market is not None else pd.DataFrame()

    def pick(period, market, col, default=np.nan):
        if pm.empty:
            return default
        sub = pm[(pm["period"] == period) & (pm["market"] == market)]
        return _f(sub.iloc[0][col], default) if not sub.empty else default

    rows = []
    for _, p in periods.iterrows():
        period = p["period"]
        vrow = (vpp[vpp["period"] == period]
                if vpp is not None and not vpp.empty else pd.DataFrame())
        days = _f(p.get("days"))

        rev_by = {m: pick(period, m, "revenue_eur", 0.0) for m, _k, _x in MARKET_ROWS}
        revenue = float(sum(rev_by.values()))

        row = {
            label_col                              : period,
            "Season"                               : p.get("season",
                                                      _season_of_month_label(period)),
            "Days"                                 : days,
            "Coverage"                             : _f(p.get("coverage")),
            "Partial period"                       : bool(p.get("partial", False)),
            "Revenue [" + EUR + "]"                : revenue,
            "Energy (DAM) [kWh]"                   : pick(period, "DAM", "energy_kwh", 0.0),
            "Energy (IDM) [kWh]"                   : pick(period, "IDM", "energy_kwh", 0.0),
            "Energy (aFRR) [kWh]"                  : pick(period, "aFRR (Ene)", "energy_kwh", 0.0),
            "Energy (Imbalance) [kWh]"             : pick(period, "Imbalance", "energy_kwh", 0.0),
            "Capacity hours (FCR) [" + MWH + "]"   : pick(period, "FCR", "capacity_mwh", 0.0),
            "Capacity hours (aFRR) [" + MWH + "]"  : pick(period, "aFRR (Cap)", "capacity_mwh", 0.0),
            # -- added ---------------------------------------------------------
            "FCR [" + EUR + "]"                    : rev_by.get("FCR", 0.0),
            "aFRR capacity [" + EUR + "]"          : rev_by.get("aFRR (Cap)", 0.0),
            "aFRR energy [" + EUR + "]"            : rev_by.get("aFRR (Ene)", 0.0),
            "DAM [" + EUR + "]"                    : rev_by.get("DAM", 0.0),
            "IDM [" + EUR + "]"                    : rev_by.get("IDM", 0.0),
            "Imbalance [" + EUR + "]"              : rev_by.get("Imbalance", 0.0),
            "Revenue [" + EUR + "/day]"            : _div(revenue, days),
            "DAM sell VWAP [" + EUR + "/MWh]"      : pick(period, "DAM", "vwap_sell"),
            "DAM market avg [" + EUR + "/MWh]"     : pick(period, "DAM", "market_avg"),
            "DAM capture [%]"                      : pick(period, "DAM", "capture_sell"),
            "IDM sell VWAP [" + EUR + "/MWh]"      : pick(period, "IDM", "vwap_sell"),
            "IDM market avg [" + EUR + "/MWh]"     : pick(period, "IDM", "market_avg"),
            "IDM capture [%]"                      : pick(period, "IDM", "capture_sell"),
            "DAM dispatch [%]"                     : pick(period, "DAM", "dispatch_pct"),
            "IDM dispatch [%]"                     : pick(period, "IDM", "dispatch_pct"),
            "Imbalance surplus VWAP [" + EUR + "/MWh]" : pick(period, "Imbalance", "vwap_sell"),
            "Imbalance shortage VWAP [" + EUR + "/MWh]": pick(period, "Imbalance", "vwap_buy"),
            "Imbalance open ISPs [%]"              : pick(period, "Imbalance", "dispatch_pct"),
            "FCR blocks won"                       : pick(period, "FCR", "blocks_won", 0.0),
            "FCR blocks available"                 : pick(period, "FCR", "blocks_available", 0.0),
            "aFRR blocks won"                      : pick(period, "aFRR (Cap)", "blocks_won", 0.0),
            "aFRR blocks available"                : pick(period, "aFRR (Cap)", "blocks_available", 0.0),
            "Tenant savings [" + EUR + "]"         : (_f(vrow.iloc[0]["tenant_savings_eur"], 0.0)
                                                      if not vrow.empty else np.nan),
            "Total benefit [" + EUR + "]"          : (_f(vrow.iloc[0]["total_benefit_eur"], 0.0)
                                                      if not vrow.empty else np.nan),
            "Market [" + EUR + "/apartment]"       : (_f(vrow.iloc[0]["market_eur_per_apartment"])
                                                      if not vrow.empty else np.nan),
        }
        if tag == "week":
            try:
                row["Week no."] = int(str(period).split("W")[-1])
            except (ValueError, IndexError):
                row["Week no."] = np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if tag == "week":
        cols = list(df.columns)
        cols.insert(1, cols.pop(cols.index("Week no.")))
        df = df[cols]
    return df


def build_market_seasonal(month_df) -> pd.DataFrame:
    """
    Seasons, by aggregating the MONTHLY table.

    Exact for every additive quantity, because each calendar month lies in
    exactly one meteorological season under the DJF convention -- so no
    re-derivation from the step arrays is needed and the seasonal row cannot
    drift from the monthly rows above it.

    Prices and capture rates are NOT carried over: a season average of monthly
    VWAPs is not the seasonal VWAP unless it is re-weighted, and the honest
    re-weighting (revenue over volume) is reported instead as the unit value.

    Seasonality is the axis the thesis needs most and the one a whole-run scalar
    cannot show at all: a fleet earns in a January week what it cannot earn in a
    June week, and the difference is a property of the price series, not of the
    model.
    """
    if month_df is None or month_df.empty or "Season" not in month_df.columns:
        return pd.DataFrame()

    add = ["Days", "Revenue [" + EUR + "]", "Energy (DAM) [kWh]",
           "Energy (IDM) [kWh]", "Energy (aFRR) [kWh]",
           "Capacity hours (FCR) [" + MWH + "]",
           "Capacity hours (aFRR) [" + MWH + "]",
           "FCR [" + EUR + "]", "aFRR capacity [" + EUR + "]",
           "aFRR energy [" + EUR + "]", "DAM [" + EUR + "]", "IDM [" + EUR + "]",
           "Imbalance [" + EUR + "]", "Energy (Imbalance) [kWh]",
           "Tenant savings [" + EUR + "]", "Total benefit [" + EUR + "]"]
    have = [c for c in add if c in month_df.columns]
    grouped = month_df.groupby("Season", sort=True)
    out = grouped[have].sum().reset_index()
    out.insert(1, "Season name",
               out["Season"].astype(str).str.split("-").str[-1].map(_SEASON_NAME))
    out.insert(2, "Months", grouped.size().to_numpy())
    out["Revenue [" + EUR + "/day]"] = [
        _div(r, d) for r, d in zip(out.get("Revenue [" + EUR + "]", []),
                                   out.get("Days", []))]
    if all(c in out.columns for c in ("DAM [" + EUR + "]", "IDM [" + EUR + "]",
                                      "Energy (DAM) [kWh]", "Energy (IDM) [kWh]")):
        out["Unit value DAM+IDM [" + EUR + "/MWh]"] = [
            _div(a + b, (c + d) / 1000.0)
            for a, b, c, d in zip(out["DAM [" + EUR + "]"], out["IDM [" + EUR + "]"],
                                  out["Energy (DAM) [kWh]"], out["Energy (IDM) [kWh]"])]
    return out


def build_market_detail(kpi) -> pd.DataFrame:
    """
    Every per-side row kpi_report produced, at every resolution, in one long
    table with a `resolution` column.

    This is the audit trail behind the folded market tables: the sell leg, the
    buy leg, the gate that defined availability, the benchmark, the capture
    definition -- exactly as computed, with no aggregation applied. When a number
    on the Overall sheet is questioned, this is the sheet that answers it.
    """
    parts = []
    for tag in ("run", "season", "month", "week", "day"):
        group = kpi.get(tag) if kpi else None
        if not group:
            continue
        for name in ("market_blocks", "market_steps"):
            frame = group.get(name)
            if frame is None or getattr(frame, "empty", True):
                continue
            f = frame.copy()
            f.insert(0, "resolution", tag)
            parts.append(f)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True, sort=False)
    front = [c for c in ("resolution", "period", "market", "side", "kind")
             if c in out.columns]
    return out[front + [c for c in out.columns if c not in front]]


# ==============================================================================
#  BATTERY / SITE EXTRAS  (derived here, from arrays kpi_report does not carry)
# ==============================================================================
def build_battery_table(site_results, positions, dt) -> pd.DataFrame:
    """
    Throughput, cycling, SoC statistics and the NO-BATTERY self-consumption
    reference, per site per period.

    WHY THESE LIVE HERE AND NOT IN kpi_report
    kpi_report is the metric authority for everything the console, the workbook
    and the thesis share. The families below are reporting-only derivations from
    arrays the orchestrator already returns, so putting them here leaves
    kpi_report's tested surface untouched:

      throughput      charge and discharge energy at the battery terminals, split
                      into the LOCAL and the MARKET part. That split is the wear
                      attribution the two-ledger accounting rests on: the housing
                      company's market revenue is earned with cycles on an asset
                      the tenants also depend on.
      equivalent full cycles
                      discharged energy / USABLE capacity, usable capacity being
                      capacity_kwh * (soc_max - soc_min). Measured against the
                      usable window rather than the nameplate because that is the
                      energy the model is allowed to move; the nameplate figure
                      would understate cycling by 1/(soc_max - soc_min) and stays
                      recoverable from the column beside it.
      SoC statistics  mean, min, max as a fraction of nameplate capacity, plus
                      how much of the permitted window was actually used. A fleet
                      that never leaves 45-55 % is not being worked; a fleet
                      pinned at soc_min is starved. Neither is visible in a EUR.
      baseline SCR / SSR
                      self-consumption and self-sufficiency WITHOUT a battery,
                      from the same pv/load arrays:
                          SCR_0 = 1 - sum(max(PV-load,0)) / sum(PV)
                          SSR_0 = 1 - sum(max(load-PV,0)) / sum(load)
                      kpi_report's SCR answers "how much PV was used locally".
                      Only the DIFFERENCE against these answers "how much of that
                      the battery caused", which is the question the case study
                      actually asks.
      cycles per day  normalised so a week and a year compare, and so the
                      configured max_cycles_per_day can be checked against what
                      the schedule really did.

    Returns an empty frame when the period positions could not be reconstructed
    (see _period_positions) -- a missing sheet is recoverable, a wrong one is not.
    """
    if not positions or not site_results:
        return pd.DataFrame()

    rows = []
    for res in site_results:
        bat  = res.get("battery_config")
        cap  = _f(getattr(bat, "capacity_kwh", np.nan))
        smin = _f(getattr(bat, "soc_min", 0.0), 0.0)
        smax = _f(getattr(bat, "soc_max", 1.0), 1.0)
        usable = cap * max(smax - smin, 1e-9) if np.isfinite(cap) else np.nan

        def arr(key):
            v = res.get(key)
            return None if v is None else np.asarray(v, dtype=float).ravel()

        p_in, p_out   = arr("p_in"), arr("p_out")
        p_in_m, p_out_m = arr("p_in_market"), arr("p_out_market")
        e_traj        = arr("e_traj")
        pv            = arr("pv")
        #   Baseline SCR/SSR describe the site WITHOUT a battery, so they are
        #   built from the metered tenant load. Using the physical series would
        #   put the battery's own standby draw into a no-battery ratio, and at
        #   a PV-only stairwell that draw is the whole of it. Falls back to
        #   "load" for an older result payload.
        load          = arr("load_metered")
        if load is None:
            load = arr("load")

        for label, sl in positions.items():
            def s(a):
                return 0.0 if a is None else float(np.sum(a[sl]) * dt)

            ch,   dis   = s(p_in),   s(p_out)
            ch_m, dis_m = s(p_in_m), s(p_out_m)
            n_steps = sl.stop - sl.start
            days = n_steps * dt / 24.0

            soc = None
            if e_traj is not None and np.isfinite(cap) and cap > 0:
                #   e_traj holds n_t+1 entries (the closing level of the last
                #   step). Slice the OPENING levels so the array lines up with
                #   the step axis every other column uses.
                soc = e_traj[:-1][sl] / cap if e_traj.size > sl.stop else None

            if pv is not None and load is not None:
                pv_p, ld_p = pv[sl], load[sl]
                base_net = ld_p - pv_p
                pv_gen  = float(np.sum(pv_p) * dt)
                ld_tot  = float(np.sum(ld_p) * dt)
                base_exp = float(np.sum(np.maximum(-base_net, 0.0)) * dt)
                base_imp = float(np.sum(np.maximum(base_net, 0.0)) * dt)
                scr0 = _div(pv_gen - base_exp, pv_gen)
                ssr0 = _div(ld_tot - base_imp, ld_tot)
            else:
                pv_gen = ld_tot = np.nan
                scr0 = ssr0 = np.nan

            rows.append({
                "period": label,
                "site"  : res.get("name"),
                "Days"  : days,
                "Nameplate capacity [kWh]"      : cap,
                "Usable capacity [kWh]"         : usable,
                "Charged [kWh]"                 : ch,
                "Discharged [kWh]"              : dis,
                "Charged from market [kWh]"     : ch_m,
                "Discharged to market [kWh]"    : dis_m,
                "Market share of charge [%]"    : _div(ch_m, ch, 100.0),
                "Market share of discharge [%]" : _div(dis_m, dis, 100.0),
                "Equivalent full cycles"        : _div(dis, usable),
                "Cycles per day"                : _div(_div(dis, usable), days),
                "Mean SoC"    : float(np.mean(soc)) if soc is not None and soc.size else np.nan,
                "Min SoC"     : float(np.min(soc))  if soc is not None and soc.size else np.nan,
                "Max SoC"     : float(np.max(soc))  if soc is not None and soc.size else np.nan,
                "SoC window used [%]": (100.0 * float(np.max(soc) - np.min(soc))
                                        / max(smax - smin, 1e-9)
                                        if soc is not None and soc.size else np.nan),
                "Baseline SCR": scr0,
                "Baseline SSR": ssr0,
                "PV generated [kWh]": pv_gen,
                "Load [kWh]"        : ld_tot,
            })
    return pd.DataFrame(rows)


def build_degradation_table(site_results, positions, dt) -> pd.DataFrame:
    """
    Wear cost per site per period, split by degradation mode.

    Reads the fields orchestrator.py writes onto each site_results entry
    (cost_degradation, degradation_flat_part, degradation_depth_part,
    mean_cycle_depth, depth_alignment, ...) — see the per-site loop right
    after final_result_local_l1 is built. Nothing here is re-derived from the
    dispatch arrays; a wrong number here is a wrong number there too, which is
    the point: this sheet and the console "WEAR" block can never disagree.

    TWO DIFFERENT "mean depth" figures live on this sheet, deliberately kept
    apart rather than reconciled into one:

      "Mean cycle depth [frac]"        the BILLING figure — mean of the once-
                                        per-sub_period_h block depths
                                        (degradation.cost_from_trajectory),
                                        the quantity degradation cost is
                                        actually computed from. RUN-TOTAL only
                                        (see PERIOD SCOPING below).
      "Mean run depth [frac]
       (diagnostic)"                   mean of run_cycle_depth: total absolute
                                        SoC movement over each uninterrupted
                                        dispatch run, held across that run and
                                        0 on idle steps. This is what the
                                        plots.py wear panel shows. It counts
                                        BOTH legs of a charge/discharge pair
                                        inside one run, where the billing
                                        measure takes max−min over a fixed
                                        block and counts one — so the two are
                                        not comparable in either direction and
                                        neither is "more correct"; they answer
                                        different questions. It scopes
                                        correctly PER PERIOD (a plain per-step
                                        array, same as throughput), unlike the
                                        billing mean.

    PERIOD SCOPING. cost_degradation and its Wöhler split (and the BILLING
    mean depth) are RUN-TOTAL figures (see cost_from_trajectory in
    degradation.py — the depth term needs the whole stitched trajectory, not
    a slice of it, so it is not meaningful to compute per month). What DOES
    scope correctly per period is throughput (p_in/p_out, summed over the
    slice like every other column in build_battery_table) and the diagnostic
    mean depth above, so the "Wöhler premium" per period below is an
    APPROXIMATION: run-total premium applied to that period's flat-equivalent
    share of throughput, not a re-solved per-period split. Flagged in the
    column name rather than silently offered as exact.

    mode == "none" sites still get a row (throughput and flat-equivalent are
    still meaningful reference numbers), with actual cost columns at 0 and
    'flat-equivalent' still populated (the answer to "what WOULD it have
    cost, had the wear term been on"). The diagnostic mean depth is populated
    for every site regardless of mode -- it is a property of the dispatch,
    not of how wear is priced.
    """
    if not positions or not site_results:
        return pd.DataFrame()

    rows = []
    for res in site_results:
        bat  = res.get("battery_config")
        mode = res.get("degradation_mode",
                       str(getattr(getattr(bat, "degradation", None),
                                  "mode", "linear")).lower())
        cyc  = _f(res.get("cycle_cost_eur_per_kwh",
                          getattr(bat, "cycle_cost_eur_per_kwh", np.nan)))

        # Run-total figures — see the PERIOD SCOPING note above.
        deg_total   = _f(res.get("cost_degradation"), 0.0)
        flat_total  = _f(res.get("cost_degradation_flat_ref"), 0.0)
        premium_run = _div(deg_total, flat_total, 1.0) if flat_total > 1e-9 else np.nan

        def arr(key):
            v = res.get(key)
            return None if v is None else np.asarray(v, dtype=float).ravel()

        p_in, p_out  = arr("p_in"), arr("p_out")
        depth_diag   = arr("cycle_depth_series")

        for label, sl in positions.items():
            def s(a):
                return 0.0 if a is None else float(np.sum(a[sl]) * dt)

            thr_p = s(p_in) + s(p_out)
            flat_equiv_p = cyc * thr_p if np.isfinite(cyc) else np.nan
            #   Run premium applied pro-rata to this period's throughput —
            #   see PERIOD SCOPING; exact only for the "run" period itself.
            deg_p = (flat_equiv_p * premium_run if premium_run == premium_run
                     else flat_equiv_p)

            #   Per-step array, so — unlike the billing figures above — this
            #   one is exact for every period, not just "run".
            mean_depth_diag = (float(np.mean(depth_diag[sl]))
                               if depth_diag is not None
                               and sl.stop <= depth_diag.size else np.nan)

            rows.append({
                "period": label,
                "site"  : res.get("name"),
                "Mode"  : mode,
                "Wöhler exponent k_p"    : res.get("wohler_exponent"),
                "Reference DoD"          : res.get("reference_dod"),
                "Sub-period [h]"         : res.get("sub_period_h"),
                "Throughput [kWh]"       : thr_p,
                "Flat-equivalent cost [" + EUR + "]": flat_equiv_p,
                "Degradation cost [" + EUR + "] (approx., see note)": deg_p,
                "Wöhler premium [x flat] (run-level, exact only for 'run')":
                    premium_run,
                "Mean cycle depth [frac]"      : res.get("mean_cycle_depth"),
                "Mean run depth [frac] (diagnostic)": mean_depth_diag,
                "Max cycle depth [frac]"       : res.get("max_cycle_depth"),
                "Depth/EFC alignment"          : res.get("depth_alignment"),
                "Flat part of run cost [" + EUR + "]"
                    : _f(res.get("degradation_flat_part"), np.nan),
                "Depth part of run cost [" + EUR + "]"
                    : _f(res.get("degradation_depth_part"), np.nan),
            })
    return pd.DataFrame(rows)
# ==============================================================================
#  THE PENALTY IS NOT MONEY.
#  ZETA_PEAK in optimizer.py (100 EUR per kW of overshoot per step) is a
#  numerical dominance device: it
#  is set high enough that the solver will always prefer to respect a connection
#  limit rather than pay, which is what makes a soft constraint behave like a
#  hard one while keeping the model feasible. It is not a tariff anybody
#  charges, and no euro of it ever changes hands.
#
#  Carrying it into the tenant ledger therefore mixes a virtual number into a
#  column of real euros: one violating step at 100 EUR per kW can swamp a month of
#  genuine savings and make the ledger unreadable. Since v2 it is excluded from
#  the reported ledger entirely (see build_ledger) and the limit behaviour is
#  reported as what it physically is instead: HOW OFTEN, WHEN, and BY HOW MUCH.
#
#  It still steers the optimisation. That is the point of it, and nothing here
#  changes the dispatch — only how the result is counted and presented.
_PEAK_EPS = 1e-4


def _peak_masks(pv, load, grid_import, grid_export, lim_imp, lim_exp,
                eps=_PEAK_EPS):
    """
    Per-step boolean masks and overshoot arrays for the peak limits.

    These formulas MIRROR kpi_report.count_peak_violations and
    kpi_report.compute_peak_shaving_activity exactly, because the counts derived
    from these masks must agree with the ones kpi_report puts in the period
    tables — a peak sheet that disagreed with the site table would be worse than
    no peak sheet. The regression test asserts that equality rather than
    trusting it.

    The masks exist here because kpi_report returns TOTALS, and the question
    "when did it happen" cannot be answered from a total. Two different
    evaluations are needed and they answer different questions:

      violation             the realised HOUSEHOLD flow breaches the limit. Peak
                            shaving is a local service, so this is the flow the
                            optimiser constrains and the only one whose breaches
                            are breaches of an actual rule. Market dispatch is
                            outside it.
      would-exceed          the NO-BATTERY flow (load - PV) breaches the limit.
                            The reference case, and a household quantity — which
                            is the second reason the realised flow above has to
                            be the household one: the two sit on the same node
                            and are therefore comparable.
      shaved                would have exceeded, and does not. The battery's
                            actual contribution to the peak problem.

    The physical meter flow is NOT evaluated here. It is bounded inside the
    optimiser by grid_connection_limit and reported separately by kpi_report
    under the `_physical` suffix; counting it against the peak limits on this
    sheet would report violations of a rule the model does not impose.

    Both flows are signed and the applicable limit depends on the direction of
    that step: the import limit binds a positive flow, the export limit a
    negative one. A direction switched off is passed as inf and can then never
    register an overshoot.
    """
    #   Re-derived from the net (kpi_report.net_split), so the counts on this
    #   sheet cannot disagree with kpi_report's — which apply the same split —
    #   and so a non-exclusive pair cannot breach both limits at the same step.
    #   A no-op on an exclusive pair, which is the only kind the optimiser now
    #   returns; kept because this sheet is also fed by older stored results.
    from .kpi_report import net_split as _net_split
    imp, exp = _net_split(grid_import, grid_export)
    lim_imp = _f(lim_imp, np.inf)
    lim_exp = _f(lim_exp, np.inf)
    if not np.isfinite(lim_imp):
        lim_imp = np.inf
    if not np.isfinite(lim_exp):
        lim_exp = np.inf

    #  Directional violation of the REALISED flow (kpi_report.count_peak_violations)
    imp_over = np.maximum(imp - lim_imp, 0.0)
    exp_over = np.maximum(exp - lim_exp, 0.0)

    #  Shaving activity against the no-battery reference
    #  (kpi_report.compute_peak_shaving_activity)
    base_net = np.asarray(load, dtype=float) - np.asarray(pv, dtype=float)
    act_net  = imp - exp

    def _over(net):
        lim = np.where(net >= 0.0, lim_imp, lim_exp)
        return np.maximum(np.abs(net) - lim, 0.0)

    base_over = _over(base_net)
    act_over  = _over(act_net)
    base_exc  = base_over > eps
    act_exc   = act_over  > eps

    return {
        "imp_over" : imp_over,
        "exp_over" : exp_over,
        "imp_hit"  : imp_over > eps,
        "exp_hit"  : exp_over > eps,
        "would"    : base_exc,
        "violation": act_exc,
        "shaved"   : base_exc & ~act_exc,
        "shave_kwh": np.maximum(base_over - act_over, 0.0),
        "base_over": base_over,
        "act_over" : act_over,
        #  The FLOWS themselves, not just their overshoot. An overshoot of zero
        #  says the limit held; it does not say whether the site ran at 5 kW or
        #  at 24 kW under a 24.15 kW limit, and that difference is the whole
        #  question for a transport tariff billed on the monthly maximum.
        #  Signed, so the sign gives the direction: positive is import.
        "act_net"  : act_net,
        "base_net" : base_net,
    }


def build_peak_tables(site_results, sites_run, positions_month, positions_week,
                      timestamps, dt) -> dict:
    """
    Everything about the connection limits, as counts and energies -- never as
    euros.

    Returns four frames:
      site     one row per location, whole run: the limits, how often each was
               breached, by how much, and how much of the underlying peak
               problem the battery removed.
      month    per month per site: would-exceed / shaved / still violated. This
               is the "WHEN were there the most violations" table.
      week     the same at ISO-week resolution.
      hour     hour-of-day profile over the whole fleet: at which hour of the
               day the limit is hit and at which hour the battery shaves. This
               is the table the seasonal/monthly view cannot give -- a peak
               problem is a time-of-day phenomenon first and a calendar
               phenomenon second, and the two questions need two tables.

    `timestamps` is required only for the hour profile. Without it the other
    three frames are still produced and the hour frame comes back empty, so a
    caller that has not been updated loses one table rather than the sheet.

    Everything here is measured on the HOUSEHOLD flow, because that is the flow
    the optimiser's peak constraint binds — peak shaving is a local service and
    market dispatch is outside it. The physical meter flow is reported by
    kpi_report under the `_physical` suffix and, as the difference of the two,
    in the "caused by market" columns of the local sheets.
    """
    if not site_results or sites_run is None or sites_run.empty:
        return {"site": pd.DataFrame(), "month": pd.DataFrame(),
                "week": pd.DataFrame(), "hour": pd.DataFrame()}

    limits = {}
    for _, r in sites_run.iterrows():
        limits[r.get("site")] = (_f(r.get("peak_limit_import_kw"), np.inf),
                                 _f(r.get("peak_limit_export_kw"), np.inf))

    hours = None
    if timestamps is not None and len(timestamps):
        try:
            hours = np.asarray([getattr(t, "hour", np.nan) +
                                getattr(t, "minute", 0) / 60.0
                                for t in timestamps], dtype=float)
        except Exception:
            hours = None

    site_rows, per_rows, hour_acc = [], [], {}

    for res in site_results:
        name = res.get("name")
        #   `limits` comes from the local site table, which already leaves out
        #   market-only batteries. A site missing from it has no household and
        #   therefore no peak rule to report against, so it is skipped rather
        #   than given an infinite limit and a row of zeros.
        if name not in limits:
            continue
        lim_i, lim_e = limits[name]
        #   The "would-exceed" mask is the NO-BATTERY flow, so it is built from
        #   the metered tenant load, exactly as kpi_report.site_table does. A
        #   battery-less site has no battery standby draw; feeding the physical
        #   series in here would make the two sheets disagree, which is the one
        #   thing the regression test asserts must never happen.
        pv   = res.get("pv")
        load = res.get("load_metered")
        if load is None:
            load = res.get("load")
        gi, ge = res.get("house_import"), res.get("house_export")
        if gi is None or ge is None or pv is None or load is None:
            continue
        m = _peak_masks(pv, load, gi, ge, lim_i, lim_e)
        n = len(m["violation"])
        days = n * dt / 24.0

        #  ── whole run, per site ──────────────────────────────────────────────
        n_would = int(m["would"].sum())
        n_viol  = int(m["violation"].sum())
        site_rows.append({
            "Location": name,
            "Peak limit import [kW]"      : lim_i if np.isfinite(lim_i) else np.nan,
            "Peak limit export [kW]"      : lim_e if np.isfinite(lim_e) else np.nan,
            "Import limit active"         : bool(np.isfinite(lim_i)),
            "Export limit active"         : bool(np.isfinite(lim_e)),
            "Steps in run"                : n,
            "Days"                        : days,
            # -- how often, and when it still breaks ---------------------------
            "Violating steps"             : n_viol,
            "Violating steps import"      : int(m["imp_hit"].sum()),
            "Violating steps export"      : int(m["exp_hit"].sum()),
            "Violating steps [% of run]"  : _div(n_viol, n, 100.0),
            "Violating steps per day"     : _div(n_viol, days),
            # -- by how much ---------------------------------------------------
            "Excess energy import [kWh]"  : float(m["imp_over"].sum() * dt),
            "Excess energy export [kWh]"  : float(m["exp_over"].sum() * dt),
            "Excess energy total [kWh]"   : float((m["imp_over"].sum()
                                                   + m["exp_over"].sum()) * dt),
            "Max overshoot import [kW]"   : (float(m["imp_over"].max())
                                             if m["imp_over"].size else 0.0),
            "Max overshoot export [kW]"   : (float(m["exp_over"].max())
                                             if m["exp_over"].size else 0.0),
            # -- the peak that was actually reached, not just its excess ------
            "Peak import [kW]"            : float(m["act_net"].max(initial=0.0)),
            "Peak export [kW]"            : float(-m["act_net"].min(initial=0.0)),
            "Peak import no battery [kW]" : float(m["base_net"].max(initial=0.0)),
            "Peak export no battery [kW]" : float(-m["base_net"].min(initial=0.0)),
            "Peak reduction import [kW]"  : float(m["base_net"].max(initial=0.0)
                                                  - m["act_net"].max(initial=0.0)),
            "Peak headroom import [kW]"   : ((lim_i - float(m["act_net"].max(initial=0.0)))
                                             if np.isfinite(lim_i) else np.nan),
            #  Mean over the VIOLATING steps only: the mean over a mostly
            #  compliant year is a near-zero number that says nothing about
            #  severity, while this answers "when it breaches, by how much".
            "Mean overshoot import [kW]"  : (float(m["imp_over"][m["imp_hit"]].mean())
                                             if m["imp_hit"].any() else 0.0),
            "Mean overshoot export [kW]"  : (float(m["exp_over"][m["exp_hit"]].mean())
                                             if m["exp_hit"].any() else 0.0),
            "Peak overshoot as % of limit": _div(
                float(m["imp_over"].max()) if m["imp_over"].size else 0.0,
                lim_i if np.isfinite(lim_i) else np.nan, 100.0),
            # -- what the battery did about it ---------------------------------
            "Steps over limit without battery": n_would,
            "Steps shaved"                : int(m["shaved"].sum()),
            "Steps still violating"       : n_viol,
            "Shaving success rate [%]"    : _div(int(m["shaved"].sum()), n_would, 100.0),
            #  The LARGEST single-step shave, in kW. "Energy shaved" is the
            #  area under the shaving curve and grows with duration; this is
            #  its height, i.e. how much power the battery had to take off the
            #  connection in the worst step of the run. A capacity tariff and a
            #  connection rating are both sized on the height, not the area.
            "Max shaved power [kW]"       : (float(m["shave_kwh"].max())
                                             if m["shave_kwh"].size else 0.0),
            "Energy shaved [kWh]"         : float(m["shave_kwh"].sum() * dt),
            "Residual problem [kWh]"      : float(m["act_over"].sum() * dt),
            "Problem removed [%]"         : _div(
                float(m["shave_kwh"].sum()), float(m["base_over"].sum()), 100.0),
        })

        #  ── per period ───────────────────────────────────────────────────────
        for tag, positions in (("month", positions_month), ("week", positions_week)):
            for label, sl in (positions or {}).items():
                w = m["would"][sl]
                v = m["violation"][sl]
                #  The PEAK ITSELF, alongside the overshoot. A transport tariff
                #  is billed on the highest power in the calendar month, so the
                #  monthly row of "Peak import [kW]" is the tariff basis — a
                #  figure that exists whether or not the limit was ever
                #  breached, and which an excess-only table cannot show.
                act = m["act_net"][sl]
                base = m["base_net"][sl]
                pk_imp  = float(act.max(initial=0.0)) if act.size else 0.0
                pk_exp  = float(-act.min(initial=0.0)) if act.size else 0.0
                bs_imp  = float(base.max(initial=0.0)) if base.size else 0.0
                bs_exp  = float(-base.min(initial=0.0)) if base.size else 0.0
                per_rows.append({
                    "resolution": tag, "period": label, "site": name,
                    "Steps over limit without battery": int(w.sum()),
                    "Steps shaved"          : int(m["shaved"][sl].sum()),
                    "Violating steps"       : int(v.sum()),
                    "Violating steps import": int(m["imp_hit"][sl].sum()),
                    "Violating steps export": int(m["exp_hit"][sl].sum()),
                    "Excess energy [kWh]"   : float((m["imp_over"][sl].sum()
                                                     + m["exp_over"][sl].sum()) * dt),
                    "Energy shaved [kWh]"   : float(m["shave_kwh"][sl].sum() * dt),
                    "Max shaved power [kW]" : (float(m["shave_kwh"][sl].max())
                                               if m["shave_kwh"][sl].size else 0.0),
                    "Max overshoot [kW]"    : float(max(
                        m["imp_over"][sl].max() if m["imp_over"][sl].size else 0.0,
                        m["exp_over"][sl].max() if m["exp_over"][sl].size else 0.0)),
                    # -- the peak that was actually reached ------------------
                    "Peak import [kW]"          : pk_imp,
                    "Peak export [kW]"          : pk_exp,
                    "Peak import no battery [kW]": bs_imp,
                    "Peak export no battery [kW]": bs_exp,
                    "Peak reduction import [kW]" : bs_imp - pk_imp,
                    "Peak limit import [kW]"     : (lim_i if np.isfinite(lim_i)
                                                    else np.nan),
                    "Peak headroom import [kW]"  : ((lim_i - pk_imp)
                                                    if np.isfinite(lim_i) else np.nan),
                })

        #  ── hour of day ──────────────────────────────────────────────────────
        if hours is not None and hours.size >= n:
            hh = np.floor(hours[:n]).astype(int)
            for key, mask in (("would", m["would"]), ("shaved", m["shaved"]),
                              ("violation", m["violation"])):
                counts = np.bincount(hh[mask], minlength=24)
                acc = hour_acc.setdefault(key, np.zeros(24))
                acc += counts[:24]
            e = np.bincount(hh, weights=m["shave_kwh"] * dt, minlength=24)[:24]
            hour_acc.setdefault("shave_kwh", np.zeros(24))
            hour_acc["shave_kwh"] += e
            o = np.bincount(hh, weights=(m["imp_over"] + m["exp_over"]) * dt,
                            minlength=24)[:24]
            hour_acc.setdefault("excess_kwh", np.zeros(24))
            hour_acc["excess_kwh"] += o

    site_df = pd.DataFrame(site_rows)
    if not site_df.empty:
        add = ["Steps in run", "Violating steps", "Violating steps import",
               "Violating steps export", "Excess energy import [kWh]",
               "Excess energy export [kWh]", "Excess energy total [kWh]",
               "Steps over limit without battery", "Steps shaved",
               "Steps still violating", "Energy shaved [kWh]",
               "Residual problem [kWh]"]
        tot = {c: np.nan for c in site_df.columns}
        tot["Location"] = "TOTALS"
        for c in add:
            tot[c] = _sum(site_df[c])
        tot["Days"] = _f(site_df["Days"].max())
        tot["Max overshoot import [kW]"] = _f(site_df["Max overshoot import [kW]"].max())
        tot["Max overshoot export [kW]"] = _f(site_df["Max overshoot export [kW]"].max())
        #  The same rule as _fleet below: a level is never summed across
        #  connections. The TOTALS row therefore reports the highest peak any
        #  single connection reached and the largest limit in force anywhere,
        #  not a fictitious fleet-coincident peak.
        for _c in ("Max shaved power [kW]", "Peak import [kW]",
                   "Peak export [kW]", "Peak import no battery [kW]",
                   "Peak export no battery [kW]", "Peak reduction import [kW]",
                   "Peak limit import [kW]", "Peak limit export [kW]"):
            if _c in site_df.columns:
                tot[_c] = _f(site_df[_c].max())
        if "Peak headroom import [kW]" in site_df.columns:
            tot["Peak headroom import [kW]"] = _f(
                site_df["Peak headroom import [kW]"].min())
        #  Rates are RE-DERIVED from the summed counts, never averaged across
        #  sites of different size.
        tot["Shaving success rate [%]"] = _div(tot["Steps shaved"],
                                               tot["Steps over limit without battery"],
                                               100.0)
        tot["Violating steps per day"] = _div(tot["Violating steps"], tot["Days"])
        tot["Problem removed [%]"] = _div(
            tot["Energy shaved [kWh]"],
            tot["Energy shaved [kWh]"] + tot["Residual problem [kWh]"], 100.0)
        site_df = pd.concat([site_df, pd.DataFrame([tot])], ignore_index=True)

    per_df = pd.DataFrame(per_rows)

    #  Columns that are POWERS, not quantities. A peak in kW reached by one
    #  connection is not the sum of the peaks of the connections next to it:
    #  they are extremes of different time series, and adding them invents a
    #  coincident peak that never occurred. Counts and energies add up over the
    #  fleet; levels are combined by taking the extreme, and headroom by taking
    #  the TIGHTEST one, because the binding connection is the one that decides
    #  whether the fleet is inside its limits.
    _PEAK_MAX_COLS = ("Max overshoot [kW]", "Max shaved power [kW]",
                      "Peak import [kW]", "Peak export [kW]",
                      "Peak import no battery [kW]",
                      "Peak export no battery [kW]",
                      "Peak reduction import [kW]", "Peak limit import [kW]")
    _PEAK_MIN_COLS = ("Peak headroom import [kW]",)

    def _fleet(tag, label_col):
        if per_df.empty:
            return pd.DataFrame()
        sub = per_df[per_df["resolution"] == tag]
        if sub.empty:
            return pd.DataFrame()
        extreme = tuple(c for c in (_PEAK_MAX_COLS + _PEAK_MIN_COLS)
                        if c in sub.columns)
        num = [c for c in sub.columns
               if c not in ("resolution", "period", "site") + extreme]
        out = sub.groupby("period", sort=True)[num].sum().reset_index()
        out = out.rename(columns={"period": label_col})
        for c in _PEAK_MAX_COLS:
            if c in sub.columns:
                out[c] = (sub.groupby("period", sort=True)[c].max().to_numpy())
        for c in _PEAK_MIN_COLS:
            if c in sub.columns:
                out[c] = (sub.groupby("period", sort=True)[c].min().to_numpy())
        out.insert(1, "Season", [_season_of_month_label(p) if tag == "month" else ""
                                 for p in out[label_col]])
        out["Shaving success rate [%]"] = [
            _div(a, b, 100.0) for a, b in
            zip(out["Steps shaved"], out["Steps over limit without battery"])]
        if tag == "week":
            out.insert(1, "Week no.", [
                int(str(p).split("W")[-1]) if "W" in str(p) else np.nan
                for p in out[label_col]])
            out = out.drop(columns=["Season"])
        return out

    hour_df = pd.DataFrame()
    if hour_acc:
        hour_df = pd.DataFrame({
            "Hour of day"                     : np.arange(24),
            "Steps over limit without battery": hour_acc.get("would", np.zeros(24)),
            "Steps shaved"                    : hour_acc.get("shaved", np.zeros(24)),
            "Violating steps"                 : hour_acc.get("violation", np.zeros(24)),
            "Energy shaved [kWh]"             : hour_acc.get("shave_kwh", np.zeros(24)),
            "Excess energy [kWh]"             : hour_acc.get("excess_kwh", np.zeros(24)),
        })
        hour_df["Shaving success rate [%]"] = [
            _div(a, b, 100.0) for a, b in
            zip(hour_df["Steps shaved"],
                hour_df["Steps over limit without battery"])]

    return {"site": site_df,
            "month": _fleet("month", "Month"),
            "week" : _fleet("week", "Week"),
            "per_site_month": (per_df[per_df["resolution"] == "month"]
                               .drop(columns=["resolution"])
                               if not per_df.empty else pd.DataFrame()),
            "hour" : hour_df}


# ==============================================================================
#  SHEET -- OVERALL LOCAL RESULT
# ==============================================================================
#   Columns A..I are exactly the specified layout, in that order; everything from
#   J onwards is added here.
LOCAL_OVERALL_COLS = [
    "Location",                          # A
    "Baseline cost [" + EUR + "]",       # B
    "With battery [" + EUR + "]",        # C
    "Savings [" + EUR + "]",             # D
    "Savings [%]",                       # E
    "Peak violation export [steps]",     # F
    "Peak violation import [steps]",     # G
    "SCR",                               # H
    "SSR",                               # I
    # -- added -----------------------------------------------------------------
    "Households",
    #   The tenant bill before the parasitic draw was transferred to the
    #   housing association, and the euros transferred. "With battery" above is
    #   NET of it, so that it is comparable with a baseline that has no
    #   battery and therefore no heater; gross = net + standby.
    "With battery, gross of standby [" + EUR + "]",
    "Battery standby cost [" + EUR + "]",
    "Battery capacity [kWh]",
    "Charge power [kW]",
    "Discharge power [kW]",
    "Baseline import cost [" + EUR + "]",
    "Savings [" + EUR + "/apartment]",
    "Savings [" + EUR + "/kWh capacity]",
    "Savings [" + EUR + "/day]",
    "Baseline SCR",
    "Baseline SSR",
    "SCR gain [pp]",
    "SSR gain [pp]",
    "PV generated [kWh]",
    "PV self-consumed [kWh]",
    "PV exported [kWh]",
    "PV curtailed [kWh]",
    "PV curtailed [%]",
    "Load [kWh]",
    "House import [kWh]",
    "Equivalent full cycles",
    "Cycles per day",
    "Market share of discharge [%]",
    "Mean SoC",
    "Market net [kWh]",
    "Markup exposure [" + EUR + "]",
    "Violating steps caused by market (import)",
    "Violating steps caused by market (export)",
    "Peak violation import, physical [steps]",
    "Peak violation export, physical [steps]",
    "Excess energy over import limit [kWh]",
    "Excess energy over export limit [kWh]",
    "Steps over limit without battery",
    "Steps shaved",
    "Energy shaved [kWh]",
    "Peak limit import [kW]",
    "Peak limit export [kW]",
]


def _site_row(s, b, *, days, apartments_of_site) -> dict:
    """
    One site, one period, folded into the Overall/Periodic local layout.

    `s` is a row of kpi_report's site table (the metric authority for cost,
    savings, SCR/SSR and the decomposed peak picture); `b` is the matching row of
    the battery table above, or None.
    """
    b = b if b is not None else {}
    savings  = _f(s.get("savings_eur"), 0.0)
    base_imp = _f(s.get("baseline_import_cost_eur"))
    cap_kwh  = _f(b.get("Nameplate capacity [kWh]"))
    scr, ssr = _f(s.get("scr")), _f(s.get("ssr"))
    scr0, ssr0 = _f(b.get("Baseline SCR")), _f(b.get("Baseline SSR"))
    return {
        "Baseline cost [" + EUR + "]"    : _f(s.get("baseline_cost_eur"), 0.0),
        "With battery [" + EUR + "]"     : _f(s.get("tenant_cost_eur"), 0.0),
        "Savings [" + EUR + "]"          : savings,
        "Savings [%]"                    : _f(s.get("savings_pct_of_import_cost")),
        "Peak violation export [steps]"  : _f(s.get("viol_export_steps")),
        "Peak violation import [steps]"  : _f(s.get("viol_import_steps")),
        "SCR"                            : scr,
        "SSR"                            : ssr,
        "Households"                     : _f(s.get("households")),
        "With battery, gross of standby [" + EUR + "]"
                                         : _f(s.get("tenant_cost_gross_eur"), 0.0),
        "Battery standby cost [" + EUR + "]"
                                         : _f(s.get("standby_cost_eur"), 0.0),
        "Battery capacity [kWh]"         : cap_kwh,
        "Baseline import cost [" + EUR + "]" : base_imp,
        "Savings [" + EUR + "/apartment]"    : _div(savings, apartments_of_site),
        "Savings [" + EUR + "/kWh capacity]" : _div(savings, cap_kwh),
        "Savings [" + EUR + "/day]"          : _div(savings, days),
        "Baseline SCR"                   : scr0,
        "Baseline SSR"                   : ssr0,
        "SCR gain [pp]"                  : 100.0 * (scr - scr0) if np.isfinite(scr) and np.isfinite(scr0) else np.nan,
        "SSR gain [pp]"                  : 100.0 * (ssr - ssr0) if np.isfinite(ssr) and np.isfinite(ssr0) else np.nan,
        "PV generated [kWh]"             : _f(s.get("pv_generated_kwh")),
        "PV self-consumed [kWh]"         : _f(s.get("pv_self_consumed_kwh")),
        "PV exported [kWh]"              : _f(s.get("pv_exported_kwh")),
        #   Priority level (4). Self-consumed + exported + curtailed = generated
        #   by construction, so this column is what keeps that identity closing.
        "PV curtailed [kWh]"             : _f(s.get("pv_curtailed_kwh")),
        "PV curtailed [%]"               : _f(s.get("pv_curtailed_pct")),
        "Load [kWh]"                     : _f(s.get("load_kwh")),
        "House import [kWh]"             : _f(s.get("house_import_kwh")),
        "Equivalent full cycles"         : _f(b.get("Equivalent full cycles")),
        "Cycles per day"                 : _f(b.get("Cycles per day")),
        "Market share of discharge [%]"  : _f(b.get("Market share of discharge [%]")),
        "Mean SoC"                       : _f(b.get("Mean SoC")),
        "Market net [kWh]"               : _f(s.get("market_net_kwh")),
        "Markup exposure [" + EUR + "]"  : _f(s.get("markup_exposure_eur")),
        "Violating steps caused by market (import)": _f(s.get("viol_import_steps_market")),
        "Violating steps caused by market (export)": _f(s.get("viol_export_steps_market")),
        #   Diagnostic pair: the same thresholds on the meter flow. Bound by
        #   nothing, priced by nothing — see the glossary.
        "Peak violation import, physical [steps]"  : _f(s.get("viol_import_steps_physical")),
        "Peak violation export, physical [steps]"  : _f(s.get("viol_export_steps_physical")),
        "Excess energy over import limit [kWh]"    : _f(s.get("viol_import_kwh")),
        "Excess energy over export limit [kWh]"    : _f(s.get("viol_export_kwh")),
        "Steps over limit without battery": _f(s.get("steps_over_limit_no_battery")),
        "Steps shaved"                   : _f(s.get("steps_shaved")),
        "Energy shaved [kWh]"            : _f(s.get("kwh_shaved")),
        "Peak limit import [kW]"         : _f(s.get("peak_limit_import_kw")),
        "Peak limit export [kW]"         : _f(s.get("peak_limit_export_kw")),
        #   Transport-tariff basis: the highest power in the period. The meter
        #   figure is the billed one; the household figure is what the
        #   optimiser controls.
        "Peak max, meter [kW]"           : _f(s.get("peak_max_kw_physical")),
        "Peak max direction, meter"      : s.get("peak_max_direction_physical"),
        "Peak max at, meter"             : s.get("peak_max_at_physical"),
        "Peak max import, meter [kW]"    : _f(s.get("peak_max_import_kw_physical")),
        "Peak max export, meter [kW]"    : _f(s.get("peak_max_export_kw_physical")),
        "Peak max, household [kW]"       : _f(s.get("peak_max_kw")),
        "Peak max direction, household"  : s.get("peak_max_direction"),
        "Peak max at, household"         : s.get("peak_max_at"),
        "Peak max import, household [kW]": _f(s.get("peak_max_import_kw")),
        "Peak max export, household [kW]": _f(s.get("peak_max_export_kw")),
        "Peak max caused by market [kW]" : _f(s.get("peak_max_kw_market")),
    }


def build_local_overall(sites_run, battery_run, site_results) -> pd.DataFrame:
    """
    One row per location plus a TOTALS row.

    THE TOTALS ROW IS NOT A COLUMN OF MEANS. Costs, savings and energies are
    summed; SCR, SSR and the savings percentage are RE-DERIVED from the summed
    energies and the summed baseline import cost, because a fleet whose sites
    differ by a factor of ten in size has a mean SCR that belongs to no building.
    The fleet SCR is fleet self-consumed PV over fleet PV, and that is what this
    row reports.

    `Savings [%]` is measured against the baseline IMPORT cost, never against the
    signed net baseline: a PV-heavy site in July has a negative net baseline, and
    savings / negative_baseline flips sign and explodes near the crossing. The
    signed net baseline stays in column B so nothing is lost.
    """
    if sites_run is None or sites_run.empty:
        return pd.DataFrame(columns=LOCAL_OVERALL_COLS)

    bat_by_site = {}
    if battery_run is not None and not battery_run.empty:
        bat_by_site = {r["site"]: r for _, r in battery_run.iterrows()}
    cfg_by_site = {r.get("name"): r.get("battery_config")
                   for r in (site_results or [])}

    rows = []
    for _, s in sites_run.iterrows():
        name = s.get("site")
        row = {"Location": name}
        row.update(_site_row(s, bat_by_site.get(name),
                             days=_f(s.get("days")),
                             apartments_of_site=_f(s.get("households"))))
        cfg = cfg_by_site.get(name)
        row["Charge power [kW]"]    = _f(getattr(cfg, "max_charge_kw", np.nan))
        row["Discharge power [kW]"] = _f(getattr(cfg, "max_discharge_kw", np.nan))
        rows.append(row)

    df = pd.DataFrame(rows)
    for c in LOCAL_OVERALL_COLS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[LOCAL_OVERALL_COLS]

    #   TOTALS -- summed where additive, re-derived where a ratio.
    additive = ["Baseline cost [" + EUR + "]", "With battery [" + EUR + "]",
                "Savings [" + EUR + "]", "Peak violation export [steps]",
                "Peak violation import [steps]", "Households",
                "With battery, gross of standby [" + EUR + "]",
                "Battery standby cost [" + EUR + "]",
                "Battery capacity [kWh]", "Charge power [kW]",
                "Discharge power [kW]", "Baseline import cost [" + EUR + "]",
                "Savings [" + EUR + "/day]", "PV generated [kWh]",
                "PV self-consumed [kWh]", "PV exported [kWh]",
                "PV curtailed [kWh]", "Load [kWh]",
                "House import [kWh]", "Market net [kWh]",
                "Markup exposure [" + EUR + "]",
                "Violating steps caused by market (import)",
                "Violating steps caused by market (export)",
                "Peak violation import, physical [steps]",
                "Peak violation export, physical [steps]",
                "Excess energy over import limit [kWh]",
                "Excess energy over export limit [kWh]",
                "Steps over limit without battery", "Steps shaved",
                "Energy shaved [kWh]"]
    tot = {c: np.nan for c in LOCAL_OVERALL_COLS}
    tot["Location"] = "TOTALS"
    for c in additive:
        tot[c] = np.nan if df[c].isna().all() else _sum(df[c])

    tot["Savings [%]"] = _div(tot["Savings [" + EUR + "]"],
                              tot["Baseline import cost [" + EUR + "]"], 100.0)
    tot["SCR"] = _div(tot["PV self-consumed [kWh]"], tot["PV generated [kWh]"])
    tot["SSR"] = _div(tot["Load [kWh]"] - tot["House import [kWh]"], tot["Load [kWh]"])
    #   Fleet baseline SCR/SSR, re-derived the same way from the per-site
    #   baselines so the gain columns below stay a like-for-like difference.
    b_scr = _wavg(df["Baseline SCR"], df["PV generated [kWh]"])
    b_ssr = _wavg(df["Baseline SSR"], df["Load [kWh]"])
    tot["Baseline SCR"], tot["Baseline SSR"] = b_scr, b_ssr
    tot["SCR gain [pp]"] = 100.0 * (tot["SCR"] - b_scr) if np.isfinite(b_scr) else np.nan
    tot["SSR gain [pp]"] = 100.0 * (tot["SSR"] - b_ssr) if np.isfinite(b_ssr) else np.nan
    tot["Savings [" + EUR + "/apartment]"] = _div(tot["Savings [" + EUR + "]"],
                                                  tot["Households"])
    tot["Savings [" + EUR + "/kWh capacity]"] = _div(tot["Savings [" + EUR + "]"],
                                                     tot["Battery capacity [kWh]"])
    tot["Equivalent full cycles"] = _wavg(df["Equivalent full cycles"],
                                          df["Battery capacity [kWh]"])
    tot["Cycles per day"] = _wavg(df["Cycles per day"],
                                  df["Battery capacity [kWh]"])
    tot["Market share of discharge [%]"] = _wavg(df["Market share of discharge [%]"],
                                                 df["Battery capacity [kWh]"])
    tot["Mean SoC"] = _wavg(df["Mean SoC"], df["Battery capacity [kWh]"])
    return pd.concat([df, pd.DataFrame([tot])], ignore_index=True)


# ==============================================================================
#  SHEETS -- MONTHLY / WEEKLY / SEASONAL LOCAL RESULTS
# ==============================================================================
def build_local_periodic(vpp, periods, sites, battery, *, tag) -> pd.DataFrame:
    """
    One row per period, at FLEET level: what the tenants saved, what the housing
    company earned, and what the fleet did to earn it.

    Fleet-level rather than per-site because this is the sheet a time-series
    chart is built from and eight sites x 52 weeks is a matrix, not a chart. The
    per-site time resolution is on the pivot block written underneath the table
    (see build_local_site_pivot) and, in full, on the raw kpi sheets.
    """
    if vpp is None or vpp.empty:
        return pd.DataFrame()

    label_col = {"month": "Month", "week": "Week"}.get(tag, "Period")
    per = periods if periods is not None else pd.DataFrame()

    rows = []
    for _, v in vpp.iterrows():
        period = v["period"]
        prow = per[per["period"] == period] if not per.empty else pd.DataFrame()
        srow = sites[sites["period"] == period] if sites is not None and not sites.empty else pd.DataFrame()
        brow = battery[battery["period"] == period] if battery is not None and not battery.empty else pd.DataFrame()

        days = _f(v.get("days"))
        pv_gen = _sum(srow.get("pv_generated_kwh")) if not srow.empty else np.nan
        pv_sc  = _sum(srow.get("pv_self_consumed_kwh")) if not srow.empty else np.nan
        load   = _sum(srow.get("load_kwh")) if not srow.empty else np.nan
        h_imp  = _sum(srow.get("house_import_kwh")) if not srow.empty else np.nan
        savings = _f(v.get("tenant_savings_eur"), 0.0)
        base_imp = _f(v.get("baseline_import_cost_eur"))

        row = {
            label_col                             : period,
            "Season"                              : (prow.iloc[0].get("season",
                                                     _season_of_month_label(period))
                                                     if not prow.empty
                                                     else _season_of_month_label(period)),
            "Days"                                : days,
            "Coverage"                            : (_f(prow.iloc[0].get("coverage"))
                                                     if not prow.empty else np.nan),
            "Partial period"                      : (bool(prow.iloc[0].get("partial", False))
                                                     if not prow.empty else False),
            "Baseline cost [" + EUR + "]"         : _f(v.get("baseline_cost_eur"), 0.0),
            "With battery [" + EUR + "]"          : _f(v.get("tenant_cost_eur"), 0.0),
            "Savings [" + EUR + "]"               : savings,
            "Savings [%]"                         : _f(v.get("savings_pct_of_import_cost")),
            "Baseline import cost [" + EUR + "]"  : base_imp,
            "Market revenue [" + EUR + "]"        : _f(v.get("market_total_eur"), 0.0),
            "Total benefit [" + EUR + "]"         : _f(v.get("total_benefit_eur"), 0.0),
            "Benefit [" + EUR + "/day]"           : _f(v.get("benefit_eur_per_day")),
            "Savings [" + EUR + "/apartment]"     : _f(v.get("savings_eur_per_apartment")),
            "Market [" + EUR + "/apartment]"      : _f(v.get("market_eur_per_apartment")),
            "Benefit [" + EUR + "/apartment]"     : _f(v.get("benefit_eur_per_apartment")),
            "Tenant share of benefit [%]"         : _div(savings,
                                                         _f(v.get("total_benefit_eur")), 100.0),
            "SCR"               : _div(pv_sc, pv_gen),
            "SSR"               : _div(load - h_imp, load),
            "PV generated [kWh]": pv_gen,
            "Load [kWh]"        : load,
            "House import [kWh]": h_imp,
            "Market net [kWh]"  : _f(v.get("market_net_kwh"), 0.0),
            "Markup exposure [" + EUR + "]": _f(v.get("markup_exposure_eur"), 0.0),
            "Peak violations import [steps]": (_sum(srow.get("viol_import_steps"))
                                               if not srow.empty else np.nan),
            "Peak violations export [steps]": (_sum(srow.get("viol_export_steps"))
                                               if not srow.empty else np.nan),
            "Discharged [kWh]"  : _sum(brow.get("Discharged [kWh]")) if not brow.empty else np.nan,
            "Charged [kWh]"     : _sum(brow.get("Charged [kWh]")) if not brow.empty else np.nan,
            "Discharged to market [kWh]": (_sum(brow.get("Discharged to market [kWh]"))
                                           if not brow.empty else np.nan),
            "Equivalent full cycles (fleet)": (_wavg(brow.get("Equivalent full cycles"),
                                                     brow.get("Nameplate capacity [kWh]"))
                                               if not brow.empty else np.nan),
        }
        if tag == "week":
            try:
                row["Week no."] = int(str(period).split("W")[-1])
            except (ValueError, IndexError):
                row["Week no."] = np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if tag == "week":
        cols = list(df.columns)
        cols.insert(1, cols.pop(cols.index("Week no.")))
        df = df[cols]
    return df


def build_local_seasonal(month_df) -> pd.DataFrame:
    """
    Seasons for the local ledger, aggregated from the monthly table.

    Same exactness argument as build_market_seasonal. Ratios are re-derived from
    the summed energies and the summed baseline import cost, never averaged.
    """
    if month_df is None or month_df.empty or "Season" not in month_df.columns:
        return pd.DataFrame()

    add = ["Days", "Baseline cost [" + EUR + "]", "With battery [" + EUR + "]",
           "Savings [" + EUR + "]", "Baseline import cost [" + EUR + "]",
           "Market revenue [" + EUR + "]", "Total benefit [" + EUR + "]",
           "PV generated [kWh]", "Load [kWh]", "House import [kWh]",
           "Market net [kWh]", "Markup exposure [" + EUR + "]",
           "Discharged [kWh]", "Charged [kWh]", "Discharged to market [kWh]"]
    have = [c for c in add if c in month_df.columns]
    grouped = month_df.groupby("Season", sort=True)
    out = grouped[have].sum().reset_index()
    out.insert(1, "Season name",
               out["Season"].astype(str).str.split("-").str[-1].map(_SEASON_NAME))
    out.insert(2, "Months", grouped.size().to_numpy())

    out["Savings [%]"] = [_div(s, b, 100.0) for s, b in
                          zip(out.get("Savings [" + EUR + "]", []),
                              out.get("Baseline import cost [" + EUR + "]", []))]
    out["SSR"] = [_div(l - i, l) for l, i in zip(out.get("Load [kWh]", []),
                                                 out.get("House import [kWh]", []))]
    out["Benefit [" + EUR + "/day]"] = [
        _div(t, d) for t, d in zip(out.get("Total benefit [" + EUR + "]", []),
                                   out.get("Days", []))]
    out["Tenant share of benefit [%]"] = [
        _div(s, t, 100.0) for s, t in zip(out.get("Savings [" + EUR + "]", []),
                                          out.get("Total benefit [" + EUR + "]", []))]
    return out


def build_local_site_pivot(sites, *, value_col="savings_eur",
                           label="Savings") -> pd.DataFrame:
    """
    Period x site matrix of one quantity.

    This is what a stacked bar chart of "who saved what, when" is built from, and
    it is written underneath the fleet table on the same sheet so that the chart
    and its data never end up in different files. Kept as a separate builder so
    the same code produces the savings matrix, and could produce an SCR matrix,
    without duplicating the reshape.
    """
    if sites is None or sites.empty or value_col not in sites.columns:
        return pd.DataFrame()
    piv = (sites.pivot_table(index="period", columns="site", values=value_col,
                             aggfunc="sum", observed=False)
                .reset_index()
                .rename(columns={"period": "Period"}))
    piv.columns.name = None
    site_cols = [c for c in piv.columns if c != "Period"]
    piv[label + " total"] = piv[site_cols].sum(axis=1)
    return piv


# ==============================================================================
#  SHEET -- LEDGER & OBJECTIVE
# ==============================================================================
def build_ledger(totals, objective_config, *, apartments, days,
                 peak=None) -> pd.DataFrame:
    """
    The one place where tenant money and housing-company money appear together,
    with the wear that each of them paid for.

    THE PEAK PENALTY IS NOT IN THIS TABLE, BY DESIGN.
    ZETA_PEAK (100 EUR per kW of overshoot per step) is a numerical dominance
    device in the optimiser,
    chosen high enough that respecting a connection limit always beats paying
    for breaking it. No euro of it is ever invoiced to anybody. Subtracting it
    from the tenant ledger would put a virtual number in a column of real
    euros, where a single violating step can outweigh a month of genuine
    savings and make the ledger unreadable.

    So the ledger reports cash quantities only:

        ledger_L = tenant_savings - local_wear
        ledger_M = market_revenue - market_wear

    and the limit behaviour is reported next to it as what it physically is --
    how often, when, and by how much -- on the "Peak & Grid Limits" sheet. The
    two peak lines at the bottom of this table are counts and kWh carried over
    from that sheet purely so the reader does not have to change sheet to see
    whether the euro figures above were bought at the cost of the connection.

    WHAT THIS DOES NOT CHANGE: the penalty still steers the optimisation. The
    dispatch is identical; only the counting changed.

    ONE HONEST CAVEAT. In `share` and `lexicographic` modes the optimiser's own
    tenant-ledger expression still contains the penalty, because in those two
    modes that expression is the only channel through which peak violations are
    penalised at all (see optimizer.py: their objectives do not carry
    local_cost directly). So whenever violations are non-zero, the L reported
    here is slightly HIGHER than the L the solver constrained. With ZETA_PEAK
    that large, violations are normally zero and the two agree exactly -- the
    "Violating steps" line below is what tells the reader whether that holds
    for this run.

    WEAR IS DERIVED, NOT PASSED IN. The orchestrator holds deg_local_run and
    deg_market_run as locals and puts only the two net ledgers into `totals`.
    Since ledger_L = tenant_savings - local_wear, the deduction comes back
    exactly by subtraction.
    """
    t = dict(totals or {})
    savings = _f(t.get("tenant_savings"), 0.0)
    market  = _f(t.get("market_revenue"), 0.0)
    led_L   = _f(t.get("ledger_local"), np.nan)
    led_M   = _f(t.get("ledger_market"), np.nan)
    basis   = str(t.get("tenant_ledger_basis", "net_of_wear")).lower()
    #   Newer runs pass wear explicitly. Older payloads only carry the net
    #   ledgers, and there the deduction is recovered by subtraction.
    if "wear_local" in t or "wear_market" in t:
        wear_L = _f(t.get("wear_local"), np.nan)
        wear_M = _f(t.get("wear_market"), np.nan)
    else:
        wear_L = savings - led_L if np.isfinite(led_L) else np.nan
        wear_M = market - led_M if np.isfinite(led_M) else np.nan
    coop    = (led_L + led_M) if np.isfinite(led_L) and np.isfinite(led_M) else np.nan
    #   The battery standby is carried by the housing association (ledger M),
    #   so it comes off the total benefit as well; older payloads carry no
    #   standby figure and keep the previous definition.
    standby = _f(t.get("standby_cost"), 0.0)
    benefit = savings + market - standby
    if basis == "bill":
        _txt_wear_L = "wear on local throughput -- STEERING ONLY, in no ledger"
        _txt_wear_M = "residual wear on market throughput -- STEERING ONLY, in no ledger"
        #   No leading "=": pandas/openpyxl writes such a string as a FORMULA,
        #   Excel cannot parse it and "repairs" local_results.xlsx on opening
        #   (removes the cell from sheet 'Ledger & Objective').
        _txt_L      = "tenant savings (electricity bill); wear is not deducted"
        _txt_M      = "market revenue, gross of battery wear"
        _txt_coop   = "L + M = total benefit of the battery, before wear"
        _lbl_coop   = "Total benefit (L + M)"
    else:
        _txt_wear_L = "cycle_cost * local throughput; = tenant savings - ledger L"
        _txt_wear_M = "cycle_cost * market throughput; = market revenue - ledger M"
        _txt_L      = "tenant savings - local wear   (NO peak penalty: it is not a cash flow)"
        _txt_M      = "market revenue - market wear"
        _txt_coop   = "the quantity the cooperative objective maximises"
        _lbl_coop   = "Cooperative value (L + M)"

    rows = [
        ("Baseline tenant cost (no battery)", _f(t.get("baseline_cost")), EUR,
         "sum over sites of price_import*max(load-PV,0) - price_export*max(PV-load,0)"),
        ("Tenant cost with battery",          _f(t.get("tenant_cost")), EUR,
         "settled on the HOUSEHOLD flow only; market flows excluded"),
        ("Tenant savings",                    savings, EUR,
         "baseline tenant cost - tenant cost with battery"),
        ("Market revenue (housing association)",  market, EUR,
         "sum over markets of the net settlement; see the market workbook"),
        ("Battery standby (housing association)", standby, EUR,
         "energy cost of keeping the ZEBRA units at temperature; carried by "
         "ledger M"),
        ("Total benefit of the battery",      benefit, EUR,
         "tenant savings + market revenue - battery standby, BEFORE wear"),
        ("Tenant ledger basis",               basis, "",
         "bill = wear is a steering term only | net_of_wear = legacy (thesis)"),
        ("Local wear",                        wear_L, EUR, _txt_wear_L),
        ("Market wear",                       wear_M, EUR, _txt_wear_M),
        ("LEDGER L - tenants",                led_L, EUR, _txt_L),
        ("LEDGER M - housing association",        led_M, EUR, _txt_M),
        (_lbl_coop,                           coop, EUR, _txt_coop),
        ("Tenant share of L + M",             _f(t.get("tenant_share_pct")), "%",
         "100 * L / (L + M)"),
        ("Benefit per apartment",             _div(benefit, apartments), EUR,
         "total benefit / dwellings of the RESIDENTIAL sites (a division, "
         "not an attribution)"),
        ("Benefit per day",                   _div(benefit, days), EUR,
         "total benefit / days covered -- the figure to compare across runs of "
         "different length"),
        ("Objective mode",                    getattr(objective_config, "mode", None), "",
         "cooperative | epsilon | share | lexicographic"),
        ("Epsilon market floor",              _f(getattr(objective_config,
                                                         "epsilon_market_eur", np.nan)), EUR,
         "per-window market revenue floor (epsilon mode only)"),
        ("Tenant share target",               _f(getattr(objective_config,
                                                         "tenant_share", np.nan)), "-",
         "ray scalarisation target (share mode only)"),
        ("Lexicographic delta",               _f(getattr(objective_config,
                                                         "lexicographic_delta", np.nan)), "-",
         "concession allowed on the stage-1 tenant optimum"),
    ]

    #  ── grid limits, as counts and kWh: deliberately NOT converted to euros ──
    if peak is not None and not getattr(peak, "empty", True):
        tot = peak[peak["Location"].astype(str).str.upper() == "TOTALS"]
        src = tot.iloc[0] if not tot.empty else peak.iloc[0]
        rows += [
            ("--- GRID LIMITS (not money) ---", np.nan, "",
             "reported as physical quantities; see the 'Peak & Grid Limits' sheet"),
            ("Violating steps",             _f(src.get("Violating steps")), "count",
             "steps where the REALISED flow (household + market) breaches the "
             "connection limit"),
            ("Excess energy over limit",    _f(src.get("Excess energy total [kWh]")),
             "kWh",
             "how much energy sat above the limit, summed over violating steps"),
            ("Steps over limit without battery",
             _f(src.get("Steps over limit without battery")), "count",
             "the reference problem: the no-battery flow (load - PV) breaches "
             "the limit"),
            ("Steps shaved",               _f(src.get("Steps shaved")), "count",
             "would have exceeded, and does not -- the battery's contribution"),
            ("Shaving success rate",       _f(src.get("Shaving success rate [%]")), "%",
             "100 * steps shaved / steps over limit without battery"),
            ("Energy shaved",              _f(src.get("Energy shaved [kWh]")), "kWh",
             "overshoot energy removed relative to the no-battery flow"),
        ]
    return pd.DataFrame(rows, columns=["Metric", "Value", "Unit",
                                       "How it is computed"])


# ==============================================================================
#  SHEET -- RUN SETUP
# ==============================================================================
def build_setup(run_rows, windows, *, periods_run, meta) -> pd.DataFrame:
    """
    Every setting that can change the answer, plus the solve quality that says
    whether the answer can be trusted.

    The MIP gap belongs on the same sheet as the results and not in a log file.
    A window that stopped at a 12 % gap returned the best schedule FOUND, not the
    optimum: the EUR totals are usually robust, but WHICH market was used is not,
    and a results chapter that compares market shares across configurations is
    reading noise unless this block is clean.
    """
    rows = [{"Setting": k, "Value": v} for k, v in (run_rows or [])]

    ws = np.asarray([w.get("seconds") for w in (windows or [])], dtype=float)
    gaps = np.asarray([w.get("mip_gap_pct") for w in (windows or [])
                       if w.get("mip_gap_pct") is not None], dtype=float)
    if ws.size:
        yr = _f(meta.get("windows_per_year"))
        rows += [
            {"Setting": "windows solved",          "Value": int(ws.size)},
            {"Setting": "solve time total [s]",    "Value": float(ws.sum())},
            {"Setting": "solve time median [s]",   "Value": float(np.median(ws))},
            {"Setting": "solve time mean [s]",     "Value": float(ws.mean())},
            {"Setting": "solve time max [s]",      "Value": float(ws.max())},
            {"Setting": "extrapolated year at median [h]",
             "Value": _div(yr * float(np.median(ws)), 3600.0)},
            {"Setting": "extrapolated year at max [h]",
             "Value": _div(yr * float(ws.max()), 3600.0)},
        ]
    if gaps.size:
        rows += [
            {"Setting": "MIP gap median [%]", "Value": float(np.median(gaps))},
            {"Setting": "MIP gap max [%]",    "Value": float(gaps.max())},
            {"Setting": "windows above 5 % gap",
             "Value": int(np.sum(gaps > 5.0))},
            {"Setting": "TRUST WARNING",
             "Value": ("at least one window stopped above a 5 % gap -- per-market "
                       "volumes and dispatch patterns are NOT reliable there"
                       if float(gaps.max()) > 5.0 else "none")},
        ]

    if periods_run is not None and not periods_run.empty:
        p = periods_run.iloc[0]
        rows += [
            {"Setting": "period covered from", "Value": str(p.get("period_start"))},
            {"Setting": "period covered to",   "Value": str(p.get("period_end"))},
            {"Setting": "days covered",        "Value": _f(p.get("days"))},
        ]
    for k in ("steps_per_block", "commitment", "block_aligned", "retail_markup"):
        if k in (meta or {}):
            rows.append({"Setting": k, "Value": meta[k]})
    if meta.get("products"):
        rows.append({"Setting": "products modelled",
                     "Value": ", ".join(meta["products"])})
    if meta.get("apartments") is not None:
        rows.append({"Setting": "apartments (residential sites)",
                     "Value": meta["apartments"]})
    if meta.get("reconcile"):
        rows.append({"Setting": "RECONCILIATION",
                     "Value": " | ".join(meta["reconcile"])})
    else:
        rows.append({"Setting": "RECONCILIATION",
                     "Value": "period tables sum back to the whole-run totals"})
    return pd.DataFrame(rows)


# ==============================================================================
#  SHEET -- METHOD & DEFINITIONS
# ==============================================================================
_DEFS = [
    # (scope, term, unit, definition, why it matters)
    ("market", "Buy", EUR,
     "Money paid for energy purchased on that market: DAM buy, IDM buy and aFRR "
     "energy DOWN. Positive = cash out; NEGATIVE means the fleet was paid to "
     "absorb, which happens at negative DAM/IDM prices and at a negative aFRR "
     "down price.",
     "Reported gross so that the net revenue below it can be audited against the "
     "two legs that produced it. aFRR energy down is a PROCUREMENT channel, not "
     "a failed sale: its value appears when the same kWh leaves again through "
     "another market or through the tenant ledger, so it must be read against "
     "the resale spread, exactly like a day-ahead purchase."),
    ("market", "Sell", EUR,
     "Money received for energy or capacity delivered: DAM sell, IDM sell, aFRR "
     "energy UP and every reserve capacity remuneration.",
     "Kept strictly to delivery, so the Buy and Sell columns mean the same thing "
     "in every market row and the rows can be compared with each other."),
    ("market", "Revenue", EUR,
     "Sell - Buy. Identical to the sum of the per-side settlements.",
     "The only market figure that reconciles to the orchestrator's "
     "market_revenue_net and to the ledger sheet."),
    ("market", "Dispatch", "%",
     "Energy products: active steps / AVAILABLE steps. Reserve products: blocks "
     "won / blocks available. Availability for aFRR energy is the TSO activation "
     "gate (gamma), not the length of the period.",
     "A voluntary aFRR bid cannot be delivered in an ISP the TSO never called, "
     "so dividing by the period length understates participation by exactly the "
     "share of steps where delivery was impossible."),
    ("market", "Market average", EUR + "/MWh",
     "Mean market price over the steps where the product was AVAILABLE.",
     "The benchmark a trader who spread the same volume flat across the period "
     "would have achieved."),
    ("market", "VW average price", EUR + "/MWh",
     "sum(price*P*dt) / sum(P*dt) over the traded volume of that leg.",
     "What the fleet actually achieved per MWh. Differs from the simple mean "
     "over active steps whenever the big positions sat in the good hours -- and "
     "that difference is itself a result."),
    ("market", "Capture rate", "%",
     "Sell-type products: 100 * VWAP / market average. Purchase sides, aFRR "
     "energy DOWN included: 100 * market average / VWAP. Blank when the "
     "benchmark series is flat or wrongly signed over that period.",
     "Oriented so that >100 % always means 'beat the period average'. This is "
     "also the sharpest single diagnostic in the workbook: an optimising model "
     "CANNOT come out below 100 % on a side it is free to time, so a capture "
     "rate under 100 % means the objective was not seeing that price series. "
     "The aFRR capacity price in this study is a constant, so its capture rate "
     "would be 100 % by construction and is suppressed rather than invented."),
    ("market", "Energy (DAM/IDM)", "kWh",
     "Throughput: sold + bought. The signed net is in 'Net energy'.",
     "A day that sells 100 kWh and buys 100 kWh traded 200 kWh and moved 0. Both "
     "facts are needed -- one sizes the wear, the other the position."),
    ("market", "Capacity-hours", MWH,
     "Reserved power integrated over the hours it was reserved. NEVER added to "
     "an energy column.",
     "Capacity and energy are different products with different units; summing "
     "them produces a number with no physical meaning."),
    ("market", "Blocks split", "count",
     "Reserve blocks whose committed volume was not constant across their own "
     "four hours.",
     "The auction sells ONE volume for four hours. A split block means a rolling "
     "window boundary re-planned a product mid-delivery -- a product-validity "
     "failure, not a rounding artefact. Set the commitment to a multiple of the "
     "block length to remove it."),
    ("market", "Unit value", EUR + "/MWh",
     "Net revenue / traded volume (energy markets) or / capacity-hours (reserve "
     "markets).",
     "Puts markets with different products on one axis: what one MWh of "
     "throughput, or one MW held for one hour, was worth."),

    ("local", "Baseline cost", EUR,
     "Cost of the site WITHOUT a battery: the grid supplies the full residual "
     "load and absorbs the full PV surplus. SIGNED -- negative for a PV-heavy "
     "site that earns more from feed-in than it pays for import.",
     "The reference every savings figure is measured against."),
    ("local", "With battery", EUR,
     "Tenant cost settled on the HOUSEHOLD flow at the retail tariff. Market "
     "flows cross the same meter but are settled separately.",
     "Keeps the tenant ledger free of the housing association's trading result."),
    ("local", "Savings [%]", "%",
     "100 * savings / baseline IMPORT cost, where baseline import cost = "
     "sum(price_import * max(load-PV,0) * dt).",
     "The signed net baseline goes negative for a PV-heavy site in summer and "
     "savings/negative_baseline flips sign and explodes near the crossing. The "
     "import cost is strictly positive whenever the site imports at all and "
     "reads as 'what fraction of the tenants' purchases the battery removed'."),
    ("local", "SCR", "-",
     "Self-consumption ratio on the household flow: 1 - exported PV / generated "
     "PV.",
     "Measured on the household flow because market charging is not a "
     "self-consumption failure and market discharging is not self-supply."),
    ("local", "SSR", "-",
     "Self-sufficiency ratio on the household flow: 1 - household import / load.",
     "Same reasoning as SCR."),
    ("local", "Baseline SCR / SSR", "-",
     "The same two ratios computed WITHOUT a battery, from load and PV alone.",
     "SCR alone says how much PV was used locally. Only the difference against "
     "the baseline says how much of that the battery caused."),
    ("local", "SCR / SSR gain", "pp",
     "100 * (SCR - baseline SCR), in percentage points.",
     "The battery's own contribution, the number a case study is judged on."),
    ("local", "Peak violation [steps]", "count",
     "Steps where the HOUSEHOLD flow (load, PV, local battery) exceeds the peak "
     "limit in that direction.",
     "Evaluated on the household flow because peak shaving is a local service: "
     "that is the flow the optimiser constrains, and market dispatch is outside "
     "the rule. The meter flow is reported separately alongside it."),
    ("local", "Peak violation, physical [steps]", "count",
     "The same thresholds applied to the PHYSICAL meter flow (household + "
     "market).",
     "A diagnostic, not a rule: no constraint holds this flow to the peak "
     "limits and no penalty prices it. It answers what the cable saw, which is "
     "worth knowing even though the optimiser was never asked to keep it "
     "inside these numbers. The physical rating itself is enforced separately, "
     "as the grid_connection_limit bound on p_grid_net."),
    ("local", "Peak max, meter / household [kW]", "kW",
     "The highest power reached in the period, on the physical meter flow and "
     "on the household flow, with the direction (import or export) that "
     "produced it and its timestamp.",
     "Transport tariffs are billed on the highest power measured in a calendar "
     "month, so the MONTHLY row of the meter column is the tariff basis. The "
     "household column is the same maximum on the flow the peak-shaving "
     "constraint actually controls; the difference between them is reported "
     "separately as the market-caused share."),
    ("local", "Peak max caused by market [kW]", "kW",
     "Meter maximum minus household maximum.",
     "How much of the billed monthly peak exists only because the fleet was "
     "trading. Can be negative where a market position happened to relieve the "
     "connection at the moment of the household maximum."),
    ("local", "Peak penalty", "-- excluded --",
     "ZETA_PEAK (100 EUR per kW of overshoot per step) in the optimiser is a "
     "numerical dominance device "
     "that makes a soft constraint behave like a hard one while keeping the "
     "model feasible. It is NOT a tariff and is NOT part of any reported euro "
     "figure: ledger L = tenant savings - local wear, full stop.",
     "No euro of it is ever invoiced. Inside a ledger of real money one "
     "violating step at 100 EUR per kW can outweigh a month of genuine savings, "
     "which makes the column unreadable and the comparison across "
     "configurations meaningless. The limit behaviour is reported as counts, "
     "kWh and timing instead. The penalty still steers the dispatch."),
    ("local", "Steps shaved", "count",
     "Steps where the no-battery flow WOULD have exceeded the limit and the "
     "realised flow does not.",
     "The battery's actual contribution to the connection problem, as opposed "
     "to how often the limit was simply never approached."),
    ("local", "Shaving success rate", "%",
     "100 * steps shaved / steps over limit without battery.",
     "Size-independent, so a small site with two events and a large one with "
     "two hundred can be compared. 100 % means every peak that would have "
     "breached was brought inside the limit."),
    ("local", "Hour-of-day profile", "count",
     "Violating, would-exceed and shaved steps binned by the hour they fall in, "
     "summed over the fleet and the whole run.",
     "A connection problem is a time-of-day phenomenon before it is a calendar "
     "one. A monthly table can show that January was bad without ever "
     "revealing that every event was between 17:00 and 20:00, which is the "
     "fact that determines whether more storage or a tariff change is the "
     "remedy."),
    ("local", "Violating steps caused by market", "count",
     "Physical violations minus household violations, on the same thresholds.",
     "grid_net = (house_import - house_export) + (p_in_market - p_out_market), "
     "so the two evaluations decompose the SAME realised flow and need no "
     "counterfactual re-solve. Expected to be non-zero: market dispatch is "
     "outside the peak rule, so an aFRR up-delivery may push the meter past a "
     "threshold that does not apply to it. This column is what makes that "
     "visible instead of silent. It can also be negative, where market "
     "dispatch happened to relieve the connection."),
    ("local", "Market net", "kWh",
     "Market import - market export over the period.",
     "Positive means the fleet was a net buyer, so (SoC being roughly cyclic) "
     "that energy left through local discharge and displaced retail import."),
    ("local", "Markup exposure", EUR,
     "UPPER BOUND on the retail markup the net market position could have "
     "avoided: market_net_kwh * eta_charge * eta_discharge * markup.",
     "Nothing in the model charges network tariff or energy tax on a market "
     "import, while a household import pays both. A large exposure against a "
     "small market revenue means the trading result is mostly tariff arbitrage. "
     "An indicator, NOT an attribution -- the rigorous measurement is a "
     "difference of two runs."),
    ("local", "Equivalent full cycles", "-",
     "Discharged energy / usable capacity, usable = capacity * (soc_max - "
     "soc_min).",
     "Against the usable window, not the nameplate, because that is the energy "
     "the model may move. The nameplate figure is recoverable from the column "
     "beside it."),
    ("local", "Market share of discharge", "%",
     "Discharge routed to a market / total discharge.",
     "The wear attribution behind the two-ledger split: the housing association's "
     "revenue is earned with cycles on an asset the tenants also depend on."),
    ("local", "Mode (degradation)", "-",
     "'linear' = flat EUR/kWh throughput price. 'wohler' = DoD-dependent, "
     "piecewise-linear cost via a convex tangent envelope. 'none' = no wear "
     "term. Set per battery in BatteryConfiguration.degradation.",
     "A fleet may mix chemistries and modes freely -- see degradation.py."),
    ("local", "Flat-equivalent cost", EUR,
     "cycle_cost_eur_per_kwh * (charged+discharged) for the SAME realised "
     "dispatch, regardless of which mode actually priced it.",
     "The counterfactual every Wöhler premium is measured against, and the "
     "only degradation figure a 'none'-mode site still gets."),
    ("local", "Degradation cost", EUR,
     "What the objective actually charged for wear: the flat price under "
     "'linear', the tangent-envelope depth cost plus its flat share under "
     "'wohler', zero under 'none'.",
     "RUN-TOTAL for Wöhler sites -- the depth term is read off the whole "
     "stitched SoC trajectory (see cost_from_trajectory in degradation.py), "
     "so it cannot be exactly re-sliced per month. Monthly rows show it "
     "distributed pro-rata to that month's throughput share, flagged as such "
     "in the column header."),
    ("local", "Wöhler premium", "x flat",
     "Degradation cost / flat-equivalent cost, for the whole run.",
     "Equal to 1.00 by construction at degradation.reference_dod -- above 1 "
     "means the site cycled deeper than the calibration point on average, "
     "below 1 means shallower. The number that says whether the DoD term "
     "found anything to reshape, or whether a binding cycle cap already fixed "
     "the throughput and made shape the only thing left for it to change."),
    ("local", "Mean / max cycle depth", "fraction",
     "Average and largest SoC excursion per sub-period "
     "(degradation.sub_period_h), Wöhler sites only.",
     "Compare against reference_dod: on which side of the calibration point "
     "the site actually operates."),
    ("local", "Mean run depth (diagnostic)", "fraction",
     "Average of run_cycle_depth: total absolute SoC movement over each "
     "uninterrupted dispatch run, held flat across that run and 0 on idle "
     "steps. Populated for every site regardless of degradation mode.",
     "A different question from 'Mean cycle depth' above, deliberately not "
     "reconciled with it: that figure is a per-sub_period_h-block BILLING "
     "mean taken as max-min, so a charge immediately followed by an equal "
     "discharge scores once; this one sums both legs, because the cell was "
     "worked twice. Neither is 'more correct' -- they answer different "
     "questions, and only the billing one drives cost. This is the number "
     "plots.py's wear panel shows, and it scopes correctly per period "
     "(month/week), unlike the billing mean, which needs the whole run to "
     "be defined."),
    ("local", "Depth/EFC alignment", "-",
     "Sum of measured cycle depths / true equivalent full cycles. ~1 means "
     "sub_period_h matches the cycling rhythm; <1 means it is too LONG "
     "(several cycles per block, only the deepest charged); >1 means too "
     "SHORT (one cycle split across a block boundary, charged twice).",
     "The diagnostic that tells you whether sub_period_h needs adjusting "
     "before trusting the depth cost, not just whether the run solved."),

    ("both", "Coverage", "-",
     "Steps present in the period / steps the complete calendar period would "
     "hold.",
     "A run starting mid-week gives a first ISO week of one day. Without this "
     "column, the first and last bar of every weekly chart read as a collapse in "
     "performance. Compare EUR/day across partial periods, never EUR."),
    ("both", "Season", "-",
     "DJF / MAM / JJA / SON, December counted into the FOLLOWING year's winter.",
     "So a winter row is never split across two calendar years."),
    ("both", "TOTAL / TOTALS row", "-",
     "Additive quantities are summed (written as =SUM() in the cell). Ratios are "
     "RE-DERIVED from the summed numerator and denominator, never averaged.",
     "A fleet whose sites differ tenfold in size has a mean SCR that belongs to "
     "no building. The fleet SCR is fleet self-consumed PV over fleet PV."),
    ("both", "Blank cell", "-",
     "The quantity is undefined here, not zero.",
     "A price that was never achieved is unknown; a market that is switched off "
     "produces no row at all. Zero would invite the reader to conclude the fleet "
     "chose not to trade."),
]


def build_definitions(scope) -> pd.DataFrame:
    """
    The metric dictionary for one workbook.

    Written into both workbooks rather than kept in a README: a sheet that
    travels with the numbers is the only documentation that is still attached to
    them six months later, and every definition here is quotable verbatim in the
    methodology chapter.
    """
    rows = [r for r in _DEFS if r[0] in (scope, "both")]
    return pd.DataFrame(rows, columns=["Scope", "Term", "Unit", "Definition",
                                       "Why it is defined this way"])


# ==============================================================================
#  EXCEL MACHINERY
# ==============================================================================
#   xlsxwriter is used directly rather than through pandas' ExcelWriter because
#   three things this report needs are unreachable from to_excel(): a formula
#   with a CACHED value (so Excel shows the arithmetic and pandas can still read
#   the number back), an embedded native chart, and several tables on one sheet.
def _have_xlsxwriter() -> bool:
    try:
        import xlsxwriter          # noqa: F401
        return True
    except Exception:
        return False


def _col_letter(idx: int) -> str:
    """0 -> A, 26 -> AA. Local so the module has no import-order dependency."""
    name = ""
    idx += 1
    while idx:
        idx, rem = divmod(idx - 1, 26)
        name = chr(65 + rem) + name
    return name


_RATIO_HEADERS = {"SCR", "SSR", "Coverage", "Baseline SCR", "Baseline SSR",
                  "Mean SoC", "Min SoC", "Max SoC", "Reference DoD",
                  "Mean cycle depth [frac]", "Max cycle depth [frac]",
                  "Mean run depth [frac] (diagnostic)"}
_COUNT_HINTS = ("[steps]", "Blocks won", "Blocks available", "Blocks split",
                "Steps active", "Steps available", "Steps shaved",
                "Steps over limit", "Households", "Months", "Week no.",
                "blocks won", "blocks available", "FCR blocks", "aFRR blocks")


def _fmt_key(header: str) -> str:
    """Which number format a column gets, decided from its header alone."""
    h = str(header)
    if h in _RATIO_HEADERS:
        return "ratio"
    if "[" + EUR in h:
        return "money"
    if h.endswith("[%]") or h.endswith("[pp]"):
        return "num1"
    if any(u in h for u in ("[kWh]", "[" + MWH + "]", "[kW]", "[MWh]", "[h]", "[s]")):
        return "num1"
    if any(k in h for k in _COUNT_HINTS):
        return "count"
    if h in ("Days", "Equivalent full cycles", "Cycles per day",
             "Equivalent full cycles (fleet)"):
        return "num2"
    return "num2"


def _make_formats(wb):
    """One format registry per workbook; xlsxwriter formats are workbook-bound."""
    base = {"font_name": "Calibri", "font_size": 10}
    f = {
        "title"  : wb.add_format({**base, "bold": True, "font_size": 14,
                                  "font_color": "#1a365d"}),
        "sub"    : wb.add_format({**base, "italic": True, "font_color": "#6b6b68",
                                  "text_wrap": False}),
        "header" : wb.add_format({**base, "bold": True, "text_wrap": True,
                                  "valign": "bottom", "bg_color": "#1a365d",
                                  "font_color": "#ffffff", "border": 1,
                                  "border_color": "#1a365d"}),
        "text"   : wb.add_format({**base}),
        "money"  : wb.add_format({**base, "num_format": "#,##0.00"}),
        "num1"   : wb.add_format({**base, "num_format": "#,##0.0"}),
        "num2"   : wb.add_format({**base, "num_format": "#,##0.00"}),
        "count"  : wb.add_format({**base, "num_format": "#,##0"}),
        "ratio"  : wb.add_format({**base, "num_format": "0.0%"}),
        "wrap"   : wb.add_format({**base, "text_wrap": True, "valign": "top"}),
    }
    #   The TOTAL row repeats every format with a bold face and a rule above it,
    #   so a reader scrolling a 50-row sheet cannot mistake it for a site.
    for key in ("text", "money", "num1", "num2", "count", "ratio"):
        src = {"text": {}, "money": {"num_format": "#,##0.00"},
               "num1": {"num_format": "#,##0.0"},
               "num2": {"num_format": "#,##0.00"},
               "count": {"num_format": "#,##0"},
               "ratio": {"num_format": "0.0%"}}[key]
        f["t_" + key] = wb.add_format({**base, **src, "bold": True, "top": 1})
    return f


def _write_cell(ws, r, c, value, fmt, formula=None):
    """
    One cell. A formula is written WITH its computed value cached, so Excel shows
    the arithmetic while pandas, LibreOffice and every previewer still read the
    number without recalculating.
    """
    if isinstance(value, str):
        ws.write_string(r, c, value, fmt)
        return
    if isinstance(value, (bool, np.bool_)):
        ws.write_boolean(r, c, bool(value), fmt)
        return
    v = _f(value)
    if not np.isfinite(v):
        ws.write_blank(r, c, None, fmt)         # unknown, not zero
        return
    if formula:
        ws.write_formula(r, c, formula, fmt, v)
    else:
        ws.write_number(r, c, v, fmt)


def _put_table(ws, fmts, df, row0, col0=0, *, formulas=None, total_row=False,
               widths=None, freeze=True):
    """
    Write a frame as a formatted table and return where it landed.

    `formulas` maps a column header to a template using <<Other header>> for a
    column letter, {r} for the current Excel row, {first}/{last} for the first
    and last DATA row. Only formulas that are exactly the arithmetic already
    performed in Python are ever passed in -- the cached value and the formula
    must agree, or the workbook lies the moment somebody presses F9.

    `total_row=True` marks the final row as a totals row. Every numeric column
    whose final value equals the sum of the rows above it is rewritten as
    =SUM(...); every column where it does NOT (a re-derived ratio) keeps its
    value. So the sheet itself distinguishes a total that is a sum from a total
    that had to be recomputed, which is the distinction a reader most often gets
    wrong.
    """
    if df is None or df.empty:
        ws.write_string(row0, col0, "(no rows -- market disabled, or no data at "
                                    "this resolution)", fmts["sub"])
        return {"header_row": row0, "first": row0, "last": row0, "cols": {}}

    headers = list(df.columns)
    col_of = {h: col0 + i for i, h in enumerate(headers)}
    for i, h in enumerate(headers):
        ws.write_string(row0, col0 + i, str(h), fmts["header"])

    n = len(df)
    body_last = n - 1 if total_row else n
    first_xl = row0 + 2                      # 1-based Excel row of first data
    last_xl  = row0 + 1 + body_last

    keys = {h: _fmt_key(h) for h in headers}
    order = sorted(col_of, key=len, reverse=True)

    def resolve(template, r):
        out = template
        for h in order:
            out = out.replace("<<%s>>" % h, _col_letter(col_of[h]))
        return (out.replace("{r}", str(r))
                   .replace("{first}", str(first_xl))
                   .replace("{last}", str(last_xl)))

    for i in range(n):
        is_total = total_row and i == n - 1
        r = row0 + 1 + i
        for h in headers:
            c = col_of[h]
            val = df.iloc[i][h]
            if isinstance(val, (str, bool, np.bool_)) or pd.isna(val):
                key = "text" if isinstance(val, (str, bool, np.bool_)) else keys[h]
            else:
                key = keys[h]
            fmt = fmts[("t_" if is_total else "") + key]

            formula = None
            if not is_total and formulas and h in formulas and not pd.isna(val):
                formula = "=" + resolve(formulas[h], r + 1)
            elif is_total and not isinstance(val, (str, bool, np.bool_)):
                col_sum = _sum(df[h].iloc[:n - 1])
                v = _f(val)
                if np.isfinite(v) and abs(v - col_sum) <= 1e-6 * max(1.0, abs(col_sum)):
                    L = _col_letter(c)
                    formula = "=SUM(%s%d:%s%d)" % (L, first_xl, L, last_xl)
                elif formulas and h in formulas and np.isfinite(v):
                    #   Not a sum, but a ratio the builder RE-DERIVED from the
                    #   summed numerator and denominator -- which is exactly the
                    #   per-row formula applied to the totals row. Writing it
                    #   makes the sheet say, in the cell itself, that this total
                    #   is a re-derivation and not a column sum.
                    formula = "=" + resolve(formulas[h], r + 1)
            _write_cell(ws, r, c, val, fmt, formula)

    #   Column widths: header length is a good enough proxy and keeps the sheet
    #   readable without a second pass over the data.
    for h in headers:
        c = col_of[h]
        w = (widths or {}).get(h)
        if w is None:
            w = min(34, max(10, int(len(str(h)) * 0.95) + 2))
        ws.set_column(c, c, w)
    if freeze:
        ws.freeze_panes(row0 + 1, col0 + 1)
        ws.autofilter(row0, col0, row0 + n, col0 + len(headers) - 1)

    return {"header_row": row0, "first": row0 + 1, "last": row0 + body_last,
            "cols": col_of}


def _title(ws, fmts, row, text, subtitle=None):
    ws.write_string(row, 0, text, fmts["title"])
    if subtitle:
        ws.write_string(row + 1, 0, subtitle, fmts["sub"])
        return row + 3
    return row + 2


def _chart(wb, ws, sheet_name, info, *, cat, values, title, y_title,
           anchor, kind="column", stacked=False, x_title=None,
           scale=(1.35, 1.25)):
    """
    One embedded native Excel chart over a table that is already on the sheet.

    Native charts are added ON TOP of the matplotlib figures, not instead of
    them: the PNG goes into the thesis, the embedded chart is what makes the
    workbook self-contained for a supervisor who does not run Python.
    """
    #   Anchor grid: charts are placed in columns A and M and 21 rows apart. At
    #   x_scale 1.35 a chart is about eleven columns wide and eighteen rows tall,
    #   so anything closer would overlap the neighbour and silently hide it.
    if not info["cols"] or cat not in info["cols"]:
        return
    have = [v for v in values if v in info["cols"]]
    if not have:
        return
    sub = "stacked" if stacked else None
    ch = wb.add_chart({"type": kind} if sub is None else {"type": kind, "subtype": sub})
    for v in have:
        ch.add_series({
            "name"      : [sheet_name, info["header_row"], info["cols"][v]],
            "categories": [sheet_name, info["first"], info["cols"][cat],
                           info["last"], info["cols"][cat]],
            "values"    : [sheet_name, info["first"], info["cols"][v],
                           info["last"], info["cols"][v]],
            "gap"       : 40,
        })
    ch.set_title({"name": title})
    ch.set_y_axis({"name": y_title, "major_gridlines": {"visible": True}})
    ch.set_x_axis({"name": x_title or cat})
    ch.set_legend({"position": "bottom" if len(have) > 1 else "none"})
    ch.set_size({"x_scale": scale[0], "y_scale": scale[1]})
    ws.insert_chart(anchor, ch)


# ==============================================================================
#  FORMULA MAPS
# ==============================================================================
#   Only relations that are EXACTLY the arithmetic already performed in Python
#   appear here. A formula that merely approximates the cached value would turn
#   the workbook into a lie the first time somebody pressed F9.
FORMULAS_MARKET_OVERALL = {
    "Revenue [" + EUR + "]": "<<Sell [" + EUR + "]>>{r}-<<Buy [" + EUR + "]>>{r}",
    "Revenue share [%]": ("100*<<Revenue [" + EUR + "]>>{r}"
                          "/SUM($<<Revenue [" + EUR + "]>>${first}"
                          ":$<<Revenue [" + EUR + "]>>${last})"),
}

FORMULAS_MARKET_PERIOD = {
    "Revenue [" + EUR + "]": ("<<FCR [" + EUR + "]>>{r}"
                              "+<<aFRR capacity [" + EUR + "]>>{r}"
                              "+<<aFRR energy [" + EUR + "]>>{r}"
                              "+<<DAM [" + EUR + "]>>{r}"
                              "+<<IDM [" + EUR + "]>>{r}"
                              "+<<Imbalance [" + EUR + "]>>{r}"),
    "Revenue [" + EUR + "/day]": "<<Revenue [" + EUR + "]>>{r}/<<Days>>{r}",
}

FORMULAS_LOCAL_OVERALL = {
    "Savings [" + EUR + "]": ("<<Baseline cost [" + EUR + "]>>{r}"
                              "-<<With battery [" + EUR + "]>>{r}"),
    "Savings [%]": ("100*<<Savings [" + EUR + "]>>{r}"
                    "/<<Baseline import cost [" + EUR + "]>>{r}"),
    "SCR gain [pp]": "100*(<<SCR>>{r}-<<Baseline SCR>>{r})",
    "SSR gain [pp]": "100*(<<SSR>>{r}-<<Baseline SSR>>{r})",
    "Savings [" + EUR + "/apartment]": ("<<Savings [" + EUR + "]>>{r}"
                                        "/<<Households>>{r}"),
    "Savings [" + EUR + "/kWh capacity]": ("<<Savings [" + EUR + "]>>{r}"
                                           "/<<Battery capacity [kWh]>>{r}"),
}

FORMULAS_LOCAL_PERIOD = {
    "Savings [" + EUR + "]": ("<<Baseline cost [" + EUR + "]>>{r}"
                              "-<<With battery [" + EUR + "]>>{r}"),
    "Savings [%]": ("100*<<Savings [" + EUR + "]>>{r}"
                    "/<<Baseline import cost [" + EUR + "]>>{r}"),
    "Total benefit [" + EUR + "]": ("<<Savings [" + EUR + "]>>{r}"
                                    "+<<Market revenue [" + EUR + "]>>{r}"),
    "Benefit [" + EUR + "/day]": ("<<Total benefit [" + EUR + "]>>{r}"
                                  "/<<Days>>{r}"),
    "Tenant share of benefit [%]": ("100*<<Savings [" + EUR + "]>>{r}"
                                    "/<<Total benefit [" + EUR + "]>>{r}"),
}


def _fallback_workbook(path, sheets) -> Path | None:
    """
    Without xlsxwriter: one frame per sheet, no formatting, no charts, no
    formulas. The numbers are all there; only the presentation is lost. A run
    that produced valid results must not fail at the very end over an optional
    dependency.
    """
    try:
        with pd.ExcelWriter(path) as xl:
            for name, frame in sheets.items():
                f = frame if (frame is not None and not getattr(frame, "empty", True)) \
                    else pd.DataFrame({"note": ["no rows"]})
                f.to_excel(xl, sheet_name=str(name)[:31], index=False)
    except Exception:
        return None
    return Path(path)


# ==============================================================================
#  WORKBOOK 1 -- MARKET RESULTS
# ==============================================================================
def write_market_workbook(path, tables) -> Path | None:
    """
    Overall / Monthly / Weekly / Seasonal market results, the per-side audit
    table, the run setup and the metric dictionary.

    Sheet order is the reading order of the results chapter: the headline table
    first, then the same numbers resolved in time at three resolutions, then the
    evidence, then the settings, then the definitions.
    """
    T = tables
    if not _have_xlsxwriter():
        return _fallback_workbook(path, {
            SHEET["market_overall"]: T.get("market_overall"),
            SHEET["market_month"]  : T.get("market_month"),
            SHEET["market_week"]   : T.get("market_week"),
            SHEET["market_season"] : T.get("market_season"),
            SHEET["market_detail"] : T.get("market_detail"),
            SHEET["setup"]         : T.get("setup"),
            SHEET["defs"]          : T.get("defs_market"),
            SHEET["figures"]       : T.get("figures"),
        })

    import xlsxwriter
    wb = xlsxwriter.Workbook(str(path), {"nan_inf_to_errors": True})
    f  = _make_formats(wb)
    span = T.get("meta", {}).get("span", "")

    # ── Overall ───────────────────────────────────────────────────────────────
    name = SHEET["market_overall"]
    ws = wb.add_worksheet(name)
    r = _title(ws, f, 0, "Overall market results",
               "Whole run  |  %s  |  one row per market that was modelled; a "
               "market that is switched off has no row. Revenue = Sell - Buy "
               "and reconciles to the run total." % span)
    info = _put_table(ws, f, T.get("market_overall"), r,
                      formulas=FORMULAS_MARKET_OVERALL, total_row=True,
                      widths={"Capture definition": 46, "Market": 14})
    below = info["last"] + 3
    _chart(wb, ws, name, info, cat="Market",
           values=["Revenue [" + EUR + "]"],
           title="Net revenue by market", y_title=EUR, anchor="A%d" % (below + 1))
    _chart(wb, ws, name, info, cat="Market",
           values=["Sell [" + EUR + "]", "Buy [" + EUR + "]"],
           title="Gross legs by market", y_title=EUR, anchor="M%d" % (below + 1))
    _chart(wb, ws, name, info, cat="Market",
           values=["VW average sell price [" + EUR + "/MWh]",
                   "Market average [" + EUR + "/MWh]"],
           title="Achieved price vs. market benchmark",
           y_title=EUR + "/MWh", anchor="A%d" % (below + 21))
    _chart(wb, ws, name, info, cat="Market", values=["Capture rate [%]"],
           title="Capture rate (100 % = period average)", y_title="%",
           anchor="M%d" % (below + 21))

    # ── Monthly / Weekly / Seasonal ───────────────────────────────────────────
    for key, tag, cat, note in (
            ("market_month",  "month",  "Month",
             "One row per calendar month. Compare EUR/day where Coverage < 1."),
            ("market_week",   "week",   "Week",
             "One row per ISO week (Monday start). 'Week no.' is the numeric "
             "axis for charts; the label keeps the year."),
            ("market_season", "season", "Season",
             "Aggregated from the monthly table -- exact, because every month "
             "lies in exactly one season. Prices are NOT averaged across "
             "months; the re-weighted figure is the unit value.")):
        df = T.get(key)
        nm = SHEET[key]
        ws = wb.add_worksheet(nm)
        r = _title(ws, f, 0, nm, note)
        info = _put_table(ws, f, df, r,
                          formulas=(FORMULAS_MARKET_PERIOD if tag != "season"
                                    else None))
        if df is None or df.empty:
            continue
        below = info["last"] + 3
        _chart(wb, ws, nm, info, cat=cat, values=["Revenue [" + EUR + "]"],
               title="Market revenue per " + tag, y_title=EUR,
               anchor="A%d" % (below + 1))
        _chart(wb, ws, nm, info, cat=cat,
               values=["FCR [" + EUR + "]", "aFRR capacity [" + EUR + "]",
                       "aFRR energy [" + EUR + "]", "DAM [" + EUR + "]",
                       "IDM [" + EUR + "]", "Imbalance [" + EUR + "]"],
               title="Revenue by market per " + tag, y_title=EUR,
               stacked=True, anchor="M%d" % (below + 1))
        _chart(wb, ws, nm, info, cat=cat,
               values=["Energy (DAM) [kWh]", "Energy (IDM) [kWh]",
                       "Energy (aFRR) [kWh]", "Energy (Imbalance) [kWh]"],
               title="Traded energy per " + tag, y_title="kWh",
               anchor="A%d" % (below + 21))
        _chart(wb, ws, nm, info, cat=cat,
               values=["Capacity hours (FCR) [" + MWH + "]",
                       "Capacity hours (aFRR) [" + MWH + "]"],
               title="Reserved capacity per " + tag, y_title=MWH,
               anchor="M%d" % (below + 21))

    # ── Evidence, settings, definitions ───────────────────────────────────────
    ws = wb.add_worksheet(SHEET["market_detail"])
    r = _title(ws, f, 0, "Market detail, per product side",
               "Exactly as kpi_report computed it, at every resolution, with no "
               "aggregation. This is the sheet that answers a question about a "
               "number on the Overall sheet.")
    _put_table(ws, f, T.get("market_detail"), r)

    ws = wb.add_worksheet(SHEET["setup"])
    r = _title(ws, f, 0, "Run setup and solve quality",
               "Every setting that can change the answer, and the MIP gap that "
               "says whether the answer can be trusted.")
    _put_table(ws, f, T.get("setup"), r, widths={"Setting": 34, "Value": 60},
               freeze=False)

    ws = wb.add_worksheet(SHEET["defs"])
    r = _title(ws, f, 0, "Method and definitions",
               "Quotable verbatim in the methodology chapter.")
    _put_table(ws, f, T.get("defs_market"), r,
               widths={"Scope": 9, "Term": 24, "Unit": 10,
                       "Definition": 68, "Why it is defined this way": 68},
               freeze=False)
    ws.set_default_row(hide_unused_rows=False)

    if T.get("figures") is not None and not T["figures"].empty:
        ws = wb.add_worksheet(SHEET["figures"])
        r = _title(ws, f, 0, "Figure index",
                   "Every figure, and the sheet and columns it can be rebuilt "
                   "from without Python.")
        _put_table(ws, f, T["figures"][T["figures"]["Workbook"] != "local"], r,
                   widths={"Figure file": 40, "Shows": 46, "Source sheet": 26,
                           "Source columns": 60}, freeze=False)

    wb.close()
    return Path(path)


# ==============================================================================
#  WORKBOOK 2 -- LOCAL RESULTS
# ==============================================================================
def write_local_workbook(path, tables) -> Path | None:
    """
    Overall / Monthly / Weekly / Seasonal local results, battery utilisation, the
    two-ledger split, the run setup and the metric dictionary.

    The monthly and weekly sheets carry the fleet table first and the per-site
    matrix underneath it, on the same sheet, so a stacked chart and the numbers
    it was drawn from can never end up in different files.
    """
    T = tables
    if not _have_xlsxwriter():
        return _fallback_workbook(path, {
            SHEET["local_overall"]: T.get("local_overall"),
            SHEET["local_month"]  : T.get("local_month"),
            SHEET["local_week"]   : T.get("local_week"),
            SHEET["local_season"] : T.get("local_season"),
            SHEET["battery"]      : T.get("battery_overall"),
            SHEET["degradation"]  : T.get("degradation_overall"),
            SHEET["peak"]         : T.get("peak_site"),
            SHEET["ledger"]       : T.get("ledger"),
            SHEET["setup"]        : T.get("setup"),
            SHEET["defs"]         : T.get("defs_local"),
        })

    import xlsxwriter
    wb = xlsxwriter.Workbook(str(path), {"nan_inf_to_errors": True})
    f  = _make_formats(wb)
    span = T.get("meta", {}).get("span", "")

    # ── Overall ───────────────────────────────────────────────────────────────
    name = SHEET["local_overall"]
    ws = wb.add_worksheet(name)
    r = _title(ws, f, 0, "Overall local result",
               "Whole run  |  %s  |  one row per location. Savings [%%] is "
               "measured against the baseline IMPORT cost, never the signed net "
               "baseline. The TOTALS row sums what is additive and re-derives "
               "every ratio." % span)
    info = _put_table(ws, f, T.get("local_overall"), r,
                      formulas=FORMULAS_LOCAL_OVERALL, total_row=True,
                      widths={"Location": 26})
    below = info["last"] + 3
    _chart(wb, ws, name, info, cat="Location",
           values=["Savings [" + EUR + "]"],
           title="Tenant savings by location", y_title=EUR,
           anchor="A%d" % (below + 1))
    _chart(wb, ws, name, info, cat="Location",
           values=["Baseline cost [" + EUR + "]", "With battery [" + EUR + "]"],
           title="Cost with and without the battery", y_title=EUR,
           anchor="M%d" % (below + 1))
    _chart(wb, ws, name, info, cat="Location", values=["SCR", "SSR"],
           title="Self-consumption and self-sufficiency", y_title="-",
           anchor="A%d" % (below + 21))
    _chart(wb, ws, name, info, cat="Location",
           values=["SCR gain [pp]", "SSR gain [pp]"],
           title="Gain over the no-battery baseline", y_title="pp",
           anchor="M%d" % (below + 21))

    # ── Monthly / Weekly / Seasonal ───────────────────────────────────────────
    for key, tag, cat, pivot_key, note in (
            ("local_month",  "month",  "Month",  "local_site_month",
             "Fleet ledger per calendar month, with the per-site savings matrix "
             "underneath."),
            ("local_week",   "week",   "Week",   "local_site_week",
             "Fleet ledger per ISO week. Compare EUR/day where Coverage < 1."),
            ("local_season", "season", "Season", None,
             "Aggregated from the monthly table. Ratios re-derived from the "
             "summed energies, never averaged.")):
        df = T.get(key)
        nm = SHEET[key]
        ws = wb.add_worksheet(nm)
        r = _title(ws, f, 0, nm, note)
        info = _put_table(ws, f, df, r,
                          formulas=(FORMULAS_LOCAL_PERIOD if tag != "season"
                                    else None))
        if df is None or df.empty:
            continue
        below = info["last"] + 3

        pivot = T.get(pivot_key) if pivot_key else None
        if pivot is not None and not pivot.empty:
            ws.write_string(below, 0,
                            "Tenant savings per location [" + EUR + "] -- the "
                            "matrix behind the stacked chart", f["sub"])
            pinfo = _put_table(ws, f, pivot, below + 1, freeze=False)
            below = pinfo["last"] + 3
            _chart(wb, ws, nm, pinfo, cat="Period",
                   values=[c for c in pivot.columns
                           if c not in ("Period",) and not c.endswith("total")],
                   title="Tenant savings by location per " + tag, y_title=EUR,
                   stacked=True, anchor="M%d" % (below + 1))

        _chart(wb, ws, nm, info, cat=cat,
               values=["Savings [" + EUR + "]", "Market revenue [" + EUR + "]"],
               title="Where the benefit came from, per " + tag, y_title=EUR,
               stacked=True, anchor="A%d" % (below + 1))
        _chart(wb, ws, nm, info, cat=cat,
               values=["Baseline cost [" + EUR + "]", "With battery [" + EUR + "]"],
               title="Tenant cost with and without the battery, per " + tag,
               y_title=EUR, anchor="A%d" % (below + 21))
        _chart(wb, ws, nm, info, cat=cat, values=["SCR", "SSR"],
               title="Self-consumption and self-sufficiency per " + tag,
               y_title="ratio [0-1]", anchor="M%d" % (below + 21))

    # ── Battery utilisation ───────────────────────────────────────────────────
    nm = SHEET["battery"]
    ws = wb.add_worksheet(nm)
    r = _title(ws, f, 0, "Battery utilisation",
               "Throughput, cycling and SoC per location, whole run. Equivalent "
               "full cycles are measured against the USABLE window "
               "capacity*(soc_max-soc_min), not the nameplate.")
    info = _put_table(ws, f, T.get("battery_overall"), r, widths={"site": 26})
    if T.get("battery_overall") is not None and not T["battery_overall"].empty:
        below = info["last"] + 3
        _chart(wb, ws, nm, info, cat="site",
               values=["Equivalent full cycles"],
               title="Equivalent full cycles by location", y_title="cycles",
               anchor="A%d" % (below + 1))
        _chart(wb, ws, nm, info, cat="site",
               values=["Charged [kWh]", "Discharged [kWh]",
                       "Discharged to market [kWh]"],
               title="Throughput by location", y_title="kWh",
               anchor="M%d" % (below + 1))
    if T.get("battery_month") is not None and not T["battery_month"].empty:
        below = info["last"] + 42
        ws.write_string(below, 0, "Per month, per location", f["sub"])
        _put_table(ws, f, T["battery_month"], below + 1, freeze=False)

    # ── Degradation (wear) ────────────────────────────────────────────────────
    nm = SHEET["degradation"]
    ws = wb.add_worksheet(nm)
    r = _title(ws, f, 0, "Degradation (wear)",
               "Wear cost per location, whole run. 'Flat-equivalent' is what "
               "cycle_cost_eur_per_kwh alone would have charged for the SAME "
               "dispatch -- the premium column is the layered/Wöhler cost "
               "divided by that figure, and the two are equal by construction "
               "at degradation.reference_dod. Cost and premium are RUN-TOTAL "
               "figures (the depth term needs the whole stitched trajectory); "
               "see the sheet note in reporting.py for what that means for the "
               "monthly rows below.")
    deg_run = T.get("degradation_overall")
    info = _put_table(ws, f, deg_run, r, widths={"site": 26})
    if deg_run is not None and not deg_run.empty:
        below = info["last"] + 3
        _chart(wb, ws, nm, info, cat="site",
               values=["Degradation cost [" + EUR + "] (approx., see note)",
                       "Flat-equivalent cost [" + EUR + "]"],
               title="Wear cost: modelled vs. flat-equivalent, by location",
               y_title=EUR, anchor="A%d" % (below + 1))
        _chart(wb, ws, nm, info, cat="site",
               values=["Mean cycle depth [frac]"],
               title="Mean cycle depth by location (Wöhler sites only)",
               y_title="fraction of nameplate", anchor="M%d" % (below + 1))
    dm = T.get("degradation_month")
    if dm is not None and not dm.empty:
        below = info["last"] + 42
        ws.write_string(below, 0,
                        "Per month, per location -- throughput and the "
                        "flat-equivalent cost scope correctly per month; the "
                        "degradation-cost and premium columns are the RUN-TOTAL "
                        "premium applied pro-rata (see sheet note above)",
                        f["sub"])
        _put_table(ws, f, dm, below + 1, freeze=False)

    # ── Peak & grid limits ────────────────────────────────────────────────────
    nm = SHEET["peak"]
    ws = wb.add_worksheet(nm)
    r = _title(ws, f, 0, "Peak and grid limits",
               "HOW OFTEN, WHEN and BY HOW MUCH the peak limit was breached, "
               "and how much of the underlying peak problem the battery "
               "removed. Measured on the HOUSEHOLD flow — peak shaving is a "
               "local service and market dispatch is outside the rule; the "
               "meter flow appears on the local sheets as the 'physical' and "
               "'caused by market' columns. Counts and kWh only — the "
               "optimiser's 100 " + EUR + "/kWh penalty is a numerical device, "
               "not a cash flow, and appears in no euro figure anywhere in "
               "this workbook.")
    info = _put_table(ws, f, T.get("peak_site"), r, total_row=True,
                      widths={"Location": 26})
    below = info["last"] + 3

    if T.get("peak_site") is not None and not T["peak_site"].empty:
        _chart(wb, ws, nm, info, cat="Location",
               values=["Steps over limit without battery", "Steps shaved",
                       "Steps still violating"],
               title="Peak problem, and what the battery did about it",
               y_title="steps", anchor="A%d" % (below + 1))
        _chart(wb, ws, nm, info, cat="Location",
               values=["Excess energy total [kWh]", "Energy shaved [kWh]"],
               title="Overshoot energy: removed vs. remaining", y_title="kWh",
               anchor="M%d" % (below + 1))
        below += 21

    #   WHEN. Three tables underneath one another, because "when" has three
    #   answers at three resolutions and the reader needs all of them: which
    #   month, which week, and — the one a calendar cannot show — which hour.
    for key, cat, caption in (
            ("peak_month", "Month",
             "Per month — when were there the most violations"),
            ("peak_week", "Week",
             "Per ISO week — the same question at finer resolution"),
            ("peak_hour", "Hour of day",
             "Per hour of day, whole fleet, whole run — a connection problem "
             "is a time-of-day phenomenon before it is a calendar one")):
        df = T.get(key)
        if df is None or df.empty:
            continue
        ws.write_string(below, 0, caption, f["sub"])
        pinfo = _put_table(ws, f, df, below + 1, freeze=False)
        below = pinfo["last"] + 3
        _chart(wb, ws, nm, pinfo, cat=cat,
               values=["Violating steps", "Steps shaved"],
               title=caption.split(" — ")[0], y_title="steps",
               anchor="A%d" % (below + 1))
        _chart(wb, ws, nm, pinfo, cat=cat,
               values=["Excess energy [kWh]", "Energy shaved [kWh]"],
               title=caption.split(" — ")[0] + " (energy)", y_title="kWh",
               anchor="M%d" % (below + 1))
        below += 21

    df = T.get("peak_site_month")
    if df is not None and not df.empty:
        ws.write_string(below, 0, "Per month and location — the matrix behind "
                                  "the charts above", f["sub"])
        _put_table(ws, f, df, below + 1, freeze=False)

    # ── Ledger ────────────────────────────────────────────────────────────────
    nm = SHEET["ledger"]
    ws = wb.add_worksheet(nm)
    r = _title(ws, f, 0, "Ledger and objective",
               "The only sheet where tenant money and housing-company money "
               "appear together. Wear is derived by subtraction from the two "
               "net ledgers. The peak penalty is NOT deducted anywhere: it is "
               "a numerical device in the optimiser, not a cash flow. The grid "
               "limits appear at the bottom as counts and kWh.")
    _put_table(ws, f, T.get("ledger"), r,
               widths={"Metric": 38, "Value": 16, "Unit": 8,
                       "How it is computed": 76}, freeze=False)

    # ── Settings, definitions, figure index ───────────────────────────────────
    ws = wb.add_worksheet(SHEET["setup"])
    r = _title(ws, f, 0, "Run setup and solve quality",
               "Every setting that can change the answer, and the MIP gap that "
               "says whether the answer can be trusted.")
    _put_table(ws, f, T.get("setup"), r, widths={"Setting": 34, "Value": 60},
               freeze=False)

    ws = wb.add_worksheet(SHEET["defs"])
    r = _title(ws, f, 0, "Method and definitions",
               "Quotable verbatim in the methodology chapter.")
    _put_table(ws, f, T.get("defs_local"), r,
               widths={"Scope": 9, "Term": 24, "Unit": 10,
                       "Definition": 68, "Why it is defined this way": 68},
               freeze=False)

    if T.get("figures") is not None and not T["figures"].empty:
        ws = wb.add_worksheet(SHEET["figures"])
        r = _title(ws, f, 0, "Figure index",
                   "Every figure, and the sheet and columns it can be rebuilt "
                   "from without Python.")
        _put_table(ws, f, T["figures"][T["figures"]["Workbook"] != "market"], r,
                   widths={"Figure file": 40, "Shows": 46, "Source sheet": 26,
                           "Source columns": 60}, freeze=False)

    wb.close()
    return Path(path)


# ==============================================================================
#  MATPLOTLIB FIGURES
# ==============================================================================
#   Deliberately built through matplotlib.figure.Figure and an explicit Agg
#   canvas rather than through pyplot. pyplot owns global state: in Spyder it
#   would push every one of these into the inline console at the end of the run,
#   and matplotlib.use("Agg") would silently change the backend for the user's
#   own plotting for the rest of the session. A bare Figure touches neither.
#
#   Every figure here is drawn from the SAME DataFrame that was written to Excel,
#   never from an array, so "the chart and the sheet disagree" is not a state the
#   report can reach.
#   Keyed by BOTH spellings a market appears under: the row label on the Overall
#   sheet ("aFRR (Cap)") and the column label on the periodic sheets ("aFRR
#   capacity"). Without the aliases two different markets fall through to the
#   generic palette and can be drawn in the same colour on a stacked chart --
#   which is a figure that misreports the result, not a cosmetic slip.
MARKET_COLORS = {
    "FCR"            : "#4c72b0",
    "aFRR (Cap)"     : "#dd8452",
    "aFRR capacity"  : "#dd8452",
    "aFRR (Ene)"     : "#c44e52",
    "aFRR energy"    : "#c44e52",
    "DAM"            : "#55a868",
    "IDM"            : "#8172b3",
    "Imbalance"      : "#b8860b",
    "TOTAL"          : "#4d4d4d",
    "Savings"        : "#4c72b0",
    "Market revenue" : "#dd8452",
}
SITE_COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3",
               "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd"]


def _source_label(ax, text, keep_xlabel=False):
    """
    Put the provenance line on the x-axis label rather than in figure
    coordinates.

    matplotlib places an axis label BELOW the tick labels, whatever their
    rotation, so a site name rotated 30 degrees can never overprint the source
    line -- which it does the moment the label is anchored to the figure instead.
    """
    if keep_xlabel and ax.get_xlabel():
        text = ax.get_xlabel() + "        " + text
    ax.set_xlabel(text, fontsize=7, color="#8a8a87", loc="left", labelpad=8)


class _GuardedFigures:
    """
    A FigureSet that survives one broken figure.

    THIS EXISTS BECAUSE OF A MEASURED FAILURE, not as a precaution. A single
    undefined name inside the argument list of ONE figure call raised a
    NameError that propagated out of write_figures; the caller catches every
    exception around the whole call, printed one line, and the run silently
    kept the twenty figures that come after it from the PREVIOUS run — same
    file names, older timestamps, no error visible in the figure folder. A
    stale figure that looks current is the worst possible failure mode for a
    results chapter, because nothing about the file says it is stale.

    Every attribute access is forwarded. Callables come back wrapped so a
    failure costs exactly the one figure that failed, names it on the console
    and lets the rest of the set be drawn. Non-callables (`ok`, `index`) pass
    through unchanged.
    """

    def __init__(self, figureset):
        self._fs = figureset

    def __getattr__(self, name):
        attr = getattr(self._fs, name)
        if not callable(attr):
            return attr

        def _call(*args, **kwargs):
            try:
                return attr(*args, **kwargs)
            except Exception as exc:
                print("  ⚠  figure %r skipped: %s: %s"
                      % (kwargs.get("stem", name), type(exc).__name__, exc))
                return None
        return _call


class FigureSet:
    """
    Writes the figures and keeps the index that says how to rebuild each one.

    The index is not decoration. A results chapter is defended by pointing at the
    two columns a figure came from; a PNG whose provenance lives only in a script
    is not evidence.
    """

    def __init__(self, out_dir, *, dpi=200, formats=("png", "pdf")):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dpi = int(dpi)
        self.formats = tuple(formats)
        self.index = []
        self.ok = True
        try:
            from matplotlib.figure import Figure                    # noqa: F401
            from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: F401
        except Exception:
            self.ok = False

    # -- plumbing --------------------------------------------------------------
    def _new(self, size=(9.0, 4.6)):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig = Figure(figsize=size, dpi=self.dpi)
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.grid(axis="y", color="#e0e0e0", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        return fig, ax

    @staticmethod
    def _headroom(ax, frac=0.24):
        """
        Reserve space above the tallest bar for the legend.

        Cheaper and more predictable than placing the legend outside the axes,
        which changes the figure's aspect ratio and therefore the point size of
        the text once the PDF is scaled into the thesis.
        """
        lo, hi = ax.get_ylim()
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            ax.set_ylim(lo, hi + frac * (hi - lo))

    def _save(self, fig, stem, *, workbook, shows, sheet, columns, note=""):
        files = []
        for ext in self.formats:
            path = self.dir / ("%s.%s" % (stem, ext))
            try:
                fig.savefig(path, bbox_inches="tight", facecolor="white")
                files.append(path)
            except Exception:
                pass
        self.index.append({
            "Figure file"   : stem + "." + (self.formats[0] if self.formats else "png"),
            "Workbook"      : workbook,
            "Shows"         : shows,
            "Source sheet"  : sheet,
            "Source columns": columns,
            "Note"          : note,
        })
        return files

    @staticmethod
    def _num(df, col):
        return pd.to_numeric(df[col], errors="coerce").to_numpy(float)

    def _drop_total(self, df, cat):
        """A TOTAL row belongs in a table, never in a bar chart of its parts."""
        if df is None or df.empty or cat not in df.columns:
            return df
        return df[~df[cat].astype(str).str.upper().isin(("TOTAL", "TOTALS"))]

    # -- primitives ------------------------------------------------------------
    def bar(self, df, cat, value, *, stem, title, ylabel, workbook, sheet,
            hline=None, colors=None, rotate=0, note="", size=(9.0, 4.6)):
        if not self.ok or df is None or df.empty or value not in df.columns:
            return
        d = self._drop_total(df, cat)
        x = np.arange(len(d))
        y = self._num(d, value)
        if not np.isfinite(y).any():
            return
        fig, ax = self._new(size)
        cols = colors or [MARKET_COLORS.get(str(c).split(" [")[0],
                                            SITE_COLORS[i % len(SITE_COLORS)])
                          for i, c in enumerate(d[cat])]
        ax.bar(x, np.nan_to_num(y), color=cols, zorder=3, width=0.7)
        if hline is not None:
            ax.axhline(hline, color="#c44e52", linewidth=1.1, linestyle="--",
                       zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in d[cat]], rotation=rotate,
                           ha="right" if rotate else "center", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=12, color="#1a365d")
        _source_label(ax, "source: %s  |  %s / %s" % (sheet, cat, value))
        return self._save(fig, stem, workbook=workbook, shows=title, sheet=sheet,
                          columns="%s, %s" % (cat, value), note=note)

    def bar_pair(self, df, cat, bar_value, bar2_value, *, stem, title,
                bar_label, bar2_label, workbook, sheet, bar_color="#4c72b0",
                bar2_color="#c44e52", rotate=0, note="", size=(9.5, 4.8)):
        """
        Two bars per category, side by side, each on its OWN y-axis.

        For pairing an absolute quantity with the ratio measuring the same
        thing — savings in EUR next to savings as a percentage of baseline
        import cost, for instance — as two bars rather than a bar and a line,
        which reads more consistently when neither series is a trend over an
        ordered axis (the categories here are locations, not time).

        Two independent axes (matplotlib twinx) so EUR and % are never forced
        onto a shared range, which would flatten whichever series has the
        smaller relative spread. `ax2.patch` is hidden so the first axis's
        bars stay visible underneath the second axis's plotting area, and
        `ax2.set_zorder` keeps its bars drawn on top rather than behind ax's
        gridlines.
        """
        if not self.ok or df is None or df.empty:
            return
        if bar_value not in df.columns or bar2_value not in df.columns:
            return
        d = self._drop_total(df, cat)
        x = np.arange(len(d))
        y1 = self._num(d, bar_value)
        y2 = self._num(d, bar2_value)
        if not np.isfinite(y1).any() and not np.isfinite(y2).any():
            return
        fig, ax = self._new(size)
        w = 0.35
        b1 = ax.bar(x - w / 2, np.nan_to_num(y1), width=w, color=bar_color,
                    zorder=3, label=bar_label)
        ax.set_ylabel(bar_label, color=bar_color)
        ax.tick_params(axis="y", colors=bar_color)

        ax2 = ax.twinx()
        ax2.set_zorder(ax.get_zorder() + 1)
        ax2.patch.set_visible(False)
        b2 = ax2.bar(x + w / 2, np.nan_to_num(y2), width=w, color=bar2_color,
                     zorder=3, label=bar2_label)
        ax2.set_ylabel(bar2_label, color=bar2_color)
        ax2.tick_params(axis="y", colors=bar2_color)
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)

        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in d[cat]], rotation=rotate,
                           ha="right" if rotate else "center", fontsize=8)
        ax.set_title(title, fontsize=12, color="#1a365d")
        ax.legend([b1, b2], [bar_label, bar2_label], frameon=False, fontsize=8,
                  loc="upper center", ncol=2)
        self._headroom(ax)
        _source_label(ax, "source: %s  |  %s vs %s, %s"
                      % (sheet, cat, bar_value, bar2_value))
        return self._save(fig, stem, workbook=workbook, shows=title, sheet=sheet,
                          columns="%s, %s, %s" % (cat, bar_value, bar2_value),
                          note=note)

    def grouped(self, df, cat, values, *, stem, title, ylabel, workbook, sheet,
                colors=None, rotate=0, note="", size=(9.0, 4.6), hline=None):
        if not self.ok or df is None or df.empty:
            return
        have = [v for v in values if v in df.columns]
        if not have:
            return
        d = self._drop_total(df, cat)
        x = np.arange(len(d))
        w = 0.8 / len(have)
        fig, ax = self._new(size)
        for i, v in enumerate(have):
            ax.bar(x + i * w - 0.4 + w / 2, np.nan_to_num(self._num(d, v)),
                   width=w, label=v,
                   color=(colors or SITE_COLORS)[i % len(colors or SITE_COLORS)],
                   zorder=3)
        if hline is not None:
            ax.axhline(hline, color="#c44e52", linewidth=1.1, linestyle="--",
                       zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in d[cat]], rotation=rotate,
                           ha="right" if rotate else "center", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=12, color="#1a365d")
        self._headroom(ax)
        ax.legend(frameon=False, fontsize=8, ncol=min(len(have), 4),
                  loc="upper center")
        _source_label(ax, "source: %s  |  %s vs %s"
                      % (sheet, cat, ", ".join(have)))
        return self._save(fig, stem, workbook=workbook, shows=title, sheet=sheet,
                          columns="%s, %s" % (cat, ", ".join(have)), note=note)

    def mirrored(self, df, cat, up_values, down_values, *, stem, title, ylabel,
                 workbook, sheet, up_limit=None, down_limit=None,
                 up_label="IMPORT", down_label="EXPORT", up_colors=None,
                 down_colors=None, rotate=0, note="", size=(10.0, 5.4)):
        """
        One category, TWO DIRECTIONS, drawn as a diverging bar chart.

        Import is plotted upwards and export downwards from a shared zero line,
        so that both directions of the same connection sit in one figure and
        can be read against their own limit.

        WHY NOT TWO SEPARATE FIGURES. A connection has one rating and two ways
        to breach it, and which of the two binds is the whole question at a
        site with a large PV field: there the import side typically never
        comes close while the export side is the one that decides whether the
        array can be built out. Splitting the directions across two figures
        makes that comparison a page turn instead of a glance, and an import
        figure ALONE — which is what this figure replaced for a while — reads
        as "no peak problem here", which is exactly the wrong conclusion.

        The y axis carries MAGNITUDES in both halves: the downward bars are
        drawn negative but labelled positive, because an export peak of 24 kW
        is 24 kW of power, not -24 kW. The two limits are drawn as dashed
        segments per category rather than as one axis-wide line, since every
        location has its own rating in each direction.
        """
        if not self.ok or df is None or df.empty:
            return
        up   = [v for v in up_values   if v in df.columns]
        down = [v for v in down_values if v in df.columns]
        if not up and not down:
            return
        d = self._drop_total(df, cat)
        x = np.arange(len(d))
        n = max(len(up), len(down))
        w = 0.8 / max(n, 1)
        fig, ax = self._new(size)
        up_c   = up_colors   or ["#8c8c8c", "#4c72b0", "#55a868"]
        down_c = down_colors or ["#c8c8c8", "#dd8452", "#937860"]
        for i, v in enumerate(up):
            ax.bar(x + i * w - 0.4 + w / 2, np.nan_to_num(self._num(d, v)),
                   width=w, label="%s — %s" % (up_label.lower(), v),
                   color=up_c[i % len(up_c)], zorder=3)
        for i, v in enumerate(down):
            ax.bar(x + i * w - 0.4 + w / 2, -np.nan_to_num(self._num(d, v)),
                   width=w, label="%s — %s" % (down_label.lower(), v),
                   color=down_c[i % len(down_c)], zorder=3)
        #   Per-category limit segments, one per direction. Drawn across the
        #   full width of the category slot so the eye reads them as belonging
        #   to that location and not to the axis.
        lim_drawn = False
        for sign, col in ((1.0, up_limit), (-1.0, down_limit)):
            if col is None or col not in d.columns:
                continue
            vals = np.nan_to_num(self._num(d, col))
            for xi, lv in zip(x, vals):
                if not np.isfinite(lv) or lv == 0:
                    continue
                ax.plot([xi - 0.42, xi + 0.42], [sign * lv, sign * lv],
                        color="#c44e52", linewidth=1.3, linestyle="--",
                        zorder=5,
                        label=("connection limit (that direction)"
                               if not lim_drawn else None))
                lim_drawn = True
        ax.axhline(0.0, color="#333333", linewidth=1.0, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in d[cat]], rotation=rotate,
                           ha="right" if rotate else "center", fontsize=8)
        #   Magnitudes on both halves.
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _pos: "%g" % abs(v)))
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=12, color="#1a365d")
        lo, hi = ax.get_ylim()
        span = max(abs(lo), abs(hi))
        ax.set_ylim(-span * 1.12, span * 1.30)
        ax.annotate("%s \u2191" % up_label, xy=(1.005, 0.5), xycoords="axes fraction",
                    va="bottom", fontsize=8, color="#5a6b7a")
        ax.annotate("%s \u2193" % down_label, xy=(1.005, 0.5), xycoords="axes fraction",
                    va="top", fontsize=8, color="#5a6b7a")
        #   Bars first, the limit legend entry last: the limit is a reference
        #   line, not a series, and matplotlib would otherwise order it by
        #   artist creation and put it in front of the data it refers to.
        handles, labels = ax.get_legend_handles_labels()
        order = ([i for i, l in enumerate(labels) if "limit" not in l.lower()]
                 + [i for i, l in enumerate(labels) if "limit" in l.lower()])
        ax.legend([handles[i] for i in order], [labels[i] for i in order],
                  frameon=False, fontsize=7.5, ncol=3, loc="upper center")
        _source_label(ax, "source: %s  |  %s vs %s"
                      % (sheet, cat, ", ".join(up + down)))
        return self._save(fig, stem, workbook=workbook, shows=title, sheet=sheet,
                          columns="%s, %s" % (cat, ", ".join(up + down)),
                          note=note)

    def stacked(self, df, cat, values, *, stem, title, ylabel, workbook, sheet,
                colors=None, rotate=0, note="", size=(9.5, 4.8)):
        if not self.ok or df is None or df.empty:
            return
        have = [v for v in values if v in df.columns]
        if not have:
            return
        d = self._drop_total(df, cat)
        x = np.arange(len(d))
        fig, ax = self._new(size)
        #   Positive and negative contributions are stacked away from zero
        #   separately. A negative aFRR-down settlement stacked on top of a
        #   positive DAM revenue would hide both.
        pos = np.zeros(len(d))
        neg = np.zeros(len(d))
        pal = colors or [MARKET_COLORS.get(str(v).split(" [")[0],
                                           SITE_COLORS[i % len(SITE_COLORS)])
                         for i, v in enumerate(have)]
        for i, v in enumerate(have):
            y = np.nan_to_num(self._num(d, v))
            up, dn = np.clip(y, 0, None), np.clip(y, None, 0)
            ax.bar(x, up, bottom=pos, color=pal[i % len(pal)], zorder=3,
                   width=0.75, label=v)
            ax.bar(x, dn, bottom=neg, color=pal[i % len(pal)], zorder=3,
                   width=0.75)
            pos += up
            neg += dn
        if (neg < 0).any():
            ax.axhline(0.0, color="#4d4d4d", linewidth=0.9, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in d[cat]], rotation=rotate,
                           ha="right" if rotate else "center", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=12, color="#1a365d")
        self._headroom(ax)
        ax.legend(frameon=False, fontsize=8, ncol=min(len(have), 4),
                  loc="upper center")
        _source_label(ax, "source: %s  |  %s vs %s"
                      % (sheet, cat, ", ".join(have)))
        return self._save(fig, stem, workbook=workbook, shows=title, sheet=sheet,
                          columns="%s, %s" % (cat, ", ".join(have)), note=note)

    def lines(self, df, cat, values, *, stem, title, ylabel, workbook, sheet,
              rotate=0, note="", size=(9.0, 4.2), ylim=None, hline=None,
              colors=None):
        if not self.ok or df is None or df.empty:
            return
        have = [v for v in values if v in df.columns]
        if not have:
            return
        d = self._drop_total(df, cat)
        x = np.arange(len(d))
        fig, ax = self._new(size)
        pal = colors or [MARKET_COLORS.get(str(v).split(" [")[0],
                                           SITE_COLORS[i % len(SITE_COLORS)])
                         for i, v in enumerate(have)]
        for i, v in enumerate(have):
            ax.plot(x, self._num(d, v), marker="o", markersize=3.5,
                    linewidth=1.6, label=v, color=pal[i % len(pal)],
                    zorder=3)
        if hline is not None:
            ax.axhline(hline, color="#c44e52", linewidth=1.1, linestyle="--",
                       zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in d[cat]], rotation=rotate,
                           ha="right" if rotate else "center", fontsize=8)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=12, color="#1a365d")
        self._headroom(ax)
        ax.legend(frameon=False, fontsize=8, ncol=min(len(have), 4),
                  loc="upper center")
        _source_label(ax, "source: %s  |  %s vs %s"
                      % (sheet, cat, ", ".join(have)))
        return self._save(fig, stem, workbook=workbook, shows=title, sheet=sheet,
                          columns="%s, %s" % (cat, ", ".join(have)), note=note)

    def price_capture_by_period(self, df, cat, panels, *, stem, title,
                                workbook, sheet, rotate=45, note="",
                                size=(9.5, 6.6)):
        """
        One stacked subplot per energy market: achieved (VWAP) sell price
        against the market-average benchmark, over the period axis, with the
        captured premium shaded between the two lines.

        `panels` is a list of (label, vwap_col, avg_col, color) tuples, one
        per subplot, top to bottom -- built for period tables (Monthly /
        Weekly Market Results), where each energy market carries its own
        VWAP/benchmark column pair (see build_market_periodic). The Overall
        sheet has only one point per market, which is exactly why this
        figure needs the period table instead; the Overall sheet keeps the
        aggregated VW average / market average / capture-rate columns
        untouched for anyone who wants the single-number version.
        """
        if not self.ok or df is None or df.empty:
            return
        panels = [(lab, vc, ac, col) for lab, vc, ac, col in panels
                  if vc in df.columns and ac in df.columns]
        if not panels:
            return
        d = self._drop_total(df, cat)
        x = np.arange(len(d))

        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig = Figure(figsize=size, dpi=self.dpi)
        FigureCanvasAgg(fig)
        axes = fig.subplots(len(panels), 1, sharex=True)
        axes = np.atleast_1d(axes)

        cols_used = []
        for i, (ax, (label, vwap_col, avg_col, color)) in enumerate(
                zip(axes, panels)):
            ax.grid(axis="y", color="#e0e0e0", linewidth=0.7, zorder=0)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            y_vwap = self._num(d, vwap_col)
            y_avg = self._num(d, avg_col)
            ax.plot(x, y_vwap, color=color, marker="o", markersize=3.5,
                    linewidth=1.6, label="Achieved (VWAP)", zorder=3)
            ax.plot(x, y_avg, color="#8c8c8c", linestyle="--", marker="s",
                    markersize=3, linewidth=1.3, label="Market average",
                    zorder=3)
            ax.fill_between(x, y_avg, y_vwap, where=(y_vwap >= y_avg),
                            color=color, alpha=0.15, zorder=2)
            ax.set_ylabel(label + " price [" + EUR + "/MWh]")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
            if i < len(panels) - 1:
                ax.tick_params(axis="x", labelbottom=False)
            cols_used += [vwap_col, avg_col]

        axes[0].set_title(title, fontsize=12, color="#1a365d")
        axes[-1].set_xticks(x)
        axes[-1].set_xticklabels([str(v) for v in d[cat]], rotation=rotate,
                                 ha="right" if rotate else "center",
                                 fontsize=8)
        _source_label(axes[-1], "source: %s  |  %s" % (sheet,
                                                        ", ".join(cols_used)))
        fig.tight_layout()
        return self._save(fig, stem, workbook=workbook, shows=title,
                          sheet=sheet, columns="%s, %s" % (cat,
                          ", ".join(cols_used)), note=note)

    def ledger_waterfall(self, ledger_df, *, stem, title, workbook, sheet,
                         note="", size=(10.5, 5.0)):
        """
        Gross -> wear -> net decomposition for both ledgers, plus the
        cooperative total, read off the seven named rows of the "Ledger &
        Objective" sheet.

        No peak penalty appears here, by construction: build_ledger()
        already keeps it off this sheet entirely (it is a numerical
        dominance device inside the optimiser, never invoiced to anybody
        -- see that function's docstring), so every bar this method draws
        is a real cash quantity, not a mix of cash and a solver artefact.

        Wear rows are stored as positive deductions; this method negates
        them so the waterfall shows them the way a waterfall needs to --
        as the piece removed between the gross bar and the net bar next
        to it.
        """
        if not self.ok or ledger_df is None or ledger_df.empty:
            return
        if "Metric" not in ledger_df.columns or "Value" not in ledger_df.columns:
            return
        vals = dict(zip(ledger_df["Metric"].astype(str),
                        pd.to_numeric(ledger_df["Value"], errors="coerce")))
        #   The total row is labelled by ledger basis: "Cooperative value
        #   (L + M)" (net_of_wear) or "Total benefit (L + M)" (bill).
        total_key = next((k for k in ("Cooperative value (L + M)",
                                      "Total benefit (L + M)") if k in vals),
                         None)
        order = ["Tenant savings", "LEDGER L - tenants",
                 "Market revenue (housing association)",
                 "LEDGER M - housing association"]
        if total_key is None or not all(
                k in vals and np.isfinite(vals[k]) for k in order + [total_key]):
            return
        basis = str(dict(zip(ledger_df["Metric"].astype(str),
                             ledger_df["Value"])).get("Tenant ledger basis",
                                                      "net_of_wear")).lower()
        #   The deductions are read as differences, so the bars always add up
        #   to the ledgers whatever the basis puts between them.
        ded_L = vals["Tenant savings"] - vals["LEDGER L - tenants"]
        ded_M = (vals["Market revenue (housing association)"]
                 - vals["LEDGER M - housing association"])
        if basis == "bill":
            lbl_L, lbl_M = "Local\ndeduction", "Battery\nstandby"
        else:
            lbl_L, lbl_M = "Local\nwear", "Market wear\n+ standby"
        order = order + [total_key]

        labels = ["Tenant\nsavings", lbl_L,
                  "Ledger L\n(tenants)", "Market\nrevenue\n(gross)",
                  lbl_M, "Ledger M\n(housing\nassociation)",
                  total_key.replace(" (L + M)", "\n(L + M)")]
        values = [vals["Tenant savings"], -ded_L,
                  vals["LEDGER L - tenants"],
                  vals["Market revenue (housing association)"],
                  -ded_M, vals["LEDGER M - housing association"],
                  vals[total_key]]
        colors = [MARKET_COLORS["Savings"], "#c7c7c7", "#55a868",
                  MARKET_COLORS["Market revenue"], "#c7c7c7", "#8172b3",
                  MARKET_COLORS["TOTAL"]]
        #   Under the bill basis nothing stands between the tenant saving and
        #   ledger L; an empty deduction bar would only suggest otherwise.
        if basis == "bill" and abs(ded_L) < 0.005:
            del labels[1], values[1], colors[1]
        #   Dotted separators after ledger L and after ledger M.
        seps = [labels.index("Ledger L\n(tenants)") + 0.5,
                len(labels) - 1.5]

        fig, ax = self._new(size)
        x = np.arange(len(labels))
        ax.bar(x, values, color=colors, width=0.62, zorder=3)
        ax.axhline(0, color="#333333", linewidth=0.9, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel(EUR + " over the run")
        ax.set_title(title, fontsize=12, color="#1a365d")
        span = max(values) - min(values)
        off = span * 0.02 if span else 1.0
        for xi, v in zip(x, values):
            va = "bottom" if v >= 0 else "top"
            ax.text(xi, v + (off if v >= 0 else -off),
                    ("\u2212" if v < -0.5 else "") + EUR
                    + "{:,.0f}".format(abs(v)), ha="center", va=va,
                    fontsize=8)
        for _sx in seps:
            ax.axvline(_sx, color="#bbbbbb", linewidth=0.8, linestyle=":",
                       zorder=2)
        _source_label(ax, "source: %s  |  Metric, Value (named rows)"
                      % sheet)
        return self._save(fig, stem, workbook=workbook, shows=title,
                          sheet=sheet, columns=", ".join(order), note=note)

    def solve_time(self, windows, *, stem="run_solve_time"):
        """
        Solve seconds per window with the MIP gap on a second axis.

        In the methodology chapter this is the figure that justifies the
        commitment length and the time limit; in the results chapter it is the
        caveat on every market share quoted, because a window that stopped above
        a 5 % gap returned the best schedule FOUND, not the optimum.
        """
        if not self.ok or not windows:
            return
        sec = np.asarray([w.get("seconds") for w in windows], dtype=float)
        gap = np.asarray([np.nan if w.get("mip_gap_pct") is None
                          else w["mip_gap_pct"] for w in windows], dtype=float)
        if not np.isfinite(sec).any():
            return
        fig, ax = self._new((9.5, 4.2))
        x = np.arange(1, sec.size + 1)
        ax.bar(x, np.nan_to_num(sec), color="#4c72b0", zorder=3, width=0.75,
               label="solve time [s]")
        ax.axhline(float(np.nanmedian(sec)), color="#4d4d4d", linestyle="--",
                   linewidth=1.0, zorder=4, label="median")
        ax.set_xlabel("window")
        ax.set_ylabel("solve time [s]")
        if np.isfinite(gap).any():
            ax2 = ax.twinx()
            ax2.plot(x, gap, color="#c44e52", marker="o", markersize=3,
                     linewidth=1.3, label="MIP gap [%]", zorder=5)
            ax2.set_ylabel("MIP gap [%]", color="#c44e52")
            ax2.spines["top"].set_visible(False)
            ax2.tick_params(axis="y", colors="#c44e52")
        ax.set_title("Solve time and solution quality per window", fontsize=12,
                     color="#1a365d")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        _source_label(ax, "source: report.xlsx / windows  |  seconds, "
                          "mip_gap_pct", keep_xlabel=True)
        return self._save(fig, stem, workbook="both",
                          shows="Solve time and MIP gap per window",
                          sheet="report.xlsx / windows",
                          columns="window, seconds, mip_gap_pct",
                          note="the caveat on every market share quoted")

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.index, columns=["Figure file", "Workbook",
                                                 "Shows", "Source sheet",
                                                 "Source columns", "Note"])



# ==============================================================================
#  LOCATION GROUPING  (figures only)
# ==============================================================================
#   A system name of the form "<Location> / <connection>" belongs to <Location>.
#   Everything before the first separator is the location; a name without the
#   separator is its own location.
LOCATION_SEPARATOR = " / "


def _vdiv(num, den, scale=1.0):
    """
    Vectorised twin of _div, for use inside a `formula` callable in
    _group_by_location: those run over `out`, a column with one value per
    LOCATION, and _div's `_f()` core is scalar-only -- calling it on a Series
    swallows the ambiguous-truth-value error and quietly returns NaN for the
    whole column, which is exactly the failure this function exists to avoid.
    """
    n = pd.to_numeric(pd.Series(num), errors="coerce").to_numpy(float)
    d = pd.to_numeric(pd.Series(den), errors="coerce").to_numpy(float)
    out = np.full(n.shape, np.nan)
    ok = np.isfinite(n) & np.isfinite(d) & (np.abs(d) > 1e-12)
    out[ok] = n[ok] / d[ok] * scale
    return out


def _base_location(name):
    """
    Collapse a per-connection system name down to its parent LOCATION, for
    FIGURES ONLY -- see the note on _group_by_location below.

    Rule: everything before the first LOCATION_SEPARATOR (" / ") is the
    location. A fleet that names its systems "Block A / Stairwell 1",
    "Block A / Stairwell 2", "Block A / PV only" therefore collapses onto
    "Block A" without a lookup table that would need updating every time a
    connection is renamed or added.

    A name without the separator -- a stand-alone community battery, or a
    "TOTAL"/"TOTALS" row or column -- is returned unchanged and keeps its own
    group, which is exactly the behaviour wanted for both: a stand-alone asset
    is already its own location, and a totals row must never be folded into one.
    """
    if not isinstance(name, str):
        return name
    s = name.strip()
    if LOCATION_SEPARATOR in s:
        return s.split(LOCATION_SEPARATOR, 1)[0].strip()
    return s


def _group_by_location(df, cat, *, wavg=None, formula=None, min_cols=(),
                       max_cols=(), any_cols=(), first_cols=(), drop_cols=(),
                       sum_cols=None):
    """
    Collapse per-connection rows to per-LOCATION rows, for one figure.

    THIS NEVER TOUCHES AN EXCEL TABLE. It runs on a COPY, called from
    write_figures immediately before the chart that needs it, and its output
    is used for nothing else. Every table builder above (build_local_overall,
    build_battery_table, ...) still produces one row per connection, and that
    resolution is what lands in the workbook unchanged -- the model optimised
    each connection separately, with its own meter, battery and peak limit,
    so the workbook keeps that detail. A bar chart is read by a person who
    wants to see the six real locations, not the twenty individually metered
    stairwells behind them, so the figures alone are re-aggregated one level
    up. Two different granularities of the same run, each correct for what
    reads it.

    The five ways a column can be combined, matching the convention
    build_local_overall's own TOTALS row already uses for the same problem at
    fleet scope -- this applies it per GROUP instead of once for everyone:

      wavg       {column: weight_column} -- weighted mean (usually by battery
                 capacity or by the underlying kWh), for a ratio that cannot
                 be summed: SCR, SSR, cycling rates, mean SoC
      formula    {column: fn(out_df) -> Series} -- re-derived from columns
                 already summed into `out`. Applied in dict order, so a later
                 formula may use an earlier one's result (e.g. "SCR gain"
                 reads the "SCR" column this same pass just wrote)
      min_cols / max_cols
                 the true minimum / maximum across the group -- for a figure
                 like "Min SoC", where an average would hide the extreme it
                 exists to report
      any_cols   boolean OR across the group -- a peak limit switched on for
                 one connection is switched on for the location
      first_cols non-numeric or run-constant columns (a period label, the
                 window length in days) where every row in the group already
                 agrees, so "first" is exact rather than an approximation
      drop_cols  columns with no honest combination at this resolution -- a
                 physical peak in kW reached by one connection is not the sum
                 of six connections' peaks, so it is set to NaN here rather
                 than left to silently sum into a wrong but plausible number
      sum_cols   override "sum every remaining numeric column" with an
                 explicit allowlist, for a table where that default would be
                 wrong for a column this call does not otherwise mention

    A TOTAL/TOTALS row in `df`, if there is one, is dropped before grouping --
    it must never be treated as one more site — and does not reappear in the
    output; every chart already strips it separately via _drop_total, so this
    is a second, independent guard rather than the only one.
    """
    if df is None or df.empty or cat not in df.columns:
        return df
    d = df[~df[cat].astype(str).str.upper().isin(("TOTAL", "TOTALS"))].copy()
    if d.empty:
        return df.iloc[0:0]
    d["__loc__"] = d[cat].map(_base_location)
    g = d.groupby("__loc__", sort=False)

    wavg, formula = dict(wavg or {}), dict(formula or {})
    min_cols, max_cols  = tuple(min_cols), tuple(max_cols)
    any_cols, first_cols = tuple(any_cols), tuple(first_cols)
    drop_cols = tuple(drop_cols)
    configured = (set(wavg) | set(formula) | set(min_cols) | set(max_cols)
                 | set(any_cols) | set(first_cols) | set(drop_cols))

    if sum_cols is None:
        sum_cols = [c for c in d.columns
                    if c not in (cat, "__loc__") and c not in configured
                    and pd.api.types.is_numeric_dtype(d[c])]
    else:
        sum_cols = [c for c in sum_cols if c in d.columns]

    out = (g[sum_cols].sum(min_count=1) if sum_cols
          else pd.DataFrame(index=list(g.groups.keys())))
    for c in min_cols:
        if c in d.columns:
            out[c] = g[c].min()
    for c in max_cols:
        if c in d.columns:
            out[c] = g[c].max()
    for c in any_cols:
        if c in d.columns:
            out[c] = g[c].any()
    for c in first_cols:
        if c in d.columns:
            out[c] = g[c].first()
    for c in drop_cols:
        if c in d.columns:
            out[c] = np.nan
    out = out.reset_index().rename(columns={"__loc__": cat})

    for c, w in wavg.items():
        if c in d.columns and w in d.columns:
            out[c] = [_wavg(d.loc[d["__loc__"] == loc, c],
                            d.loc[d["__loc__"] == loc, w])
                     for loc in out[cat]]
    for c, fn in formula.items():
        try:
            out[c] = fn(out)
        except Exception as e:
            #   Loud, not silent. A swallowed exception here once meant an
            #   entire column came back NaN with no trace of why (the
            #   scalar-vs-vectorized _div/_vdiv bug this pattern caught) -- a
            #   figure with a blank series is a debugging dead end, a printed
            #   warning is not.
            print(f"  ⚠  _group_by_location: formula for {c!r} failed "
                  f"({type(e).__name__}: {e}) — column left as NaN")
            out[c] = np.nan

    ordered = [c for c in df.columns if c in out.columns]
    ordered += [c for c in out.columns if c not in ordered]
    return out[ordered]


def _group_wide_columns_by_location(df, id_col):
    """
    The wide-pivot equivalent of _group_by_location: one column PER SITE
    (build_local_site_pivot's "local_site_month" table) instead of one row
    per site.

    Every column is mapped through _base_location and summed with every other
    column that mapped to the same name. A column that maps to itself --
    a stand-alone community battery, or a "... total" column the caller has not already dropped -- comes
    through as a single-member group, i.e. unchanged. `id_col` (the period
    column) is carried through untouched.
    """
    if df is None or df.empty:
        return df
    groups: dict = {}
    for c in df.columns:
        if c == id_col:
            continue
        groups.setdefault(_base_location(c), []).append(c)
    out = df[[id_col]].copy()
    for loc, cols in groups.items():
        out[loc] = (df[cols].apply(pd.to_numeric, errors="coerce")
                   .sum(axis=1, min_count=1))
    return out



def _peak_month_by_location(df, value_col, *, agg="max"):
    """
    Reshape the per-connection monthly peak table into Month x LOCATION.

    `df` is peak_site_month: one row per (month, connection). The figures want
    one row per month and one COLUMN per location, and the cell has to be the
    EXTREME over that location's connections, never their sum -- see the note
    on _group_by_location and on _fleet for why a kW level is not additive
    across separately metered connections.

    Returns None when the source table is missing the column, so the caller can
    skip the figure instead of drawing an empty one.
    """
    if df is None or getattr(df, "empty", True):
        return None
    if value_col not in df.columns or "site" not in df.columns:
        return None
    d = df.copy()
    d["__loc__"] = d["site"].map(_base_location)
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    out = d.pivot_table(index="period", columns="__loc__", values=value_col,
                        aggfunc=agg)
    if out.empty:
        return None
    out.columns.name = None
    out = out.sort_index().reset_index().rename(columns={"period": "Month"})
    return out


def write_figures(out_dir, tables, windows, *, dpi=200,
                  formats=("png", "pdf")) -> pd.DataFrame:
    """
    Draw the whole figure set and return the index.

    The set is chosen so the results chapter needs no further plotting: the
    headline decomposition, the same decomposition resolved in time at two
    resolutions, the seasonal contrast, the price-capture evidence, the
    self-consumption gain, the cycling that paid for it, the wear it cost, the
    ledger split, and the solve-quality caveat.
    """
    fs = FigureSet(out_dir, dpi=dpi, formats=formats)
    if not fs.ok:
        return fs.frame()
    #   From here on every draw call goes through the guard: one figure that
    #   fails costs that figure and nothing else. `index` is kept on the real
    #   object, so the frame at the end is complete for everything that WAS
    #   drawn.
    _figures = fs
    fs = _GuardedFigures(fs)

    S = SHEET
    mo, mm, mw, msn = (tables.get("market_overall"), tables.get("market_month"),
                       tables.get("market_week"), tables.get("market_season"))
    lo, lm, lw, lsn = (tables.get("local_overall"), tables.get("local_month"),
                       tables.get("local_week"), tables.get("local_season"))

    # ── per-LOCATION copies, for figures only ──────────────────────────────────
    #   The workbook keeps the per-connection resolution; figures collapse
    #   technical connections belonging to the same physical location.
    lo_loc = _group_by_location(
        lo, "Location",
        #   Same rule as for the peak sheet: a limit in kW belongs to ONE
        #   connection and is not additive over the connections of a location.
        #   Battery charge/discharge power IS additive and keeps summing.
        max_cols=("Peak limit import [kW]", "Peak limit export [kW]"),
        wavg={"Baseline SCR": "PV generated [kWh]",
              "Baseline SSR": "Load [kWh]",
              "Equivalent full cycles": "Battery capacity [kWh]",
              "Cycles per day": "Battery capacity [kWh]",
              "Market share of discharge [%]": "Battery capacity [kWh]",
              "Mean SoC": "Battery capacity [kWh]"},
        formula={
            "Savings [%]": lambda o: _vdiv(
                o["Savings [" + EUR + "]"], o["Baseline import cost [" + EUR + "]"], 100.0),
            "SCR": lambda o: _vdiv(o["PV self-consumed [kWh]"], o["PV generated [kWh]"]),
            "PV curtailed [%]": lambda o: _vdiv(
                o["PV curtailed [kWh]"], o["PV generated [kWh]"], 100.0),
            "SSR": lambda o: _vdiv(o["Load [kWh]"] - o["House import [kWh]"], o["Load [kWh]"]),
            "SCR gain [pp]": lambda o: 100.0 * (o["SCR"] - o["Baseline SCR"]),
            "SSR gain [pp]": lambda o: 100.0 * (o["SSR"] - o["Baseline SSR"]),
            "Savings [" + EUR + "/apartment]": lambda o: _vdiv(
                o["Savings [" + EUR + "]"], o["Households"]),
            "Savings [" + EUR + "/kWh capacity]": lambda o: _vdiv(
                o["Savings [" + EUR + "]"], o["Battery capacity [kWh]"]),
        })

    bo_loc = _group_by_location(
        tables.get("battery_overall"), "site",
        wavg={"Mean SoC": "Usable capacity [kWh]",
              "SoC window used [%]": "Usable capacity [kWh]",
              "Baseline SCR": "PV generated [kWh]",
              "Baseline SSR": "Load [kWh]"},
        min_cols=("Min SoC",), max_cols=("Max SoC",),
        first_cols=("period", "Days"),
        formula={
            "Market share of charge [%]": lambda o: _vdiv(
                o["Charged from market [kWh]"], o["Charged [kWh]"], 100.0),
            "Market share of discharge [%]": lambda o: _vdiv(
                o["Discharged to market [kWh]"], o["Discharged [kWh]"], 100.0),
            "Equivalent full cycles": lambda o: _vdiv(
                o["Discharged [kWh]"], o["Usable capacity [kWh]"]),
            "Cycles per day": lambda o: _vdiv(
                _vdiv(o["Discharged [kWh]"], o["Usable capacity [kWh]"]), o["Days"]),
        })

    do_loc = _group_by_location(
        tables.get("degradation_overall"), "site",
        wavg={"Mean cycle depth [frac]": "Throughput [kWh]",
              "Mean run depth [frac] (diagnostic)": "Throughput [kWh]",
              "Depth/EFC alignment": "Throughput [kWh]"},
        max_cols=("Max cycle depth [frac]",),
        first_cols=("period", "Mode", "Wöhler exponent k_p", "Reference DoD",
                   "Sub-period [h]"),
        formula={
            "Wöhler premium [x flat] (run-level, exact only for 'run')": lambda o: _vdiv(
                o["Degradation cost [" + EUR + "] (approx., see note)"],
                o["Flat-equivalent cost [" + EUR + "]"]),
        })

    #   PEAK LEVELS AND LIMITS ARE MAXIMA OVER THE CONNECTIONS, NEVER SUMS.
    #   A location may be several separately metered stairwells, each with
    #   its own 3x35 A connection and its own peak. Summing those peaks would
    #   report a coincident peak that never happened, and summing six limits
    #   would report a 145 kW limit that no single connection has. Both columns therefore report the WORST CONNECTION at that
    #   location: the highest peak any one meter reached, against the largest
    #   limit in force at that location. Counts, energies and step tallies keep
    #   summing, because those genuinely add up over the location.
    ps_loc = _group_by_location(
        tables.get("peak_site"), "Location",
        any_cols=("Import limit active", "Export limit active"),
        first_cols=("Steps in run", "Days"),
        max_cols=("Max overshoot import [kW]", "Max overshoot export [kW]",
                 "Peak import [kW]", "Peak export [kW]",
                 "Peak import no battery [kW]", "Peak export no battery [kW]",
                 "Peak reduction import [kW]", "Max shaved power [kW]",
                 "Peak limit import [kW]", "Peak limit export [kW]"),
        drop_cols=("Peak headroom import [kW]", "Mean overshoot import [kW]",
                   "Mean overshoot export [kW]", "Peak overshoot as % of limit"),
        formula={
            "Violating steps [% of run]": lambda o: _vdiv(
                o["Violating steps"], o["Steps in run"], 100.0),
            "Violating steps per day": lambda o: _vdiv(
                o["Violating steps"], o["Days"]),
        })

    piv_loc = None
    _piv_src = tables.get("local_site_month")
    if _piv_src is not None and not _piv_src.empty:
        piv_loc = _group_wide_columns_by_location(_piv_src, "Period")

    rev_cols = ["FCR [" + EUR + "]", "aFRR capacity [" + EUR + "]",
                "aFRR energy [" + EUR + "]", "DAM [" + EUR + "]",
                "IDM [" + EUR + "]", "Imbalance [" + EUR + "]"]

    # ── market ────────────────────────────────────────────────────────────────
    fs.bar(mo, "Market", "Revenue [" + EUR + "]",
           stem="market_01_revenue_by_market",
           title="Net market revenue by market", ylabel=EUR + " over the run",
           workbook="market", sheet=S["market_overall"],
           note="Revenue = Sell - Buy; reconciles to the run total")
    fs.grouped(mo, "Market", ["Sell [" + EUR + "]", "Buy [" + EUR + "]"],
               stem="market_02_gross_legs",
               title="Gross legs behind the net revenue", ylabel=EUR,
               workbook="market", sheet=S["market_overall"],
               colors=["#55a868", "#c44e52"])
    fs.price_capture_by_period(
        mm, "Month",
        [("DAM", "DAM sell VWAP [" + EUR + "/MWh]",
          "DAM market avg [" + EUR + "/MWh]", MARKET_COLORS["DAM"]),
         ("IDM", "IDM sell VWAP [" + EUR + "/MWh]",
          "IDM market avg [" + EUR + "/MWh]", MARKET_COLORS["IDM"])],
        stem="market_03_price_vs_benchmark",
        title="Achieved price against the market benchmark, by month",
        workbook="market", sheet=S["market_month"], rotate=45,
        note="benchmark = mean price over the steps where the product was "
             "available; the run-total figure is on the Overall Market "
             "Results sheet")
    fs.lines(mm, "Month", ["DAM capture [%]", "IDM capture [%]"],
             stem="market_04_capture_rate",
             title="Capture rate by month (100 % = the period average)",
             ylabel="%", workbook="market", sheet=S["market_month"],
             rotate=45, hline=100.0,
             colors=[MARKET_COLORS["DAM"], MARKET_COLORS["IDM"]],
             note="blank where the benchmark was flat or wrongly signed; "
                  "the run-total figure is on the Overall Market Results "
                  "sheet")
    fs.stacked(mm, "Month", rev_cols, stem="market_05_revenue_monthly",
               title="Market revenue by market and month", ylabel=EUR,
               workbook="market", sheet=S["market_month"], rotate=45)
    fs.bar(mw, "Week", "Revenue [" + EUR + "]", stem="market_06_revenue_weekly",
           title="Market revenue per ISO week", ylabel=EUR, workbook="market",
           sheet=S["market_week"], rotate=90, colors=["#dd8452"],
           note="compare EUR/day where Coverage < 1")
    fs.grouped(mm, "Month", ["Energy (DAM) [kWh]", "Energy (IDM) [kWh]",
                             "Energy (aFRR) [kWh]"],
               stem="market_07_energy_monthly",
               title="Traded energy per month (throughput)", ylabel="kWh",
               workbook="market", sheet=S["market_month"], rotate=45,
               colors=["#55a868", "#8172b3", "#c44e52"])
    fs.grouped(mm, "Month", ["Capacity hours (FCR) [" + MWH + "]",
                             "Capacity hours (aFRR) [" + MWH + "]"],
               stem="market_08_capacity_hours_monthly",
               title="Reserved capacity per month", ylabel=MWH,
               workbook="market", sheet=S["market_month"], rotate=45,
               colors=["#4c72b0", "#dd8452"])
    fs.stacked(msn, "Season", rev_cols, stem="market_09_revenue_seasonal",
               title="Market revenue by season", ylabel=EUR, workbook="market",
               sheet=S["market_season"])
    fs.bar(mm, "Month", "Revenue [" + EUR + "/day]",
           stem="market_10_revenue_per_day",
           title="Market revenue per day (length-normalised)",
           ylabel=EUR + "/day", workbook="market", sheet=S["market_month"],
           rotate=45, colors=["#4c72b0"],
           note="the comparable figure across partial periods")

    # ── local ─────────────────────────────────────────────────────────────────
    #   Absolute and relative savings merged into one figure: bars = EUR on the
    #   left axis, line = % of baseline import cost on the right axis. A large
    #   site and a small site can look similar in EUR while being very
    #   different in relative benefit (or the reverse); showing both at once is
    #   what lets a reader catch that without flipping between two figures.
    fs.bar_pair(lo_loc, "Location", "Savings [" + EUR + "]", "Savings [%]",
               stem="local_01_savings_by_site",
               title="Tenant savings by location — absolute and relative",
               bar_label="Savings [" + EUR + "]", bar2_label="Savings [%]",
               workbook="local", sheet=S["local_overall"], rotate=30,
               note="% is of the baseline IMPORT cost, never the signed net "
                    "baseline")
    fs.grouped(lo_loc, "Location", ["Baseline cost [" + EUR + "]",
                                "With battery [" + EUR + "]"],
               stem="local_02_cost_by_site",
               title="Tenant cost with and without the battery", ylabel=EUR,
               workbook="local", sheet=S["local_overall"], rotate=30,
               colors=["#8c8c8c", "#4c72b0"])
    fs.grouped(lo_loc, "Location", ["Baseline SCR", "SCR", "Baseline SSR", "SSR"],
               stem="local_04_scr_ssr_by_site",
               title="Self-consumption and self-sufficiency, with and without "
                     "the battery", ylabel="ratio [0-1]", workbook="local",
               sheet=S["local_overall"], rotate=30,
               colors=["#b0b0b0", "#4c72b0", "#d0d0d0", "#55a868"])

    #   Where every kWh of PV ended up. The three bars sum to the metered
    #   generation by construction (see compute_self_consumption), so this is
    #   the figure that shows what the self-consumption priority order actually
    #   did — and the only place curtailment is visible as an outcome rather
    #   than as a column. A tall curtailment bar is not a modelling artefact:
    #   it is generation the connection could not take and the battery could
    #   not absorb, and it is the argument for either more storage or a bigger
    #   connection at that location.
    fs.stacked(lo_loc, "Location",
               ["PV self-consumed [kWh]", "PV exported [kWh]",
                "PV curtailed [kWh]"],
               stem="local_04b_pv_fate_by_site",
               title="What happened to the PV: used locally, exported, curtailed",
               ylabel="kWh", workbook="local", sheet=S["local_overall"],
               rotate=30, colors=["#55a868", "#4c72b0", "#c44e52"],
               note="the three bars sum to PV generated; curtailment is "
                    "priority level (4) of the self-consumption strategy — "
                    "surplus that could neither serve load, nor be stored, nor "
                    "be exported inside the connection's export limit")
    fs.stacked(lm, "Month", ["Savings [" + EUR + "]",
                             "Market revenue [" + EUR + "]"],
               stem="local_05_benefit_monthly",
               title="Where the benefit came from, per month", ylabel=EUR,
               workbook="local", sheet=S["local_month"], rotate=45,
               colors=["#4c72b0", "#dd8452"])
    fs.bar(lw, "Week", "Savings [" + EUR + "]", stem="local_06_savings_weekly",
           title="Tenant savings per ISO week", ylabel=EUR, workbook="local",
           sheet=S["local_week"], rotate=90, colors=["#4c72b0"])
    fs.lines(lm, "Month", ["SCR", "SSR"], stem="local_07_scr_ssr_monthly",
             title="Self-consumption and self-sufficiency over the year",
             ylabel="ratio [0-1]", workbook="local", sheet=S["local_month"], rotate=45)
    fs.stacked(lsn, "Season", ["Savings [" + EUR + "]",
                               "Market revenue [" + EUR + "]"],
               stem="local_08_benefit_seasonal",
               title="Benefit by season", ylabel=EUR, workbook="local",
               sheet=S["local_season"], colors=["#4c72b0", "#dd8452"])
    if piv_loc is not None and not piv_loc.empty:
        fs.stacked(piv_loc, "Period",
                   [c for c in piv_loc.columns
                    if c != "Period" and not str(c).endswith("total")],
                   stem="local_09_savings_by_site_monthly",
                   title="Tenant savings by location and month", ylabel=EUR,
                   workbook="local", sheet=S["local_month"], rotate=45,
                   colors=SITE_COLORS)
    fs.grouped(bo_loc, "site", ["Equivalent full cycles", "Cycles per day"],
               stem="local_10_cycles_by_site",
               title="Cycling per location (usable-capacity basis)",
               ylabel="cycles", workbook="local", sheet=S["battery"],
               rotate=30, colors=["#4c72b0", "#dd8452"])
    fs.grouped(bo_loc, "site", ["Charged [kWh]", "Discharged [kWh]",
                            "Discharged to market [kWh]"],
               stem="local_11_throughput_by_site",
               title="Battery throughput and the market share of it",
               ylabel="kWh", workbook="local", sheet=S["battery"], rotate=30,
               colors=["#8c8c8c", "#4c72b0", "#dd8452"])

    ledger = tables.get("ledger")
    if ledger is not None and not ledger.empty:
        fs.ledger_waterfall(
            ledger, stem="local_12_ledger_split",
            title="From gross value to the two ledgers",
            workbook="local", sheet=S["ledger"],
            note="the peak penalty is deliberately absent from every bar "
                 "-- it is a numerical device, not a cash flow (see "
                 "build_ledger)")

    fs.stacked(lm, "Month", ["Savings [" + EUR + "]",
                             "Market revenue [" + EUR + "]"],
               stem="local_13_benefit_monthly",
               title="Where the monthly benefit came from, before wear",
               ylabel=EUR, workbook="local", sheet=S["local_month"],
               rotate=45,
               colors=[MARKET_COLORS["Savings"],
                      MARKET_COLORS["Market revenue"]],
               note="stacked bars only, no total-benefit overlay; compare "
                    "local_05_benefit_monthly, which covers the same two "
                    "series")

    # ── degradation (wear) ───────────────────────────────────────────────────
    #   Whole-run figures only -- the depth term is a run-total quantity (see
    #   the sheet note on "Degradation (Wear)"), so there is no monthly
    #   equivalent to draw here the way local_09/local_13 have one.
    deg_col  = "Degradation cost [" + EUR + "] (approx., see note)"
    flat_col = "Flat-equivalent cost [" + EUR + "]"
    fs.grouped(do_loc, "site", [flat_col, deg_col],
               stem="local_14_degradation_cost_by_site",
               title="Wear cost: flat-equivalent vs. what the model actually "
                     "charged",
               ylabel=EUR, workbook="local", sheet=S["degradation"],
               rotate=30, colors=["#8c8c8c", "#dd8452"],
               note="flat-equivalent = cycle_cost_eur_per_kwh * throughput, "
                    "for every site regardless of mode; the second bar equals "
                    "the first for 'linear' sites by construction, and is 0 "
                    "for 'none' sites")
    fs.bar(do_loc, "site", "Mean cycle depth [frac]",
           stem="local_15_cycle_depth_by_site",
           title="Mean cycle depth by location (Wöhler-mode sites only)",
           ylabel="fraction of nameplate", workbook="local",
           sheet=S["degradation"], rotate=30, colors=SITE_COLORS,
           note="blank/0 for 'linear' and 'none' sites -- they have no depth "
                "measure, not a measured depth of zero; compare each bar "
                "against that site's Reference DoD on the Degradation sheet")

    # ── peak / grid limits ───────────────────────────────────────────────────
    #   Four figures because the request has four separate questions in it:
    #   how often, where, when in the year, and when in the day.
    fs.grouped(ps_loc, "Location",
               ["Steps over limit without battery", "Steps shaved",
                "Steps still violating"],
               stem="peak_01_problem_by_site",
               title="Peak problem by location, and what the battery did about it",
               ylabel="steps", workbook="local", sheet=S["peak"], rotate=30,
               colors=["#8c8c8c", "#55a868", "#c44e52"],
               note="grey = the no-battery reference problem; green = brought "
                    "back inside the limit; red = still breaching. Both "
                    "directions together — see peak_01b for the split")

    #   THE SAME COUNT, SPLIT BY DIRECTION. peak_01 answers "how big is the
    #   problem", this answers "which way does it point", and at a site with a
    #   large array those are different problems with different remedies: an
    #   import breach argues for a bigger connection or a tariff, an export
    #   breach argues for curtailment, a different inverter, or more storage.
    #   Aggregating them into one bar hides which one the site actually has.
    fs.grouped(ps_loc, "Location",
               ["Violating steps import", "Violating steps export"],
               stem="peak_01b_problem_direction_by_site",
               title="Which direction breaches the limit, per location",
               ylabel="steps", workbook="local", sheet=S["peak"], rotate=30,
               colors=["#4c72b0", "#dd8452"],
               note="counted on the NO-BATTERY reference flow, so this is the "
                    "problem the site presents, not what is left after "
                    "shaving")

    fs.grouped(ps_loc, "Location",
               ["Excess energy import [kWh]", "Excess energy export [kWh]",
                "Energy shaved [kWh]"],
               stem="peak_02_energy_by_site",
               title="Overshoot energy by direction, and what the battery removed",
               ylabel="kWh", workbook="local", sheet=S["peak"], rotate=30,
               colors=["#4c72b0", "#dd8452", "#55a868"],
               note="the first two bars sum to the total overshoot energy; "
                    "the third is what the battery took off it")

    #   THE LEVEL, per location, IN BOTH DIRECTIONS. Everything above this
    #   point counts steps and sums kWh; this is the only per-location figure
    #   in kW, and it is the one a connection rating or a capacity tariff is
    #   read off.
    #
    #   Every bar is a MAXIMUM OVER THE CONNECTIONS of that location, not a sum
    #   (see the note on ps_loc): the highest peak reached by any single meter,
    #   against the largest limit in force at that location. Reading it as a
    #   location-coincident peak would overstate every bar, which is exactly
    #   what summing the columns used to do.
    #
    #   IMPORT UP, EXPORT DOWN. An import-only version of this figure was in
    #   place for a while and it is actively misleading here: it shows four of
    #   the five locations sitting far below their limit and invites the
    #   conclusion that there is no peak problem, while the export side — the
    #   one a PV field pushes against — is not drawn at all. The limits are
    #   dashed per location and per direction, because each connection has its
    #   own rating each way.
    fs.mirrored(ps_loc, "Location",
                ["Peak import no battery [kW]", "Peak import [kW]"],
                ["Peak export no battery [kW]", "Peak export [kW]"],
                stem="peak_02b_peak_level_by_site",
                title="Highest single-connection peak per location, BOTH "
                      "directions, against the connection limit",
                ylabel="kW  (magnitude)", workbook="local", sheet=S["peak"],
                rotate=30, up_limit="Peak limit import [kW]",
                down_limit="Peak limit export [kW]",
                note="MAXIMUM over the connections of the location, never "
                     "their sum: the peaks are extremes of different time "
                     "series and adding them invents a coincident peak that "
                     "never occurred. The dashed lines are likewise the "
                     "largest single connection limit in that direction, not "
                     "the sum of them. Both halves show magnitudes.")

    pm = tables.get("peak_month")
    fs.grouped(pm, "Month", ["Violating steps", "Steps shaved"],
               stem="peak_03_when_monthly",
               title="When were the violations — per month", ylabel="steps",
               workbook="local", sheet=S["peak"], rotate=45,
               colors=["#c44e52", "#55a868"],
               note="THE 'when in the year' figure requested")

    #   The monthly peak LEVEL, next to the counts above. The two answer
    #   different questions and neither substitutes for the other: the counts
    #   say how often the limit broke, this says how high the site actually
    #   ran. A month with zero violations still has a peak, and that peak is
    #   what a capacity tariff is billed on.
    fs.grouped(pm, "Month",
               ["Peak import no battery [kW]", "Peak import [kW]",
                "Peak limit import [kW]"],
               stem="peak_03b_monthly_peak_level",
               title="Monthly peak import — reached, and what it would have been",
               ylabel="kW", workbook="local", sheet=S["peak"], rotate=45,
               colors=["#8c8c8c", "#4c72b0", "#c44e52"],
               note="The peak ITSELF, not its excess. Billed basis of a "
                    "capacity tariff, and defined in months with no violation "
                    "at all — which the violation counts cannot show. Every "
                    "series is the WORST CONNECTION in the fleet that month, "
                    "not the fleet sum.")

    #   The same question resolved by LOCATION rather than for the fleet as a
    #   whole. peak_03b says the fleet's worst month; these two say WHICH
    #   location that was, which is the level at which anything can be done
    #   about it — a connection is upgraded, a tariff is negotiated and a
    #   battery is resized per location, never per fleet.
    #
    #   Two figures rather than one, because the two quantities are not
    #   comparable on one axis and answer different questions: the first is the
    #   level the location ran at, the second is how much power the battery
    #   took off that connection in its single worst step of the month. A month
    #   with a high peak and no shaving is a month the battery was empty or
    #   busy elsewhere, and only the pair shows that.
    _pk_m = _peak_month_by_location(tables.get("peak_site_month"),
                                    "Peak import [kW]")
    if _pk_m is not None:
        fs.grouped(_pk_m, "Month",
                   [c for c in _pk_m.columns if c != "Month"],
                   stem="peak_03c_monthly_peak_by_location",
                   title="Highest single-connection peak per month, by location",
                   ylabel="kW", workbook="local", sheet=S["peak"], rotate=45,
                   colors=SITE_COLORS,
                   note="one bar per location per month, each the MAXIMUM "
                        "over that location's separately metered connections "
                        "— never their sum")

    _sh_m = _peak_month_by_location(tables.get("peak_site_month"),
                                    "Max shaved power [kW]")
    if _sh_m is not None:
        fs.grouped(_sh_m, "Month",
                   [c for c in _sh_m.columns if c != "Month"],
                   stem="peak_03d_monthly_shaved_peak_by_location",
                   title="Largest peak actually shaved per month, by location",
                   ylabel="kW removed in the worst step", workbook="local",
                   sheet=S["peak"], rotate=45, colors=SITE_COLORS,
                   note="the HEIGHT of the shaving, not its area: how much "
                        "power the battery took off the connection in the "
                        "single largest event of that month. Zero means the "
                        "no-battery flow never crossed the limit that month, "
                        "not that the battery was idle — compare "
                        "peak_06_shaved_energy_by_hour for the energy.")
    pw = tables.get("peak_week")
    fs.bar(pw, "Week", "Violating steps", stem="peak_04_when_weekly",
           title="Violating steps per ISO week", ylabel="steps",
           workbook="local", sheet=S["peak"], rotate=90, colors=["#c44e52"])

    ph = tables.get("peak_hour")
    fs.grouped(ph, "Hour of day",
               ["Steps over limit without battery", "Steps shaved",
                "Violating steps"],
               stem="peak_05_hour_of_day",
               title="At which hour of the day the limit is hit, and shaved",
               ylabel="steps over the whole run", workbook="local",
               sheet=S["peak"], colors=["#8c8c8c", "#55a868", "#c44e52"],
               note="THE 'when was peak shaving performed' figure — a monthly "
                    "table can show that January was bad without revealing "
                    "that every event was between 17:00 and 20:00")
    fs.bar(ph, "Hour of day", "Energy shaved [kWh]",
           stem="peak_06_shaved_energy_by_hour",
           title="Energy shaved by hour of day", ylabel="kWh",
           workbook="local", sheet=S["peak"], colors=["#55a868"])

    fs.solve_time(windows)
    return _figures.frame()


# ==============================================================================
#  RAW AUDIT WORKBOOK  (unchanged behaviour, kept as the evidence file)
# ==============================================================================
def write_xlsx_report(run_dir, payload) -> Path | None:
    """
    The raw frames, one sheet each, exactly as kpi_report produced them.

    Superseded for READING by the two curated workbooks, kept for AUDITING: it is
    the only file in the run folder that has had no selection, no folding and no
    renaming applied to it. When a curated number is disputed, this is where the
    dispute is settled.

        run       every setting that changes the answer, incl. solver options
        totals    tenant savings, market revenue by market, total benefit
        systems   one row per site: sizing, cost, savings, SCR/SSR, peak shaving
        windows   per-window solve time and MIP gap
        <kpi>     the period-resolved frames, one group per resolution

    Returns None rather than raising if no Excel writer is installed.
    """
    path = Path(run_dir) / FILE_RAW
    try:
        with pd.ExcelWriter(path) as xl:
            for sheet, rows in (("run",     payload.get("run", [])),
                                ("totals",  payload.get("totals", [])),
                                ("systems", payload.get("systems", [])),
                                ("windows", payload.get("windows", []))):
                df = pd.DataFrame(rows)
                if df.empty:
                    df = pd.DataFrame({"note": ["no data"]})
                df.to_excel(xl, sheet_name=sheet, index=False)

            for sheet, frame in (payload.get("kpi_sheets", {}) or {}).items():
                if frame is None or getattr(frame, "empty", True):
                    pd.DataFrame({"note": ["no rows - market disabled or "
                                           "no data in this resolution"]}
                                 ).to_excel(xl, sheet_name=sheet, index=False)
                else:
                    frame.to_excel(xl, sheet_name=sheet, index=False)
    except Exception:
        return None
    return path


# ==============================================================================
#  PAYLOAD ASSEMBLY
# ==============================================================================
def build_payload(*, market_config, objective_config, solver_config,
                  retail_config, n_t, dt, horizon, commitment,
                  window_seconds, window_gaps, site_results,
                  scr_by_name, shave_by_name, totals,
                  kpi_tables=None, timestamps=None,
                  deg_local=None, deg_market=None,
                  peak_penalty=None, **_forward_compat) -> dict:
    """
    Flatten what the orchestrator already has into every table the run folder
    needs.

    Kept here rather than in orchestrator.py so that adding a column never means
    touching the optimisation path. The signature is unchanged apart from three
    OPTIONAL wear arguments and a **kwargs sink, so the existing call site keeps
    working untouched: everything the curated workbooks need is derived from
    `kpi_tables` and `site_results`, both of which were already being passed.

    `timestamps` is optional and used only for the hour-of-day peak profile;
    without it that one table is empty and everything else is unaffected.

    deg_local / deg_market / peak_penalty are accepted but not required. The
    peak penalty in particular is NOT used in any reported euro figure -- see
    build_ledger for why -- and is accepted only so a caller can record it.
    """
    def _g(obj, name, default=None):
        return getattr(obj, name, default) if obj is not None else default

    # ── the four whole-run sheets, as before ─────────────────────────────────
    mc = market_config
    run_rows = [
        ("n_t",                  n_t),
        ("dt_h",                 dt),
        ("horizon_steps",        horizon),
        ("commitment_steps",     commitment),
        ("objective_mode",       _g(objective_config, "mode")),
        ("epsilon_market_eur",   _g(objective_config, "epsilon_market_eur")),
        ("tenant_share",         _g(objective_config, "tenant_share")),
        ("lexicographic_delta",  _g(objective_config, "lexicographic_delta")),
        ("lexicographic_numeric_slack",
         _g(objective_config, "lexicographic_numeric_slack")),
        ("retail_scenario",      _g(retail_config, "scenario")),
        ("retail_net_metering",  _g(retail_config, "net_metering")),
        ("retail_feed_in",       _g(retail_config, "feed_in")),
        ("retail_markup_buy",    _g(retail_config, "markup_buy")),
        ("markets_enabled",      _g(mc, "enabled")),
        ("solver",               _g(solver_config, "solver")),
        ("solver_threads",       _g(solver_config, "threads")),
        ("solver_mip_gap",       _g(solver_config, "mip_gap")),
        ("solver_time_limit_s",  _g(solver_config, "time_limit")),
        ("solver_extra_options", str(_g(solver_config, "extra_options", {}) or {})),
    ]
    for label, sub in (("fcr", _g(mc, "fcr")), ("afrr", _g(mc, "afrr")),
                       ("day_ahead", _g(mc, "day_ahead")),
                       ("intraday", _g(mc, "intraday"))):
        if sub is None:
            continue
        run_rows.append((f"{label}.toggle", _g(sub, "toggle")))
        for field in ("min_bid_mw", "min_bid_cap_mw", "min_bid_ene_mw",
                      "volume_tick_mw", "min_bid_mw_energy"):
            val = _g(sub, field, "__absent__")
            if val != "__absent__":
                run_rows.append((f"{label}.{field}", val))
    run = [{"setting": k, "value": v} for k, v in run_rows]

    systems = []
    for res in site_results:
        bat  = res.get("battery_config")
        name = res.get("name")
        scr  = (scr_by_name or {}).get(name, {}) or {}
        shv  = (shave_by_name or {}).get(name, {}) or {}
        systems.append({
            "system"            : name,
            "capacity_kwh"      : _g(bat, "capacity_kwh"),
            "max_charge_kw"     : _g(bat, "max_charge_kw"),
            "max_discharge_kw"  : _g(bat, "max_discharge_kw"),
            "tenant_cost_eur"   : res.get("cost_energy"),
            "baseline_cost_eur" : res.get("baseline_cost"),
            "tenant_savings_eur": res.get("tenant_savings"),
            "soc_end_frac"      : res.get("soc_end"),
            "pv_generated_kwh"  : scr.get("pv_gen"),
            "pv_exported_kwh"   : scr.get("pv_exported"),
            "pv_curtailed_kwh"  : scr.get("pv_curtailed"),
            "grid_import_kwh"   : scr.get("imported"),
            "scr"               : scr.get("scr"),
            "ssr"               : scr.get("ssr"),
            "steps_over_limit"  : shv.get("n_would_exceed"),
            "steps_shaved"      : shv.get("n_shaved"),
            "kwh_shaved"        : shv.get("kwh_shaved"),
            "violations_left"   : shv.get("n_violations"),
        })

    windows = []
    gaps = list(window_gaps or [])
    for i, sec in enumerate(window_seconds or []):
        gap = gaps[i] if i < len(gaps) else None
        windows.append({
            "window"        : i + 1,
            "seconds"       : sec,
            "mip_gap_pct"   : None if gap is None else 100.0 * gap,
            "hit_time_limit": (None if solver_config is None else
                               sec >= 0.95 * float(_g(solver_config,
                                                      "time_limit", 1e9))),
        })

    kpi_sheets = {}
    if kpi_tables:
        try:
            from . import kpi_report
            kpi_sheets = kpi_report.as_sheets(kpi_tables)
        except Exception:
            kpi_sheets = {}

    payload = {"run": run,
               "totals": [{"metric": k, "value": v}
                          for k, v in (totals or {}).items()],
               "systems": systems,
               "windows": windows,
               "kpi_sheets": kpi_sheets}

    # ── the curated tables ───────────────────────────────────────────────────
    try:
        payload["tables"] = build_tables(
            kpi_tables=kpi_tables or {}, site_results=site_results,
            totals=totals or {}, objective_config=objective_config,
            run_rows=run_rows, windows=windows, n_t=n_t, dt=dt,
            commitment=commitment, timestamps=timestamps,
            deg_local=deg_local, deg_market=deg_market,
            peak_penalty=peak_penalty)
    except Exception as exc:                       # never break the run
        payload["tables"] = {}
        payload["tables_error"] = "%s: %s" % (type(exc).__name__, exc)
    return payload


def build_tables(*, kpi_tables, site_results, totals, objective_config,
                 run_rows, windows, n_t, dt, commitment, timestamps=None,
                 deg_local=None, deg_market=None, peak_penalty=None) -> dict:
    """
    Everything the two workbooks and the figure set are written from.

    Separated from build_payload so it can be called on a stored kpi_tables dict
    — a finished run kept in a variable, or a scenario from a sweep — without
    re-running anything. That is what makes a thesis figure reproducible a month
    later from the same numbers.
    """
    kpi = kpi_tables or {}
    run_g   = kpi.get("run", {})   or {}
    month_g = kpi.get("month", {}) or {}
    week_g  = kpi.get("week", {})  or {}
    meta    = dict(kpi.get("_meta", {}) or {})

    periods_run   = run_g.get("periods",   pd.DataFrame())
    periods_month = month_g.get("periods", pd.DataFrame())
    periods_week  = week_g.get("periods",  pd.DataFrame())
    sites_run     = run_g.get("sites",     pd.DataFrame())
    sites_month   = month_g.get("sites",   pd.DataFrame())
    sites_week    = week_g.get("sites",    pd.DataFrame())
    vpp_run       = run_g.get("vpp",       pd.DataFrame())
    vpp_month     = month_g.get("vpp",     pd.DataFrame())
    vpp_week      = week_g.get("vpp",      pd.DataFrame())

    days = (_f(periods_run.iloc[0].get("days")) if not periods_run.empty
            else _div(n_t * dt, 24.0))
    apartments = (int(_f(vpp_run.iloc[0].get("apartments"), 0))
                  if not vpp_run.empty else 0)
    span = ""
    if not periods_run.empty:
        span = "%s to %s (%.1f days)" % (periods_run.iloc[0].get("period_start"),
                                         periods_run.iloc[0].get("period_end"),
                                         days if np.isfinite(days) else 0.0)

    # ── market ───────────────────────────────────────────────────────────────
    m_run   = market_by_period(run_g.get("market_steps"),   run_g.get("market_blocks"))
    m_month = market_by_period(month_g.get("market_steps"), month_g.get("market_blocks"))
    m_week  = market_by_period(week_g.get("market_steps"),  week_g.get("market_blocks"))

    market_overall = build_market_overall(m_run, days=days, apartments=apartments)
    market_month   = build_market_periodic(m_month, periods_month, vpp_month,
                                           tag="month")
    market_week    = build_market_periodic(m_week, periods_week, vpp_week,
                                           tag="week")
    market_season  = build_market_seasonal(market_month)

    # ── local ────────────────────────────────────────────────────────────────
    pos_run   = _period_positions(periods_run,   n_t)
    pos_month = _period_positions(periods_month, n_t)
    pos_week  = _period_positions(periods_week,  n_t)

    battery_run   = build_battery_table(site_results, pos_run,   dt)
    battery_month = build_battery_table(site_results, pos_month, dt)
    battery_week  = build_battery_table(site_results, pos_week,  dt)

    degradation_run   = build_degradation_table(site_results, pos_run,   dt)
    degradation_month = build_degradation_table(site_results, pos_month, dt)

    peak = build_peak_tables(site_results, sites_run, pos_month, pos_week,
                             timestamps, dt)

    local_overall = build_local_overall(sites_run, battery_run, site_results)
    local_month   = build_local_periodic(vpp_month, periods_month, sites_month,
                                         battery_month, tag="month")
    local_week    = build_local_periodic(vpp_week, periods_week, sites_week,
                                         battery_week, tag="week")
    local_season  = build_local_seasonal(local_month)

    # ── reconciliation: the tables must sum back to the run scalars ──────────
    problems = []
    try:
        from . import kpi_report
        problems = kpi_report.reconcile(kpi, totals or {})
    except Exception:
        problems = []
    meta.update({"apartments": apartments, "span": span,
                 "windows_per_year": (365 * 24 / (commitment * dt)
                                      if commitment and dt else np.nan),
                 "reconcile": problems})
    if deg_local is not None:
        meta["deg_local"] = deg_local
    if deg_market is not None:
        meta["deg_market"] = deg_market
    if peak_penalty is not None:
        meta["peak_penalty"] = peak_penalty

    return {
        "market_overall"  : market_overall,
        "market_month"    : market_month,
        "market_week"     : market_week,
        "market_season"   : market_season,
        "market_detail"   : build_market_detail(kpi),
        "market_by_period": m_month,

        "local_overall"   : local_overall,
        "local_month"     : local_month,
        "local_week"      : local_week,
        "local_season"    : local_season,
        "local_site_month": build_local_site_pivot(sites_month),
        "local_site_week" : build_local_site_pivot(sites_week),

        "battery_overall" : battery_run,
        "battery_month"   : battery_month,

        "degradation_overall": degradation_run,
        "degradation_month"  : degradation_month,

        "peak_site"       : peak["site"],
        "peak_month"      : peak["month"],
        "peak_week"       : peak["week"],
        "peak_hour"       : peak["hour"],
        "peak_site_month" : peak.get("per_site_month", pd.DataFrame()),

        "ledger"          : build_ledger(totals, objective_config,
                                         apartments=apartments, days=days,
                                         peak=peak["site"]),
        "setup"           : build_setup(run_rows, windows,
                                        periods_run=periods_run, meta=meta),
        "defs_market"     : build_definitions("market"),
        "defs_local"      : build_definitions("local"),
        "figures"         : pd.DataFrame(),
        "meta"            : meta,
    }


# ==============================================================================
#  ENTRY POINT
# ==============================================================================
def write_run_report(run_dir, output_config, console_text, payload) -> list:
    """
    Write whatever report_format asks for, plus the two curated workbooks and the
    figure set. Returns the paths written.

    Order matters: the figures are drawn FIRST so that the figure index they
    return can be embedded in both workbooks. A figure whose provenance is not in
    the workbook is not evidence.

    Toggles read from OutputConfiguration:
        report_file       the master switch (make_run_dir already honoured it)
        report_format     "xlsx" | "html" | "both"
        plots_report      draw the aggregated matplotlib figures (declared in
                          OutputConfiguration for a long time and never read by
                          anything until now)
        report_figure_dpi        default 200
        report_figure_formats    default ("png", "pdf") -- PDF because a thesis
                                 figure that has to be re-rendered at print size
                                 must be vector
    """
    if run_dir is None:
        return []
    run_dir = Path(run_dir)
    fmt = str(getattr(output_config, "report_format", "both") or "both").lower()
    if fmt not in ("xlsx", "html", "both"):
        raise ValueError(
            f"report_format must be 'xlsx', 'html' or 'both', got {fmt!r}")

    written = []
    tables = payload.get("tables") or {}
    if payload.get("tables_error"):
        print("  !  curated report tables skipped: %s" % payload["tables_error"])

    if fmt in ("html", "both"):
        written.append(write_html_report(run_dir, console_text))

    if fmt not in ("xlsx", "both"):
        return written

    # ── figures first, so the index can go into both workbooks ───────────────
    if tables and getattr(output_config, "plots_report", True):
        try:
            tables["figures"] = write_figures(
                run_dir / FIGURE_DIR, tables, payload.get("windows"),
                dpi=int(getattr(output_config, "report_figure_dpi", 200)),
                formats=tuple(getattr(output_config, "report_figure_formats",
                                      ("png", "pdf"))))
        except Exception as exc:
            print("  !  figures skipped: %s: %s" % (type(exc).__name__, exc))
            tables["figures"] = pd.DataFrame()

    # ── raw audit workbook ───────────────────────────────────────────────────
    raw = write_xlsx_report(run_dir, payload)
    if raw is not None:
        written.append(raw)

    # ── the two curated workbooks ────────────────────────────────────────────
    if tables:
        for builder, fname in ((write_market_workbook, FILE_MARKET),
                               (write_local_workbook,  FILE_LOCAL)):
            try:
                p = builder(run_dir / fname, tables)
                if p is not None:
                    written.append(p)
            except Exception as exc:
                print("  !  %s not written: %s: %s"
                      % (fname, type(exc).__name__, exc))
    return written
