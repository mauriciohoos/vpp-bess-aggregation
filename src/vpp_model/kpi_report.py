"""
kpi_report.py
=============

Period-resolved KPI tables.

Every table is built by slicing the full-length per-step arrays with the index
positions of a period, so a weekly row, a monthly row and the whole-run row are
the same metric evaluated on different slices and cannot drift apart.

    build_periods(...)   group the run's steps into week / month / season / run
    market_tables(...)   per market per period: volumes, revenue, capture rate
    site_table(...)      per site per period: tenant cost, savings, SCR/SSR,
                         the peak picture, market-flow diagnostics
    vpp_table(...)       per period: the cooperative's whole ledger
    build_kpi_report(..) all of the above at several resolutions at once
    print_kpi_report(..) console rendering
    as_sheets(...)       flatten for reporting.write_xlsx_report
    reconcile(...)       check the period tables sum to the whole-run totals

Two conventions worth knowing before reading a number off these tables.

Peak metrics are evaluated on the HOUSEHOLD flow, because that is the flow the
optimiser constrains; the same thresholds applied to the physical meter flow
are reported alongside under a `_physical` suffix as a diagnostic, and the
difference between the two is the market-caused share. The peak MAXIMA
(peak_max_*) are separate from the violation counts: they are the basis of a
transport tariff and are reported whether or not a peak limit is set.

Savings percentages are taken against the baseline IMPORT cost, never the
signed net baseline, which goes negative for a PV-heavy site in summer and
would make the ratio flip sign near the crossing.

There is deliberately no per-site market revenue. The model has no per-site
market P&L: FCR and aFRR are allocated by fixed capacity-proportional shares,
and splitting the cooperative's revenue by DAM/IDM volumes would produce a
number that reads like a settlement and is not one. Market money is reported at
VPP level only, including per apartment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════════
#  TOLERANCES
# ═══════════════════════════════════════════════════════════════════════════════
#   TOL_KW    a solver returns 1e-11 kW where it means zero. Counting that as an
#             active step would report a market position in every step of the
#             year, so activity is measured against a physical threshold rather
#             than against exact zero.
#   TOL_PRICE below this spread the benchmark series is constant and a capture
#             rate is arithmetic, not evidence.
TOL_KW    = 1e-4      # kW
TOL_EUR   = 1e-9
TOL_PRICE = 1e-6      # EUR/MWh

#   Product length of the reserve capacity auctions [h]. FCR and aFRR capacity
#   are both offered per 4-hour block (six blocks per day).
BLOCK_H = 4.0


# ═══════════════════════════════════════════════════════════════════════════════
#  METRIC DEFINITIONS  (single source of truth; orchestrator.py imports these)
# ═══════════════════════════════════════════════════════════════════════════════
def compute_baseline_tenant_cost(pv, load, price_import, price_export, dt,
                                 peak_limit_export_kw=None,
                                 curtail_negative_price=False):
    """
    Net grid cost of a site WITHOUT a battery.

    In the baseline the grid supplies the full residual load and absorbs the PV
    surplus: no storage, no peak shaving, no market participation. The net flow
    at the meter is load - PV.

        grid_net    = load - PV
        cost_tenant = sum( price_import*max(grid_net,0)
                           - price_export*max(-grid_net,0) ) * dt

    This is the reference against which tenant savings are measured
    (savings = baseline_cost - with_battery_cost). It is SIGNED: a PV-heavy site
    in summer has a negative baseline cost because it earns more from feed-in
    than it pays for import. See baseline_import_cost for the denominator that
    survives that sign change.

    peak_limit_export_kw
        The connection's export rating, in kW. When given, the baseline export
        is CLIPPED to it and the surplus above is treated as curtailed at the
        inverter, earning and costing nothing.

        This matters, and it is not cosmetic. A reference that exports 30 kW
        through a 24.15 kW connection is not a reference — it is physically
        unavailable, and the battery would be credited with avoiding an export
        that could never have happened. At a NEGATIVE feed-in tariff the sign
        makes it worse: the unclipped baseline pays to push energy through a
        cable that cannot carry it, inflating every saving measured against it.

        Left at None the function behaves exactly as before, so a caller that
        does not know the site's limit loses nothing but the clipping.

    curtail_negative_price
        When True, the reference also sheds surplus in every step whose export
        price is NEGATIVE, because feeding in there is a pure loss.

        This is not a control strategy in the optimiser's sense. It is a single
        sign test on a published price, which is what a grid-code-compliant
        inverter and every commercial feed-in contract already implement: an
        owner does not pay to export. Leaving it off credits the battery with
        avoiding a loss the reference site would never have taken, and the
        effect is one-sided — it can only ever OVERSTATE the saving, and it
        grows with the number of negative-price hours, which is exactly the
        direction the Dutch market has moved.

        The steps it touches are disjoint from the ones the export clipping
        touches only by accident, so the two are applied in physical order:
        price curtailment first (the inverter decides not to produce), then
        the connection limit on whatever is left.
    """
    grid_net    = np.asarray(load, dtype=float) - np.asarray(pv, dtype=float)
    grid_import = np.maximum( grid_net, 0.0)
    grid_export = np.maximum(-grid_net, 0.0)
    #   (1) Price-driven shedding at the inverter. Import is untouched: a site
    #       in deficit has no surplus to shed, and the negative price there is
    #       a benefit it keeps.
    if curtail_negative_price:
        grid_export = np.where(np.asarray(price_export, dtype=float) < 0.0,
                               0.0, grid_export)
    #   (2) Physical shedding at the connection, on what the inverter left.
    if peak_limit_export_kw is not None and np.isfinite(peak_limit_export_kw):
        grid_export = np.minimum(grid_export, float(peak_limit_export_kw))
    return float(np.sum(price_import * grid_import * dt
                        - price_export * grid_export * dt))


def baseline_import_cost(pv, load, price_import, dt):
    """
    What the tenants would have PAID for imported energy without a battery,
    ignoring feed-in income.

        sum( price_import * max(load - PV, 0) * dt )

    The percentage denominator. Strictly positive whenever the site imports at
    all, so savings-in-per-cent stays finite and comparable across a winter week
    and a summer week — which savings / net_baseline does not.
    """
    grid_net = np.asarray(load, dtype=float) - np.asarray(pv, dtype=float)
    return float(np.sum(np.asarray(price_import, dtype=float)
                        * np.maximum(grid_net, 0.0) * dt))


def net_split(imp, exp):
    """
    Re-derive an exclusive import/export pair from its own net.

        net = imp - exp        ->        (max(net, 0), max(-net, 0))

    Every flow in this model is defined by its NET. The two legs are pinned to
    one direction at a time by economics, not by a constraint: as long as the
    import price exceeds the export price, running both at once strictly costs
    money and the optimum sets one to zero. Where that spread is zero — net
    metering with an exactly equal price pair — the wash is free, the optimum
    is a family rather than a point, and the solver may hand back two large
    legs that cancel. The euro ledger never notices (it only ever sees the
    difference); every ratio and count built on the legs does.

    Applying this makes a KPI independent of which vertex the solver picked. It
    is a no-op on an already-exclusive pair, so it is safe to apply to any flow
    — including the physical meter pair, which is split from its net upstream
    anyway.

    This is the LAST line of defence. The first is the token price spread
    (RetailConfiguration.net_metering_spread), the second the re-derivation in
    optimizer.py. Each is cheap and each catches the case alone.
    """
    net = np.asarray(imp, dtype=float) - np.asarray(exp, dtype=float)
    return np.maximum(net, 0.0), np.maximum(-net, 0.0)


def count_peak_violations(grid_import, grid_export,
                          peak_limit_import_kw, peak_limit_export_kw=None,
                          dt: float = 0.25, eps: float = 1e-4):
    """
    How often, by how much and in which direction a flow exceeds the peak limit.

        import-limit violation : grid_import[t] > P_limit_import  (drawing power)
        export-limit violation : grid_export[t] > P_limit_export  (feeding power)

    The function is deliberately agnostic about WHICH flow it is handed — the
    parameter names are historical. Peak shaving binds the HOUSEHOLD flow, so
    that is what callers pass for the reported violation counts; the physical
    meter flow is passed separately for the diagnostic columns. Handing it the
    wrong flow produces a well-formed number that answers the wrong question, so
    the call site is where the choice has to be right.

    The two limits are independent, mirroring the optimiser's two one-sided
    constraints. `peak_limit_export_kw=None` means "same limit both ways", which
    keeps the older four-argument call sites working and is the right default
    for a site whose connection rating is symmetric.

    A direction that is switched off in LocalServiceConfiguration should be
    passed as `float('inf')`, which reports zero violations for it rather than
    silently counting against a limit the model was never asked to respect.

    Returns, per direction:
        n_*      number of violating steps
        max_*    largest single overshoot                       [kW]
        mean_*   mean overshoot OVER THE VIOLATING STEPS ONLY   [kW]
        kwh_*    total excess energy above the limit            [kWh]

    mean_* is taken over violating steps rather than over all steps on purpose.
    The mean over all steps of a mostly-compliant year is a near-zero number that
    says nothing about severity; the mean over the violations answers "when it
    breaches, by how much", which is the question a grid operator asks.

    `dt` is needed for the energy figures and defaults to 15-minute steps so the
    older four-key call sites keep working unchanged.
    """
    if peak_limit_export_kw is None:
        peak_limit_export_kw = peak_limit_import_kw

    #   From the net, so a non-exclusive pair cannot register a breach in both
    #   directions at the same step — see net_split.
    imp, exp = net_split(grid_import, grid_export)

    imp_over = np.maximum(imp - peak_limit_import_kw, 0.0)
    exp_over = np.maximum(exp - peak_limit_export_kw, 0.0)
    imp_hit  = imp_over > eps
    exp_hit  = exp_over > eps

    def _mean(over, hit):
        return float(over[hit].mean()) if hit.any() else 0.0

    return {
        "n_import":    int(imp_hit.sum()),
        "n_export":    int(exp_hit.sum()),
        "max_import":  float(imp_over.max()) if imp_over.size else 0.0,
        "max_export":  float(exp_over.max()) if exp_over.size else 0.0,
        "mean_import": _mean(imp_over, imp_hit),
        "mean_export": _mean(exp_over, exp_hit),
        "kwh_import":  float(imp_over.sum() * dt),
        "kwh_export":  float(exp_over.sum() * dt),
    }


def compute_self_consumption(pv, load, house_import, house_export, dt,
                             pv_curtailed=None):
    """
    Self-consumption ratio (SCR) and self-sufficiency ratio (SSR) on the
    HOUSEHOLD flow (local battery + PV + load; market flows excluded).

        SCR = locally used PV / PV generated
        SSR = load covered without grid import / total load
            = 1 - household import / total load

    A local-first optimisation should push both UP. Measured on the household
    flow because market charging is not a self-consumption failure and market
    discharging is not self-supply.

    pv_curtailed
        Per-step PV shed at the inverter (priority level 4), in kW. The
        denominator stays the METERED generation, so the three fates of a kWh
        of PV -- used locally, exported, curtailed -- add back up to the whole:

            SCR + exported/generated + curtailed/generated = 1

        Curtailed energy is therefore NOT counted as self-consumed. Netting it
        out of the denominator instead would let a site raise its SCR by
        throwing generation away, which is the opposite of what the ratio is
        for. Left at None (a run with no curtailment) the formula collapses to
        the previous one exactly.
    """
    #   From the net: a simultaneous import and export of the same kWh is not a
    #   PV export and not a grid supply, and counting it as both is what turned
    #   an SCR of 0.62 into 0.00 on the first net-metering run — see net_split.
    _imp, _exp = net_split(house_import, house_export)
    pv_gen   = float(np.sum(pv)   * dt)
    load_tot = float(np.sum(load) * dt)
    exported = float(np.sum(_exp) * dt)
    imported = float(np.sum(_imp) * dt)
    curtailed = (0.0 if pv_curtailed is None
                 else float(np.sum(np.maximum(np.asarray(pv_curtailed,
                                                         dtype=float), 0.0)) * dt))
    self_cons_pv = max(0.0, pv_gen - exported - curtailed)
    scr = self_cons_pv / pv_gen   if pv_gen   > 1e-9 else float('nan')
    ssr = max(0.0, load_tot - imported) / load_tot if load_tot > 1e-9 else float('nan')
    return {"pv_gen": pv_gen, "pv_exported": exported,
            "pv_curtailed": curtailed,
            "pv_curtailed_pct": (100.0 * curtailed / pv_gen
                                 if pv_gen > 1e-9 else float('nan')),
            "pv_self_consumed": self_cons_pv,
            "load": load_tot, "imported": imported, "scr": scr, "ssr": ssr}


def peak_extremes(imp, exp, dt: float = 0.25, index=None) -> dict:
    """
    The largest import and export power in a window, and which of the two is
    the bigger event.

    Transport tariffs (the Dutch capaciteitstarief and its equivalents) are
    billed on the highest power measured in a calendar month, so this is the
    quantity that turns a dispatch into a network charge. It is a maximum, not
    a violation count: it is defined whether or not a peak limit is set.

    `imp` and `exp` are the two non-negative legs of one flow; the signed
    residual is imp - exp. Pass the household legs for the flow the optimiser
    constrains, the meter legs for what the DSO bills.

    index
        Optional DatetimeIndex aligned with the arrays. When given, the returned
        `at_*` fields carry the timestamp of each maximum instead of None.

    Returns max_import_kw, max_export_kw, peak_kw (the larger magnitude),
    direction ("import" / "export" / "none"), and the position and timestamp of
    each maximum.
    """
    imp = np.asarray(imp, dtype=float)
    exp = np.asarray(exp, dtype=float)
    if imp.size == 0:
        return {"max_import_kw": 0.0, "max_export_kw": 0.0, "peak_kw": 0.0,
                "direction": "none", "i_import": None, "i_export": None,
                "i_peak": None, "at_import": None, "at_export": None,
                "at_peak": None}

    net = imp - exp
    i_imp = int(np.argmax(net))
    i_exp = int(np.argmin(net))
    max_imp = float(max(0.0, net[i_imp]))
    max_exp = float(max(0.0, -net[i_exp]))

    if max_imp >= max_exp:
        direction, peak, i_peak = "import", max_imp, i_imp
    else:
        direction, peak, i_peak = "export", max_exp, i_exp
    if peak <= TOL_KW:
        direction = "none"

    def _at(i):
        if index is None or i is None or i >= len(index):
            return None
        return index[i]

    return {"max_import_kw": max_imp, "max_export_kw": max_exp,
            "peak_kw": peak, "direction": direction,
            "i_import": i_imp, "i_export": i_exp, "i_peak": i_peak,
            "at_import": _at(i_imp), "at_export": _at(i_exp),
            "at_peak": _at(i_peak)}


def compute_peak_shaving_activity(pv, load, grid_import, grid_export,
                                  peak_limit_import_kw, dt,
                                  peak_limit_export_kw=None, eps=1e-4):
    """
    How often the battery actually shaved the peak vs. how often the limit was
    still exceeded.

    Reference is the no-battery flow (load - PV). A step "would exceed" if the
    no-battery flow breaches the limit; it is "shaved" if the battery brings the
    actual flow back within the limit, and a "violation" if the actual flow still
    breaches it.

    Both flows are signed, so the applicable limit depends on the direction of
    that particular step: the import limit binds a positive flow, the export
    limit a negative one. A direction that is switched off is passed as
    `float('inf')` and can then never register an overshoot.

    THE TWO FLOWS MUST SIT ON THE SAME NODE. The reference (load - PV) is a
    household quantity by construction, so the realised flow has to be the
    household one too, or the comparison silently mixes nodes: a market
    discharge would read as the battery "shaving" a peak the tenants never
    caused, and a market charge as the battery creating one. Callers pass
    house_import / house_export. The parameter names are historical.
    """
    if peak_limit_export_kw is None:
        peak_limit_export_kw = peak_limit_import_kw

    base_net = np.asarray(load, float) - np.asarray(pv, float)      # no battery
    #   Already a net by construction, so net_split is not needed here; the
    #   difference below IS the quantity that carries the information.
    act_net  = np.asarray(grid_import, float) - np.asarray(grid_export, float)

    def _over(net):
        """Overshoot of a signed flow against its direction's own limit."""
        lim = np.where(net >= 0.0, peak_limit_import_kw, peak_limit_export_kw)
        return np.maximum(np.abs(net) - lim, 0.0)

    base_over = _over(base_net)
    act_over  = _over(act_net)
    base_exc  = base_over > eps
    act_exc   = act_over  > eps
    return {
        "n_would_exceed": int(np.sum(base_exc)),
        "n_shaved":       int(np.sum(base_exc & ~act_exc)),
        "n_violations":   int(np.sum(act_exc)),
        "kwh_shaved":     float(np.sum(np.maximum(base_over - act_over, 0.0)) * dt),
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  PERIODS
# ═══════════════════════════════════════════════════════════════════════════════
#   Grouping is done on the ISO calendar directly rather than through
#   pandas resample/to_period. Both of those read "W-MON" as "weekly period
#   ENDING on Monday" and label the bin with its right edge, which is not what
#   ISO weeks are and produces an off-by-one-week label that is very hard to see
#   in a table. isocalendar() is unambiguous: weeks start Monday, week 1 is the
#   one containing the first Thursday.
_FREQ_ALIASES = {
    "ISO_WEEK": "ISO_WEEK", "WEEK": "ISO_WEEK", "W": "ISO_WEEK",
    "W-MON": "ISO_WEEK", "7D": "ISO_WEEK",
    "MONTH": "MONTH", "M": "MONTH", "MS": "MONTH",
    "DAY": "DAY", "D": "DAY",
    "SEASON": "SEASON", "QS-DEC": "SEASON",
    "ALL": "ALL", "RUN": "ALL", "TOTAL": "ALL",
}

_SEASON_OF_MONTH = {12: "DJF", 1: "DJF", 2: "DJF",
                    3: "MAM", 4: "MAM", 5: "MAM",
                    6: "JJA", 7: "JJA", 8: "JJA",
                    9: "SON", 10: "SON", 11: "SON"}

_FREQ_TAG = {"ISO_WEEK": "week", "MONTH": "month", "DAY": "day",
             "SEASON": "season", "ALL": "run"}


def canonical_freq(freq: str) -> str:
    """Map a user-supplied resolution name onto the five supported ones."""
    key = str(freq).strip().upper()
    if key not in _FREQ_ALIASES:
        raise ValueError(
            f"Unknown report period {freq!r}. Supported: "
            f"{sorted(set(_FREQ_ALIASES.values()))} (aliases: "
            f"{sorted(_FREQ_ALIASES)}).")
    return _FREQ_ALIASES[key]


def _season_label(ts: pd.Timestamp) -> str:
    """DJF/MAM/JJA/SON. December belongs to the following year's winter."""
    season = _SEASON_OF_MONTH[ts.month]
    year   = ts.year + (1 if ts.month == 12 else 0)
    return f"{year}-{season}"


def _to_index(timestamps, n_t: int) -> pd.DatetimeIndex:
    """
    Turn the orchestrator's `timestamps` list into a DatetimeIndex of length n_t.

    Raises rather than inventing a fake calendar. Period labels are the whole
    point of this module; a synthetic index would silently produce a report whose
    week numbers mean nothing, which is worse than no period report at all.
    """
    if timestamps is None:
        raise ValueError("period report needs `timestamps`; got None "
                         "(synthetic run? call with periods=() to skip)")
    idx = pd.DatetimeIndex(pd.to_datetime(list(timestamps)[:n_t]))
    if len(idx) != n_t:
        raise ValueError(f"timestamps has {len(idx)} usable entries but n_t is "
                         f"{n_t}; the loading window and the horizon disagree")
    return idx


def _labels(idx: pd.DatetimeIndex, freq: str) -> np.ndarray:
    if freq == "ALL":
        return np.full(len(idx), "ALL", dtype=object)
    if freq == "ISO_WEEK":
        iso = idx.isocalendar()
        return (iso["year"].astype(str) + "-W"
                + iso["week"].astype(int).map("{:02d}".format)).to_numpy(dtype=object)
    if freq == "MONTH":
        return idx.strftime("%Y-%m").to_numpy(dtype=object)
    if freq == "DAY":
        return idx.strftime("%Y-%m-%d").to_numpy(dtype=object)
    if freq == "SEASON":
        return np.array([_season_label(ts) for ts in idx], dtype=object)
    raise ValueError(freq)                                   # unreachable


def _calendar_bounds(first: pd.Timestamp, freq: str):
    """
    The calendar span the period WOULD cover if it were complete, from any one
    timestamp inside it. Used for coverage; computed as a real timestamp
    difference so a DST week (167 h or 169 h) gives the right step count instead
    of a hardcoded 672.
    """
    if freq == "ISO_WEEK":
        start = first.normalize() - pd.Timedelta(days=int(first.day_of_week))
        return start, start + pd.Timedelta(days=7)
    if freq == "MONTH":
        start = first.normalize().replace(day=1)
        return start, start + pd.offsets.MonthBegin(1)
    if freq == "DAY":
        start = first.normalize()
        return start, start + pd.Timedelta(days=1)
    if freq == "SEASON":
        month = first.month
        first_month = {12: 12, 1: 12, 2: 12, 3: 3, 4: 3, 5: 3,
                       6: 6, 7: 6, 8: 6, 9: 9, 10: 9, 11: 9}[month]
        year  = first.year - (1 if (month in (1, 2) and first_month == 12) else 0)
        start = pd.Timestamp(year=year, month=first_month, day=1, tz=first.tz)
        return start, start + pd.offsets.MonthBegin(3)
    raise ValueError(freq)


@dataclass
class Periods:
    """
    A period grouping of the run: the frame that is reported, plus the step
    positions each row was built from.

    positions[label] is an array of indices into the 0..n_t-1 step axis. Every
    table in this module is built by slicing the full-length arrays with it, so
    every metric is defined once and applied identically at every resolution —
    a weekly row and the ALL row cannot drift apart.
    """
    freq     : str
    frame    : pd.DataFrame
    positions: dict
    dt       : float
    index    : object = None   # DatetimeIndex over the step axis, or None

    @property
    def tag(self) -> str:
        return _FREQ_TAG[self.freq]

    def __iter__(self):
        for label in self.frame["period"]:
            yield label, self.positions[label]

    def __len__(self):
        return len(self.frame)


def build_periods(timestamps, n_t: int, dt: float, freq: str,
                  season: bool = True) -> Periods:
    """
    Group the run's steps into periods.

    Every row carries n_steps and coverage on purpose. A run from 2024-09-01 to
    2024-11-01 starts on a Sunday, so its first ISO week holds one day and its
    last holds five; without those two columns the first and last bar of every
    weekly chart look like a collapse in performance instead of a partial week.
    With them, the artefact is explainable and EUR/day is available as the
    comparable figure.
    """
    freq = canonical_freq(freq)
    idx  = _to_index(timestamps, n_t)
    lab  = _labels(idx, freq)

    positions, rows = {}, []
    for label in pd.unique(lab):
        pos = np.flatnonzero(lab == label)
        positions[label] = pos
        first, last = idx[pos[0]], idx[pos[-1]]
        n_steps = int(pos.size)
        if freq == "ALL":
            expected = n_steps
            p_start, p_end = first, last
        else:
            p_start, p_end_excl = _calendar_bounds(first, freq)
            expected = int(round((p_end_excl - p_start).total_seconds()
                                 / 3600.0 / dt))
            p_end = last
        rows.append({
            "period"        : label,
            "period_start"  : first,
            "period_end"    : last,
            "calendar_start": p_start,
            "n_steps"       : n_steps,
            "expected_steps": expected,
            "coverage"      : (n_steps / expected) if expected else np.nan,
            "days"          : n_steps * dt / 24.0,
            "partial"       : bool(expected and n_steps < expected),
            **({"season": _season_label(first)} if season else {}),
        })

    frame = (pd.DataFrame(rows).sort_values("period").reset_index(drop=True))
    return Periods(freq=freq, frame=frame, positions=positions, dt=dt,
                   index=idx)


# ═══════════════════════════════════════════════════════════════════════════════
#  PRODUCTS
# ═══════════════════════════════════════════════════════════════════════════════
#   A product is the (volume, price, revenue) triple for one tradable side of one
#   market, as full-length per-step arrays. Building them once up front is what
#   lets the two table builders below be generic: adding a market later means
#   adding a descriptor, not another branch in the reporting code.
#
#   revenue_step is built with the SAME arithmetic as the orchestrator's
#   whole-run breakdown, so the sum over periods reconciles to the cent. That is
#   checked by reconcile() rather than assumed.

#   capture_kind — which way "good" points; see the module docstring.
#     "sell" : revenue = +price*E, higher price better
#     "buy"  : cost    = +price*E, lower  price better
#     "paid_to_absorb" : revenue = -price*E, more negative price better
@dataclass
class Product:
    name        : str
    side        : str
    kind        : str                      # "step" | "block"
    power_kw    : np.ndarray
    price       : np.ndarray
    revenue_step: np.ndarray
    capture_kind: str
    price_unit  : str
    gate        : np.ndarray | None = None   # availability mask (aFRR: gamma)
    gate_label  : str = "all steps"
    per_block_price: bool = False            # price is EUR/MW per 4h block


def _arr(val, n_t: int) -> np.ndarray | None:
    if val is None:
        return None
    out = np.asarray(val, dtype=float).ravel()
    if out.size < n_t:
        return None
    return out[:n_t]


def collect_products(market_config, market_prices, vpp_series,
                     n_t: int, dt: float,
                     alpha_up=None, alpha_down=None) -> list[Product]:
    """
    Assemble the product list from the toggles, the price arrays and the
    committed VPP dispatch.

    A market whose toggle is off, or whose price series was never loaded,
    produces no rows at all. Reporting a market as "0 steps active, 0 EUR" when
    it was never in the model invites the reader to conclude the fleet chose not
    to trade there, which is a different statement from "not modelled".
    """
    steps_per_block = max(1, int(round(BLOCK_H / dt)))

    def series(key):
        return _arr((vpp_series or {}).get(key), n_t)

    fcr_cfg  = market_config.fcr
    afrr_cfg = market_config.afrr
    dam_cfg  = market_config.day_ahead
    idm_cfg  = market_config.intraday

    products: list[Product] = []

    # ── FCR: symmetric capacity, 4h blocks, price in EUR/MW per block ─────────
    #   At VPP level the per-site shares sum to one, so p_fcr_up IS the block bid
    #   and the up/down split carries no extra information: one row, labelled
    #   symmetric, is the honest presentation.
    p_fcr   = series("p_fcr_up")
    pi_fcr  = _arr(getattr(market_prices, "FCR", None), n_t)
    if fcr_cfg.toggle and p_fcr is not None and pi_fcr is not None:
        products.append(Product(
            name="FCR", side="symmetric", kind="block",
            power_kw=p_fcr, price=pi_fcr,
            #   EUR/MW per 4h block: /1000 for kW->MW, /steps_per_block so the
            #   block price is paid once per block and a partial final block is
            #   remunerated by its true duration.
            revenue_step=(pi_fcr / 1000.0) * p_fcr / steps_per_block,
            capture_kind="sell", price_unit="EUR/MW/4h-block",
            per_block_price=True))

    # ── aFRR capacity: reserved power per 4h block, price in EUR/MW/h ─────────
    p_cap_up, p_cap_dn = series("p_afrr_up"), series("p_afrr_down")
    pi_cap = _arr(getattr(market_prices, "aFRR_Capacity", None), n_t)
    if afrr_cfg.toggle and pi_cap is not None:
        for side, power in (("up", p_cap_up), ("down", p_cap_dn)):
            if power is None:
                continue
            products.append(Product(
                name="aFRR-cap", side=side, kind="block",
                power_kw=power, price=pi_cap,
                revenue_step=(pi_cap / 1000.0) * power * dt,
                capture_kind="sell", price_unit="EUR/MW/h"))

    # ── aFRR energy: per-ISP delivery, only where the TSO activated ───────────
    #   The availability denominator is gamma, not the length of the period. A
    #   voluntary bid cannot be delivered in an ISP the TSO never called, so
    #   "active in 12 % of steps" understates participation by exactly the share
    #   of steps where delivery was impossible. steps_available = sum(gamma)
    #   makes the number answer the question actually being asked: of the calls
    #   that happened, how many did the fleet serve.
    a_up = _arr(alpha_up   if alpha_up   is not None else (vpp_series or {}).get("alpha_up"),   n_t)
    a_dn = _arr(alpha_down if alpha_down is not None else (vpp_series or {}).get("alpha_down"), n_t)
    p_egy_up, p_egy_dn = series("p_afrr_egy_up"), series("p_afrr_egy_down")
    pi_up = _arr(getattr(market_prices, "aFRR_Energy_up", None), n_t)
    pi_dn = _arr(getattr(market_prices, "aFRR_Energy_down", None), n_t)
    pi_both = _arr(getattr(market_prices, "aFRR_Energy", None), n_t)
    pi_up = pi_up if pi_up is not None else pi_both
    pi_dn = pi_dn if pi_dn is not None else pi_both

    if afrr_cfg.toggle and p_egy_up is not None and pi_up is not None:
        products.append(Product(
            name="aFRR-egy", side="up", kind="step",
            power_kw=p_egy_up, price=pi_up,
            revenue_step=(pi_up / 1000.0) * p_egy_up * dt,
            capture_kind="sell", price_unit="EUR/MWh",
            gate=a_up, gate_label="TSO activated (gamma_up = 1)"))
    if afrr_cfg.toggle and p_egy_dn is not None and pi_dn is not None:
        #   Native TenneT down-price sign: a negative down price means the fleet
        #   is PAID to absorb, hence the minus in front of the revenue.
        products.append(Product(
            name="aFRR-egy", side="down", kind="step",
            power_kw=p_egy_dn, price=pi_dn,
            revenue_step=-(pi_dn / 1000.0) * p_egy_dn * dt,
            capture_kind="paid_to_absorb", price_unit="EUR/MWh",
            gate=a_dn, gate_label="TSO activated (gamma_down = 1)"))

    # ── DAM / IDM: 15-minute energy, both directions ──────────────────────────
    for label, cfg, sell_key, buy_key, price_attr in (
            ("DAM", dam_cfg, "p_dam_sell", "p_dam_buy", "Day_Ahead"),
            ("IDM", idm_cfg, "p_idm_sell", "p_idm_buy", "Intraday")):
        price = _arr(getattr(market_prices, price_attr, None), n_t)
        sell, buy = series(sell_key), series(buy_key)
        if not cfg.toggle or price is None:
            continue
        if sell is not None:
            products.append(Product(
                name=label, side="sell", kind="step",
                power_kw=sell, price=price,
                revenue_step=(price / 1000.0) * sell * dt,
                capture_kind="sell", price_unit="EUR/MWh"))
        if buy is not None:
            products.append(Product(
                name=label, side="buy", kind="step",
                power_kw=buy, price=price,
                revenue_step=-(price / 1000.0) * buy * dt,
                capture_kind="buy", price_unit="EUR/MWh"))

    # ── Passive imbalance: the fleet's open position, settled per ISP ─────────
    #   Two sides against TWO price series, exactly as the orchestrator settles
    #   it (see "MARKET REVENUE / COST BREAKDOWN" there): a LONG position
    #   (p_imb_sell, surplus) is paid the TenneT surplus price, a SHORT position
    #   (p_imb_buy, shortage) pays the shortage price. A NEGATIVE shortage price
    #   turns the short leg into income -- the RS -1 case in which the fleet is
    #   paid to absorb. That is why the shortage side is booked as a purchase
    #   (reporting.BUY_SIDES_BY_MARKET) and why its buy column can be negative.
    #
    #   No activation gate: a passive position can be taken in any ISP, so the
    #   benchmark is the period average of each price series, like DAM/IDM.
    #   Before this block existed the imbalance revenue was in the run total but
    #   in no market table, and every week/month sheet under-reported by exactly
    #   the imbalance net (the RECONCILIATION warning on the Run Setup sheet).
    imb_cfg = getattr(market_config, "imbalance", None)
    imb_on  = bool(imb_cfg is not None and getattr(imb_cfg, "toggle", False)
                   and getattr(imb_cfg, "pass_through_contract", True))
    pi_sur  = _arr(getattr(market_prices, "Imb_Surplus",  None), n_t)
    pi_sho  = _arr(getattr(market_prices, "Imb_Shortage", None), n_t)
    p_long, p_short = series("p_imb_sell"), series("p_imb_buy")
    if imb_on and pi_sur is not None and p_long is not None:
        products.append(Product(
            name="Imbalance", side="surplus", kind="step",
            power_kw=p_long, price=pi_sur,
            revenue_step=(pi_sur / 1000.0) * p_long * dt,
            capture_kind="sell", price_unit="EUR/MWh",
            gate_label="all ISPs (passive position, no activation gate)"))
    if imb_on and pi_sho is not None and p_short is not None:
        products.append(Product(
            name="Imbalance", side="shortage", kind="step",
            power_kw=p_short, price=pi_sho,
            revenue_step=-(pi_sho / 1000.0) * p_short * dt,
            capture_kind="buy", price_unit="EUR/MWh",
            gate_label="all ISPs (passive position, no activation gate)"))

    return products


# ── capture-rate arithmetic ───────────────────────────────────────────────────
_CAPTURE_DEF = {
    "sell":           "achieved / market average (higher price better)",
    "buy":            "market average / achieved (lower price better)",
    "paid_to_absorb": "(-achieved) / (-market average) (more negative better)",
}


def _capture(vwap: float, benchmark: float, kind: str,
             benchmark_flat: bool) -> float:
    """
    Capture rate in per cent, oriented so > 100 always means "beat the period
    average". NaN where the comparison would be an artefact:

      * benchmark_flat  a constant price series cannot be beaten or missed. The
                        aFRR capacity price in this study is a flat 20 EUR/MW/h,
                        so its capture rate is 100 % by construction — reporting
                        that as a result would be inventing evidence.
      * wrong sign      a positive average down-price, or a non-positive average
                        DAM price, makes the ratio uninterpretable rather than
                        merely large.
    """
    if benchmark_flat or not np.isfinite(vwap) or not np.isfinite(benchmark):
        return np.nan
    if kind == "paid_to_absorb":
        num, den = -vwap, -benchmark
    elif kind == "buy":
        num, den = benchmark, vwap
    else:
        num, den = vwap, benchmark
    if den <= TOL_PRICE or num <= 0.0:
        return np.nan
    return 100.0 * num / den


# ═══════════════════════════════════════════════════════════════════════════════
#  MARKET TABLES
# ═══════════════════════════════════════════════════════════════════════════════
def market_step_table(products, periods: Periods) -> pd.DataFrame:
    """
    One row per period x step product (DAM sell/buy, IDM sell/buy, aFRR energy
    up/down). Volumes in kWh; nothing in this frame is a capacity.
    """
    dt   = periods.dt
    rows = []
    for prod in (p for p in products if p.kind == "step"):
        for label, pos in periods:
            power = prod.power_kw[pos]
            price = prod.price[pos]
            rev   = prod.revenue_step[pos]
            gate  = None if prod.gate is None else prod.gate[pos] > 0.5

            active   = power > TOL_KW
            avail    = np.ones(pos.size, dtype=bool) if gate is None else gate
            energy   = float(np.sum(power * dt))
            days     = pos.size * dt / 24.0

            #   Volume-weighted: what the fleet actually achieved per MWh. The
            #   simple mean over active steps is reported beside it because the
            #   two differ a lot and the difference is itself informative (it
            #   says whether the big positions were placed in the good hours).
            vwap = (float(np.sum(price * power * dt) / (energy))
                    if energy > TOL_KW * dt else np.nan)
            mean_active = float(price[active].mean()) if active.any() else np.nan
            bench_src   = price[avail]
            benchmark   = float(bench_src.mean()) if bench_src.size else np.nan
            flat        = bool(bench_src.size) and float(np.ptp(bench_src)) < TOL_PRICE
            best = (float(price[active].max()) if prod.capture_kind == "sell"
                    else float(price[active].min())) if active.any() else np.nan

            rows.append({
                "period": label, "market": prod.name, "side": prod.side,
                "kind": "step", "volume_unit": "kWh",
                "steps_in_period"  : int(pos.size),
                "steps_available"  : int(avail.sum()),
                "availability"     : prod.gate_label,
                "steps_active"     : int(active.sum()),
                "active_pct_of_available": (100.0 * active.sum() / avail.sum()
                                            if avail.sum() else np.nan),
                "energy_kwh"       : energy,
                "max_position_kw"  : float(power.max()) if power.size else 0.0,
                "mean_position_active_kw": (float(power[active].mean())
                                            if active.any() else 0.0),
                "vwap_eur_per_mwh" : vwap,
                "mean_price_active_eur_per_mwh": mean_active,
                "market_avg_eur_per_mwh": benchmark,
                "best_price_eur_per_mwh": best,
                "capture_pct"      : _capture(vwap, benchmark,
                                              prod.capture_kind, flat),
                "capture_definition": _CAPTURE_DEF[prod.capture_kind],
                "revenue_eur"      : float(np.sum(rev)),
                "revenue_eur_per_day": float(np.sum(rev)) / days if days else np.nan,
            })
    return pd.DataFrame(rows)


def market_block_table(products, periods: Periods) -> pd.DataFrame:
    """
    One row per period x block product (FCR, aFRR capacity). Volumes in MW.h of
    reserved capacity; nothing in this frame is an energy delivery.

    A block is counted in the period containing its FIRST step, while volumes
    and revenue are summed over the period's own steps. With a run that starts
    at midnight and a commitment that is a multiple of the block length, no block
    straddles a period boundary and the distinction is empty; `blocks_split`
    reports when it is not.
    """
    dt = periods.dt
    steps_per_block = max(1, int(round(BLOCK_H / dt)))
    rows = []
    for prod in (p for p in products if p.kind == "block"):
        n_t    = prod.power_kw.size
        starts = np.arange(0, n_t, steps_per_block)      # first step of each block
        for label, pos in periods:
            power = prod.power_kw[pos]
            rev   = prod.revenue_step[pos]
            days  = pos.size * dt / 24.0
            in_period = np.isin(starts, pos)

            awarded, split, block_price = [], 0, []
            for s in starts[in_period]:
                sl = slice(s, min(s + steps_per_block, n_t))
                blk = prod.power_kw[sl]
                if blk.size == 0:
                    continue
                awarded.append(float(blk.max()))
                block_price.append(float(prod.price[sl].mean()))
                #   A block whose committed volume is not constant across its own
                #   steps was cut by a rolling-horizon boundary and re-planned
                #   mid-product. The auction sells one volume for four hours, so
                #   this is a product-validity flag, not a rounding artefact.
                if float(np.ptp(blk)) > TOL_KW:
                    split += 1

            awarded = np.asarray(awarded, dtype=float)
            bprice  = np.asarray(block_price, dtype=float)
            won     = awarded > TOL_KW

            #   Capacity is priced per block for FCR and per MW-hour for aFRR, so
            #   the volume weight differs: MW per block vs. MW.h.
            if prod.per_block_price:
                weight = awarded[won] / 1000.0
                vwap = (float(np.sum(bprice[won] * weight) / np.sum(weight))
                        if weight.size and np.sum(weight) > TOL_KW else np.nan)
                bench_src = bprice
            else:
                mwh_step = power / 1000.0 * dt
                tot = float(np.sum(mwh_step))
                vwap = (float(np.sum(prod.price[pos] * mwh_step) / tot)
                        if tot > TOL_KW * dt else np.nan)
                bench_src = prod.price[pos]

            benchmark = float(bench_src.mean()) if bench_src.size else np.nan
            flat = bool(bench_src.size) and float(np.ptp(bench_src)) < TOL_PRICE

            rows.append({
                "period": label, "market": prod.name, "side": prod.side,
                "kind": "block", "volume_unit": "MWh (capacity)",
                "block_hours"      : BLOCK_H,
                "blocks_available" : int(awarded.size),
                "blocks_won"       : int(won.sum()),
                "block_win_pct"    : (100.0 * won.sum() / awarded.size
                                      if awarded.size else np.nan),
                "blocks_split"     : int(split),
                "capacity_mwh"     : float(np.sum(power / 1000.0 * dt)),
                "mean_awarded_mw"  : (float(awarded[won].mean() / 1000.0)
                                      if won.any() else 0.0),
                "max_awarded_mw"   : (float(awarded.max() / 1000.0)
                                      if awarded.size else 0.0),
                "price_unit"       : prod.price_unit,
                "vw_price"         : vwap,
                "market_avg_price" : benchmark,
                "best_price"       : (float(bprice[won].max()) if won.any()
                                      else np.nan),
                "capture_pct"      : _capture(vwap, benchmark,
                                              prod.capture_kind, flat),
                "capture_definition": _CAPTURE_DEF[prod.capture_kind],
                "revenue_eur"      : float(np.sum(rev)),
                "revenue_eur_per_day": float(np.sum(rev)) / days if days else np.nan,
            })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
#  SITE TABLE
# ═══════════════════════════════════════════════════════════════════════════════
def site_table(site_results, energysystems, periods: Periods,
               price_import, price_export,
               retail_markup: float = 0.0,
               price_export_by_site: dict | None = None) -> pd.DataFrame:
    """
    One row per period x site: tenant economics, self-consumption, the peak
    picture decomposed into local and market-caused parts, and the market-flow
    diagnostics that say whether the fleet is buying wholesale energy to displace
    retail import.

    No market EUR REVENUE appear here. See the module docstring: the model has no
    per-site market P&L, and a post-hoc split would read as a settlement. The
    market columns that DO appear are volumes and the grid fee charged on them —
    both per-site facts the model decided, not attributions.

    WHOLESALE-TO-RETAIL SUBSTITUTION
    The household flow is settled at the retail price (commodity + ~0.15 EUR/kWh
    of network tariff, energy tax and margin) while a market position is settled
    at the commodity price alone. Both cross the same meter, and NOTHING IN THE
    MODEL CHARGES THE DIFFERENCE: the model may buy a kWh wholesale, discharge it
    into the building and keep the whole non-commodity wedge — independent of the
    price spread, hence in almost every step. That is a modelling choice, and
    these columns are what make it visible in the results rather than silent:

        market_import_kwh      energy taken IN through market positions
        market_export_kwh      energy sold OUT through market positions
        market_net_kwh         import - export. Positive = net buyer over the
                               period, so (SoC being roughly cyclic) that energy
                               left through local discharge and displaced retail
        markup_exposure_eur    UPPER BOUND on the retail markup the net position
                               could have avoided: net_kwh x eta_ch x eta_dis x
                               markup. With no tariff charged anywhere in the
                               model, this is the ONLY figure that says how much
                               of the reported benefit came from wholesale
                               procurement of energy consumed at retail. Read it
                               on every run; a large value against a small market
                               revenue means the trading result is mostly tariff
                               arbitrage.
        markup_exposure_eur    UPPER BOUND on the retail markup the net position
                               could have avoided: net_kwh x eta_ch x eta_dis x
                               markup. An indicator, NOT an attribution — some of
                               the net purchase may have raised export instead of
                               cutting import, and separating the two would mean
                               labelling electrons. The rigorous measurement is a
                               difference of two runs (tariff 0 vs. tariff set),
                               which is why this column is named "exposure".
    """
    dt = periods.dt
    sys_by_name = {s.name: s for s in energysystems}
    price_import = np.asarray(price_import, dtype=float)
    price_export = np.asarray(price_export, dtype=float)
    rows = []

    for res in site_results:
        name = res["name"]
        system = sys_by_name.get(name)

        #   PURE-MARKET batteries (no load, no PV) are not local assets and are
        #   left out of every local table. A row of structural zeros is worse
        #   than no row: it would enter the fleet totals, dilute the per-site
        #   averages and read as a site that saved its tenants nothing, rather
        #   than as a site with no tenants. Their market volumes are reported at
        #   VPP level.
        #
        #   PV-ONLY sites DO appear. They have no tenant, but they do have a
        #   baseline ("export the whole array") and a saving against it once the
        #   export price is non-zero, so their row is a real quantity rather
        #   than a structural zero.
        if system is not None and getattr(system, "pure_market", False):
            continue

        local  = getattr(system, "local_config", None)
        #   Does the no-battery reference shed surplus when the export price is
        #   negative? Defaults to the configured site behaviour; a result
        #   payload from before the flag existed falls back to False, so an old
        #   run reproduces its old numbers exactly.
        _base_curt_neg = bool(getattr(
            local, "baseline_curtails_at_negative_price", False))
        #   A direction that is switched off gets an infinite limit, so it can
        #   never be counted as a violation of a rule the model never imposed.
        imp_on = bool(getattr(local, "peak_import_toggle", False))
        exp_on = bool(getattr(local, "peak_export_toggle", False))
        lim_imp = (float(getattr(local, "peak_limit_import_kw", np.nan))
                   if imp_on else float("inf"))
        lim_exp = (float(getattr(local, "peak_limit_export_kw", np.nan))
                   if exp_on else float("inf"))
        shaving_on = imp_on or exp_on
        households = getattr(system, "households", None)
        residential = bool(getattr(system, "residential", True))

        n_t = len(price_import)
        pv   = np.asarray(res["pv"],   dtype=float)[:n_t]
        #   load      the PHYSICAL house load: tenant demand plus the battery's
        #             own standby draw. Paired with realised flows (SCR/SSR).
        #   load_ref  the METERED tenant load: what the site would consume with
        #             no battery. Every no-battery reference is built from it.
        #   The fallback keeps an older result payload readable; there the two
        #   series were the same object, which is precisely the conflation this
        #   split removes.
        load     = np.asarray(res["load"], dtype=float)[:n_t]
        load_ref = np.asarray(res.get("load_metered", res["load"]),
                              dtype=float)[:n_t]
        standby_kw_site = float(res.get("standby_kw", 0.0))

        #   Round-trip efficiency, for the markup-exposure indicator: a kWh
        #   bought on a market arrives at the household meter reduced by both
        #   conversion steps, so the retail import it can displace is smaller
        #   than the volume purchased.
        bat = getattr(system, "battery_config", None)
        eta_rt = (float(getattr(bat, "eta_charge", 1.0))
                  * float(getattr(bat, "eta_discharge", 1.0))) if bat else 1.0

        def _flow(key):
            val = res.get(key)
            return (np.zeros(n_t) if val is None
                    else np.asarray(val, dtype=float)[:n_t])

        mkt_in, mkt_out = _flow("p_in_market"), _flow("p_out_market")
        #   PV shed at the inverter. Absent (an older result payload, or a run
        #   with self-consumption off everywhere) it is a zero series and every
        #   figure below reduces to its previous definition.
        pv_curt = _flow("pv_curtail")

        #   The site's OWN export price. Under the annual netting cap two sites
        #   on the same tariff face different export prices -- salderen nets
        #   only up to a connection's own annual offtake -- and the baseline
        #   below is priced with the same series as the realised bill, so the
        #   saving stays a like-for-like difference.
        pe_site = np.asarray((price_export_by_site or {}).get(name, price_export),
                             dtype=float)[:n_t]

        for label, pos in periods:
            days = pos.size * dt / 24.0
            pi, pe = price_import[pos], pe_site[pos]
            h_imp = np.asarray(res["house_import"], dtype=float)[pos]
            h_exp = np.asarray(res["house_export"], dtype=float)[pos]
            g_imp = np.asarray(res["grid_import"],  dtype=float)[pos]
            g_exp = np.asarray(res["grid_export"],  dtype=float)[pos]
            pv_p, load_p = pv[pos], load[pos]
            load_ref_p   = load_ref[pos]

            tenant_gross = float(np.sum(pi * h_imp * dt - pe * h_exp * dt))
            #   STANDBY TRANSFER, identical in form to the one the orchestrator
            #   applies to the run total, so the periods still sum to it. The
            #   battery's own parasitic draw is a cost of the asset, not a
            #   tenant demand: the baseline beside it is built on load_ref and
            #   a site without a battery has no heater, so leaving the draw in
            #   the with-battery bill compares two different things. It is
            #   charged to the housing association (ledger M) instead — a transfer,
            #   not a deduction, and one applied AFTER the solve so no
            #   constraint, flow or market position moves.
            #
            #   Priced at the realised marginal rate of each step: the import
            #   price where the site draws, the export price where it feeds in
            #   and the heater costs a forgone export rather than a purchase.
            #   Equal under salderen, materially different from 2027.
            _net_p = h_imp - h_exp
            standby_cost_p = float(np.sum(np.where(_net_p >= 0.0, pi, pe)
                                          * standby_kw_site * dt))
            tenant   = tenant_gross - standby_cost_p
            #   The reference is clipped to the connection's export rating:
            #   see the note in compute_baseline_tenant_cost. Without it the
            #   baseline exports through a cable that cannot carry it and every
            #   saving measured against it is overstated.
            #   load_ref_p, not load_p: a site without a battery has no battery
            #   standby draw, so charging the reference for it would credit the
            #   battery with supplying a load it created itself. At the PV-only
            #   stairwells that draw WAS the entire reference load.
            base_net = compute_baseline_tenant_cost(
                pv_p, load_ref_p, pi, pe, dt,
                peak_limit_export_kw   = lim_exp,
                curtail_negative_price = _base_curt_neg)
            base_imp = baseline_import_cost(pv_p, load_ref_p, pi, dt)
            savings  = base_net - tenant

            scr = compute_self_consumption(pv_p, load_p, h_imp, h_exp, dt,
                                           pv_curtailed=pv_curt[pos])

            #   The HOUSEHOLD flow is the one the optimiser constrains, so it is
            #   the one the primary violation columns report. The physical flow
            #   is evaluated against the same thresholds as a diagnostic — it is
            #   bound by nothing here and priced by nothing, but "what did the
            #   cable see" remains worth reporting. Same function for both, so
            #   the two are comparable by construction.
            house = (count_peak_violations(h_imp, h_exp, lim_imp, lim_exp, dt)
                     if shaving_on else None)
            phys  = (count_peak_violations(g_imp, g_exp, lim_imp, lim_exp, dt)
                     if shaving_on else None)
            #   Shaving activity compares the no-battery reference (load - PV,
            #   a household quantity) against the realised flow. Both sides must
            #   sit on the same node or the comparison is meaningless, so this
            #   is the household flow too.
            shave = (compute_peak_shaving_activity(pv_p, load_ref_p, h_imp, h_exp,
                                                   lim_imp, dt, lim_exp)
                     if shaving_on else None)

            #   Peak MAXIMA, for the transport tariff. Billed on the highest
            #   power in the period regardless of whether a peak limit is set,
            #   so these are computed unconditionally. Both flows are reported:
            #   the household flow is what the optimiser shapes, the meter flow
            #   is what the DSO measures and charges.
            idx_p = (periods.index[pos] if getattr(periods, "index", None)
                     is not None else None)
            ext_h = peak_extremes(h_imp, h_exp, dt, idx_p)
            ext_g = peak_extremes(g_imp, g_exp, dt, idx_p)

            row = {
                "period": label, "site": name,
                "households": households, "residential": residential,
                "n_steps": int(pos.size), "days": days,
                #   tenant_cost_eur is NET of the standby transfer, so that
                #   savings_eur is a like-for-like comparison with a baseline
                #   that has no heater in it. The two components are carried
                #   beside it so the transfer can always be undone on the
                #   sheet: gross = net + standby.
                "tenant_cost_eur"      : tenant,
                "tenant_cost_gross_eur": tenant_gross,
                "standby_cost_eur"     : standby_cost_p,
                "baseline_cost_eur"    : base_net,
                "baseline_import_cost_eur": base_imp,
                "savings_eur"          : savings,
                #   Denominator is the import cost, never the signed baseline:
                #   a PV-heavy site in July has a negative net baseline and the
                #   ratio would flip sign and blow up near the crossing.
                "savings_pct_of_import_cost": (100.0 * savings / base_imp
                                               if base_imp > TOL_EUR else np.nan),
                "savings_eur_per_day"  : savings / days if days else np.nan,
                "savings_per_unit_eur" : (savings / households
                                          if households else np.nan),
                "pv_generated_kwh"     : scr["pv_gen"],
                "pv_self_consumed_kwh" : scr["pv_self_consumed"],
                "pv_exported_kwh"      : scr["pv_exported"],
                "pv_curtailed_kwh"     : scr["pv_curtailed"],
                "pv_curtailed_pct"     : scr["pv_curtailed_pct"],
                #   Three load figures, because they answer three questions:
                #   what the meter served (load_kwh), what the tenants used
                #   (load_metered_kwh), and what the battery cost the site just
                #   by being switched on (standby_kwh). The third is a cost of
                #   the asset, not a demand, so it never enters the baseline.
                "load_kwh"             : scr["load"],
                "load_metered_kwh"     : float(np.sum(load_ref_p) * dt),
                "standby_kwh"          : standby_kw_site * pos.size * dt,
                "house_import_kwh"     : scr["imported"],
                "scr"                  : scr["scr"],
                "ssr"                  : scr["ssr"],
                "peak_limit_import_kw" : lim_imp,
                "peak_limit_export_kw" : lim_exp,
                "peak_shaving"         : shaving_on,
                #   Household flow: the peak the optimiser controls.
                "peak_max_kw"          : ext_h["peak_kw"],
                "peak_max_direction"   : ext_h["direction"],
                "peak_max_at"          : ext_h["at_peak"],
                "peak_max_import_kw"   : ext_h["max_import_kw"],
                "peak_max_import_at"   : ext_h["at_import"],
                "peak_max_export_kw"   : ext_h["max_export_kw"],
                "peak_max_export_at"   : ext_h["at_export"],
                #   Meter flow: the peak a transport tariff is billed on.
                "peak_max_kw_physical"        : ext_g["peak_kw"],
                "peak_max_direction_physical" : ext_g["direction"],
                "peak_max_at_physical"        : ext_g["at_peak"],
                "peak_max_import_kw_physical" : ext_g["max_import_kw"],
                "peak_max_export_kw_physical" : ext_g["max_export_kw"],
                #   Meter minus household: the part of the monthly maximum the
                #   fleet's market dispatch is responsible for. Can be negative
                #   where a market position happened to relieve the connection.
                "peak_max_kw_market"   : (ext_g["peak_kw"] - ext_h["peak_kw"]),
                #   Market flow diagnostics — see the docstring. Volumes are
                #   per-site facts the solver decided; the tariff is exact; the
                #   exposure is an upper bound and labelled as one.
                "market_import_kwh"    : float(np.sum(mkt_in[pos]) * dt),
                "market_export_kwh"    : float(np.sum(mkt_out[pos]) * dt),
                "market_net_kwh"       : float(np.sum(mkt_in[pos]
                                                      - mkt_out[pos]) * dt),
                "markup_exposure_eur"  : float(
                    max(0.0, np.sum(mkt_in[pos] - mkt_out[pos]) * dt)
                    * eta_rt * retail_markup),
            }

            if shaving_on:
                for direction in ("import", "export"):
                    #   PRIMARY — the enforced rule, on the household flow.
                    row[f"viol_{direction}_steps"]   = house[f"n_{direction}"]
                    row[f"viol_{direction}_mean_kw"] = house[f"mean_{direction}"]
                    row[f"viol_{direction}_max_kw"]  = house[f"max_{direction}"]
                    row[f"viol_{direction}_kwh"]     = house[f"kwh_{direction}"]
                    #   DIAGNOSTIC — the same thresholds on the meter flow. No
                    #   constraint holds this and no penalty prices it.
                    row[f"viol_{direction}_steps_physical"] = phys[f"n_{direction}"]
                    row[f"viol_{direction}_kwh_physical"]   = phys[f"kwh_{direction}"]
                    #   Physical minus household = the part of the overshoot that
                    #   exists only because the fleet was trading. Expected to be
                    #   non-zero now that market flows are outside the rule, and
                    #   can be negative where market dispatch happened to relieve
                    #   the connection, which is a finding in its own right.
                    row[f"viol_{direction}_steps_market"] = (
                        phys[f"n_{direction}"] - house[f"n_{direction}"])
                    row[f"viol_{direction}_kwh_market"] = (
                        phys[f"kwh_{direction}"] - house[f"kwh_{direction}"])
                row["steps_over_limit_no_battery"] = shave["n_would_exceed"]
                row["steps_shaved"] = shave["n_shaved"]
                row["kwh_shaved"]   = shave["kwh_shaved"]
            rows.append(row)

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
#  VPP TABLE
# ═══════════════════════════════════════════════════════════════════════════════
def vpp_table(products, site_table_df: pd.DataFrame,
              periods: Periods) -> pd.DataFrame:
    """
    One row per period: the cooperative's whole ledger.

    Market revenue is aggregated per market from the same per-step arrays the
    market tables use, so the two always agree. Per-apartment figures divide the
    FLEET total by the dwellings of the RESIDENTIAL sites — a division, not an
    attribution: the cooperative earns market revenue as one entity, and the
    facilities meter is excluded from the denominator because its two units are
    not dwellings.
    """
    dt = periods.dt
    #   "aFRR-cap" -> "afrr_cap", so the columns match the naming the
    #   orchestrator's market_revenue breakdown already uses and a hyphen never
    #   reaches a column name.
    market_names = []
    for prod in products:
        if prod.name not in market_names:
            market_names.append(prod.name)
    col_of = {n: "market_" + n.lower().replace("-", "_") + "_eur"
              for n in market_names}

    sites = site_table_df
    apartments = 0
    if not sites.empty:
        per_site = (sites[sites["residential"]]
                    .drop_duplicates("site")[["households"]].dropna())
        apartments = int(per_site["households"].sum()) if not per_site.empty else 0

    rows = []
    for label, pos in periods:
        days = pos.size * dt / 24.0
        sub  = sites[sites["period"] == label] if not sites.empty else sites

        tenant   = float(sub["tenant_cost_eur"].sum())          if not sub.empty else 0.0
        base_net = float(sub["baseline_cost_eur"].sum())        if not sub.empty else 0.0
        base_imp = float(sub["baseline_import_cost_eur"].sum()) if not sub.empty else 0.0
        savings  = base_net - tenant

        row = {
            "period": label, "n_steps": int(pos.size), "days": days,
            "tenant_cost_eur": tenant,
            "baseline_cost_eur": base_net,
            "baseline_import_cost_eur": base_imp,
            "tenant_savings_eur": savings,
            "savings_pct_of_import_cost": (100.0 * savings / base_imp
                                           if base_imp > TOL_EUR else np.nan),
        }
        market_total = 0.0
        for name in market_names:
            val = float(sum(np.sum(p.revenue_step[pos])
                            for p in products if p.name == name))
            row[col_of[name]] = val
            market_total += val
        row["market_total_eur"] = market_total
        row["market_net_kwh"] = (float(sub["market_net_kwh"].sum())
                                 if (not sub.empty
                                     and "market_net_kwh" in sub) else 0.0)
        row["markup_exposure_eur"] = (float(sub["markup_exposure_eur"].sum())
                                      if (not sub.empty
                                          and "markup_exposure_eur" in sub)
                                      else 0.0)
        net_market = market_total
        #   The battery standby is carried by the housing association: it is
        #   already OUT of tenant_cost_eur (so it raises the tenant saving) and
        #   has to come off the total here, otherwise the period total would
        #   exceed the run-level TOTAL BENEFIT by exactly the standby cost.
        standby = (float(sub["standby_cost_eur"].sum())
                   if (not sub.empty and "standby_cost_eur" in sub) else 0.0)
        row["standby_cost_eur"] = standby
        row["total_benefit_eur"] = savings + net_market - standby
        row["benefit_eur_per_day"] = ((savings + net_market - standby) / days
                                      if days else np.nan)
        row["apartments"] = apartments
        row["savings_eur_per_apartment"] = (savings / apartments
                                            if apartments else np.nan)
        row["market_eur_per_apartment"] = (net_market / apartments
                                           if apartments else np.nan)
        row["benefit_eur_per_apartment"] = ((savings + net_market) / apartments
                                            if apartments else np.nan)
        rows.append(row)

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
#  TOP-LEVEL BUILD
# ═══════════════════════════════════════════════════════════════════════════════
def build_kpi_report(*, timestamps, n_t: int, dt: float, commitment: int,
                     energysystems, site_results,
                     price_import, price_export,
                     market_config, market_prices, vpp_series,
                     price_export_by_site: dict | None = None,
                     alpha_up=None, alpha_down=None,
                     retail_markup: float = 0.0,
                     periods=("ISO_WEEK", "MONTH", "ALL"),
                     season: bool = True) -> dict:
    """
    Build every table at every requested resolution.

    Returns {freq_tag: {"periods":…, "market_blocks":…, "market_steps":…,
                        "sites":…, "vpp":…}} plus a "_meta" entry holding the
    diagnostics that belong to the run rather than to a period.
    """
    products = collect_products(market_config, market_prices, vpp_series,
                                n_t, dt, alpha_up, alpha_down)
    steps_per_block = max(1, int(round(BLOCK_H / dt)))

    out = {"_meta": {
        "steps_per_block"   : steps_per_block,
        "commitment"        : commitment,
        #   The rolling horizon commits `commitment` steps at a time. If that is
        #   not a whole number of 4h blocks, every window boundary falls inside a
        #   block and the second half of that block can be re-planned to a
        #   different volume — which is not a product the auction sells.
        "block_aligned"     : bool(commitment % steps_per_block == 0),
        "products"          : [f"{p.name}/{p.side}" for p in products],
        "retail_markup"        : float(retail_markup),
    }}

    for freq in periods:
        per = build_periods(timestamps, n_t, dt, freq, season=season)
        sites = site_table(site_results, energysystems, per,
                           price_import, price_export,
                           retail_markup=retail_markup,
                           price_export_by_site=price_export_by_site)
        out[per.tag] = {
            "periods"      : per.frame,
            "market_blocks": market_block_table(products, per),
            "market_steps" : market_step_table(products, per),
            "sites"        : sites,
            "vpp"          : vpp_table(products, sites, per),
        }
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  RECONCILIATION
# ═══════════════════════════════════════════════════════════════════════════════
def reconcile(tables: dict, totals: dict, tol: float = 1e-6) -> list[str]:
    """
    Check the period tables against the orchestrator's whole-run scalars.

    The tables re-derive revenue and cost from the same arrays rather than
    reusing the orchestrator's sums, which is what makes them worth having — and
    also what makes them capable of being wrong in a way nobody notices. Summing
    a period column back to the number printed above it is a cheap, complete
    test of the entire aggregation path, so it runs on every reporting run.

    Returns a list of human-readable mismatch lines (empty = everything agrees).
    """
    problems = []
    for tag, sheets in tables.items():
        if tag.startswith("_") or "vpp" not in sheets or sheets["vpp"].empty:
            continue
        vpp = sheets["vpp"]
        checks = [
            ("tenant savings", "tenant_savings_eur", totals.get("tenant_savings")),
            ("tenant cost",    "tenant_cost_eur",    totals.get("tenant_cost")),
            ("baseline cost",  "baseline_cost_eur",  totals.get("baseline_cost")),
            ("market revenue", "market_total_eur",   totals.get("market_revenue")),
            ("total benefit",  "total_benefit_eur",  totals.get("total_benefit")),
        ]
        for what, col, expected in checks:
            if expected is None or col not in vpp:
                continue
            got = float(vpp[col].sum())
            scale = max(1.0, abs(float(expected)))
            if abs(got - float(expected)) / scale > tol:
                problems.append(
                    f"{tag}: {what} sums to {got:,.4f} EUR but the run reports "
                    f"{float(expected):,.4f} EUR (delta {got - float(expected):+,.4f})")
    return problems


# ═══════════════════════════════════════════════════════════════════════════════
#  CONSOLE RENDERING
# ═══════════════════════════════════════════════════════════════════════════════
_BLOCK_COLS = ["period", "market", "side", "blocks_won", "blocks_available",
               "block_win_pct", "capacity_mwh", "max_awarded_mw", "vw_price",
               "market_avg_price", "capture_pct", "revenue_eur"]
_STEP_COLS  = ["period", "market", "side", "steps_active", "steps_available",
               "active_pct_of_available", "energy_kwh", "max_position_kw",
               "vwap_eur_per_mwh", "market_avg_eur_per_mwh", "capture_pct",
               "best_price_eur_per_mwh", "revenue_eur"]
_SITE_COLS  = ["period", "site", "tenant_cost_eur", "baseline_cost_eur",
               "savings_eur", "savings_pct_of_import_cost",
               "savings_per_unit_eur", "scr", "ssr",
               "viol_import_steps", "viol_import_steps_market",
               "viol_import_kwh", "viol_import_kwh_market"]
_MKT_FLOW_COLS = ["period", "site", "market_import_kwh", "market_export_kwh",
                  "market_net_kwh", "markup_exposure_eur"]
#   Transport-tariff view: the billed maximum is the METER one, so it leads.
_PEAK_MAX_COLS = ["period", "site",
                  "peak_max_kw_physical", "peak_max_direction_physical",
                  "peak_max_at_physical",
                  "peak_max_kw", "peak_max_direction",
                  "peak_max_kw_market"]
_VPP_COLS   = ["period", "days", "tenant_savings_eur", "market_total_eur",
               "total_benefit_eur", "benefit_eur_per_day",
               "benefit_eur_per_apartment"]


def _show(df: pd.DataFrame, cols, sort=None) -> str:
    keep = [c for c in cols if c in df.columns]
    if df.empty or not keep:
        return "   (no rows)"
    sub = df[keep]
    if sort:
        sub = sub.sort_values([c for c in sort if c in sub.columns])
    with pd.option_context("display.width", 200,
                           "display.max_columns", 50,
                           "display.float_format", lambda v: f"{v:,.2f}"):
        return "   " + sub.to_string(index=False).replace("\n", "\n   ")


def print_kpi_report(tables: dict, freqs=("month", "run"),
                     totals: dict | None = None) -> None:
    """
    Print the curated view. The spreadsheet holds every column; the console holds
    the ones a person reads while the run is still warm.

    `freqs` are period TAGS ("week", "month", "season", "day", "run"), so the
    console can stay at monthly while the weekly detail still goes to the file.
    """
    meta = tables.get("_meta", {})
    print("═" * 65)
    print("          PERIOD KPI REPORT")
    print("═" * 65)

    if not meta.get("block_aligned", True):
        spb = meta.get("steps_per_block")
        print(f" ⚠  commitment={meta.get('commitment')} is not a multiple of "
              f"{spb} steps ({BLOCK_H:.0f} h).")
        print( "    Every window boundary falls INSIDE a reserve block, so the")
        print( "    second part of that block may be re-planned to a different")
        print( "    volume than was bid. Check blocks_split below; set the")
        print(f"    commitment to a multiple of {spb} to remove the effect.")
        print("-" * 65)

    for tag in freqs:
        sheets = tables.get(tag)
        if not sheets:
            continue
        print(f"\n RESOLUTION: {tag.upper()}")
        pf = sheets["periods"]
        if "partial" in pf and bool(pf["partial"].any()):
            n_part = int(pf["partial"].sum())
            print(f"   note: {n_part} of {len(pf)} period(s) are partial "
                  f"(coverage < 1). Compare EUR/day, not EUR.")
        print("\n  VPP LEDGER")
        print(_show(sheets["vpp"], _VPP_COLS, sort=["period"]))

        blocks = sheets["market_blocks"]
        print("\n  RESERVE CAPACITY (block products; volumes in MW.h)")
        print(_show(blocks, _BLOCK_COLS, sort=["market", "side", "period"]))
        if not blocks.empty and int(blocks["blocks_split"].sum()) > 0:
            print(f"   ⚠  {int(blocks['blocks_split'].sum())} block(s) carry more "
                  f"than one committed volume — see the alignment note above.")

        steps = sheets["market_steps"]
        print("\n  ENERGY MARKETS (step products; volumes in kWh)")
        print(_show(steps, _STEP_COLS, sort=["market", "side", "period"]))
        if not steps.empty and steps["capture_pct"].isna().any():
            print("   note: a blank capture rate means the benchmark price was "
                  "flat or wrongly signed")
            print("         over that period, so the ratio would be an artefact "
                  "rather than a result.")

        print("\n  PER SITE")
        print(_show(sheets["sites"], _SITE_COLS, sort=["site", "period"]))
        print("   (market revenue is not attributed to sites — see kpi_report "
              "docstring; the")
        print("    fleet figure per apartment is in the VPP ledger above.)")

        print("\n  PEAK MAXIMUM PER SITE (basis of the transport tariff)")
        print(_show(sheets["sites"], _PEAK_MAX_COLS, sort=["site", "period"]))
        print("   _physical is the meter maximum, which is what a capacity")
        print("   tariff is billed on. The unsuffixed column is the household")
        print("   maximum, which is what the peak-shaving constraint controls;")
        print("   peak_max_kw_market is the difference between the two.")

        print("\n  MARKET FLOW PER SITE (wholesale-to-retail exposure)")
        print(_show(sheets["sites"], _MKT_FLOW_COLS, sort=["site", "period"]))
        print("   market imports pay no network tariff or energy tax in this")
        print("   model, while household imports pay both. A positive")
        print("   market_net_kwh is energy bought wholesale and consumed at")
        print("   retail; markup_exposure_eur bounds what that was worth.")

    if totals:
        problems = reconcile(tables, totals)
        print()
        if problems:
            print(" ⚠  RECONCILIATION FAILED — the period tables do not sum to the")
            print("    whole-run totals. Trust neither until this is resolved:")
            for p in problems:
                print(f"      {p}")
        else:
            print(" ✓  period tables reconcile with the whole-run totals")
    print("═" * 65 + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  SHEET FLATTENING (for reporting.write_xlsx_report)
# ═══════════════════════════════════════════════════════════════════════════════
def as_sheets(tables: dict) -> dict:
    """
    Flatten {tag: {name: frame}} into {sheet_name: frame} for the workbook.

    Sheet names are kept short because Excel refuses anything over 31
    characters, and a run that finished must not fail while being written down.
    """
    sheets = {}
    for tag, group in tables.items():
        if tag.startswith("_"):
            continue
        for name, frame in group.items():
            short = {"market_blocks": "blocks", "market_steps": "steps",
                     "periods": "periods", "sites": "sites", "vpp": "vpp"}[name]
            sheets[f"{short}_{tag}"[:31]] = frame
    return sheets
