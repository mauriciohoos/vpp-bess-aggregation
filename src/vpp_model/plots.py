"""
plots.py
========

Plotly figures for one run.

    plot_local(...)  per site: PV and load, battery activity, battery wear,
                     peak shaving. One dropdown entry per site, written to a
                     single HTML file.
    plot_vpp(...)    fleet level: market positions, prices, aggregate SoC.
                     One combined HTML file by default; separate_files=True
                     writes one page per market plus an index.

Every power trace uses line_shape='hv', so a value is held flat across its own
step and drops at the boundary. The dropdown works by trace index, so each site
must contribute exactly N_PER_BAT traces: a series that does not apply to a site
is drawn as NaN rather than omitted.
"""

# Plots.py
# ============================================================================
#  Two plotting entry points for the unified VPP rolling-horizon results.
#
#  plot_local(...)  per-system view (dropdown, or one file per system):
#                     row 1  PV & Load
#                     row 2  Battery charge/discharge split into LOCAL vs
#                            MARKET (DAM/IDM, aFRR energy, passive
#                            imbalance, stacked)  +  SoC (secondary y)
#                     row 3  Battery wear — cycle depth per dispatch run
#                     row 4  House balance: no-battery reference, tenant
#                            balance after local dispatch, and the same
#                            balance plus the passive-imbalance position
#
#  plot_vpp(...)    fleet market view, ONE HTML FILE, one row per market:
#                     FCR       reserved capacity / price
#                     aFRR CAP  reserved volume / covered calls / capacity price
#                     aFRR EGY  delivered volume / energy price / signed revenue
#                     DAM, IDM  sell / buy position / price
#                     IMB       passive-imbalance position / surplus &
#                               shortage price / signed settlement
#                   separate_files=True splits it into one page per market plus
#                   an index, which a full-year run may still want (see below).
#
#  Data contracts are documented at the top of each function.
#
# ----------------------------------------------------------------------------
#  CHANGES (2026-09-22) — passive imbalance made visible
# ----------------------------------------------------------------------------
#  Row 2 (plot_local): aFRR ENERGY is no longer an overlay inside the reserve
#  band; it now stacks with DAM/IDM and the passive-imbalance position as one
#  market-dispatch block. So that the stack top still equals the headroom
#  actually committed, the aFRR reserve band shows only the part of the
#  reservation that was NOT called (cap - delivered, floored at 0). Stack top
#  = uncalled reserve + FCR + local + DAM/IDM + aFRR energy + imbalance, which
#  is exactly the model's headroom accounting (energy within the reservation
#  re-uses it, energy beyond it takes fresh headroom).
#
#  Row 4: a third line, house balance + imbalance position, with the band
#  between it and the tenant balance shaded gold. Blue band = what local
#  dispatch did for the tenants; gold band = what the battery put on the
#  connection for passive imbalance.
#
#  plot_vpp: new IMB row (fleet surplus / shortage position, both settlement
#  prices, signed settlement in the row note).
#
#  Requires the per-site keys p_imb_in / p_imb_out from the orchestrator; an
#  older payload without them draws zeros and the figure reduces to the
#  previous content.
#
# ----------------------------------------------------------------------------
#  CHANGES (2026-08-14) — why a full-year run never finished
# ----------------------------------------------------------------------------
#  MEASURED, not guessed. On n_t = 35 040 (one year at 15 min):
#
#    add_vline(row=..., col=...)   n=  50 :    0.72 s
#                                  n= 100 :    2.70 s
#                                  n= 200 :   11.18 s
#                                  n= 400 :   53.14 s      <-- QUADRATIC
#
#  Every call re-runs Plotly's multi-axis-spanning-shape resolution over all
#  shapes already present, so cost grows as O(n^2). The old code drew one
#  boundary per delivery block on three rows:
#
#    FCR      4 h blocks -> 35040/16 =  2 190 lines  ->  ~27 min
#    aFRR CAP 1 h blocks -> 35040/4  =  8 760 lines  ->  ~7.1 h
#    aFRR EGY 1 h blocks -> 35040/4  =  8 760 lines  ->  ~7.1 h
#                                      ~19 700 lines ->  ~36 h total
#
#  That is the hang. It is NOT the trace volume: twenty full-year traces build
#  and write in ~13 s. Splitting the figure into separate files therefore does
#  not fix it on its own — each file would still carry its own boundaries.
#
#  Four changes, in order of how much they matter:
#
#  1. BLOCK BOUNDARIES ARE BUILT IN BULK, AND CAPPED.
#     The shape dicts are assembled in a list comprehension and handed to
#     update_layout once: 8 760 boundaries in 1.1 s instead of 7 hours, a
#     factor of ~23 000. They are then capped at max_block_lines (default 150)
#     because above roughly one line per eight screen pixels the boundaries
#     stop being a grid and become a grey wash over the data. When the cap
#     bites, the subplot note says so — a silently dropped annotation is worse
#     than a slow one.
#
#  2. ONE FILE PER MARKET (available, no longer the default).
#     A single full-year VPP figure is ~23 MB of JSON in one page. Per market
#     it is 2-5 MB, which a browser opens instead of stalling on. An index
#     page keeps the original file name, so anything that looked for
#     Optimization_Result(VPP).html still finds a page.
#     REVERTED TO ONE FILE (2026-08-18, requested): reading the markets against
#     one another on a shared time axis is what the figure is for, and the index
#     page made that a five-tab exercise. The split path is intact and is one
#     argument away — pass separate_files=True to plot_vpp if a full-year page
#     turns out to be too heavy on a given machine. Note that changes 1, 3 and 4
#     below are what made the single page viable again; the split was never the
#     thing that fixed the hang.
#
#  3. LOSSLESS DECIMATION OF STEP TRACES.
#     Every power trace is drawn with line_shape='hv': the value at i holds
#     until i+1. A point whose value equals its predecessor therefore draws
#     nothing, and dropping it leaves the rendered line IDENTICAL. A 4-hour
#     FCR reservation over a year is 35 040 points carrying 2 190 changes.
#     Prices change every step and are not compressible; they are left alone.
#     COST: the dropped steps no longer produce a hover entry. The line is
#     exact, the hover readout is coarser. Set decimate=False to turn it off.
#
#  4. WEBGL ABOVE A THRESHOLD, AND A SHARED plotly.js.
#     Traces longer than webgl_threshold points are rendered by Scattergl.
#     Scattergl has no stackgroup, so the stacked battery traces in plot_local
#     stay on SVG — they are decimated instead, on a SHARED mask (see
#     _step_keep) that keeps the stack alignment exact.
#     include_plotlyjs="directory" writes plotly.min.js ONCE into the run
#     folder and has every page reference it, instead of embedding ~3.5 MB in
#     each of six files. Works offline, unlike "cdn".
#
#  Earlier changes (2026-07-14) retained: individually toggleable legend items,
#  aFRR split into separate capacity and energy rows with per-row revenue notes.
# ============================================================================

import os
import numpy                as np
import plotly.graph_objects as go
import plotly.io            as pio
from   plotly.subplots      import make_subplots
from   datetime             import timedelta

from .configurations       import MarketConfiguration
from .dataclass_collection import MarketPrices


# Shared colour palette for per-battery traces
COLORS = ['royalblue', 'darkorange', 'green', 'firebrick',
          'mediumpurple', 'teal', 'crimson', 'darkgoldenrod']

_EPS = 1e-6

#  Above this many points a trace is handed to WebGL. 5 000 is roughly seven
#  weeks at 15 min: below it SVG is smoother and keeps crisp hover behaviour,
#  above it SVG starts to cost more than the fidelity is worth.
WEBGL_THRESHOLD = 5_000

#  Above this many delivery-block boundaries the grid is denser than the eye
#  can separate on a 1200 px canvas, so it is dropped and reported instead.
MAX_BLOCK_LINES = 150

#  Per-step markers (the "bid-capable" ticks) cannot be decimated losslessly —
#  each one is its own glyph. Above this length they are dropped, because the
#  same information is already carried by the reserve band being non-zero.
MAX_MARKER_STEPS = 20_000

#  Background bands marking the ISPs where the TSO called no aFRR energy in
#  either direction. Each band is a layout shape, and shapes are not decimated,
#  so a hard cap is needed. In the 2025 TenneT data the both-directions-off case
#  produces roughly 240 bands over a full year, comfortably under this ceiling;
#  a run that exceeds it is reporting the count instead.
MAX_GAMMA_BANDS = 600


def _as_array(x, n_t):
    """Return x as a float ndarray of length n_t, or zeros if x is None."""
    if x is None:
        return np.zeros(n_t)
    return np.asarray(x, dtype=float)


def _first_available(obj, *names):
    """Return the first attribute in *names that exists on obj and is not None."""
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            return v
    return None


# ═══════════════════════════════════════════════════════════════════════
#  PERFORMANCE HELPERS
# ═══════════════════════════════════════════════════════════════════════
def _step_keep(*series):
    """
    Boolean keep-mask for traces drawn with line_shape='hv'.

    With a step ('hv') line the value at index i is held until i+1, so a point
    whose value equals its predecessor contributes no visible geometry. Keeping
    only the first point, the last point and every CHANGE therefore renders a
    pixel-identical line from far fewer points.

    Several series may be passed at once, in which case the UNION of their
    change points is returned. That is what makes decimation safe for a
    stackgroup: Plotly stacks by position, so every member of a stack must keep
    exactly the same x. A stacked step curve changes only where one of its
    members changes, so the union mask is still lossless for the stack as a
    whole.

    NaN is treated as a value like any other; a NaN run compares unequal to
    itself and is therefore never compressed, which is the safe direction (gaps
    stay gaps).
    """
    arrays = [np.asarray(s, dtype=float) for s in series if s is not None]
    if not arrays:
        return None
    n = max(a.size for a in arrays)
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    for a in arrays:
        if a.size < 2:
            continue
        changed = a[1:] != a[:-1]
        keep[1:a.size] |= changed
    return keep


def _apply(mask, x, *ys):
    """Subset a shared x axis and any number of y series with one mask."""
    if mask is None:
        return (x, *ys)
    idx = np.flatnonzero(mask)
    xs = [x[i] for i in idx] if isinstance(x, list) else np.asarray(x)[idx]
    return (xs, *[np.asarray(y, dtype=float)[idx] for y in ys])


def _scatter(n_points, webgl_threshold=WEBGL_THRESHOLD, allow_gl=True):
    """
    Pick Scattergl or Scatter for a trace of this length.

    Scattergl has NO stackgroup support, so any trace that participates in a
    stack must pass allow_gl=False and rely on decimation alone.
    """
    if allow_gl and n_points > webgl_threshold:
        return go.Scattergl
    return go.Scatter


def _block_shapes(t_axis, n_t, block_steps, *, xref="x", yref="y domain",
                  max_lines=MAX_BLOCK_LINES):
    """
    Delivery-block boundaries as a LIST OF SHAPE DICTS, to be handed to
    update_layout in ONE call.

    Never use add_vline in a loop here. add_vline re-resolves every shape
    already on the figure on each call, which is O(n^2): 400 boundaries cost
    53 s, and a year of 1-hour aFRR blocks (8 760) extrapolates to about seven
    hours. Building the same dicts directly and assigning them once takes 1.1 s.

    Returns (shapes, note). `note` is a non-empty string when the cap bit, so
    the caller can say on the figure that the grid is not shown rather than
    letting it vanish silently.
    """
    if not block_steps or block_steps <= 1:
        return [], ""
    bounds = range(block_steps, n_t, block_steps)
    n_lines = len(bounds)
    if n_lines > max_lines:
        return [], (f"block grid hidden ({n_lines:,} boundaries — too dense to "
                    f"resolve; shown below {max_lines:,})")
    shapes = [dict(type="line", xref=xref, yref=yref,
                   x0=t_axis[b], x1=t_axis[b], y0=0, y1=1,
                   line=dict(color="rgba(0,0,0,0.10)", width=1))
              for b in bounds]
    return shapes, ""


def _write(fig, filename, out_dir, auto_open, plotlyjs="directory"):
    """
    Write one figure and return its path.

    include_plotlyjs="directory" drops plotly.min.js into the run folder once
    and has every page reference it relatively. With six pages that saves about
    18 MB over embedding, and unlike "cdn" it still opens with no network.
    """
    path = os.path.join(str(out_dir), filename) if out_dir else filename
    pio.write_html(fig, path, include_plotlyjs=plotlyjs, auto_open=auto_open)
    size = os.path.getsize(path) / 1e6 if os.path.exists(path) else 0.0
    print(f"  → Saved: {path}  ({size:,.1f} MB)")
    return path


_INDEX_HTML = """<!DOCTYPE html>
<meta charset="utf-8">
<title>{title}</title>
<style>
 body{{background:#fbfbfa;color:#141413;margin:0;padding:2.5rem 3rem;
      font-family:"IBM Plex Sans",system-ui,sans-serif}}
 h1{{font-family:"EB Garamond",Georgia,serif;font-size:1.7rem;margin:0 0 .3rem;
     color:#1a365d;font-weight:600}}
 .sub{{color:#6b6b68;font-size:.85rem;margin-bottom:2rem}}
 a{{display:block;background:#fff;border:1px solid #e8e8e6;border-radius:6px;
    padding:.9rem 1.2rem;margin-bottom:.6rem;text-decoration:none;color:#1a365d;
    font-weight:600;max-width:640px}}
 a:hover{{border-color:#1a365d}}
 a span{{display:block;font-weight:400;color:#6b6b68;font-size:.8rem;
         margin-top:.2rem}}
</style>
<h1>{title}</h1>
<div class="sub">{sub}</div>
{links}
"""


def _write_index(entries, filename, out_dir, title, sub, auto_open):
    """
    A plain link page, written under the ORIGINAL single-file name.

    Splitting into per-market files would otherwise break every habit and every
    script that expects Optimization_Result(VPP).html to exist; this way that
    name still opens something useful and leads to the rest.
    """
    links = "\n".join(
        f'<a href="{os.path.basename(p)}">{label}<span>{note}</span></a>'
        for label, note, p in entries)
    html = _INDEX_HTML.format(title=title, sub=sub, links=links or
                              "<p>No active market to plot.</p>")
    path = os.path.join(str(out_dir), filename) if out_dir else filename
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"  → Saved: {path}  (index)")
    if auto_open:
        try:
            import webbrowser
            webbrowser.open("file://" + os.path.abspath(path))
        except Exception:
            pass
    return path


# ═══════════════════════════════════════════════════════════════════════
#  LOCAL PLOT  (per energy system)
# ═══════════════════════════════════════════════════════════════════════
def plot_local(
    all_results : list[dict],
    n_t         : int,
    dt          : float,
    price_import: np.ndarray,
    price_export: np.ndarray,
    horizon     : int,
    commitment  : int,
    timestamps  : list,
    out_dir     = None,      # per-run folder; None = current working directory
    auto_open   : bool = True,
    separate_files: bool = False,
    decimate      : bool = True,
    webgl_threshold: int = WEBGL_THRESHOLD,
    max_points    : int | None = None,
):
    """
    Per-system dispatch view.  Expected keys in each all_results[i]:
        name, battery_config, pv, load,
        p_in_local, p_out_local, p_in_market, p_out_market,
        p_imb_in, p_imb_out     (row 2 + row 4: per-site passive-imbalance
                                position, already contained in p_*_market;
                                optional, zeros if missing),
        e_traj (len n_t+1),
        house_import, house_export   (row 4: the retail-settled household
                                residual, and the flow the peak limits bind),
        cost_energy, soc_end,
        local_config           (peak limits, row 4 -- optional, NaN line if
                                missing),
        pv, load                (row 4: also used for the no-battery
                                reference, load - PV),
        pv_curtail              (row 1: PV shed at the inverter, priority
                                level (4) of the self-consumption strategy --
                                optional, zeros if missing, in which case
                                row 1 reduces to the plain PV/Load pair),
        cycle_depth_series      (row 3: per-step depth-of-move diagnostic from
                                degradation.run_cycle_depth, set for
                                every site regardless of degradation mode --
                                optional, empty panel if missing),
        reference_dod           (row 3 Wöhler-calibration reference line --
                                optional, Wöhler-mode sites only)

    Row 1 separates the PV resource from the PV actually used. The dotted line
    is what the array could have produced, the solid line is what was kept,
    and the shaded band between them is what was curtailed -- with the shed
    power also drawn as its own red trace so the magnitude can be read
    directly instead of inferred from a gap. Curtailment is the argument for
    more storage or a bigger connection at that location, and it is invisible
    on a single combined PV trace.

    Row order puts battery wear (row 3) directly under battery activity
    (row 2), because the wear panel is a derived reading of the dispatch panel
    above it — a deep excursion in row 3 should be traceable to the charge or
    discharge block sitting immediately above at the same x.

    Row 4 separates what the battery does FOR THE TENANTS from what it does
    for passive imbalance. Three lines: the no-battery reference (load - PV),
    the tenant balance after local dispatch (house_import - house_export), and
    that balance plus the per-site imbalance position (+shortage - surplus).
    Blue band between the first two = local battery effect (bill reduction,
    peak shaving). Gold band between the last two = the imbalance position the
    battery put on the same connection. DAM/IDM and aFRR energy stay on row 2
    only. The peak limits bind the tenant balance, not the gold line; a gold
    line past a limit is therefore not a model violation, but it is load on
    the physical connection and worth seeing. grid_import / grid_export and the retail price series
    are not read by this figure either; they remain in the result dict and are
    reported in the workbooks.

    separate_files=False (default) keeps the historical single file with a
    dropdown. That file holds 20 traces PER SYSTEM: with eight sites and a full
    year that is 160 traces of 35 040 points, roughly 190 MB, which no browser
    opens comfortably. separate_files=True writes one page per system plus an
    index and removes the site multiplier entirely.

    decimate=True compresses the step traces losslessly (see _step_keep). The
    stacked battery traces share one mask so the stack stays aligned; Plotly
    stacks by position, and a per-trace mask would silently misalign the layers.

    max_points is the one LOSSY lever here, and it exists because this figure
    has a floor that decimation cannot reach: PV, load, SoC and the two price
    series change at every step, so there is nothing to compress. A full year
    at 15 min is therefore ~16 MB per system however it is drawn. Setting
    max_points=8000 takes every k-th step (k = ceil(n_t/max_points)) and gets
    that to ~4 MB.

    The stride is applied to ALL series with the SAME index set, before
    decimation, so the stacks stay aligned and the layers still sum correctly.
    What it costs is real and worth stating: short events between two kept
    steps disappear, so a strided figure is for reading SHAPE over a year, not
    for judging whether a single peak was shaved. Leave it at None whenever the
    question is about individual steps.

    Returns the list of paths written.
    """
    t_axis = timestamps
    n_bat  = len(all_results)
    if n_bat == 0:
        print("  → plot_local skipped: no systems.")
        return []

    # Per-battery trace block (must match the add-order below exactly):
    #   row1: PV used, PV available (fill), PV curtailed, Load  -> 4
    #   row2 charge:  aFRR-cap↓ uncalled, FCR↓, local, DAM/IDM,
    #                 aFRR-egy↓, imbalance shortage               -> 6
    #   row2 dischg:  aFRR-cap↑ uncalled, FCR↑, local, DAM/IDM,
    #                 aFRR-egy↑, imbalance surplus                -> 6
    #   row2 SoC:     SoC, SoC_max, SoC_min                      -> 3
    #   row3: cycle depth, period average, reference DoD          -> 3
    #   row4: no-battery reference, house balance,
    #         house balance + imbalance,
    #         peak limit (import), peak limit (export)              -> 5
    N_PER_BAT = 27   # 4 + 15 + 3 + 5
    N_GLOBAL  = 0    # nothing global left on row 4 -- no price traces

    #   One stride for the whole figure. Computed once, outside the per-system
    #   loop, so every system and every trace lands on the same time grid.
    sel = None
    if max_points and n_t > max_points:
        stride = int(np.ceil(n_t / float(max_points)))
        sel = np.arange(0, n_t, stride)
        print(f"  → plot_local: {n_t:,} steps strided by {stride} "
              f"to {sel.size:,} points (lossy — set max_points=None for full "
              f"resolution)")
    tax = [t_axis[i] for i in sel] if sel is not None else t_axis

    def A(value, n=n_t):
        """Series as a float array on the (possibly strided) plotting grid."""
        a = _as_array(value, n)
        return a[sel] if sel is not None else a

    def _imb_tag(res):
        """Title suffix: energy the site moved for passive imbalance."""
        e_in  = float(np.sum(_as_array(res.get("p_imb_in"),  n_t)) * dt)
        e_out = float(np.sum(_as_array(res.get("p_imb_out"), n_t)) * dt)
        if e_in < _EPS and e_out < _EPS:
            return ""
        return (f" — Imbalance: {e_in:,.1f} kWh charged / "
                f"{e_out:,.1f} kWh discharged")

    def _build(results, with_dropdown):
        """Build one figure holding the systems in `results`."""
        fig = make_subplots(
            rows=4, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            specs=[[{"secondary_y": False}],
                   [{"secondary_y": True}],
                   [{"secondary_y": False}],
                   [{"secondary_y": False}]],
            subplot_titles=(
                "Power Profile — PV & Load",
                "Battery Activity (Local vs Market: DAM/IDM · aFRR energy · "
                "passive imbalance) & SoC",
                "Battery Wear — Cycle Depth per Dispatch Run",
                "House Balance — blue: local battery for tenants · "
                "gold: passive-imbalance position",
            ),
        )
        fig.update_xaxes(showticklabels=True)

        for b_idx, res in enumerate(results):
            bat = res["battery_config"]
            vis = (b_idx == 0) or not with_dropdown
            grp = res["name"]

            pv   = A(res["pv"])
            load = A(res["load"])
            pinl = A(res["p_in_local"])
            pinm = A(res["p_in_market"])
            potl = A(res["p_out_local"])
            potm = A(res["p_out_market"])
            #   e_traj holds n_t+1 entries; drop the opening level so the
            #   trajectory lines up with the step axis, THEN stride it.
            _soc = _as_array(res["e_traj"], n_t + 1)[1:]
            soc  = _soc[sel] if sel is not None else _soc
            #   Retail-settled household residual. This is what the TENANTS
            #   actually buy and sell, at price_import / price_export, and it
            #   is the flow the peak limits bind (see row 4).
            #
            #   res["grid_import"] / res["grid_export"] — the physical meter
            #   flow — are deliberately NOT read here any more. Nothing in this
            #   figure is measured against them: the four areas in row 4 are the
            #   retail and market components, and their sum is the meter flow,
            #   so drawing it as well would add a fifth series that is a linear
            #   combination of the other four. It remains in the result dict and
            #   is reported in the workbooks under the "physical" columns.
            himp = A(res.get("house_import"))
            hexp = A(res.get("house_export"))
            #   PV shed at the inverter (optimizer.p_pv_curtail, carried
            #   through the orchestrator as "pv_curtail"). Absent from an
            #   older result payload it comes back as zeros, and row 1 then
            #   reduces to exactly the figure it drew before.
            curt = A(res.get("pv_curtail"))
            fcr_up_bat    = A(res.get("p_fcr_up_bat"))     # discharge headroom held
            fcr_down_bat  = A(res.get("p_fcr_down_bat"))   # charge headroom held
            afrr_cap_up   = A(res.get("p_afrr_cap_up"))    # aFRR reserved discharge
            afrr_cap_down = A(res.get("p_afrr_cap_down"))  # aFRR reserved charge
            afrr_egy_up   = A(res.get("p_afrr_egy_up"))    # aFRR energy discharge
            afrr_egy_down = A(res.get("p_afrr_egy_down"))  # aFRR energy charge
            #   Passive-imbalance position at this site. in = shortage (the
            #   battery charges), out = surplus (it discharges). Already part
            #   of p_in_market / p_out_market (optimizer.p_in_market), so it
            #   is subtracted below to leave DAM/IDM on their own.
            imb_in  = A(res.get("p_imb_in"))
            imb_out = A(res.get("p_imb_out"))
            # DAM/IDM only: the market schedule minus aFRR energy and minus
            # the imbalance position, each of which gets its own layer.
            pinm_dam_idm = np.maximum(pinm - afrr_egy_down - imb_in,  0.0)
            potm_dam_idm = np.maximum(potm - afrr_egy_up   - imb_out, 0.0)
            #   aFRR reserve NOT called. Delivered energy inside the
            #   reservation re-uses that headroom, so drawing the full
            #   reservation AND stacking the energy on top would count the
            #   same kW twice. Reserve-uncalled + energy = headroom used.
            afrr_res_down = np.maximum(afrr_cap_down - afrr_egy_down, 0.0)
            afrr_res_up   = np.maximum(afrr_cap_up   - afrr_egy_up,   0.0)

            #   ONE mask per stackgroup, shared by every member of that stack.
            #   Plotly stacks by position, so members must keep identical x;
            #   the union of their change points is lossless for the stack.
            m_chg = _step_keep(afrr_res_down, fcr_down_bat, pinl, pinm_dam_idm,
                               afrr_egy_down, imb_in) if decimate else None
            m_dis = _step_keep(afrr_res_up, fcr_up_bat, potl, potm_dam_idm,
                               afrr_egy_up, imb_out) if decimate else None
            m_r1  = _step_keep(pv, load, curt) if decimate else None
            #   Row 4 draws the no-battery reference (load - PV) and the
            #   household balance (himp - hexp); each pair's change points are
            #   already in the union of its own two series, so this covers
            #   both without a separate entry for either difference.
            m_r4  = _step_keep(load, pv, himp, hexp, imb_in, imb_out) \
                if decimate else None

            # ── row 1: PV, curtailment & Load ───────────────────────────
            #   PV IS DRAWN AS TWO LINES, NOT ONE.
            #
            #   A single "PV [kW]" trace is the AVAILABLE resource, and it is
            #   silent about priority level (4) of the self-consumption
            #   strategy: surplus that could neither serve load, nor be
            #   stored, nor be exported inside the export limit is shed at the
            #   inverter, and on that trace a curtailed hour looks exactly
            #   like a productive one. Since curtailment is the argument for
            #   either more storage or a bigger connection at that location,
            #   it has to be visible in the dispatch figure and not only as a
            #   run total in the workbook.
            #
            #   Three traces, added in this order because Plotly's
            #   fill='tonexty' fills to the PREVIOUS trace: "used" first,
            #   then "available" filling the band down to it. The band has
            #   zero width wherever nothing was shed, so a run with no
            #   curtailment looks exactly as it did before, and the explicit
            #   red step line gives the magnitude directly rather than
            #   leaving it to be read off the gap between two lines.
            x1, y_pv, y_ld, y_curt = _apply(m_r1, tax, pv, load, curt)
            y_used = np.asarray(y_pv, dtype=float) - np.asarray(y_curt, dtype=float)
            #   SVG, never WebGL, for the whole row: "PV available" fills
            #   'tonexty' to "PV used", and a filled area between two
            #   Scattergl traces of ~8 000 steps stalls plotly.js for minutes
            #   (the page never finishes loading). tonexty also only pairs
            #   traces of the SAME type, so the whole row must share one type.
            S1 = _scatter(len(x1), webgl_threshold, allow_gl=False)
            fig.add_trace(S1(
                x=x1, y=y_used, name="PV used [kW]", line_shape='hv',
                line_color='orange', legendgroup=grp,
                legendgrouptitle_text=grp, visible=vis,
            ), row=1, col=1)
            fig.add_trace(S1(
                x=x1, y=y_pv, name="PV available [kW] — shaded gap = curtailed",
                line=dict(color='orange', width=1, dash='dot'), line_shape='hv',
                fill='tonexty', fillcolor='rgba(196,78,82,0.35)',
                legendgroup=grp, visible=vis,
            ), row=1, col=1)
            fig.add_trace(S1(
                x=x1, y=y_curt, name="PV curtailed [kW]", line_shape='hv',
                line=dict(color='#c44e52', width=1.4), legendgroup=grp,
                visible=vis,
            ), row=1, col=1)
            fig.add_trace(S1(
                x=x1, y=y_ld, name="Load [kW]", line_shape='hv',
                line_color='steelblue', legendgroup=grp, visible=vis,
            ), row=1, col=1)

            # ── row 2: Battery dispatch stacked around zero ─────────────
            # Innermost: held but unused reserve (aFRR reserve not called,
            # then FCR). Then local (tenants). Then the market dispatch block:
            # DAM/IDM, aFRR energy, passive imbalance. Stack top = headroom
            # committed in that step. Positive = charge, negative = discharge.
            #
            # These traces carry stackgroup, which Scattergl does not support,
            # so they stay on go.Scatter and rely on the shared mask above.

            # Charge direction (positive) ────────────────────────────────
            xc, y_acd, y_fcd, y_pinl, y_pmd, y_aed, y_imi = _apply(
                m_chg, tax, afrr_res_down, fcr_down_bat, pinl, pinm_dam_idm,
                afrr_egy_down, imb_in)
            fig.add_trace(go.Scatter(
                x=xc, y=y_acd,
                name="aFRR reserve ↓ held, not called [kW]",
                line_shape='hv', line=dict(color='teal', width=0.8),
                fill='tozeroy', fillcolor='rgba(0,128,128,0.20)',
                stackgroup='chg', legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(
                x=xc, y=y_fcd,
                name="FCR reserve ↓ (charge blocked) [kW]",
                line_shape='hv', line=dict(color='indigo', width=0.8),
                fillcolor='rgba(75,0,130,0.25)',
                stackgroup='chg', legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(
                x=xc, y=y_pinl,
                name="Charge — local [kW]",
                line_shape='hv', line=dict(color='green', width=1.2),
                fillcolor='rgba(0,128,0,0.35)',
                stackgroup='chg', legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(
                x=xc, y=y_pmd,
                name="Charge — market DAM/IDM [kW]",
                line_shape='hv', line=dict(color='mediumseagreen', width=1.0),
                fillcolor='rgba(60,179,113,0.30)',
                stackgroup='chg', legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(
                x=xc, y=y_aed,
                name="Charge — aFRR energy ↓ delivered [kW]",
                line_shape='hv', line=dict(color='darkcyan', width=1.0),
                fillcolor='rgba(0,139,139,0.45)',
                stackgroup='chg', legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(
                x=xc, y=y_imi,
                name="Charge — passive imbalance (shortage) [kW]",
                line_shape='hv', line=dict(color='darkgoldenrod', width=1.2),
                fillcolor='rgba(218,165,32,0.55)',
                stackgroup='chg', legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=False)

            # Discharge direction (negative) ─────────────────────────────
            xd, y_acu, y_fcu, y_potl, y_pod, y_aeu, y_imo = _apply(
                m_dis, tax, afrr_res_up, fcr_up_bat, potl, potm_dam_idm,
                afrr_egy_up, imb_out)
            fig.add_trace(go.Scatter(
                x=xd, y=-y_acu,
                name="aFRR reserve ↑ held, not called [kW]",
                line_shape='hv', line=dict(color='sienna', width=0.8),
                fill='tozeroy', fillcolor='rgba(160,82,45,0.20)',
                stackgroup='dis', legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(
                x=xd, y=-y_fcu,
                name="FCR reserve ↑ (discharge blocked) [kW]",
                line_shape='hv', line=dict(color='darkviolet', width=0.8),
                fillcolor='rgba(128,0,128,0.25)',
                stackgroup='dis', legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(
                x=xd, y=-y_potl,
                name="Discharge — local [kW]",
                line_shape='hv', line=dict(color='red', width=1.2),
                fillcolor='rgba(220,20,60,0.35)',
                stackgroup='dis', legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(
                x=xd, y=-y_pod,
                name="Discharge — market DAM/IDM [kW]",
                line_shape='hv', line=dict(color='lightcoral', width=1.0),
                fillcolor='rgba(240,128,128,0.30)',
                stackgroup='dis', legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(
                x=xd, y=-y_aeu,
                name="Discharge — aFRR energy ↑ delivered [kW]",
                line_shape='hv', line=dict(color='saddlebrown', width=1.0),
                fillcolor='rgba(139,69,19,0.45)',
                stackgroup='dis', legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(
                x=xd, y=-y_imo,
                name="Discharge — passive imbalance (surplus) [kW]",
                line_shape='hv', line=dict(color='darkgoldenrod', width=1.2),
                fillcolor='rgba(218,165,32,0.55)',
                stackgroup='dis', legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=False)

            # SoC trajectory + bounds (secondary y)
            dt_td    = timedelta(hours=dt)
            soc_axis = [ts + dt_td for ts in tax]
            #   SoC is a continuous curve, so a step mask would not compress it.
            #   WebGL instead.
            SS = _scatter(len(soc_axis), webgl_threshold)
            fig.add_trace(SS(
                x=soc_axis, y=soc, name="SoC [kWh]",
                line_color='royalblue', line_width=3,
                legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=True)
            fig.add_trace(go.Scatter(
                x=[tax[0], tax[-1]],
                y=[bat.soc_max * bat.capacity_kwh] * 2,
                name=f"SoC max ({bat.soc_max*100:.0f}%)",
                line=dict(dash='dash', color='navy', width=1),
                legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=True)
            fig.add_trace(go.Scatter(
                x=[tax[0], tax[-1]],
                y=[bat.soc_min * bat.capacity_kwh] * 2,
                name=f"SoC min ({bat.soc_min*100:.0f}%)",
                line=dict(dash='dash', color='navy', width=1),
                legendgroup=grp, visible=vis,
            ), row=2, col=1, secondary_y=True)

            # ── row 3: battery wear — depth per dispatch run ─────────────
            #   res["cycle_depth_series"] is degradation.run_cycle_depth:
            #   total absolute SoC movement over each uninterrupted stretch
            #   of dispatch, held flat across that whole stretch, and exactly
            #   0 on any idle step. A 4-step 80 % cycle therefore reads 80 %
            #   across all four steps, not 20 % each; a charge immediately
            #   followed by an equal discharge reads the sum of both legs,
            #   since the cell was worked twice even though the SoC came back
            #   to where it started. Computed for every site regardless of
            #   degradation mode, since it is a property of the dispatch, not
            #   of how wear happens to be priced -- so a 'linear'/'none'
            #   site's real cycling still shows here, it just has no
            #   reference_dod line to compare against (Wöhler calibration).
            #
            #   line_shape='hv': each value holds flat across ITS OWN step
            #   and drops vertically at the boundary, so a run renders as one
            #   rectangle at a constant height. A default linear
            #   interpolation would slope into and out of every run and turn
            #   that rectangle into a trapezoid.
            raw_depth = res.get("cycle_depth_series")
            depth = A(raw_depth) * 100.0
            x3, y_depth = tax, depth
            SD = _scatter(len(x3), webgl_threshold)
            fig.add_trace(SD(
                x=x3, y=y_depth, name="Cycle depth [%]",
                line_color='darkviolet', line_width=1, line_shape='hv',
                fill='tozeroy', fillcolor='rgba(148,0,211,0.35)',
                legendgroup=grp, visible=vis,
            ), row=3, col=1, secondary_y=False)

            #   Average of the series actually drawn above -- not the
            #   sub-period billing mean (mean_cycle_depth), which is a
            #   different quantity answering a different question (see the
            #   "Degradation (Wear)" sheet for that one). Keeping this line
            #   tied to what is on screen means it always matches the shape
            #   next to it.
            avg_pct = float(np.mean(depth)) if raw_depth is not None \
                else float('nan')
            fig.add_trace(go.Scatter(
                x=[tax[0], tax[-1]], y=[avg_pct] * 2,
                name=(f"Period average ({avg_pct:.1f} %)"
                     if avg_pct == avg_pct else "Period average (n/a)"),
                line=dict(dash='dash', color='red', width=1.5),
                legendgroup=grp, visible=vis,
            ), row=3, col=1, secondary_y=False)

            #   Wöhler-specific: where the flat and Wöhler models cost the
            #   same. Only meaningful for a Wöhler-mode site; n/a otherwise.
            ref_dod = res.get("reference_dod")
            ref_pct = float(ref_dod) * 100.0 if ref_dod is not None \
                else float('nan')
            fig.add_trace(go.Scatter(
                x=[tax[0], tax[-1]], y=[ref_pct] * 2,
                name=(f"Reference DoD ({ref_pct:.0f} %, calibration point)"
                     if ref_pct == ref_pct else "Reference DoD (n/a)"),
                line=dict(dash='dot', color='navy', width=1),
                legendgroup=grp, visible=vis,
            ), row=3, col=1, secondary_y=False)

            # ── row 4: tenant balance vs passive-imbalance position ─────
            #   Three lines:
            #     grey dotted  load - PV              no battery at all
            #     black        house balance          after LOCAL dispatch
            #     gold         house balance + imb    plus the imbalance
            #                                         position (+shortage
            #                                         -surplus), same sign
            #                                         convention: + = import
            #   Blue band (grey→black)  = what the battery does for the tenants.
            #   Gold band (black→gold)  = what it puts on the connection for
            #   passive imbalance. DAM/IDM and aFRR energy stay on row 2.
            #
            #   The peak limits bind the black line (optimizer.py, constraint
            #   4), not the gold one.
            h_net = himp - hexp
            x4, y_ref, y_hnet, y_himb = _apply(
                m_r4, tax, load - pv, h_net, h_net + imb_in - imb_out)
            #   SVG for the same reason as row 1: two tonexty bands.
            S4 = _scatter(len(x4), webgl_threshold, allow_gl=False)
            fig.add_trace(S4(
                x=x4, y=y_ref, name="No battery (load - PV) [kW]",
                line=dict(color='grey', width=1, dash='dot'), line_shape='hv',
                legendgroup=grp, visible=vis,
            ), row=4, col=1, secondary_y=False)
            # fill='tonexty' shades the gap to the reference trace just added;
            # the fill has zero width wherever the two agree, so it appears
            # only where local battery dispatch actually changed the flow.
            fig.add_trace(S4(
                x=x4, y=y_hnet,
                name="House balance, tenants [kW] — blue = local battery effect",
                line=dict(color='black', width=1.5), line_shape='hv',
                fill='tonexty', fillcolor='rgba(70,130,180,0.30)',
                legendgroup=grp, visible=vis,
            ), row=4, col=1, secondary_y=False)
            # Same fill trick, now against the house balance just added: the
            # gold band is non-zero only where an imbalance position is open.
            fig.add_trace(S4(
                x=x4, y=y_himb,
                name="House balance + passive imbalance [kW] — gold = imbalance",
                line=dict(color='darkgoldenrod', width=1.2), line_shape='hv',
                fill='tonexty', fillcolor='rgba(218,165,32,0.45)',
                legendgroup=grp, visible=vis,
            ), row=4, col=1, secondary_y=False)

            # Peak limits — the contractual capacity each direction is not
            # supposed to cross (see optimizer.py's peak penalty and
            # LocalServiceConfiguration). Flat reference lines, not a data
            # series, so two points spanning the axis is enough — same
            # construction as the SoC max/min lines above. They sit on the
            # HOUSE BALANCE line drawn just above, which is the flow the
            # optimiser constrains.
            #
            # A toggled-off direction gets a NaN line: still one trace (so the
            # per-battery trace count the dropdown indexes by stays fixed at
            # N_PER_BAT regardless of this site's configuration), but nothing
            # drawn -- there is no limit to show, not a limit of zero.
            local = res.get("local_config")
            imp_on  = bool(getattr(local, "peak_import_toggle", False))
            exp_on  = bool(getattr(local, "peak_export_toggle", False))
            imp_lim = (float(local.peak_limit_import_kw) if local and imp_on
                      else float('nan'))
            exp_lim = (float(local.peak_limit_export_kw) if local and exp_on
                      else float('nan'))
            fig.add_trace(go.Scatter(
                x=[tax[0], tax[-1]], y=[imp_lim] * 2,
                name=f"Peak limit, import ({imp_lim:.0f} kW)" if imp_on
                     else "Peak limit, import (off)",
                line=dict(dash='dash', color='red', width=1.5),
                legendgroup=grp, visible=vis,
            ), row=4, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(
                x=[tax[0], tax[-1]], y=[-exp_lim] * 2,
                name=f"Peak limit, export ({exp_lim:.0f} kW)" if exp_on
                     else "Peak limit, export (off)",
                line=dict(dash='dash', color='red', width=1.5),
                legendgroup=grp, visible=vis,
            ), row=4, col=1, secondary_y=False)

        fig.update_yaxes(title_text="Power [kW]",    row=1, col=1)
        fig.update_yaxes(title_text="Power [kW]",    row=2, col=1, secondary_y=False)
        fig.update_yaxes(title_text="Energy [kWh]",  row=2, col=1, secondary_y=True)
        fig.update_yaxes(title_text="Cycle depth [%]", row=3, col=1)
        fig.update_yaxes(title_text="Power [kW]",    row=4, col=1)
        fig.update_xaxes(title_text="Time",          row=4, col=1)
        return fig

    written = []

    # ── one file per system ─────────────────────────────────────────────
    if separate_files:
        entries = []
        for res in all_results:
            fig = _build([res], with_dropdown=False)
            bat = res["battery_config"]
            fig.update_layout(
                height=1200, hovermode="x unified", template="plotly_white",
                legend=dict(groupclick="toggleitem"),
                title=(f"Local Dispatch — {res['name']} — "
                       f"Foresight {horizon*dt:.0f}h / "
                       f"Commitment {commitment*dt:.0f}h — "
                       f"Net cost {res['cost_energy']:.2f} €{_imb_tag(res)}"),
            )
            safe = "".join(c if c.isalnum() or c in "-_" else "_"
                           for c in str(res["name"]))
            path = _write(fig, f"Optimization_Result(LOCAL)_{safe}.html",
                          out_dir, auto_open=False)
            written.append(path)
            entries.append((
                res["name"],
                f"{bat.capacity_kwh:.0f} kWh · "
                f"{bat.max_charge_kw:.0f}/{bat.max_discharge_kw:.0f} kW · "
                f"net cost {res['cost_energy']:.2f} € · "
                f"SoC_end {res['soc_end']*100:.0f}%",
                path))
        written.append(_write_index(
            entries, "Optimization_Result(LOCAL).html", out_dir,
            "Local Dispatch — per system",
            f"{n_bat} systems · foresight {horizon*dt:.0f} h / "
            f"commitment {commitment*dt:.0f} h · {n_t:,} steps",
            auto_open))
        return written

    # ── single file with the dropdown (historical behaviour) ────────────
    fig = _build(all_results, with_dropdown=True)

    buttons = []
    for b_idx, res in enumerate(all_results):
        vis_arr = []
        for j in range(n_bat):
            vis_arr.extend([j == b_idx] * N_PER_BAT)
        vis_arr.extend([True] * N_GLOBAL)

        bat = res["battery_config"]
        buttons.append(dict(
            label  = (f"{res['name']}  |  {bat.capacity_kwh:.0f} kWh  "
                      f"{bat.max_charge_kw:.0f}/{bat.max_discharge_kw:.0f} kW  |  "
                      f"Cost {res['cost_energy']:.2f} €  "
                      f"SoC_end {res['soc_end']*100:.0f}%"),
            method = "update",
            args   = [
                {"visible": vis_arr},
                {"title": (f"Local Dispatch — {res['name']} — "
                           f"Foresight {horizon*dt:.0f}h / "
                           f"Commitment {commitment*dt:.0f}h — "
                           f"Net cost {res['cost_energy']:.2f} €"
                           f"{_imb_tag(res)}")},
            ],
        ))

    fig.update_layout(
        height    = 1200,
        title     = (f"Local Dispatch — {all_results[0]['name']} — "
                     f"Foresight {horizon*dt:.0f}h / Commitment {commitment*dt:.0f}h"
                     f"{_imb_tag(all_results[0])}"),
        hovermode = "x unified",
        template  = "plotly_white",
        # ── Individually toggleable legend items (keeps visual grouping) ──
        legend    = dict(groupclick="toggleitem"),
        updatemenus=[dict(
            active=0, buttons=buttons, direction="down",
            x=0.0, xanchor="left", y=1.12, yanchor="top",
            showactive=True, bgcolor="white",
            bordercolor="lightgray", font=dict(size=12),
        )],
    )

    #   out_dir=None keeps the historical behaviour (current working directory).
    #   The orchestrator passes the per-run folder, so the plots land next to
    #   the report they belong to instead of wherever the interpreter happened
    #   to be started — in Spyder that is frequently not the project folder.
    written.append(_write(fig, 'Optimization_Result(LOCAL).html', out_dir,
                          auto_open))
    return written


# ═══════════════════════════════════════════════════════════════════════
#  VPP PLOT  (fleet level — ONE FILE PER MARKET)
# ═══════════════════════════════════════════════════════════════════════
def plot_vpp(
        all_l1       : list[dict],
        all_l2       : list[dict],
        l2_summary   : dict,
        market_prices: MarketPrices,
        market_config: MarketConfiguration,
        n_t          : int,
        dt           : float,
        timestamps   : list,
        out_dir      = None,     # per-run folder; None = current working directory
        auto_open    : bool = True,
        separate_files : bool = False,
        decimate       : bool = True,
        webgl_threshold: int = WEBGL_THRESHOLD,
        max_block_lines: int = MAX_BLOCK_LINES,
    ):
    """
    Fleet-level market view: ONE HTML FILE, one row per market.

    Every active market sits on a shared time axis, so an FCR block, an aFRR
    activation and a DAM position at the same hour line up vertically and can be
    read against one another. That is the question this figure exists to answer,
    and splitting it across pages made it a five-tab exercise.

    separate_files=True writes one page per market plus an index instead. It is
    worth reaching for when a full-year page is too heavy on a given machine: a
    single full-year figure is roughly 23 MB of JSON, per market 2-5 MB, and a
    page that fails to build no longer takes the others with it. It is no longer
    the default because the bulk-shape assembly, the lossless step decimation
    and the shared plotly.js (see the module header) are what made the page
    build in seconds — the split was never the thing that fixed the hang.

    Expected l2_summary keys (None where a market is off):
        p_fcr_up, p_fcr_down,           symmetric FCR reservation
        p_afrr_up, p_afrr_down,         reserved aFRR capacity
        p_afrr_egy_up, p_afrr_egy_down, activated aFRR energy
        alpha_up, alpha_down,           TSO activation indicators 0/1
        p_dam_sell, p_dam_buy,
        p_idm_sell, p_idm_buy,
        p_imb_sell, p_imb_buy,          passive-imbalance surplus / shortage
        vpp_revenue                     (title annotation only)

    all_l1 / all_l2 are accepted but not plotted — the aggregate-envelope and
    per-battery net-flexibility rows were removed. The per-site view they
    provided lives in plot_local(); the aggregate series (p_agg_flex,
    vpp_sell_max, vpp_buy_max) are still computed and returned by the
    orchestrator for the KPI/reporting layer, they are simply not drawn here.

    Returns the list of paths written; empty if no market is active.
    """
    t_axis = timestamps

    def g(key):
        return l2_summary.get(key, None)

    # ── Which markets get a page? ───────────────────────────────────────
    market_rows = []
    if market_config.fcr.toggle       and g('p_fcr_up')   is not None:
        market_rows.append('FCR')
    if market_config.afrr.toggle:
        # aFRR is split into TWO views: the capacity product (reserved volume,
        # paid unconditionally per block) and the energy product (delivered
        # volume on activation, paid per direction with TenneT's asymmetric
        # settlement sign).  Conflating them was what made the negative aFRR
        # energy ledger undiagnosable.
        #
        # Each is drawn ONLY if its sub-product is switched on in the
        # configuration.  With capacity_toggle=False the block variables are
        # pinned to zero in optimizer.py, so a capacity page would be a flat
        # line at zero that invites exactly the wrong conclusion.
        _afrr_cap_on = bool(getattr(market_config.afrr, 'capacity_toggle', True))
        _afrr_egy_on = bool(getattr(market_config.afrr, 'energy_toggle',   True))
        if _afrr_cap_on and g('p_afrr_up') is not None:
            market_rows.append('aFRR_CAP')
        if _afrr_egy_on and g('p_afrr_egy_up') is not None:
            market_rows.append('aFRR_EGY')
    if market_config.day_ahead.toggle and g('p_dam_sell') is not None:
        market_rows.append('DAM')
    if market_config.intraday.toggle  and g('p_idm_sell') is not None:
        market_rows.append('IDM')
    _imb_cfg = getattr(market_config, 'imbalance', None)
    if (_imb_cfg is not None and bool(getattr(_imb_cfg, 'toggle', False))
            and bool(getattr(_imb_cfg, 'pass_through_contract', False))
            and g('p_imb_sell') is not None):
        market_rows.append('IMB')

    if not market_rows:
        print("  → plot_vpp skipped: no active market to plot.")
        return []

    _ROW_TITLE = {
        'FCR'      : "FCR — reserved capacity / price",
        'aFRR_CAP' : "aFRR CAPACITY — reserved volume / activation flags / capacity price",
        'aFRR_EGY' : "aFRR ENERGY — delivered volume / energy price / signed revenue",
        'DAM'      : "DAM — sell / buy position / price",
        'IDM'      : "IDM — sell / buy position / price",
        'IMB'      : "PASSIVE IMBALANCE — surplus / shortage position / settlement prices",
    }
    _AXIS_UNIT = {
        'FCR'      : "Price [€/MW]",
        'aFRR_CAP' : "Capacity price [€/MW/h]",
        'aFRR_EGY' : "Energy price [€/MWh]",
        'DAM'      : "Price [€/MWh]",
        'IDM'      : "Price [€/MWh]",
        'IMB'      : "Imbalance price [€/MWh]",
    }
    _FILE_TAG = {'FCR': 'FCR', 'aFRR_CAP': 'aFRR_capacity',
                 'aFRR_EGY': 'aFRR_energy', 'DAM': 'DAM', 'IDM': 'IDM',
                 'IMB': 'imbalance'}

    #  Notes rendered under each subplot title: revenue attribution, and any
    #  place where the figure had to leave something out.
    _row_notes = {}

    def _row_note(row, text):
        _row_notes[row] = (_row_notes.get(row, "") + "   " + text).strip()

    #  Shapes are collected per row and assigned ONCE at the end, never through
    #  add_vline in a loop (see the module header: that path is O(n^2)).
    _row_shapes = {}

    def _add_block_shapes(row, block_steps, single):
        xref = "x" if single else ("x" if row == 1 else f"x{row}")
        yref = "y domain" if single else ("y domain" if row == 1
                                          else f"y{2*row-1} domain")
        shapes, note = _block_shapes(t_axis, n_t, block_steps, xref=xref,
                                     yref=yref, max_lines=max_block_lines)
        if shapes:
            _row_shapes.setdefault(row, []).extend(shapes)
        if note:
            _row_note(row, note)

    # ── Trace builders ──────────────────────────────────────────────────
    def _mark_bid_regions(fig, row, capable_mask, group, show):
        """
        Light markers on the zero line where a bid is placed/capable.

        Markers are one glyph per point and cannot be decimated without losing
        information, so above MAX_MARKER_STEPS they are dropped: at that length
        they are a solid black line along zero, and the reserve band above them
        already says where a bid exists.
        """
        if n_t > MAX_MARKER_STEPS:
            _row_note(row, "bid-capable ticks hidden (too many steps)")
            return
        y0 = np.where(capable_mask, 0.0, np.nan)
        fig.add_trace(go.Scatter(
            x=t_axis, y=y0, name="bid-capable", mode='markers',
            marker=dict(symbol='line-ns-open', size=6, color='rgba(0,0,0,0.45)'),
            legendgroup=group, showlegend=show,
        ), row=row, col=1, secondary_y=False)

    def _add_reserve_market(fig, row, single, name, up, down, sell, buy,
                            gup, gdown, price, price_label, block_steps):
        up   = _as_array(up,   n_t)
        down = _as_array(down, n_t)
        group = name
        #   One shared mask for the reservation pair so the two bands stay in
        #   register; both are block-constant, so this is a large saving.
        m = _step_keep(up, down) if decimate else None
        xr, y_up, y_dn = _apply(m, t_axis, up, down)
        S = _scatter(len(xr), webgl_threshold)

        # Reserved capacity (block-constant via hv); up positive, down negative.
        fig.add_trace(S(
            x=xr, y=y_up, name=f"{name} up reserve [kW]",
            line=dict(color='crimson', width=1.4), line_shape='hv',
            fill='tozeroy', fillcolor='rgba(220,20,60,0.12)',
            legendgroup=group,
        ), row=row, col=1, secondary_y=False)
        fig.add_trace(S(
            x=xr, y=-y_dn, name=f"{name} down reserve [kW]",
            line=dict(color='darkorange', width=1.4, dash='dash'), line_shape='hv',
            fill='tozeroy', fillcolor='rgba(255,140,0,0.12)',
            legendgroup=group,
        ), row=row, col=1, secondary_y=False)

        # Activation overlay (only meaningful for aFRR where alpha exists).
        if gup is not None:
            gup     = _as_array(gup,  n_t)
            base_up = _as_array(sell, n_t) if sell is not None else up
            act = gup * base_up
            ma = _step_keep(act) if decimate else None
            xa, y_a = _apply(ma, t_axis, act)
            fig.add_trace(_scatter(len(xa), webgl_threshold)(
                x=xa, y=y_a, name=f"{name} activated up [kW]",
                line=dict(color='darkred', width=2), line_shape='hv',
                fill='tozeroy', fillcolor='rgba(139,0,0,0.30)',
                legendgroup=group,
            ), row=row, col=1, secondary_y=False)
        if gdown is not None:
            gdown   = _as_array(gdown, n_t)
            base_dn = _as_array(buy, n_t) if buy is not None else down
            act = gdown * base_dn
            ma = _step_keep(act) if decimate else None
            xa, y_a = _apply(ma, t_axis, act)
            fig.add_trace(_scatter(len(xa), webgl_threshold)(
                x=xa, y=-y_a, name=f"{name} activated down [kW]",
                line=dict(color='saddlebrown', width=2), line_shape='hv',
                fill='tozeroy', fillcolor='rgba(139,69,19,0.30)',
                legendgroup=group,
            ), row=row, col=1, secondary_y=False)

        _mark_bid_regions(fig, row, up > _EPS, group, show=True)
        _add_block_shapes(row, block_steps, single)

        if price is not None:
            p = _as_array(price, n_t)
            mp_ = _step_keep(p) if decimate else None
            xp, y_p = _apply(mp_, t_axis, p)
            fig.add_trace(_scatter(len(xp), webgl_threshold)(
                x=xp, y=y_p, name=price_label,
                line=dict(color='navy', width=1, dash='dot'), line_shape='hv',
                legendgroup=group,
            ), row=row, col=1, secondary_y=True)
            rev = float(np.sum(up * p) * dt / 1000.0)
            _row_note(row, f"reservation revenue ≈ {rev:+,.2f} €")

    def _add_energy_market(fig, row, single, name, sell, buy, price, price_label):
        sell = _as_array(sell, n_t)
        buy  = _as_array(buy,  n_t)
        group = name
        m = _step_keep(sell, buy) if decimate else None
        xs, y_s, y_b = _apply(m, t_axis, sell, buy)
        S = _scatter(len(xs), webgl_threshold)
        fig.add_trace(S(
            x=xs, y=y_s, name=f"{name} sell [kW]",
            line=dict(color='darkgreen', width=1.5), line_shape='hv',
            fill='tozeroy', fillcolor='rgba(0,100,0,0.15)',
            legendgroup=group,
        ), row=row, col=1, secondary_y=False)
        fig.add_trace(S(
            x=xs, y=-y_b, name=f"{name} buy [kW]",
            line=dict(color='firebrick', width=1.5, dash='dash'), line_shape='hv',
            fill='tozeroy', fillcolor='rgba(178,34,34,0.15)',
            legendgroup=group,
        ), row=row, col=1, secondary_y=False)
        _mark_bid_regions(fig, row, (sell > _EPS) | (buy > _EPS), group, show=True)
        if price is not None:
            p = _as_array(price, n_t)
            mp_ = _step_keep(p) if decimate else None
            xp, y_p = _apply(mp_, t_axis, p)
            fig.add_trace(_scatter(len(xp), webgl_threshold)(
                x=xp, y=y_p, name=price_label,
                line=dict(color='navy', width=1, dash='dot'), line_shape='hv',
                legendgroup=group,
            ), row=row, col=1, secondary_y=True)
            rev_s = float(np.sum(sell * p) * dt / 1000.0)
            rev_b = float(np.sum(buy  * p) * dt / 1000.0)
            _row_note(row, f"sell {rev_s:+,.2f} €   buy {-rev_b:+,.2f} €   "
                           f"net {rev_s - rev_b:+,.2f} €")

    # ═══════════════════════════════════════════════════════════════════
    #  aFRR — CAPACITY   (drawn only when capacity_toggle is on)
    # ═══════════════════════════════════════════════════════════════════
    def _add_afrr_capacity(fig, row, single, up_cap, down_cap, alpha_up,
                           alpha_down, price_cap_up, price_cap_down, block_steps):
        """
        The aFRR CAPACITY product: volume reserved for a whole delivery block
        and remunerated unconditionally, whether or not TenneT ever calls it.

        Drawn per direction (up positive = discharge headroom held, down
        negative = charge headroom held):
          1. reserved capacity  — block-constant band
          2. called WITH cover  — markers where gamma = 1 and the VPP actually
                                  holds capacity in that direction, i.e. the
                                  reservation earns its energy leg
          3. capacity prices    — dotted, secondary y

        The uncovered-call ("called, no bid") count lives on the ENERGY page,
        where the forgone volume is the meaningful quantity.
        """
        group    = 'aFRR cap'
        up_cap   = _as_array(up_cap,   n_t)
        down_cap = _as_array(down_cap, n_t)
        gup      = _as_array(alpha_up,   n_t)
        gdn      = _as_array(alpha_down, n_t)

        # 1) reserved capacity (block-constant)
        m = _step_keep(up_cap, down_cap) if decimate else None
        xr, y_up, y_dn = _apply(m, t_axis, up_cap, down_cap)
        S = _scatter(len(xr), webgl_threshold)
        fig.add_trace(S(
            x=xr, y=y_up, name="aFRR ↑ capacity reserved [kW]",
            line=dict(color='crimson', width=1.6), line_shape='hv',
            fill='tozeroy', fillcolor='rgba(220,20,60,0.15)',
            legendgroup=group, legendgrouptitle_text="aFRR capacity",
        ), row=row, col=1, secondary_y=False)
        fig.add_trace(S(
            x=xr, y=-y_dn, name="aFRR ↓ capacity reserved [kW]",
            line=dict(color='darkorange', width=1.6, dash='dash'), line_shape='hv',
            fill='tozeroy', fillcolor='rgba(255,140,0,0.15)',
            legendgroup=group,
        ), row=row, col=1, secondary_y=False)

        # 2) activation calls that ARE covered by a reservation.
        #    Markers again — one glyph per call — so the same length guard as
        #    the bid ticks applies. The COUNT is always reported in the note,
        #    so the information survives even when the glyphs do not.
        cov_up_m = (gup > 0.5) & (up_cap   > _EPS)
        cov_dn_m = (gdn > 0.5) & (down_cap > _EPS)
        if n_t <= MAX_MARKER_STEPS:
            cov_up = np.where(cov_up_m,  up_cap,   np.nan)
            cov_dn = np.where(cov_dn_m, -down_cap, np.nan)
            fig.add_trace(go.Scatter(
                x=t_axis, y=cov_up, name="↑ called (covered)", mode='markers',
                marker=dict(symbol='triangle-up', size=7, color='darkred'),
                legendgroup=group,
            ), row=row, col=1, secondary_y=False)
            fig.add_trace(go.Scatter(
                x=t_axis, y=cov_dn, name="↓ called (covered)", mode='markers',
                marker=dict(symbol='triangle-down', size=7, color='saddlebrown'),
                legendgroup=group,
            ), row=row, col=1, secondary_y=False)
        else:
            _row_note(row, f"covered-call markers hidden "
                           f"(↑ {int(cov_up_m.sum()):,} / "
                           f"↓ {int(cov_dn_m.sum()):,} steps)")

        _add_block_shapes(row, block_steps, single)

        # 3) capacity prices
        pu = _as_array(price_cap_up,   n_t)
        pd = _as_array(price_cap_down, n_t)
        mp_ = _step_keep(pu, pd) if decimate else None
        xp, y_pu, y_pd = _apply(mp_, t_axis, pu, pd)
        SP = _scatter(len(xp), webgl_threshold)
        if price_cap_up is not None:
            fig.add_trace(SP(
                x=xp, y=y_pu, name="cap price ↑ [€/MW/h]",
                line=dict(color='crimson', width=1, dash='dot'),
                line_shape='hv', legendgroup=group,
            ), row=row, col=1, secondary_y=True)
        if price_cap_down is not None:
            fig.add_trace(SP(
                x=xp, y=y_pd, name="cap price ↓ [€/MW/h]",
                line=dict(color='darkorange', width=1, dash='dot'),
                line_shape='hv', legendgroup=group,
            ), row=row, col=1, secondary_y=True)

        rev_cap_up = float(np.sum(up_cap   * pu) * dt / 1000.0)
        rev_cap_dn = float(np.sum(down_cap * pd) * dt / 1000.0)
        _row_note(row,
                  f"capacity revenue: ↑ {rev_cap_up:+,.2f} €   "
                  f"↓ {rev_cap_dn:+,.2f} €   "
                  f"Σ {rev_cap_up + rev_cap_dn:+,.2f} €")

    # ═══════════════════════════════════════════════════════════════════
    #  aFRR — ENERGY  (the diagnostic view for a negative aFRR ledger)
    # ═══════════════════════════════════════════════════════════════════
    def _add_afrr_energy(fig, row, single, egy_up, egy_down, alpha_up,
                         alpha_down, price_egy_up, price_egy_down, block_steps):
        """
        The aFRR ENERGY product: volume actually delivered on activation.

        TenneT settlement asymmetry (the reason this view exists):
            UP   activation  → TenneT pays the BSP   → revenue = +p·price
            DOWN activation  → the BSP pays TenneT   → revenue = -p·price
                               unless the down price is negative, in which case
                               the sign flips and TenneT pays the BSP.

        Plotted:
          1. delivered energy — up positive in GREEN, down negative in RED,
             matching the DAM/IDM sell/buy convention: green is energy leaving
             the battery (a sale), red is energy entering it (a purchase).
          2. energy prices — dotted lines, secondary y, with a zero line
             because the sign is the whole point.

        Counted in the row note rather than drawn (a year of mostly-zero bars
        is a lot of trace weight for no information):
          - called, nothing delivered — how many steps the TSO called this
            direction but the VPP delivered nothing.
          - the signed revenue split by direction and by price sign.
        """
        group    = 'aFRR egy'
        egy_up   = _as_array(egy_up,   n_t)
        egy_down = _as_array(egy_down, n_t)
        gup      = _as_array(alpha_up,   n_t)
        gdn      = _as_array(alpha_down, n_t)
        pu       = _as_array(price_egy_up,   n_t)
        pd       = _as_array(price_egy_down, n_t)

        # 1) delivered energy — DAM/IDM colour convention
        m = _step_keep(egy_up, egy_down) if decimate else None
        xe, y_up, y_dn = _apply(m, t_axis, egy_up, egy_down)
        S = _scatter(len(xe), webgl_threshold)
        fig.add_trace(S(
            x=xe, y=y_up, name="aFRR ↑ energy delivered [kW]",
            line=dict(color='darkgreen', width=1.5), line_shape='hv',
            fill='tozeroy', fillcolor='rgba(0,100,0,0.15)',
            legendgroup=group, legendgrouptitle_text="aFRR energy",
        ), row=row, col=1, secondary_y=False)
        fig.add_trace(S(
            x=xe, y=-y_dn, name="aFRR ↓ energy delivered [kW]",
            line=dict(color='firebrick', width=1.5, dash='dash'), line_shape='hv',
            fill='tozeroy', fillcolor='rgba(178,34,34,0.15)',
            legendgroup=group,
        ), row=row, col=1, secondary_y=False)

        # called but nothing delivered → forgone energy opportunity, counted
        # for the note rather than drawn.
        forgone_up = (gup > 0.5) & (egy_up   < _EPS)
        forgone_dn = (gdn > 0.5) & (egy_down < _EPS)

        # ── γ↑ = γ↓ = 0 : the TSO called NOTHING, so no bid was possible ─────
        #   Shaded, not plotted, because it is the absence of an opportunity
        #   rather than a decision. Without it a flat stretch in this row is
        #   ambiguous: it could be "the VPP chose not to bid" or "there was
        #   nothing to bid into", and those two read very differently.
        #
        #   Only the BOTH-directions-off case is shaded. In the 2025 TenneT
        #   data that is under 1 % of ISPs and a few dozen contiguous bands,
        #   which stays legible; shading each direction separately would draw
        #   several thousand bands per year and bury the traces. The
        #   per-direction counts go into the row note instead.
        xref = "x" if single else ("x" if row == 1 else f"x{row}")
        yref = "y domain" if (single or row == 1) else f"y{2*row-1} domain"
        off    = ((gup <= 0.5) & (gdn <= 0.5)).astype(np.int8)
        edges  = np.diff(np.concatenate(([0], off, [0])))
        starts = np.flatnonzero(edges ==  1)
        ends   = np.flatnonzero(edges == -1) - 1
        if 0 < len(starts) <= MAX_GAMMA_BANDS:
            _row_shapes.setdefault(row, []).extend(
                dict(type="rect", xref=xref, yref=yref, layer="below",
                     x0=t_axis[s], x1=t_axis[e], y0=0, y1=1,
                     line=dict(width=0), fillcolor="rgba(120,120,120,0.16)")
                for s, e in zip(starts, ends))
            _gamma_band_note = f"{len(starts):,} bands"
        elif len(starts) > MAX_GAMMA_BANDS:
            _gamma_band_note = f"{len(starts):,} bands — not shaded, too many"
        else:
            _gamma_band_note = "none"

        _add_block_shapes(row, block_steps, single)

        # 2) energy prices — sign matters, so a zero line is drawn too
        fig.add_hline(y=0, line=dict(color='rgba(0,0,0,0.25)', width=1),
                      row=row, col=1, secondary_y=True)
        mp_ = _step_keep(pu, pd) if decimate else None
        xp, y_pu, y_pd = _apply(mp_, t_axis, pu, pd)
        SP = _scatter(len(xp), webgl_threshold)
        if price_egy_up is not None:
            fig.add_trace(SP(
                x=xp, y=y_pu, name="energy price ↑ [€/MWh]",
                line=dict(color='darkgreen', width=1, dash='dot'),
                line_shape='hv', legendgroup=group,
            ), row=row, col=1, secondary_y=True)
        if price_egy_down is not None:
            fig.add_trace(SP(
                x=xp, y=y_pd, name="energy price ↓ [€/MWh]",
                line=dict(color='firebrick', width=1, dash='dot'),
                line_shape='hv', legendgroup=group,
            ), row=row, col=1, secondary_y=True)

        # Sign convention identical to markets.py revenue_energy:
        #     + price_up · p_egy_up  −  price_down · p_egy_down
        tot_up = float(np.sum(egy_up    * pu) * dt / 1000.0)
        tot_dn = float(np.sum(-egy_down * pd) * dt / 1000.0)
        n_up   = int(np.sum(egy_up   > _EPS))
        n_dn   = int(np.sum(egy_down > _EPS))
        pd_pos = int(np.sum((egy_down > _EPS) & (pd > 0)))
        pd_neg = int(np.sum((egy_down > _EPS) & (pd < 0)))
        n_forg = int(forgone_up.sum() + forgone_dn.sum())
        px_note = ("  ⚠ NO ↓ PRICE SERIES — revenue shown as 0"
                   if price_egy_down is None else "")
        _row_note(row,
                  f"energy revenue: ↑ {tot_up:+,.2f} € ({n_up:,} steps)   "
                  f"↓ {tot_dn:+,.2f} € ({n_dn:,} steps: {pd_pos:,} at price>0 "
                  f"= BSP pays, {pd_neg:,} at price<0 = TenneT pays)   "
                  f"Σ {tot_up + tot_dn:+,.2f} €   |   "
                  f"called, nothing delivered: {n_forg:,}{px_note}")
        #   Activation gate, separate line: how much of the flat area in this
        #   row is "no opportunity" rather than "no bid".
        _row_note(row,
                  f"activation gate — no call at all (shaded): "
                  f"{int(off.sum()):,} steps, {_gamma_band_note}   |   "
                  f"γ↑=0: {int((gup <= 0.5).sum()):,} steps   "
                  f"γ↓=0: {int((gdn <= 0.5).sum()):,} steps")
        #   Price sanity: a flat-zero price series is the signature of a series
        #   that never reached the optimiser, and it produces a very specific
        #   wrong answer (never sells up, always buys down). Say so on the plot
        #   rather than leaving it to be found in the revenue table.
        if np.allclose(pu, 0.0) and np.allclose(pd, 0.0):
            _row_note(row,
                      "⚠ BOTH aFRR ENERGY PRICE SERIES ARE IDENTICALLY ZERO — "
                      "the optimiser priced this market at 0 €/MWh. Check that "
                      "aFRR_Energy_up / aFRR_Energy_down are sliced through in "
                      "orchestrator.run_rolling_horizon.")

    # ═══════════════════════════════════════════════════════════════════
    #  PASSIVE IMBALANCE  (fleet open position against TenneT settlement)
    # ═══════════════════════════════════════════════════════════════════
    def _add_imbalance(fig, row, single, sell, buy, p_sur, p_sho):
        """
        Fleet passive-imbalance position, same sign convention as DAM/IDM:
        surplus (battery discharges, sell) up in green, shortage (battery
        charges, buy) down in red. Settlement follows markets.imbalance:
            surplus  → + price_surplus  · p   (positive price = TenneT pays)
            shortage → − price_shortage · p   (negative price = TenneT pays)
        """
        group = 'IMB'
        sell = _as_array(sell, n_t)
        buy  = _as_array(buy,  n_t)
        m = _step_keep(sell, buy) if decimate else None
        xs, y_s, y_b = _apply(m, t_axis, sell, buy)
        S = _scatter(len(xs), webgl_threshold)
        fig.add_trace(S(
            x=xs, y=y_s, name="Imbalance surplus (discharge) [kW]",
            line=dict(color='darkgreen', width=1.5), line_shape='hv',
            fill='tozeroy', fillcolor='rgba(218,165,32,0.35)',
            legendgroup=group, legendgrouptitle_text="Passive imbalance",
        ), row=row, col=1, secondary_y=False)
        fig.add_trace(S(
            x=xs, y=-y_b, name="Imbalance shortage (charge) [kW]",
            line=dict(color='firebrick', width=1.5, dash='dash'), line_shape='hv',
            fill='tozeroy', fillcolor='rgba(218,165,32,0.35)',
            legendgroup=group,
        ), row=row, col=1, secondary_y=False)
        _mark_bid_regions(fig, row, (sell > _EPS) | (buy > _EPS), group,
                          show=True)

        fig.add_hline(y=0, line=dict(color='rgba(0,0,0,0.25)', width=1),
                      row=row, col=1, secondary_y=True)
        pu = _as_array(p_sur, n_t)
        pd = _as_array(p_sho, n_t)
        mp_ = _step_keep(pu, pd) if decimate else None
        xp, y_pu, y_pd = _apply(mp_, t_axis, pu, pd)
        SP = _scatter(len(xp), webgl_threshold)
        if p_sur is not None:
            fig.add_trace(SP(
                x=xp, y=y_pu, name="surplus price [€/MWh]",
                line=dict(color='darkgreen', width=1, dash='dot'),
                line_shape='hv', legendgroup=group,
            ), row=row, col=1, secondary_y=True)
        if p_sho is not None:
            fig.add_trace(SP(
                x=xp, y=y_pd, name="shortage price [€/MWh]",
                line=dict(color='firebrick', width=1, dash='dot'),
                line_shape='hv', legendgroup=group,
            ), row=row, col=1, secondary_y=True)

        rev_s  = float(np.sum(sell * pu) * dt / 1000.0)
        cost_b = float(np.sum(buy  * pd) * dt / 1000.0)
        e_s    = float(np.sum(sell) * dt)
        e_b    = float(np.sum(buy)  * dt)
        px_note = ("  ⚠ imbalance price series missing — settlement shown as 0"
                   if (p_sur is None or p_sho is None) else "")
        _row_note(row,
                  f"surplus {e_s:,.1f} kWh → {rev_s:+,.2f} €   "
                  f"shortage {e_b:,.1f} kWh → {-cost_b:+,.2f} €   "
                  f"net {rev_s - cost_b:+,.2f} €   "
                  f"({int(np.sum((sell > _EPS) | (buy > _EPS))):,} open ISPs)"
                  f"{px_note}")

    fcr_block  = max(1, int(round(4.0 / dt)))   # 4-hour FCR block
    afrr_block = max(1, int(round(1.0 / dt)))   # 1-hour aFRR display grid

    # aFRR prices — try direction-specific attributes, fall back to the single
    # legacy aFRR_Capacity attribute for cap; energy has no legacy.
    #  Attribute names must match dataclass_collection.MarketPrices EXACTLY:
    #      aFRR_Capacity      capacity price   [€/MW]   (no direction split)
    #      aFRR_Energy        energy price     [€/MWh]  (both directions)
    #      aFRR_Energy_up     energy price up  [€/MWh]  (optional override)
    #      aFRR_Energy_down   energy price down[€/MWh]  (optional override)
    #  Capitalised variants are accepted first for forward compatibility, then
    #  the real names, then the both-directions fallback.  Getting this wrong
    #  silently yields zeros — hence the explicit warning below.
    afrr_cap_up_price = _first_available(
        market_prices, 'aFRR_Capacity_up', 'aFRR_Capacity_Up', 'aFRR_Capacity')
    afrr_cap_dn_price = _first_available(
        market_prices, 'aFRR_Capacity_down', 'aFRR_Capacity_Down', 'aFRR_Capacity')
    afrr_egy_up_price = _first_available(
        market_prices, 'aFRR_Energy_up', 'aFRR_Energy_Up', 'aFRR_Energy')
    afrr_egy_dn_price = _first_available(
        market_prices, 'aFRR_Energy_down', 'aFRR_Energy_Down', 'aFRR_Energy')

    if ('aFRR_CAP' in market_rows or 'aFRR_EGY' in market_rows):
        _missing = [n for n, v in (('capacity', afrr_cap_up_price),
                                   ('energy up', afrr_egy_up_price),
                                   ('energy down', afrr_egy_dn_price))
                    if v is None]
        if _missing:
            print("  ⚠  plot_vpp: no aFRR price series found for "
                  f"{', '.join(_missing)} — those revenue figures will read 0.00 €"
                  " and are NOT a model result.")

    def _draw(fig, mkt, row, single):
        """Put one market's traces on `fig` at `row`."""
        if mkt == 'FCR':
            _add_reserve_market(
                fig, row, single, 'FCR', g('p_fcr_up'), g('p_fcr_down'),
                sell=None, buy=None, gup=None, gdown=None,
                price=getattr(market_prices, 'FCR', None),
                price_label="FCR price [€/MWh]", block_steps=fcr_block)
        elif mkt == 'aFRR_CAP':
            _add_afrr_capacity(
                fig, row, single,
                up_cap=g('p_afrr_up'), down_cap=g('p_afrr_down'),
                alpha_up=g('alpha_up'), alpha_down=g('alpha_down'),
                price_cap_up=afrr_cap_up_price,
                price_cap_down=afrr_cap_dn_price,
                block_steps=afrr_block)
        elif mkt == 'aFRR_EGY':
            _add_afrr_energy(
                fig, row, single,
                egy_up=g('p_afrr_egy_up'), egy_down=g('p_afrr_egy_down'),
                alpha_up=g('alpha_up'), alpha_down=g('alpha_down'),
                price_egy_up=afrr_egy_up_price,
                price_egy_down=afrr_egy_dn_price,
                block_steps=afrr_block)
        elif mkt == 'DAM':
            _add_energy_market(
                fig, row, single, 'DAM', g('p_dam_sell'), g('p_dam_buy'),
                price=getattr(market_prices, 'Day_Ahead', None),
                price_label="DAM price [€/MWh]")
        elif mkt == 'IDM':
            _add_energy_market(
                fig, row, single, 'IDM', g('p_idm_sell'), g('p_idm_buy'),
                price=getattr(market_prices, 'Intraday', None),
                price_label="IDM price [€/MWh]")
        elif mkt == 'IMB':
            _add_imbalance(
                fig, row, single, g('p_imb_sell'), g('p_imb_buy'),
                p_sur=getattr(market_prices, 'Imb_Surplus',  None),
                p_sho=getattr(market_prices, 'Imb_Shortage', None))

    rev    = l2_summary.get('vpp_revenue', 0.0) or 0.0
    active = []
    if market_config.fcr.toggle:       active.append("FCR")
    if market_config.afrr.toggle:      active.append("aFRR")
    if market_config.day_ahead.toggle: active.append("Day-Ahead")
    if market_config.intraday.toggle:  active.append("Intraday")
    if 'IMB' in market_rows:           active.append("Passive imbalance")
    mkt_str = " + ".join(active) if active else "—"

    def _apply_notes(fig, rows):
        """
        Render the per-row notes just under each subplot title.

        The subplot titles occupy annotations[0:n_rows], so the notes are
        appended after them and positioned against the same paper-relative y.
        """
        for row in rows:
            text = _row_notes.get(row)
            if not text:
                continue
            title_ann = fig.layout.annotations[row - 1]
            fig.add_annotation(
                x=title_ann.x, y=title_ann.y, xref='paper', yref='paper',
                yshift=-16, xanchor=title_ann.xanchor, yanchor='top',
                text=text, showarrow=False,
                font=dict(size=11, color='dimgray'),
            )

    written = []

    # ── one file per market (opt-in: separate_files=True) ───────────────
    if separate_files:
        entries = []
        for mkt in market_rows:
            _row_shapes.clear()
            _row_notes.clear()
            fig = make_subplots(rows=1, cols=1,
                                specs=[[{"secondary_y": True}]],
                                subplot_titles=(_ROW_TITLE.get(mkt, mkt),))
            _draw(fig, mkt, 1, single=True)
            fig.update_layout(
                height     = 700,
                hovermode  = "x unified",
                template   = "plotly_white",
                title      = (f"VPP — {_ROW_TITLE.get(mkt, mkt)}<br>"
                              f"<sub>Markets active: {mkt_str} · "
                              f"fleet net revenue {rev:,.2f} € · "
                              f"{n_t:,} steps at {dt:g} h</sub>"),
                showlegend = True,
                legend     = dict(groupclick="toggleitem"),
                barmode    = "overlay",
                shapes     = _row_shapes.get(1, []),
            )
            fig.update_yaxes(title_text="Power [kW]", secondary_y=False)
            fig.update_yaxes(title_text=_AXIS_UNIT.get(mkt, "Price"),
                             secondary_y=True)
            fig.update_xaxes(title_text="Time", showticklabels=True)
            _apply_notes(fig, [1])

            path = _write(fig, f"Optimization_Result(VPP)_{_FILE_TAG[mkt]}.html",
                          out_dir, auto_open=False)
            written.append(path)
            entries.append((_ROW_TITLE.get(mkt, mkt),
                            _row_notes.get(1, ""), path))

        written.append(_write_index(
            entries, "Optimization_Result(VPP).html", out_dir,
            "VPP Optimisation — market pages",
            f"Markets: {mkt_str} · fleet net revenue {rev:,.2f} € · "
            f"{n_t:,} steps at {dt:g} h",
            auto_open))
        return written

    # ── single file, one row per market (DEFAULT) ───────────────────────
    n_rows = len(market_rows)
    titles = [_ROW_TITLE.get(m, f"{m} — capacity / activation / price")
              for m in market_rows]
    fig = make_subplots(
        rows=n_rows, cols=1, shared_xaxes=True,
        vertical_spacing=0.045,
        specs=[[{"secondary_y": True}] for _ in market_rows],
        subplot_titles=titles,
    )
    for k, mkt in enumerate(market_rows):
        _draw(fig, mkt, 1 + k, single=False)

    all_shapes = [s for r in sorted(_row_shapes) for s in _row_shapes[r]]
    fig.update_layout(
        height     = 320 + 260 * n_rows,
        hovermode  = "x unified",
        template   = "plotly_white",
        title      = (f"VPP Optimisation — Markets: {mkt_str} — "
                      f"Net revenue: {rev:,.2f} €"),
        showlegend = True,
        # ── Individually toggleable legend items (keeps visual grouping) ──
        legend     = dict(groupclick="toggleitem"),
        barmode    = "overlay",
        shapes     = all_shapes,
    )
    for k, mkt in enumerate(market_rows):
        row = 1 + k
        fig.update_yaxes(title_text="Power [kW]", row=row, col=1, secondary_y=False)
        fig.update_yaxes(title_text=_AXIS_UNIT.get(mkt, "Price"),
                         row=row, col=1, secondary_y=True)
    _apply_notes(fig, range(1, n_rows + 1))
    fig.update_xaxes(title_text="Time", row=n_rows, col=1)
    fig.update_xaxes(showticklabels=True)

    written.append(_write(fig, 'Optimization_Result(VPP).html', out_dir,
                          auto_open))
    return written
