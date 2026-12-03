"""
degradation.py
==============

Cycle-depth battery wear cost for the MILP.

Cycle life follows an S-N (Woehler) power law in cycle depth d, fitted by
Brinkel et al. (2020), Applied Energy 276:115285, Sec. 3:

    N_full(d)   = b * d^m,   m < 0                                        (14)
    N_actual(d) = b * d^(m-1)                                             (15)

With a replacement cost c_bat per kWh of nameplate capacity C, one cycle of
depth d costs

    Phi(d) = c_bat*C / N_actual(d) = K_w * d^k_p ,     k_p = 1 - m         (2)

Phi is convex for k_p >= 1, so it is represented exactly as the upper envelope
of its tangent lines:

    wear >= a_j * d + b_j ,     j = 1..J                                   (3)

The MILP minimises, so `wear` is pushed down onto the envelope. This costs J
inequality rows and one continuous variable per battery per sub-period, and no
binaries.

Depth is the SoC excursion within a sub-period:

    d[i,p] = ( max_{t in p} E[i,t] - min_{t in p} E[i,t] ) / C_i           (5)

carried by two continuous variables E_hi >= E[t] and E_lo <= E[t], which are
tight at the optimum because wear grows with the range.

Known approximation: (5) charges the LARGEST excursion in each sub-period, not
a rainflow decomposition of every sub-cycle inside it. cost_from_trajectory
returns an `alignment` ratio that reports how far off sub_period_h is.

Public API
----------
    build_wear(bat)              -> WearModel, or None if not in Woehler mode
    sub_periods(n_t, dt, h)      -> the step blocks depth is measured over
    cost_from_trajectory(...)    -> run-level wear cost from a stitched SoC path
    flat_cost_from_dispatch(...) -> the flat-model cost of the same dispatch
    run_cycle_depth(...)         -> plot-only depth diagnostic, priced by nothing
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
#  WEAR MODEL  (the object the optimiser consumes)
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class WearModel:
    """
    One battery's Woehler wear cost, ready for the MILP.

    The optimiser reads tangent_a / tangent_b (the epigraph rows) and d_max
    (the deepest excursion the SoC band allows). The remaining fields are
    provenance for the methodology and results tables.
    """
    tangent_a  : np.ndarray       # [J] EUR per unit of SoC fraction
    tangent_b  : np.ndarray       # [J] EUR
    breakpoints: np.ndarray       # [J] depths the tangents touch at

    K_w          : float = 0.0    # scale in Phi(d) = K_w * d^k_p  [EUR]
    k_p          : float = 1.0    # Woehler exponent, = 1 - m (derived)
    b_sn         : float = 0.0    # S-N intercept: cycles at 100 % DoD
    m_sn         : float = 0.0    # S-N curvature (< 0)
    replacement_cost_eur_per_kwh: float = 0.0
    capacity_kwh : float = 0.0
    d_max        : float = 1.0
    reference_dod : float = 0.8
    reference_rate: float = 0.0   # delta_eff(d_ref), EUR/kWh of throughput
    sub_period_h : float = 24.0
    label        : str = ""

    @property
    def n_tangents(self) -> int:
        return int(len(self.tangent_a))

    # ── The curve itself ─────────────────────────────────────────────────────
    def cycle_cost(self, dod) -> np.ndarray:
        """Phi(d): EUR for one cycle of depth d, exact."""
        d = np.asarray(dod, dtype=float)
        return self.K_w * np.power(np.maximum(d, 0.0), self.k_p)

    def cycle_cost_pwl(self, dod) -> np.ndarray:
        """What the MILP charges: the tangent envelope of Phi."""
        d = np.atleast_1d(np.asarray(dod, dtype=float))
        env = np.max(self.tangent_a[None, :] * d[:, None]
                     + self.tangent_b[None, :], axis=1)
        return np.maximum(env, 0.0)

    def effective_rate(self, dod) -> np.ndarray:
        """
        delta_eff(d): EUR/kWh a full cycle of depth d pays on average, since a
        cycle of depth d moves 2*d*C kWh. Equals reference_rate at
        reference_dod by construction, which is the depth at which a Woehler
        run and a flat run charge the same money.
        """
        d = np.asarray(dod, dtype=float)
        return self.cycle_cost(d) / (2.0 * np.maximum(d, 1e-12)
                                     * self.capacity_kwh)

    def cycles_to_eol(self, dod, replacement_cost_eur_per_kwh: float) -> np.ndarray:
        """N(d) implied by this calibration, given a replacement cost."""
        d = np.asarray(dod, dtype=float)
        return replacement_cost_eur_per_kwh / (
            2.0 * d * self.effective_rate(d))

    def max_pwl_error(self, n: int = 4001) -> float:
        """
        Worst relative gap between the tangent envelope and Phi over [0, d_max].
        The envelope is an outer approximation, so the MILP always charges
        slightly less than the curve; this is the size of that bias.
        """
        d    = np.linspace(0.0, self.d_max, n)
        true = self.cycle_cost(d)
        env  = self.cycle_cost_pwl(d)
        denom = max(float(true.max()), 1e-12)
        return float(np.max(true - env) / denom)

    def summary_rows(self) -> list[dict]:
        """Per-tangent table for the methodology appendix."""
        return [{"j": j,
                 "touches_at_dod": float(self.breakpoints[j]),
                 "slope_eur_per_dod": float(self.tangent_a[j]),
                 "intercept_eur": float(self.tangent_b[j])}
                for j in range(self.n_tangents)]


# ═══════════════════════════════════════════════════════════════════════════════
#  CALIBRATION
# ═══════════════════════════════════════════════════════════════════════════════
def calibrate(reference_rate: float,
              reference_dod : float,
              k_p           : float,
              capacity_kwh  : float) -> float:
    r"""
    Solve for the depth scale K_w so that delta_eff(d_ref) == reference_rate.

    One cycle of depth d moves 2*d*C kWh, so requiring the cycle cost at d_ref
    to equal reference_rate * 2 * d_ref * C gives

        K_w * d_ref^k_p = delta_ref * 2 * d_ref * C
        K_w             = 2 * delta_ref * C * d_ref^(1 - k_p)

    Returns K_w [EUR].
    """
    if reference_dod <= 0.0:
        raise ValueError(f"reference_dod must be > 0; got {reference_dod!r}")
    if k_p < 1.0:
        raise ValueError(
            f"the derived exponent k_p = 1 - m must be >= 1; got {k_p!r} "
            f"(from wohler_m). k_p < 1 would make deep cycles cheaper per kWh "
            f"than shallow ones and would make the cycle cost concave, which "
            f"the tangent epigraph cannot represent.")
    if capacity_kwh <= 0.0:
        raise ValueError(f"capacity_kwh must be > 0; got {capacity_kwh!r}")

    return float(2.0 * reference_rate * capacity_kwh
                 * reference_dod ** (1.0 - k_p))


def _tangents(K_w: float, k_p: float, d_max: float,
              n_tangents: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Tangent lines to Phi(d) = K_w * d^k_p on [0, d_max].

        Phi'(d_j) = K_w * k_p * d_j^(k_p-1)
        tangent:    y = a_j*d + b_j,   b_j = -K_w*(k_p-1)*d_j^k_p

    Breakpoints are spaced d_j = d_max * (j/(J-1))^(2/k_p), which equalises the
    envelope gap across the range: the gap between adjacent tangents scales
    with the curvature Phi'', and sqrt(Phi'') integrates to d^(k_p/2). The
    spacing is uniform at k_p = 2, packs tangents toward d_max above it and
    toward zero below it.

    Returns (a, b, breakpoints).
    """
    if n_tangents < 2:
        raise ValueError(f"n_tangents must be >= 2; got {n_tangents}")
    u  = np.linspace(0.0, 1.0, n_tangents)
    dj = d_max * np.power(u, 2.0 / k_p)
    a  = K_w * k_p * np.power(dj, k_p - 1.0)
    b  = -K_w * (k_p - 1.0) * np.power(dj, k_p)
    return a, b, dj


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════════
def build_wear(bat, label: str = "") -> Optional[WearModel]:
    """
    Build the WearModel for one BatteryConfiguration.

    Returns None when the battery is not in Woehler mode; the caller then keeps
    the flat throughput term, so a fleet may mix chemistries and modes.
    """
    deg = getattr(bat, "degradation", None)
    if deg is None or str(getattr(deg, "mode", "linear")).lower() != "wohler":
        return None

    C     = float(bat.capacity_kwh)
    d_max = float(bat.soc_max) - float(bat.soc_min)
    if d_max <= 0.0:
        raise ValueError(
            f"[{label}] soc_max ({bat.soc_max}) must exceed soc_min "
            f"({bat.soc_min}); the usable band is the deepest cycle possible.")

    # ── S-N curve -> cost curve (Brinkel et al. 2020, Sec. 3) ────────────────
    #   k_p is derived from the fitted m, never configured separately.
    b_w   = float(deg.wohler_b)
    m_w   = float(deg.wohler_m)
    c_bat = float(deg.replacement_cost_eur_per_kwh)
    if b_w <= 0.0:
        raise ValueError(f"[{label}] wohler_b must be > 0; got {b_w}")
    if m_w >= 0.0:
        raise ValueError(
            f"[{label}] wohler_m must be < 0; got {m_w}. A non-negative m "
            f"would mean deeper cycles give MORE cycles to end of life, "
            f"inverting the stress-life relation and making the cost concave "
            f"— the tangent epigraph is only valid for a convex cost.")
    if c_bat <= 0.0:
        raise ValueError(
            f"[{label}] replacement_cost_eur_per_kwh must be > 0; got {c_bat}. "
            f"It is the only thing converting battery life into euros, so a "
            f"non-positive value makes cycling free.")

    k_p = 1.0 - m_w

    #   reference_rate: EUR/kWh of throughput a cycle at reference_dod pays.
    #   Follows from equating K_w = c_bat*C/b against the calibrate() form
    #   K_w = 2*delta_ref*C*d_ref^(1-k_p).
    ref_rate = c_bat * float(deg.reference_dod) ** (k_p - 1.0) / (2.0 * b_w)

    if float(deg.reference_dod) > d_max + 1e-9:
        raise ValueError(
            f"[{label}] reference_dod ({deg.reference_dod}) exceeds the usable "
            f"band ({d_max:.3f}). The rate would be reported at a depth the "
            f"battery cannot reach.")

    K_w = calibrate(reference_rate = ref_rate,
                    reference_dod  = float(deg.reference_dod),
                    k_p            = k_p,
                    capacity_kwh   = C)

    a, b, dj = _tangents(K_w, k_p, d_max, int(deg.n_tangents))

    wm = WearModel(
        tangent_a   = a,
        tangent_b   = b,
        breakpoints = dj,
        K_w         = K_w,
        k_p         = k_p,
        b_sn        = b_w,
        m_sn        = m_w,
        replacement_cost_eur_per_kwh = c_bat,
        capacity_kwh= C,
        d_max       = d_max,
        reference_dod  = float(deg.reference_dod),
        reference_rate = ref_rate,
        sub_period_h   = float(deg.sub_period_h),
        label          = label,
    )

    # The epigraph must not be loose enough to matter. 5 % is generous for J>=6.
    err = wm.max_pwl_error()
    if err > 0.05:
        raise ValueError(
            f"[{label}] the {wm.n_tangents}-tangent envelope understates the "
            f"cycle cost by up to {err:.1%}. Raise n_tangents.")
    return wm


# ═══════════════════════════════════════════════════════════════════════════════
#  SUB-PERIOD SPLIT
# ═══════════════════════════════════════════════════════════════════════════════
def sub_periods(n_t: int, dt: float, sub_period_h: float) -> list[range]:
    """
    Cut a window's steps into the blocks depth is measured over.

    A partial trailing block is kept rather than merged, and charged on its own
    excursion. That is conservative: a shorter block cannot show a deeper cycle
    than the full one it came from.
    """
    k = max(1, int(round(float(sub_period_h) / float(dt))))
    return [range(s, min(s + k, n_t)) for s in range(0, n_t, k)]


# ═══════════════════════════════════════════════════════════════════════════════
#  POST-HOC COST  (run-level, from the stitched trajectories)
# ═══════════════════════════════════════════════════════════════════════════════
def cost_from_trajectory(e_traj_kwh: np.ndarray,
                         p_in, p_out,
                         wear: WearModel,
                         dt  : float) -> dict:
    """
    Wear cost implied by a committed SoC trajectory, in EUR.

    Depth is read off the SoC path, which makes the result composable across
    rolling-horizon windows: e_traj_final holds committed steps only, so
    summing over it gives the run-level cost with no per-window accumulator.

    `alignment` is sum(depths) / equivalent-full-cycles. The depth term charges
    one excursion per block, so the two agree only when each block holds about
    one complete cycle:

        ~1   aligned, the calibration holds
        <1   sub_period_h TOO LONG: several cycles per block, only the largest
             is charged
        >1   sub_period_h TOO SHORT: one cycle straddles a boundary and its
             charge and discharge legs are charged as two excursions

    Returns total, throughput, the per-block depths and their mean/max, the
    equivalent-full-cycle count, and alignment.
    """
    e   = np.asarray(e_traj_kwh, dtype=float)
    thr = float(np.sum(np.asarray(p_in) + np.asarray(p_out)) * dt)

    depth_cost = 0.0
    depths     = []
    for blk in sub_periods(len(e) - 1, dt, wear.sub_period_h):
        seg = e[blk.start: blk.stop + 1]
        if len(seg) < 2:
            continue
        d = float(seg.max() - seg.min()) / wear.capacity_kwh
        depths.append(d)
        depth_cost += float(wear.cycle_cost_pwl(d)[0])

    efc   = thr / (2.0 * wear.capacity_kwh) if wear.capacity_kwh > 0 else 0.0
    ratio = (float(np.sum(depths)) / efc) if efc > 1e-9 else float('nan')

    return {"total"      : depth_cost,
            "depth"      : depth_cost,
            "throughput" : thr,
            "depths"     : np.asarray(depths),
            "mean_depth" : float(np.mean(depths)) if depths else 0.0,
            "max_depth"  : float(np.max(depths)) if depths else 0.0,
            "efc"        : efc,
            "alignment"  : ratio}


def flat_cost_from_dispatch(p_in, p_out, rate_eur_per_kwh: float,
                            dt: float) -> float:
    """The flat-model cost of the same dispatch — the comparison figure."""
    return float(rate_eur_per_kwh
                 * np.sum(np.asarray(p_in) + np.asarray(p_out)) * dt)


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT-ONLY DIAGNOSTIC  (not read by the cost model)
# ═══════════════════════════════════════════════════════════════════════════════
def run_cycle_depth(e_traj_kwh, capacity_kwh: float,
                    tol_frac: float = 1e-9) -> np.ndarray:
    r"""
    Depth of each uninterrupted dispatch RUN, held flat across the whole run.

    A run is a maximal stretch of consecutive steps in which the battery moves.
    Its depth is the total ABSOLUTE SoC movement over that stretch, and every
    step of the run reports that same total:

        depth(t) = ( sum_{s in run(t)} |E(s+1) - E(s)| ) / capacity_kwh
        depth(t) = 0                                     if step t is idle

    A battery that cycles 80 % across four consecutive steps reads 80 % for all
    four, not 20 % each. One idle step ends the run; the next movement starts a
    fresh run from 0. Charging and immediately discharging 20 % without pausing
    is one run of depth 40 %, not 0 %.

    NOT the measure the cost model prices: build_wear / cost_from_trajectory
    take max-minus-min once per sub_period_h block, which would score that same
    charge/discharge pair as 20 %. This function feeds plots only.

    Render with a step line shape (Plotly line_shape='hv'); linear
    interpolation would draw a slope into and out of every run.

    tol_frac
        A step counts as movement when |dE| exceeds tol_frac * capacity, which
        keeps solver noise from welding two separate runs into one.
    """
    e = np.asarray(e_traj_kwh, dtype=float)
    n = len(e) - 1
    if n <= 0 or capacity_kwh <= 0:
        return np.zeros(max(n, 0))

    step = np.abs(np.diff(e))
    active = step > tol_frac * capacity_kwh
    depth = np.zeros(n)

    t = 0
    while t < n:
        if not active[t]:
            t += 1
            continue
        s = t
        while t < n and active[t]:
            t += 1
        depth[s:t] = step[s:t].sum() / capacity_kwh
    return depth
