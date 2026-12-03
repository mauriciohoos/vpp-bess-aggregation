"""
markets.py
==========

Market rule blocks for the composite VPP.

Each function adds one market's variables and constraints to an existing Pyomo
model and returns its revenue expression, which the optimiser sums into the
operator ledger. Parameters come from configurations.MarketConfiguration; a
market whose toggle is False contributes 0.0 and adds nothing to the model.

    fcr(...)    symmetric FCR capacity, 4 h blocks, BSP lot and SoC window
    afrr(...)   aFRR up/down capacity and energy, 4 h capacity blocks
    dam(...)    day-ahead energy, per step
    idm(...)    intraday energy, per step, with optional gate closure
    imbalance(...) deliberately open position per ISP, dual-priced, RS-gated

DAM and IDM carry two independent volume rules. Direction exclusivity
(z_sell + z_buy <= 1) always applies. On top of it, min_bid_mw imposes a
semicontinuous floor reusing those same binaries, and volume_tick_mw imposes a
grid resolution using general integers. The tick is much the more expensive of
the two and is disabled by setting volume_tick_mw = 0.
"""

# Markets.py
# =============================================================================
#  Composite-VPP market rules
# -----------------------------------------------------------------------------
#  fleet participates in every market as ONE aggregate device
#
#      p_dam_sell[t]  / p_dam_buy[t]              DAM position   (per step)
#      p_idm_sell[t]  / p_idm_buy[t]              IDM position   (per step)
#      p_fcr_agg_block[b]                         symmetric FCR offer (block)
#      p_fcr_site[i, b]                           internal FCR allocation
#
#  FCR is the one product with a TWO-LEVEL structure: the offer that leaves
#  the fleet is discretised on the BSP lot (min_bid_mw), while the split of
#  that offer over the assets follows MarketConfiguration.fcr.allocation_mode
#  — "free" (a genuine internal decision, per-site gate) or "share" (the fixed
#  capacity-proportional substitution, one fleet-wide gate).
#      p_afrr_up_block[b] / p_afrr_down_block[b]  aFRR capacity  (per block)
#
# =============================================================================

import numpy as np
import pyomo.environ as pyo

from typing import List, Callable, Sequence

from .dataclass_collection import EnergySystem
from .configurations       import MarketConfiguration


# ═════════════════════════════════════════════════════════════════════════════
#  FCR — Frequency Containment Reserve  (symmetric capacity product)
# ═════════════════════════════════════════════════════════════════════════════
def fcr(
        model          : pyo.ConcreteModel,
        market_cfg     : MarketConfiguration,
        fcr_prices     : np.ndarray,
        systems        : List[EnergySystem],
        n_t            : int,
        dt             : float,
        block_of       : Callable[[int], int],
        steps_per_block: int,
        reachable      : bool = True,
        share_ch       : Sequence[float] | None = None,
        share_dis      : Sequence[float] | None = None,
    ):
    """
    Symmetric FCR capacity, 4 h blocks.

    TWO-LEVEL STRUCTURE (VPP -> BSP)
    --------------------------------
    Level 1 — what leaves the fleet.  The VPP offers ONE aggregate capacity to
    its balancing service provider, and that offer must sit on the BSP's lot
    grid: p_fcr_agg_block[b] = n_fcr_block[b] * min_bid_mw.  This is the only
    place granularity applies, because the lot is a property of the contract
    with the BSP, not of any individual cabinet.  Level 1 is identical in both
    allocation modes.

    Level 2 — who supplies it.  Selected by
    MarketConfiguration.fcr.allocation_mode:

      "free"  (default)  Which assets back the offer is an INTERNAL dispatch
              decision, so p_fcr_site[i, b] is a free continuous variable that
              sums to the aggregate.  z_fcr_site[i, b] marks the units that
              actually reserve; only those are held inside the FCR SoC window
              and only those are locked out of DAM / IDM / aFRR by the
              exclusivity rules in optimizer.py.  Units with no reservation
              keep trading normally.  This mirrors the treatment of aFRR
              energy: the fleet owes the BSP a number of kW, and which unit
              delivers them is the VPP's own business.

      "share" (legacy)   The offer is substituted onto every unit by the fixed
              capacity-proportional shares, P_i = share_dis[i] * aggregate for
              the up direction and share_ch[i] * aggregate for the down
              direction, and the whole fleet is gated by the single block
              binary z_fcr_block[b].  Any offer therefore drags EVERY unit
              into the FCR SoC band and out of DAM/IDM for the full block.
              share_ch / share_dis are required in this mode.

    p_fcr_site, z_fcr_site and the aggregation equality (free mode) are
    declared in optimizer.py next to the other composite market variables;
    this function adds the market RULES on top of them.
    """
    if not market_cfg.fcr.toggle:
        return 0.0

    n_bat = len(systems)

    # ── Allocation mode ─────────────────────────────────────────────────────
    alloc_mode = str(getattr(market_cfg.fcr, "allocation_mode", "free")).lower()
    free_alloc = (alloc_mode != "share")
    if not free_alloc and (share_ch is None or share_dis is None):
        raise ValueError(
            "markets.fcr: allocation_mode='share' needs share_ch and share_dis. "
            "They are the fixed capacity-proportional allocation shares computed "
            "in optimizer.build_and_solve; pass them through.")

    def gate(i, b):
        """Binary that switches site i's FCR obligations on in block b."""
        return model.z_fcr_site[i, b] if free_alloc else model.z_fcr_block[b]

    def p_site(i, b, direction):
        """Site i's reserved FCR power [kW] in block b, per allocation mode."""
        if free_alloc:
            # Symmetric product: one quantity for both directions.
            return model.p_fcr_site[i, b]
        w = share_dis[i] if direction == "up" else share_ch[i]
        return w * model.p_fcr_agg_block[b]

    # ── Structural reachability ─────────────────────────────────────────────
    if reachable is False:
        model.p_fcr_zero = pyo.ConstraintList()
        for b in model.B_FCR:
            model.p_fcr_zero.add(model.p_fcr_agg_block[b] == 0.0)
            # In free mode the aggregation equality forces every p_fcr_site to
            # 0 already, but z_fcr_site must be pinned too: a free 1 would
            # still drag the site into the FCR SoC band for no revenue.
            if free_alloc:
                for i in range(n_bat):
                    model.p_fcr_zero.add(model.z_fcr_site[i, b] == 0.0)
        return 0.0

    #   A symmetric bid is limited by the tighter of the two directions.
    total_dis_kw = sum(s.battery_config.max_discharge_kw for s in systems)
    total_ch_kw  = sum(s.battery_config.max_charge_kw    for s in systems)
    fcr_cap_kw   = min(total_dis_kw, total_ch_kw)

    model.fcr_discrete = pyo.ConstraintList()
    model.fcr_min_bid  = pyo.ConstraintList()

    # ── Rule 1: the BSP lot grid, applied to the AGGREGATE offer ─────────────
    #   min_bid_mw is the lot the VPP must meet towards its BSP (0.10 MW under
    #   the current contract assumption; 1.0 MW would model bidding straight
    #   into the TenneT auction).  Setting it to 0 removes the lot entirely and
    #   makes the offer continuous — by far the cheapest case for the solver,
    #   but it no longer represents a contracted aggregation.
    P_fcr_min_kw = market_cfg.fcr.min_bid_mw * 1000.0

    if P_fcr_min_kw <= 0.0:
        #   Continuous offer.  z_fcr_block is still declared: the warm-start
        #   package and the result arrays index it unconditionally, and the
        #   site gate below is linked to it.
        model.z_fcr_block = pyo.Var(model.B_FCR, within=pyo.Binary)
        for b in model.B_FCR:
            model.p_fcr_agg_block[b].setub(fcr_cap_kw)
            model.fcr_min_bid.add(
                model.p_fcr_agg_block[b] <= fcr_cap_kw * model.z_fcr_block[b])

        # ── Rule 1b (OPTIONAL): put the aggregate on the allocation grid ─────
        #   Only meaningful in the lot-less case.  When min_bid_mw > 0 the lot
        #   itself already discretises the offer and this flag is redundant.
        #
        #   NOTE  This is deliberately a rule about the AGGREGATE.  The former
        #   per-site 0.10 MW grid did not represent any market rule: it forced
        #   every cabinet onto a 100 kW raster while the SoC rules kept using
        #   the fixed shares, so the two allocations never agreed.  Its
        #   max(1, ...) floor also handed every ZEBRA cabinet a full 100 kW
        #   step it cannot physically sustain.
        if market_cfg.fcr.enforce_allocation_granularity:
            alloc_step_kw = market_cfg.fcr.allocation_step_mw * 1000.0
            n_alloc_max   = max(1, int(fcr_cap_kw / alloc_step_kw))
            model.n_fcr_block = pyo.Var(model.B_FCR,
                                        within=pyo.NonNegativeIntegers,
                                        bounds=(0, n_alloc_max))
            for b in model.B_FCR:
                model.fcr_discrete.add(
                    model.p_fcr_agg_block[b]
                    == model.n_fcr_block[b] * alloc_step_kw)
                model.fcr_min_bid.add(
                    model.n_fcr_block[b] <= n_alloc_max * model.z_fcr_block[b])
    else:
        n_steps_max = max(1, int(fcr_cap_kw / P_fcr_min_kw))

        # ── Discrete lot count + on/off indicator for the aggregate offer ────
        model.n_fcr_block = pyo.Var(model.B_FCR, within=pyo.NonNegativeIntegers,
                                    bounds=(0, n_steps_max))
        model.z_fcr_block = pyo.Var(model.B_FCR, within=pyo.Binary)

        for b in model.B_FCR:
            model.p_fcr_agg_block[b].setub(n_steps_max * P_fcr_min_kw)
            model.fcr_discrete.add(
                model.p_fcr_agg_block[b] == model.n_fcr_block[b] * P_fcr_min_kw)
            model.fcr_min_bid.add(model.n_fcr_block[b] >= 1           * model.z_fcr_block[b])
            model.fcr_min_bid.add(model.n_fcr_block[b] <= n_steps_max * model.z_fcr_block[b])

    # ── Rule 1c: link the site gate to the aggregate gate ────────────────────
    #   No unit can reserve in a block in which the fleet placed no offer.
    #   Free mode only — in share mode there IS no per-site gate; the single
    #   z_fcr_block[b] is the gate for the whole fleet.
    if free_alloc:
        model.fcr_site_gate = pyo.ConstraintList()
        for b in model.B_FCR:
            for i in range(n_bat):
                model.fcr_site_gate.add(
                    model.z_fcr_site[i, b] <= model.z_fcr_block[b])

    # ── Rule 1d (OPTIONAL, OFF by default): symmetry-breaking order ──────────
    #   ONLY valid for units that are interchangeable in EVERY respect — same
    #   hardware AND same PV / load profile.  Two cabinets with identical
    #   batteries but different rooftops are NOT interchangeable, and the
    #   ordering cut would remove valid optima (the case "unit 7 reserves while
    #   unit 3 absorbs its PV peak" would be forbidden).
    #
    #   For a heterogeneous fleet use Gurobi's Symmetry=2 instead: it detects
    #   genuine symmetry itself and never cuts a distinguishable solution.
    #
    #   No-op in share mode: there is no per-site gate to order there.
    if free_alloc and getattr(market_cfg.fcr, "break_site_symmetry", False):
        groups: dict = {}
        for i, s in enumerate(systems):
            bat = s.battery_config
            key = (bat.chemistry, round(bat.capacity_kwh, 6),
                   round(bat.max_charge_kw, 6), round(bat.max_discharge_kw, 6))
            groups.setdefault(key, []).append(i)
        model.fcr_symmetry = pyo.ConstraintList()
        for idx in groups.values():
            for a, c in zip(idx, idx[1:]):
                for b in model.B_FCR:
                    model.fcr_symmetry.add(
                        model.z_fcr_site[a, b] >= model.z_fcr_site[c, b])

    # ── Rule 2 + 3 share the same band; build the band per mode, then apply ──
    #   mode "fixed"          : E_min = soc_fcr_min·C , E_max = soc_fcr_max·C
    #   mode "tennet_formula" : E_min = P_i·Δt_FAT    , E_max = C − P_i·Δt_FAT
    #
    #   P_i is the unit's own reservation: p_fcr_site[i, b] in free mode, the
    #   share-weighted slice of the aggregate in share mode.  In free mode a
    #   unit that reserves nothing carries no band at all.
    mode      = getattr(market_cfg.fcr, "soc_window_mode", "fixed")
    dt_fat_h  = float(getattr(market_cfg.fcr, "dt_fat_h", 1.0 / 12.0))

    def band(i, bat, b):
        """Return (E_fcr_min, E_fcr_max) for site i in block b, per the mode."""
        if mode == "tennet_formula":
            #   Symmetric product; the up direction sets the binding band, so
            #   share mode uses share_dis[i] here exactly as before.
            P_i_kw    = p_site(i, b, "up")
            e_reserve = P_i_kw * dt_fat_h           # energy [kWh] for Δt_FAT
            return e_reserve, bat.capacity_kwh - e_reserve
        # "fixed" (legacy band)
        E_fcr_min = market_cfg.fcr.soc_fcr_min * bat.capacity_kwh
        E_fcr_max = market_cfg.fcr.soc_fcr_max * bat.capacity_kwh
        return E_fcr_min, E_fcr_max

    # ── Big-M for the participation gate, shared by Rules 4 and 5 ───────────
    def _big_M(bat):
        if mode == "tennet_formula":
            span = (bat.soc_max - bat.soc_min) * bat.capacity_kwh
            return span, span
        M_lo = (market_cfg.fcr.soc_fcr_min - bat.soc_min) * bat.capacity_kwh
        M_hi = (bat.soc_max - market_cfg.fcr.soc_fcr_max) * bat.capacity_kwh
        return M_lo, M_hi

    # ── Rule 4: 15-minute energy proof (per site, live SoC) ──────────────────
    #   Free mode  : gated on z_fcr_site — only reserving units prove energy.
    #   Share mode : gated on z_fcr_block — every unit proves its share.
    model.fcr_energy_proof = pyo.ConstraintList()
    for i, system in enumerate(systems):
        bat = system.battery_config
        M_lo, M_hi = _big_M(bat)
        for t in model.T:
            b = block_of(t)
            E_fcr_min, E_fcr_max = band(i, bat, b)
            # Down-activation charges the site → must not overflow.
            model.fcr_energy_proof.add(
                model.E_soc[i, t]
                + p_site(i, b, "down") * 0.25 * bat.eta_charge
                <= E_fcr_max + M_hi * (1 - gate(i, b)))
            # Up-activation discharges the site → must not deplete.
            model.fcr_energy_proof.add(
                model.E_soc[i, t]
                - p_site(i, b, "up") * 0.25 / bat.eta_discharge
                >= E_fcr_min - M_lo * (1 - gate(i, b)))

    # ── Rule 5: FCR SoC window (per site, conditional on participation) ──────
    model.fcr_soc_window = pyo.ConstraintList()
    for i, system in enumerate(systems):
        bat = system.battery_config
        for t in model.T:
            b = block_of(t)
            E_fcr_min, E_fcr_max = band(i, bat, b)
            if mode == "tennet_formula":
                # Loosest valid big-M: full SoC span (bid-independent, safe).
                M_lo = (bat.soc_max - bat.soc_min) * bat.capacity_kwh
                M_hi = M_lo
            else:
                # Tight big-M (legacy): gap between physical and FCR band.
                M_lo = (market_cfg.fcr.soc_fcr_min - bat.soc_min) * bat.capacity_kwh
                M_hi = (bat.soc_max - market_cfg.fcr.soc_fcr_max) * bat.capacity_kwh
            model.fcr_soc_window.add(
                model.E_soc[i, t]
                >= E_fcr_min - M_lo * (1 - gate(i, b)))
            model.fcr_soc_window.add(
                model.E_soc[i, t]
                <= E_fcr_max + M_hi * (1 - gate(i, b)))

    # ── Revenue (4h-block capacity price scaled to dt) ───────────────────────
    revenue = sum(
        (float(fcr_prices[t]) / 1000.0)                    # €/MW → €/kW
        * (model.p_fcr_agg_block[block_of(t)] / steps_per_block)
        for t in model.T)
    return revenue


# ═════════════════════════════════════════════════════════════════════════════
#  aFRR — automatic Frequency Restoration Reserve
#         (CAPACITY reservation  +  parallel VOLUNTARY ENERGY bids)
# ═════════════════════════════════════════════════════════════════════════════
def afrr(
        model          : pyo.ConcreteModel,
        market_cfg     : MarketConfiguration,
        cap_prices     : np.ndarray,          # capacity price   [€/MW/h], len n_t
        egy_up_prices  : np.ndarray,          # energy price up  [€/MWh],  len n_t
        egy_down_prices: np.ndarray,          # energy price down[€/MWh],  len n_t
        gamma_up       : np.ndarray,          # activation up   {0,1},     len n_t
        gamma_down     : np.ndarray,          # activation down {0,1},     len n_t
        systems        : List[EnergySystem],
        n_t            : int,
        dt             : float,
        block_of       : Callable[[int], int],
        steps_per_block: int,
        cap_up_reachable  : bool = True,
        cap_down_reachable: bool = True,
        egy_up_reachable  : bool = True,
        egy_down_reachable: bool = True,
        semicontinuous : bool = False,
    ):
    
    if not market_cfg.afrr.toggle:
        return 0.0

    #   min_bid_cap_mw = 0 models bidding THROUGH a balancing service provider:
    #   the BSP meets the lot from its own portfolio, so this fleet's capacity
    #   contribution is continuous and needs no integer per block.
    P_afrr_min_kw = market_cfg.afrr.min_bid_cap_mw * 1000.0
    afrr_lotless  = P_afrr_min_kw <= 0.0

    total_dis_kw = sum(s.battery_config.max_discharge_kw for s in systems)
    total_ch_kw  = sum(s.battery_config.max_charge_kw    for s in systems)
    n_up_max     = 0 if afrr_lotless else max(1, int(total_dis_kw / P_afrr_min_kw))
    n_down_max   = 0 if afrr_lotless else max(1, int(total_ch_kw  / P_afrr_min_kw))

    # ─────────────────────────────────────────────────────────────────────────
    #  (A) CAPACITY — discrete / minimum-bid integrality per direction
    # ─────────────────────────────────────────────────────────────────────────
    model.afrr_cap_zero = pyo.ConstraintList()

    if not cap_up_reachable:
        # Up-regulation lot exceeds available discharge power: no valid up bid
        # exists. Pin it; declare no discrete variables for this direction.
        for b in model.B_aFRR:
            model.afrr_cap_zero.add(model.p_afrr_up_block[b] == 0.0)
    elif afrr_lotless:
        #   Continuous capacity offer, bounded by the fleet's discharge power.
        for b in model.B_aFRR:
            model.p_afrr_up_block[b].setub(total_dis_kw)
    else:
        model.n_afrr_up = pyo.Var(model.B_aFRR, within=pyo.NonNegativeIntegers,
                                  bounds=(0, n_up_max))
        model.z_afrr_up = pyo.Var(model.B_aFRR, within=pyo.Binary)
        model.afrr_discrete_up = pyo.ConstraintList()
        model.afrr_min_bid_up  = pyo.ConstraintList()
        for b in model.B_aFRR:
            model.afrr_discrete_up.add(
                model.p_afrr_up_block[b] == model.n_afrr_up[b] * P_afrr_min_kw)
            model.afrr_min_bid_up.add(model.n_afrr_up[b] >= 1        * model.z_afrr_up[b])
            model.afrr_min_bid_up.add(model.n_afrr_up[b] <= n_up_max * model.z_afrr_up[b])

    if not cap_down_reachable:
        # Down-regulation lot exceeds available charge power.
        for b in model.B_aFRR:
            model.afrr_cap_zero.add(model.p_afrr_down_block[b] == 0.0)
    elif afrr_lotless:
        for b in model.B_aFRR:
            model.p_afrr_down_block[b].setub(total_ch_kw)
    else:
        model.n_afrr_down = pyo.Var(model.B_aFRR, within=pyo.NonNegativeIntegers,
                                    bounds=(0, n_down_max))
        model.z_afrr_down = pyo.Var(model.B_aFRR, within=pyo.Binary)
        model.afrr_discrete_down = pyo.ConstraintList()
        model.afrr_min_bid_down  = pyo.ConstraintList()
        for b in model.B_aFRR:
            model.afrr_discrete_down.add(
                model.p_afrr_down_block[b] == model.n_afrr_down[b] * P_afrr_min_kw)
            model.afrr_min_bid_down.add(model.n_afrr_down[b] >= 1          * model.z_afrr_down[b])
            model.afrr_min_bid_down.add(model.n_afrr_down[b] <= n_down_max * model.z_afrr_down[b])

    # ─────────────────────────────────────────────────────────────────────────
    #  (B) ENERGY — activation gating + minimum bid
    # ─────────────────────────────────────────────────────────────────────────
    P_afrr_egy_min_kw = ((market_cfg.afrr.min_bid_ene_mw or 0.0) * 1000.0)

    model.afrr_energy_gate = pyo.ConstraintList()
    for t in model.T:
        model.afrr_energy_gate.add(
            model.p_afrr_egy_up[t]   <= float(gamma_up[t])   * total_dis_kw)
        model.afrr_energy_gate.add(
            model.p_afrr_egy_down[t] <= float(gamma_down[t]) * total_ch_kw)

    
    egy_reachable = egy_up_reachable and egy_down_reachable
    model.afrr_egy_zero = pyo.ConstraintList()

    if P_afrr_egy_min_kw > 0.0 and not (egy_up_reachable or egy_down_reachable):
        # ── BOTH DIRECTIONS UNREACHABLE ──────────────────────────────────────
        for t in model.T:
            model.afrr_egy_zero.add(model.p_afrr_egy_up[t]   == 0.0)
            model.afrr_egy_zero.add(model.p_afrr_egy_down[t] == 0.0)

    elif P_afrr_egy_min_kw > 0.0 and not egy_reachable:
        # ── ONE DIRECTION UNREACHABLE ─────────────────────────────────────────
        if not egy_up_reachable:
            for t in model.T:
                model.afrr_egy_zero.add(model.p_afrr_egy_up[t] == 0.0)
        if not egy_down_reachable:
            for t in model.T:
                model.afrr_egy_zero.add(model.p_afrr_egy_down[t] == 0.0)

        n_up_max   = max(1, int(total_dis_kw / P_afrr_egy_min_kw))
        n_down_max = max(1, int(total_ch_kw  / P_afrr_egy_min_kw))
        model.afrr_egy_minbid = pyo.ConstraintList()

        if egy_up_reachable:
            model.n_afrr_egy_up = pyo.Var(model.T, within=pyo.NonNegativeIntegers,
                                          bounds=(0, n_up_max))
            model.z_afrr_egy_up = pyo.Var(model.T, within=pyo.Binary)
            for t in model.T:
                model.afrr_egy_minbid.add(
                    model.p_afrr_egy_up[t] == model.n_afrr_egy_up[t] * P_afrr_egy_min_kw)
                model.afrr_egy_minbid.add(
                    model.n_afrr_egy_up[t] >= 1            * model.z_afrr_egy_up[t])
                model.afrr_egy_minbid.add(
                    model.n_afrr_egy_up[t] <= n_up_max     * model.z_afrr_egy_up[t])

        if egy_down_reachable:
            model.n_afrr_egy_down = pyo.Var(model.T, within=pyo.NonNegativeIntegers,
                                            bounds=(0, n_down_max))
            model.z_afrr_egy_down = pyo.Var(model.T, within=pyo.Binary)
            for t in model.T:
                model.afrr_egy_minbid.add(
                    model.p_afrr_egy_down[t] == model.n_afrr_egy_down[t] * P_afrr_egy_min_kw)
                model.afrr_egy_minbid.add(
                    model.n_afrr_egy_down[t] >= 1            * model.z_afrr_egy_down[t])
                model.afrr_egy_minbid.add(
                    model.n_afrr_egy_down[t] <= n_down_max   * model.z_afrr_egy_down[t])

    elif P_afrr_egy_min_kw > 0.0 and semicontinuous:
        # ── SEMI-CONTINUOUS ─────────────────────────────────────────────────
        n_up_max   = max(P_afrr_egy_min_kw, total_dis_kw)
        n_down_max = max(P_afrr_egy_min_kw, total_ch_kw)
        model.p_afrr_egy_up.domain   = pyo.NonNegativeReals
        model.p_afrr_egy_down.domain = pyo.NonNegativeReals
        model.afrr_egy_semicont = {
            "up":   (P_afrr_egy_min_kw, n_up_max),
            "down": (P_afrr_egy_min_kw, n_down_max),
        }
        for t in model.T:
            model.p_afrr_egy_up[t].setlb(0.0)
            model.p_afrr_egy_up[t].setub(n_up_max)
            model.p_afrr_egy_down[t].setlb(0.0)
            model.p_afrr_egy_down[t].setub(n_down_max)

    elif P_afrr_egy_min_kw > 0.0:
        # ── BINARY + BIG-M (portable) ───────────────────────────────────────
         n_egy_up_max   = max(1, int(total_dis_kw / P_afrr_egy_min_kw))
         n_egy_down_max = max(1, int(total_ch_kw  / P_afrr_egy_min_kw))
         model.n_afrr_egy_up   = pyo.Var(model.T, within=pyo.NonNegativeIntegers,
                                         bounds=(0, n_egy_up_max))
         model.n_afrr_egy_down = pyo.Var(model.T, within=pyo.NonNegativeIntegers,
                                         bounds=(0, n_egy_down_max))
         model.z_afrr_egy_up   = pyo.Var(model.T, within=pyo.Binary)
         model.z_afrr_egy_down = pyo.Var(model.T, within=pyo.Binary)

         model.afrr_egy_minbid = pyo.ConstraintList()
         for t in model.T:
             model.afrr_egy_minbid.add(
                 model.p_afrr_egy_up[t] == model.n_afrr_egy_up[t] * P_afrr_egy_min_kw)
             model.afrr_egy_minbid.add(
                 model.n_afrr_egy_up[t] >= 1            * model.z_afrr_egy_up[t])
             model.afrr_egy_minbid.add(
                 model.n_afrr_egy_up[t] <= n_egy_up_max * model.z_afrr_egy_up[t])
             model.afrr_egy_minbid.add(
                 model.p_afrr_egy_down[t] == model.n_afrr_egy_down[t] * P_afrr_egy_min_kw)
             model.afrr_egy_minbid.add(
                 model.n_afrr_egy_down[t] >= 1              * model.z_afrr_egy_down[t])
             model.afrr_egy_minbid.add(
                 model.n_afrr_egy_down[t] <= n_egy_down_max * model.z_afrr_egy_down[t])

    # ── Revenue: capacity (held) + energy (delivered) ────────────────────────
    revenue_capacity = sum(
        (float(cap_prices[t]) / 1000.0)                    # €/MW/h → €/kW/h
        * (model.p_afrr_up_block[block_of(t)]
           + model.p_afrr_down_block[block_of(t)]) * dt
        for t in model.T)

    revenue_energy = sum(
        (float(egy_up_prices[t])   / 1000.0) * model.p_afrr_egy_up[t]   * dt
        - (float(egy_down_prices[t]) / 1000.0) * model.p_afrr_egy_down[t] * dt
        for t in model.T)

    return revenue_capacity + revenue_energy


# ═════════════════════════════════════════════════════════════════════════════
#  DAM — Day-Ahead Market  (pure energy, pay-as-cleared)
# ═════════════════════════════════════════════════════════════════════════════
def dam(
        model      : pyo.ConcreteModel,
        market_cfg : MarketConfiguration,
        dam_prices : np.ndarray,             # [€/MWh], length n_t
        n_t        : int,
        dt         : float,
        M_sell     : float,                  # tight big-M = Σ P_dis_max  [kW]
        M_buy      : float,                  # tight big-M = Σ P_ch_max   [kW]
    ):
    
    if not market_cfg.day_ahead.toggle:
        return 0.0
 
    P_tick_kw = market_cfg.day_ahead.volume_tick_mw * 1000.0
    P_min_kw  = getattr(market_cfg.day_ahead, "min_bid_mw", 0.0) * 1000.0
 
    model.z_dam_sell = pyo.Var(model.T, within=pyo.Binary)
    model.z_dam_buy  = pyo.Var(model.T, within=pyo.Binary)
 
    # ── Rule 1: direction exclusivity — zero lower bound, no floor ──────────
    model.dam_direction = pyo.ConstraintList()
    for t in model.T:
        model.dam_direction.add(model.z_dam_sell[t] + model.z_dam_buy[t] <= 1)
        model.dam_direction.add(model.p_dam_sell[t] <= M_sell * model.z_dam_sell[t])
        model.dam_direction.add(model.p_dam_buy[t]  <= M_buy  * model.z_dam_buy[t])

    # ── Rule 1b: minimum bid — SEMICONTINUOUS floor, zero extra integers ─────
    if P_min_kw > 0.0:
        model.dam_min_bid = pyo.ConstraintList()
        for t in model.T:
            model.dam_min_bid.add(
                model.p_dam_sell[t] >= P_min_kw * model.z_dam_sell[t])
            model.dam_min_bid.add(
                model.p_dam_buy[t]  >= P_min_kw * model.z_dam_buy[t])
 
    # ── Rule 2: volume tick — pure grid resolution, independent of Rule 1 ────
    #   DISABLED by volume_tick_mw = 0
    if P_tick_kw > 0.0:
        model.n_dam_sell = pyo.Var(model.T, within=pyo.NonNegativeIntegers)
        model.n_dam_buy  = pyo.Var(model.T, within=pyo.NonNegativeIntegers)
        model.dam_tick = pyo.ConstraintList()
        for t in model.T:
            model.dam_tick.add(model.p_dam_sell[t] == model.n_dam_sell[t] * P_tick_kw)
            model.dam_tick.add(model.p_dam_buy[t]  == model.n_dam_buy[t]  * P_tick_kw)
 
    # ── Revenue ──────────────────────────────────────────────────────────────
    revenue = sum(
        (float(dam_prices[t]) / 1000.0)                    # €/MWh → €/kWh
        * (model.p_dam_sell[t] - model.p_dam_buy[t]) * dt
        for t in model.T)
    return revenue
 
 
# ═════════════════════════════════════════════════════════════════════════════
#  IDM — Intraday Market  (pure energy)
# ═════════════════════════════════════════════════════════════════════════════
def idm(
        model      : pyo.ConcreteModel,
        market_cfg : MarketConfiguration,
        idm_prices : np.ndarray,             # [€/MWh], length n_t
        n_t        : int,
        dt         : float,
        M_sell     : float,                  # tight big-M = Σ P_dis_max  [kW]
        M_buy      : float,                  # tight big-M = Σ P_ch_max   [kW]
    ):
    
    if not market_cfg.intraday.toggle:
        return 0.0
 
    P_tick_kw = market_cfg.intraday.volume_tick_mw * 1000.0
    P_min_kw  = getattr(market_cfg.intraday, "min_bid_mw", 0.0) * 1000.0
 
    model.z_idm_sell = pyo.Var(model.T, within=pyo.Binary)
    model.z_idm_buy  = pyo.Var(model.T, within=pyo.Binary)
 
    # ── Rule 1: direction exclusivity — zero lower bound, no floor ──────────
    model.idm_direction = pyo.ConstraintList()
    for t in model.T:
        model.idm_direction.add(model.z_idm_sell[t] + model.z_idm_buy[t] <= 1)
        model.idm_direction.add(model.p_idm_sell[t] <= M_sell * model.z_idm_sell[t])
        model.idm_direction.add(model.p_idm_buy[t]  <= M_buy  * model.z_idm_buy[t])

    # ── Rule 1b: minimum bid — see dam() above for the encoding ──────────────
    if P_min_kw > 0.0:
        model.idm_min_bid = pyo.ConstraintList()
        for t in model.T:
            model.idm_min_bid.add(
                model.p_idm_sell[t] >= P_min_kw * model.z_idm_sell[t])
            model.idm_min_bid.add(
                model.p_idm_buy[t]  >= P_min_kw * model.z_idm_buy[t])
 
    # ── Rule 2: volume tick — pure grid resolution, independent of Rule 1 ────
    #   DISABLED by volume_tick_mw = 0
    if P_tick_kw > 0.0:
        model.n_idm_sell = pyo.Var(model.T, within=pyo.NonNegativeIntegers)
        model.n_idm_buy  = pyo.Var(model.T, within=pyo.NonNegativeIntegers)
        model.idm_tick = pyo.ConstraintList()
        for t in model.T:
            model.idm_tick.add(model.p_idm_sell[t] == model.n_idm_sell[t] * P_tick_kw)
            model.idm_tick.add(model.p_idm_buy[t]  == model.n_idm_buy[t]  * P_tick_kw)
 
    # ── Revenue ──────────────────────────────────────────────────────────────
    revenue = sum(
        (float(idm_prices[t]) / 1000.0)                    # €/MWh → €/kWh
        * (model.p_idm_sell[t] - model.p_idm_buy[t]) * dt
        for t in model.T)
    return revenue


# ═════════════════════════════════════════════════════════════════════════════
#  IMBALANCE — passive imbalance settlement  (open position, NOT a bid)
# -----------------------------------------------------------------------------
#  Structurally unlike dam()/idm(): there is no bid and no clearing. TenneT
#  settles the BRP's open position per ISP against two published prices, and the
#  regulation state decides whether those prices are equal or differ.
#
#  THE NOMINATION ASSUMPTION
#      E_nom[t] := the site's position with no battery action (load - PV).
#      The BRP nominates it exactly, so every settled deviation is DELIBERATE.
#      This is why no E_nom variable appears below: p_imb_sell / p_imb_buy join
#      the existing p_out_market / p_in_market decomposition in optimizer.py, so
#      the deviation from that nomination IS the battery's market channel. SoC
#      balance, power ratings, cycle cap and the grid-connection bound all apply
#      unchanged, and the same kWh cannot be settled twice against aFRR.
#
#  WHAT MAKES IT MARKET-CONFORM
#    * two price series -> dual pricing in RS 2 (equal series in RS -1/0/+1)
#    * no min_bid_mw, no volume tick, no gate closure: the access asymmetry
#      against FCR/aFRR is the whole point and must not be quietly imposed
#    * direction exclusivity is PHYSICAL: a BRP holds exactly one signed
#      position per ISP, so z_sell + z_buy <= 1 is a modelling requirement, not
#      a numerical convenience. Without it the solver books both sides of the
#      RS 2 spread inside one ISP.
#    * regulation-state gate: only the direction that REDUCES the system
#      imbalance. RS +1 = system short -> inject (surplus); RS -1 = system long
#      -> withdraw (shortage); RS 0 and RS 2 carry no helpful direction.
#
#  WHAT IT STILL IS NOT
#      The regulation state is published ex post. The gate therefore makes the
#      dispatch BEHAVIOURALLY admissible — it never aggravates the system — but
#      it remains a perfect-foresight upper bound, exactly like every other
#      market figure in this model.
# ═════════════════════════════════════════════════════════════════════════════
def imbalance(
        model        : pyo.ConcreteModel,
        market_cfg   : MarketConfiguration,
        price_surplus: np.ndarray,      # [€/MWh] settled on a SURPLUS position
        price_short  : np.ndarray,      # [€/MWh] settled on a SHORTAGE position
        regul_state  : np.ndarray,      # per ISP: -1, 0, +1, 2
        n_t          : int,
        dt           : float,
        M_sell       : float,           # tight big-M = Σ P_dis_max  [kW]
        M_buy        : float,           # tight big-M = Σ P_ch_max   [kW]
    ):

    cfg = market_cfg.imbalance
    if not cfg.toggle:
        return 0.0

    #   Settlement happens at BRP level. Without a supply contract that passes
    #   the exposure through, the revenue is unreachable regardless of what the
    #   battery can do.
    if not cfg.pass_through_contract:
        return 0.0

    model.z_imb_sell = pyo.Var(model.T, within=pyo.Binary)
    model.z_imb_buy  = pyo.Var(model.T, within=pyo.Binary)

    # ── Rule 1: ONE signed position per ISP ─────────────────────────────────
    model.imb_direction = pyo.ConstraintList()
    for t in model.T:
        model.imb_direction.add(model.z_imb_sell[t] + model.z_imb_buy[t] <= 1)
        model.imb_direction.add(model.p_imb_sell[t] <= M_sell * model.z_imb_sell[t])
        model.imb_direction.add(model.p_imb_buy[t]  <= M_buy  * model.z_imb_buy[t])

    # ── Rule 2: exposure cap on the open position ────────────────────────────
    P_cap_kw = float(cfg.max_open_position_mw) * 1000.0
    if P_cap_kw > 0.0:
        model.imb_exposure = pyo.ConstraintList()
        for t in model.T:
            model.imb_exposure.add(model.p_imb_sell[t] <= P_cap_kw)
            model.imb_exposure.add(model.p_imb_buy[t]  <= P_cap_kw)

    # ── Rule 3: regulation-state gate ────────────────────────────────────────
    #   Blocking the BINARY, not the power variable: it pins both to zero and
    #   removes the ISP from the branching tree instead of leaving a free binary
    #   attached to a variable that is forced to zero anyway.
    if cfg.rs_policy != "free":
        _aligned = (cfg.rs_policy == "system_aligned")
        model.imb_rs_gate = pyo.ConstraintList()
        for t in model.T:
            rs = int(regul_state[t])
            if _aligned:
                #   Surplus helps only when TenneT regulated UP  (system short).
                #   Shortage helps only when it regulated DOWN   (system long).
                allow_sell = (rs == 1)
                allow_buy  = (rs == -1)
            else:                                   # "avoid_rs2"
                allow_sell = allow_buy = (rs != 2)
            if not allow_sell:
                model.imb_rs_gate.add(model.z_imb_sell[t] == 0.0)
            if not allow_buy:
                model.imb_rs_gate.add(model.z_imb_buy[t]  == 0.0)

    # ── Settlement ───────────────────────────────────────────────────────────
    #   Surplus  -> settled at price_surplus : positive price = TenneT pays.
    #   Shortage -> settled at price_short   : positive price = the BRP pays,
    #               negative price = TenneT pays (paid to absorb).
    #   Both signs come out right from one expression because Rule 1 keeps the
    #   two variables from being nonzero in the same ISP, which is exactly what
    #   makes the RS 2 spread bite instead of netting out.
    revenue = sum(
        ((float(price_surplus[t]) / 1000.0) * model.p_imb_sell[t]
         - (float(price_short[t]) / 1000.0) * model.p_imb_buy[t]) * dt
        for t in model.T)
    return revenue
