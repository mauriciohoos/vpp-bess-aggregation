"""
dataclass_collection.py
=======================

Containers passed between the model's layers.

    EnergySystem     one site: name, profiles, battery and local-service config
    MarketPrices     the price series each market is settled at
    TwoLevelResult   everything one call of unified_optimization returns —
                     dispatch, SoC trajectories, both ledgers, market positions,
                     degradation and peak diagnostics

These hold data only. Anything derived lives in the module that derives it.
"""

import numpy as np

from typing import List, Optional

from dataclasses    import dataclass
from .configurations import BatteryConfiguration, LocalServiceConfiguration


@dataclass
class EnergySystem:
    """
    One physical site: its load, its PV, its battery and its local service
    configuration.

    households
        Number of dwellings behind the meter. Used ONLY for reporting, to
        express tenant savings per apartment — the figure a housing association
        actually acts on, and the one that makes sites of very different size
        comparable. It has no effect on the optimisation. Leave as None for a
        non-residential site (e.g. a facilities meter); per-apartment metrics
        are then reported as n/a rather than as a division by zero.

    residential
        Whether `households` counts DWELLINGS. Reporting only, and it exists for
        one reason: the fleet-level "EUR per apartment" figure divides a total by
        a number of homes, and a facilities meter's units are not homes. Setting
        this False keeps such a site in every per-site table (its own EUR per
        unit still makes sense) while excluding it from the pooled per-apartment
        denominator, so the headline figure a housing association reads is not
        quietly diluted by plant rooms.

    standby_kw
        Constant parasitic draw of the BATTERY itself, in kW for the whole
        site (per-unit value times the unit count). For the Na-NiCl2 units
        this is the cell heater plus the inverter's idle consumption; an LFP
        site leaves it at 0.

        It is held apart from `load_profile` on purpose, because the two
        answer different questions. `load_profile` is the METERED TENANT LOAD
        and is therefore the correct no-battery reference: remove the battery
        and this is what remains. `load_total` is the PHYSICAL house load the
        dispatch has to serve, and it includes the standby draw.

        Mixing the two produces two errors at once. The baseline would charge
        the tenants for energy that a battery-less site would never have
        consumed, which inflates every saving; and because `has_load` below
        tests the profile for any positive value, a constant standby draw
        would make unmetered PV-only sites look like metered sites, switching
        off the `pv_only` dispatch rules in optimizer.py and letting those
        batteries discharge locally into a "household" made up of their own
        heaters.
    """
    name          : str
    load_name     : str  # label used by the plot dropdown
    battery_config: BatteryConfiguration
    pv_profile    : np.ndarray
    load_profile  : np.ndarray
    local_config  : LocalServiceConfiguration
    households    : int | None = None
    residential   : bool = True
    standby_kw    : float = 0.0

    @property
    def load_total(self) -> np.ndarray:
        """
        Physical load behind the meter: metered tenant load + battery standby.

        This is the series the ENERGY BALANCE must be closed against, and the
        one to pass to any metric evaluated on realised flows (SCR/SSR, peak
        shaving activity). Every metric that describes the site WITHOUT a
        battery takes `load_profile` instead.
        """
        load = np.asarray(self.load_profile, dtype=float)
        if not self.standby_kw:
            return load
        return load + float(self.standby_kw)

    @property
    def standby_profile(self) -> np.ndarray:
        """The standby draw as a series, for step-resolved reporting."""
        n = np.asarray(self.load_profile, dtype=float).size
        return np.full(n, float(self.standby_kw), dtype=float)

    @property
    def has_load(self) -> bool:
        """
        True when a household load was measured behind this meter.

        Tests the METERED profile, never `load_total`: a battery's own standby
        draw is not a tenant, and counting it as one reclassifies every
        unmetered PV-only site as a supplied connection.
        """
        load = np.asarray(self.load_profile, dtype=float)
        return load.size > 0 and bool(np.any(load > 0.0))

    @property
    def has_pv(self) -> bool:
        """True when a PV array feeds this site."""
        pv = np.asarray(self.pv_profile, dtype=float)
        return pv.size > 0 and bool(np.any(pv > 0.0))

    @property
    def market_only(self) -> bool:
        """
        True when there is no HOUSEHOLD behind this battery.

        Kept as the "no tenant" test, and it is deliberately NOT the same as
        "no local role". A site with no measured load has no tenant, no retail
        bill and no peak to shave for anybody — but if it has PV it still has a
        baseline and can still post a saving against it. Use pure_market to ask
        whether a site is outside the local problem entirely; use this one only
        to ask whether it has tenants.

        Detected from the data rather than configured, so a site simply drops
        out of the tenant tables when its measured load does not reach the
        window.
        """
        return not self.has_load

    @property
    def pv_only(self) -> bool:
        """
        PV and a battery, but no measured load — e.g. an unmetered stairwell.

        Dispatch rules, enforced in optimizer.py:

            charge    from its own PV, or from a market purchase
            discharge to the market only
            NEVER charge from the grid outside a market position

        The last rule is the one that needs stating: without it the local layer
        would import at a retail price no term in the objective charges for,
        which is free energy and would be exploited.

        THESE SITES DO HAVE A LOCAL LEDGER. With no battery the whole array is
        exported, and that is the baseline. Under Dutch net metering
        ("salderen") the distinction was academic; with net metering abolished
        the feed-in tariff is 0, and congestion pricing may take it NEGATIVE. At a negative export
        price, exporting costs money and storing the PV instead is a real
        saving against a real baseline. At an export price of 0 both sides
        collapse to 0 and the site simply contributes nothing locally, which is
        the correct answer for the current tariff rather than a special case.
        """
        return (not self.has_load) and self.has_pv

    @property
    def pure_market(self) -> bool:
        """
        Neither load nor PV — a battery that exists purely for aggregation
        (e.g. a utility-scale or community battery). Every kWh it moves must
        enter and leave through a market position; it has no local channel of
        any kind.
        """
        return (not self.has_load) and (not self.has_pv)
    
@dataclass
class MarketPrices:
    FCR            : np.ndarray = None   # capacity price [€/MW per 4 h block]
    aFRR_Capacity  : np.ndarray = None   # capacity price [€/MW]
    #   aFRR_Energy is the SINGLE-SERIES FALLBACK, used only when the
    #   directional pair below is absent. TenneT publishes up and down
    #   separately and loading_data fills the pair, so on the default data path
    #   this stays None — but the fallback is live code in optimizer.py,
    #   orchestrator.py and kpi_report.py and is kept for a price source that
    #   does not separate the directions.
    aFRR_Energy    : np.ndarray = None   # energy price   [€/MWh] (both directions)
    aFRR_Energy_up : np.ndarray = None   # energy price   [€/MWh] up   (optional)
    aFRR_Energy_down: np.ndarray = None  # energy price   [€/MWh] down (optional)
    aFRR_alpha_up  : np.ndarray = None   # 1 = TSO activates up bid in step t
    aFRR_alpha_down: np.ndarray = None   # 1 = TSO activates down bid in step t
    Day_Ahead      : np.ndarray = None
    Intraday       : np.ndarray = None
    #   Passive imbalance. All three come from the SAME TenneT settlement file
    #   that already feeds aFRR energy, so no new data source is introduced.
    #   Imb_Surplus   price paid to a BRP with a SURPLUS   [€/MWh]
    #   Imb_Shortage  price paid by a BRP with a SHORTAGE  [€/MWh]
    #   Regulation_State  -1 / 0 / +1 / 2, per ISP. Equal prices in -1/0/+1,
    #                     dual pricing in 2.
    Imb_Surplus    : np.ndarray = None
    Imb_Shortage   : np.ndarray = None
    Regulation_State: np.ndarray = None

@dataclass
class TwoLevelResult:
    
    # per-battery dispatch
    p_in        : np.ndarray    # [n_bat, n_t]  total charge  (local + market)
    p_out       : np.ndarray    # [n_bat, n_t]  total discharge
    p_in_local  : np.ndarray    # [n_bat, n_t]  local-only charge
    p_out_local : np.ndarray    # [n_bat, n_t]  local-only discharge
    p_in_market : np.ndarray    # [n_bat, n_t]  market-only charge  (sum)
    p_out_market: np.ndarray    # [n_bat, n_t]  market-only discharge (sum)
    p_fcr_up_bat: np.ndarray
    p_fcr_down_bat: np.ndarray
    
    # SoC trajectory
    E_trajectory: np.ndarray    # [n_bat, n_t+1]
    
    # Grid import/export per system
    grid_import : np.ndarray    # [n_bat, n_t]  physical net import (incl. market)
    grid_export : np.ndarray    # [n_bat, n_t]  physical net export (incl. market)
    house_import: np.ndarray    # [n_bat, n_t]  household retail import (local only)
    house_export: np.ndarray    # [n_bat, n_t]  household retail export (local only)
    # VPP aggregated total
    p_vpp_sell  : np.ndarray    # [n_t] sum of all market discharge
    p_vpp_buy   : np.ndarray    # [n_t] sum of all market charge
    p_net_flex  : np.ndarray    # [n_t] p_vpp_sell - p_vpp_buy
    vpp_sell_max: np.ndarray    # [n_t] theoretical max power
    vpp_buy_max : np.ndarray    # [n_t] theoretical max power
    
    # How the objective was formulated for this solve.
    #   objective_mode : "cooperative" (single netted ledger) | "epsilon"
    #   epsilon_market : the € per-window market-revenue floor, or None
    # Recorded on the result so a swept Pareto front can be reassembled from the
    # returned points without tracking the sweep parameter separately.
    objective_mode : str
    epsilon_market : float | None

    # Objectives
    total_objective : float
    local_cost      : float
    market_revenue  : float
    cost_energy_net : float
    cost_peak_viol  : float
    cost_degradation: float   

    # ── The two ledgers for THIS window [€] ───────────────────────────────────
    #   Reported (wear-free) and optimised (wear-inclusive) pairs are declared
    #   further down. The OPTIMISED pair sums to baseline_window minus the
    #   cooperative objective, which is what lets every objective mode be
    #   plotted on one pair of axes; the reported pair sits above it by exactly
    #   the wear the solver charged.
    #
    #   tenant_share_actual is ledger_local / (ledger_local + ledger_market) —
    #   the realised split, NaN when the total is ~0. In "share" mode it should
    #   come out at tenant_share_target wherever the ray meets the front; where
    #   it does not, one of the two ray constraints was slack and that window
    #   could not deliver the requested split.
    # ── Degradation diagnostics ───────────────────────────────────────────────
    #   cost_degradation is the fleet total AS THE OBJECTIVE CHARGED IT. The
    #   three fields below are what make a Wöhler run interpretable against a
    #   flat one:
    #
    #   cost_degradation_by_site  [n_bat] € — per site, so a mixed-mode fleet
    #                             can be read apart.
    #   cost_degradation_flat_ref [n_bat] € — what the FLAT coefficient would
    #                             have charged for the SAME dispatch. The ratio
    #                             against cost_degradation_by_site is the
    #                             realised depth premium: 1.0 means this site
    #                             cycled at exactly reference_dod, above 1.0
    #                             means it cycled deeper than the calibration
    #                             point, below 1.0 shallower. This is the number
    #                             that says whether the DoD term is doing
    #                             anything at all.
    #   mean_cycle_depth_by_site  [n_bat] fraction — the mean SoC excursion per
    #                             sub-period that the depth term actually
    #                             charged. Compare it against
    #                             degradation.reference_dod: at the reference
    #                             depth the Wöhler and flat models cost the
    #                             same, so this says which side of the crossing
    #                             point the site is operating on.
    cost_degradation_by_site  : Optional[np.ndarray] = None
    cost_degradation_flat_ref : Optional[np.ndarray] = None
    mean_cycle_depth_by_site  : Optional[np.ndarray] = None
    degradation_modes         : Optional[List[str]] = None

    # ── REPORTED ledgers [€] — wear-free, and the only pair the analysis uses ──
    #   ledger_local  = baseline − household cost − peak penalty
    #   ledger_market = market revenue
    #   Battery wear is a SHADOW PRICE inside the objective, not a cash flow, so
    #   it is not deducted here. See the wear note in optimizer.py.
    ledger_local        : float = 0.0
    # Same as ledger_local but summed over the COMMITTED steps of the window
    ledger_local_commit : float = 0.0
    #   ledger_local_commit per system (None: the site has no local ledger)
    ledger_local_commit_sites : Optional[List[Optional[float]]] = None
    ledger_market       : float = 0.0

    # ── OPTIMISATION ledgers [€] — wear included. NOT money. ─────────────────
    #   These are the expressions the objective scalarises, the share-mode ray
    #   is laid on and the lexicographic floor constrains. The orchestrator
    #   hands ledger_local_opt from stage 1 into stage 2 as local_floor, so the
    #   floor and the constrained expression are the same quantity.
    ledger_local_opt    : float = 0.0
    ledger_market_opt   : float = 0.0

    # ── Wear split [€] — diagnostic only ─────────────────────────────────────
    #   wear_local  : local throughput at the site's flat reference rate
    #   wear_market : the depth-dependent residual
    #   Printed on the console, reported on the degradation sheet, and deducted
    #   from nothing.
    wear_local          : float = 0.0
    wear_market         : float = 0.0

    baseline_window     : float = 0.0
    tenant_share_actual : float = 0.0
    tenant_share_target : Optional[float] = None
    local_floor_used    : Optional[float] = None
    
    # Market dispatch of VPP [n_t]
    p_fcr_up    : Optional[np.ndarray] = None   # aggregated FCR up   (VPP)
    p_fcr_down  : Optional[np.ndarray] = None   # aggregated FCR down (VPP)
    p_afrr_up   : Optional[np.ndarray] = None   # reserved up   capacity (block)
    p_afrr_down : Optional[np.ndarray] = None   # reserved down capacity (block)
    p_afrr_sell : Optional[np.ndarray] = None   # = aFRR energy up   delivery
    p_afrr_buy  : Optional[np.ndarray] = None   # = aFRR energy down delivery
    p_afrr_egy_up  : Optional[np.ndarray] = None  # activated energy up   [n_t]
    p_afrr_egy_down: Optional[np.ndarray] = None  # activated energy down [n_t]
    p_dam_sell  : Optional[np.ndarray] = None
    p_dam_buy   : Optional[np.ndarray] = None
    #   Deliberately open position, fleet level. sell = BRP surplus (inject
    #   more than nominated), buy = BRP shortage (withdraw more).
    p_imb_sell  : Optional[np.ndarray] = None
    p_imb_buy   : Optional[np.ndarray] = None
    #   Headroom above the terminal SoC floor per battery [kWh], or None where
    #   no floor applied. 0 = the lexicographic state coupling was BINDING.
    soc_terminal_slack : Optional[list] = None
    p_idm_sell  : Optional[np.ndarray] = None
    p_idm_buy   : Optional[np.ndarray] = None
    
    # PV curtailed at the inverter [n_bat, n_t], kW.
    #   Step (4) of the self-consumption priority order: generation that could
    #   neither serve the load, nor be stored, nor be exported inside the
    #   connection's export limit. It is REAL LOST GENERATION, not an
    #   accounting residue, and it is the reason "PV generated" and "PV
    #   injected" are no longer the same number. Zero everywhere for a site
    #   whose self_consumption_toggle is off — that site has no priority order
    #   to enforce and keeps its previous behaviour exactly.
    p_pv_curtail       : Optional[np.ndarray] = None  # [n_bat, n_t]

    # Residual diagnostics of the Mᵢxᵢ ≤ mᵢ battery description: mᵢ − Mᵢ·xᵢ_own*
    m_residuals : Optional[List[np.ndarray]] = None  # one per battery
    x_owns      : Optional[List[np.ndarray]] = None  # local schedule vectors
    x_flexes    : Optional[List[np.ndarray]] = None  # market schedule vectors
    
    # Warm-start cache (binaries from the solved window; used as MIP-start)
    z_dam_sell  : Optional[np.ndarray] = None
    z_dam_buy   : Optional[np.ndarray] = None
    z_idm_sell  : Optional[np.ndarray] = None
    z_idm_buy   : Optional[np.ndarray] = None
    z_fcr_block : Optional[np.ndarray] = None
    n_fcr_block : Optional[np.ndarray] = None
    #   Per-site FCR participation gate and allocation, [n_bat, n_blocks].
    #   Both warm-start material and the record of WHICH assets backed the
    #   offer in each block — the internal split the VPP chose.
    z_fcr_site  : Optional[np.ndarray] = None
    p_fcr_site  : Optional[np.ndarray] = None

    # Per-battery aFRR capacity/energy (for the local activity plot)
    p_afrr_cap_up_bat  : Optional[np.ndarray] = None  # [n_bat, n_t]
    p_afrr_cap_down_bat: Optional[np.ndarray] = None
    p_afrr_egy_up_bat  : Optional[np.ndarray] = None
    p_afrr_egy_down_bat: Optional[np.ndarray] = None

    # Per-battery passive-imbalance position (for the local activity plot)
    #   in  = shortage leg (battery charges), out = surplus leg (discharges).
    #   Already contained in p_in_market / p_out_market; split out here only
    #   so it can be drawn apart from DAM/IDM.
    p_imb_in_bat       : Optional[np.ndarray] = None  # [n_bat, n_t]
    p_imb_out_bat      : Optional[np.ndarray] = None

    # aFRR binaries (for warm-start caching, mirrors FCR/DAM/IDM)
    z_afrr_up      : Optional[np.ndarray] = None  # [n_blocks] capacity up
    z_afrr_down    : Optional[np.ndarray] = None  # [n_blocks] capacity down
    n_afrr_up      : Optional[np.ndarray] = None  # [n_blocks] capacity up (integer)
    n_afrr_down    : Optional[np.ndarray] = None  # [n_blocks] capacity down (integer)
    z_afrr_egy_up  : Optional[np.ndarray] = None  # [n_t] energy min-bid up (if active)
    z_afrr_egy_down: Optional[np.ndarray] = None  # [n_t] energy min-bid down (if active)

    # ── Shadow prices (fix-and-solve LP dual pass; None unless extract_duals) ──
    #   Duals are conditional on the committed integer structure of THIS window.
    #     mu_soc     [n_bat, n_t]  €/kWh  water value (dual of the SoC balance);
    #                              signed — the internal time-price of storage
    #     mu_pwr_ch  [n_bat, n_t]  €/kW   dual of the per-site charge power cap
    #     mu_pwr_dis [n_bat, n_t]  €/kW   dual of the per-site discharge power cap
    #     mu_soc_min [n_bat, n_t]  €/kWh  dual of the SoC floor
    #     mu_soc_max [n_bat, n_t]  €/kWh  dual of the SoC ceiling
    shadow_prices  : Optional[dict] = None

    # ── Solve quality for THIS window (see solver_backend.extract_solve_stats) ─
    #   status / objective / bound / gap / nodes / hit_limit.
    #   gap is the fraction, not the percentage. A window that hit the time
    #   limit reports the best solution FOUND, not a proven optimum — this is
    #   the field that says which of the two you are looking at.
    solve_stats    : Optional[dict] = None

    # ── Household wash: simultaneous import AND export at one site-step ──────
    #   The model constrains only the NET of the household pair; the solver may
    #   return two legs that cancel. house_import / house_export above are
    #   already re-derived from the net, so nothing downstream sees the wash —
    #   these two arrays only record THAT it happened, for the run summary.
    #
    #     house_wash         [n_bat, n_t]  kW   min(import leg, export leg), raw
    #     house_wash_spread  [n_bat, n_t]  EUR/kWh  price_import - price_export
    #                                      at that site-step: what the wash
    #                                      would have cost per kWh. Near zero
    #                                      under salderen (expected wash), well
    #                                      above it otherwise (suspicious wash).
    house_wash        : Optional[np.ndarray] = None
    house_wash_spread : Optional[np.ndarray] = None
    



    


    