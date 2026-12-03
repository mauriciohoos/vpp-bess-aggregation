"""
configurations.py
=================

Dataclasses holding every tunable parameter of the model. Nothing here computes
anything; each class is a typed container with defaults, passed by the caller
into the optimiser, the orchestrator or the reporting layer.

    DegradationConfiguration   how battery wear is priced
    BatteryConfiguration       one battery's physics, limits and wear settings
    LocalServiceConfiguration  peak-shaving limits and toggles, per site
    RetailConfiguration        the tariff the household flow is settled at
    DayAheadMarketConfiguration / IntradayConfiguration /
    FCRConfiguration / aFRRConfiguration / MarketConfiguration
                               market products and their bidding rules
    ObjectiveConfiguration     how the tenant and operator ledgers are combined
    OutputConfiguration        which plots, workbooks and console blocks to emit
    SolverConfiguration        Gurobi interface, threads, gap and time limits
"""
from dataclasses import dataclass, field, replace

#   Only NetMeteringPolicy needs it: the tariff decomposition is a per-step
#   array operation, so the policy returns series rather than scalars.
import numpy as np

###############################################################################
# Configuration of Batteries, Markets and Solver
###############################################################################

###############################################################################
# Battery Degradation

@dataclass
class DegradationConfiguration:
    """
    mode
        "linear" : flat price per kWh of throughput, taken from
                   BatteryConfiguration.cycle_cost_eur_per_kwh. Depth-blind.
        "wohler" : DoD-dependent cost through a convex tangent envelope.
                   See degradation.py.
        "none"   : no wear term.

    wohler_b, wohler_m
        The fitted S-N curve N_full(d) = b * d^m. Brinkel et al. report 
        b = 4084 (+/-367) and m = -0.7514 (+/-0.0324), adjusted R^2 = 0.997.

    replacement_cost_eur_per_kwh
        Cost of a new battery per kWh of NAMEPLATE capacity. Supersedes
        cycle_cost_eur_per_kwh for Woehler-mode batteries; the flat coefficient
        still applies to "linear"-mode ones.

    sub_period_h
        Length of the block cycle depth is measured over. The model charges the
        largest SoC excursion in each block. Align it with the rolling-horizon
        COMMITMENT (commitment * dt) so each committed stretch is charged once;
        a 24 h block under a 16 h commitment charges part of the horizon twice.

    n_tangents
        Lines in the convex epigraph. One inequality row per battery per
        sub-period each, and no binaries. Brinkel et al. use four segments;
        8 keeps the approximation error near half a percent, and build_wear
        raises above 5 %.
    """

    mode: str                       = "linear"  # "linear" | "wohler" | "none"

    # --- S-N curve, Coccato et al. (2026)  ------------------------------
    wohler_b: float                     = 4059.0    # cycles at 100 % DoD
    # cycles at 100 % DoD, derived from 6,000 cycles at DoD 0.8
    # (iwell PowerCube spec via Coccato et al. 2026) through the Brinkel S-N exponent.
    wohler_m: float                     = -0.7514   # curvature (< 0); k_p=1-m
    replacement_cost_eur_per_kwh: float = 200.0     # EUR/kWh of nameplate

    # --- Measurement and linearisation ----------------------------------
    reference_dod: float            = 0.80      # reporting only (not used for curve)
    sub_period_h: float             = 8.0      # Commitment * dt
    n_tangents: int                 = 4         # Brinkel et al. (2020) 


###############################################################################
# Battery Parameter

###############################################################################
# Battery Chemistry Presets
_UNSET = object()   # sentinel: max_cycles_per_day=None means "unlimited",
                    # which is a real setting and must stay distinguishable
                    # from "not specified, take the preset".


@dataclass(frozen=True)
class ChemistryPreset:
    """Datasheet values for one cell technology, per SINGLE unit."""
    unit_capacity_kwh      : float
    c_rate_charge          : float   # of nameplate capacity [1/h]
    c_rate_discharge       : float
    eta_charge             : float
    eta_discharge          : float
    soc_min                : float
    soc_max                : float
    soc_initial            : float
    cycle_cost_eur_per_kwh : float   # ignored in "wohler" mode
    max_cycles_per_day     : float | None
    degradation            : DegradationConfiguration


CHEMISTRY_PRESETS: dict[str, ChemistryPreset] = {

    # ---- Lithium iron phosphate (LFP) --------------------------------------
    #   Wear is priced by the Woehler envelope -> flat coeff set to zero
    "LFP": ChemistryPreset(
        unit_capacity_kwh      = 35.0,
        c_rate_charge          = 30.0 / 35.0,
        c_rate_discharge       = 30.0 / 35.0,
        eta_charge             = 0.92, # round trip: 0.85
        eta_discharge          = 0.92, # round trip: 0.85
        soc_min                = 0.10,
        soc_max                = 0.90,
        soc_initial            = 0.50,
        cycle_cost_eur_per_kwh = 0.0,
        max_cycles_per_day     = 1.0,
        degradation            = DegradationConfiguration(mode="wohler"),
    ),

    # ---- Sodium nickel chloride (ZEBRA) -----------------------------------
    "ZEBRA": ChemistryPreset(
        unit_capacity_kwh      = 19.2,        # 2 x 48TL200 at 9.6 kWh  [48TL200 manual §1.1]
        c_rate_charge          = 4.8 / 19.2,  # 2 x 50 A x 48 V, max recharge current [§6.2]
        c_rate_discharge       = 6.0 / 19.2,  # limited by the Leonardo PRO X 8000/48 Li inverter
        eta_charge             = 0.92, # round trip: 0.85
        eta_discharge          = 0.92, # round trip: 0.85
        soc_min                = 0.10,
        soc_max                = 0.90,
        soc_initial            = 0.50,
        cycle_cost_eur_per_kwh = 0.0278, # from 200 EUR/kWh and eq. 14 of Coccato et al. (2026)
        max_cycles_per_day     = 1.0,
        degradation            = DegradationConfiguration(mode="linear"),
    ),
}

@dataclass
class BatteryConfiguration:
    """
    Declare a battery by its chemistry and its unit count:

        BatteryConfiguration(chemistry="LFP",   units=2)   # 70.0 kWh
        BatteryConfiguration(chemistry="ZEBRA", units=1)   # 19.2 kWh

    Every field left at None is then taken from CHEMISTRY_PRESETS; every
    field given explicitly wins over the preset. 

    Power is derived from the C-rates unless stated.
    """

    # Which technology, and how many units behind this meter
    chemistry: str                  = "LFP"     # "LFP" | "ZEBRA"
    units: float                    = 1.0       # number of units

    # Capacity and Power
    capacity_kwh: float | None      = None      # Battery Capacity [kWh]
    max_charge_kw: float | None     = None      # Max Charging Power [kW]
    max_discharge_kw: float | None  = None      # Max Discharge Power [kW]

    # State-of-Charge Boundaries
    soc_min: float | None           = None      # Minimum SoC * 100 [%]
    soc_max: float | None           = None      # Maximum SoC * 100 [%]
    soc_initial: float | None       = None      # Initial SoC * 100 [%]

    # Efficiency (one-way)
    eta_charge: float | None        = None      # Charge Efficiency    * 100 [%]
    eta_discharge: float | None     = None      # Discharge Efficiency * 100 [%]

    # Degradation cost
    #   Read ONLY in "linear" mode
    #   In "wohler" mode derived from degradation.replacement_cost_eur_per_kwh
    #   and this field is unused.
    cycle_cost_eur_per_kwh: float | None = None  # Cycle Cost [€/kWh]

    # Degradatio Method (flat vs. DoD-dependent)
    degradation: DegradationConfiguration | None = None

    # Cycle limit (None = unlimited, and that is a valid setting)
    max_cycles_per_day: float | None = _UNSET   # e.g. 1.5 full cycles/day

    def __post_init__(self) -> None:
        key = str(self.chemistry).strip().upper()
        if key not in CHEMISTRY_PRESETS:
            raise ValueError(
                f"unknown chemistry {self.chemistry!r}; "
                f"expected one of {sorted(CHEMISTRY_PRESETS)}")
        self.chemistry = key
        p = CHEMISTRY_PRESETS[key]

        # --- size first: the C-rates are relative to the final capacity ----
        if self.capacity_kwh is None:
            self.capacity_kwh = self.units * p.unit_capacity_kwh
        if self.max_charge_kw is None:
            self.max_charge_kw = p.c_rate_charge * self.capacity_kwh
        if self.max_discharge_kw is None:
            self.max_discharge_kw = p.c_rate_discharge * self.capacity_kwh

        # --- scalars straight from the datasheet ---------------------------
        for name in ("soc_min", "soc_max", "soc_initial",
                     "eta_charge", "eta_discharge",
                     "cycle_cost_eur_per_kwh"):
            if getattr(self, name) is None:
                setattr(self, name, getattr(p, name))

        if self.max_cycles_per_day is _UNSET:
            self.max_cycles_per_day = p.max_cycles_per_day

        # A shared mutable DegradationConfiguration would let one site's
        # sensitivity run silently re-tune every other site, so hand out a copy.
        if self.degradation is None:
            self.degradation = replace(p.degradation)

        # --- guards --------------------------------------------------------
        if not (0.0 <= self.soc_min < self.soc_max <= 1.0):
            raise ValueError(
                f"{self.chemistry}: require 0 <= soc_min < soc_max <= 1, "
                f"got {self.soc_min} / {self.soc_max}")
        if not (self.soc_min <= self.soc_initial <= self.soc_max):
            raise ValueError(
                f"{self.chemistry}: soc_initial {self.soc_initial} outside "
                f"the [{self.soc_min}, {self.soc_max}] window")
        if min(self.capacity_kwh, self.max_charge_kw,
               self.max_discharge_kw) <= 0.0:
            raise ValueError(f"{self.chemistry}: capacity and power must be > 0")


###############################################################################
# ZEBRA standby
#   Horien 48TL200 manual, §5.3 floating consumption: ~118 W at 20 °C ambient 
#
#   The 48TL200 module is 100 ML3X cells, 48 V / 200 Ah = 9.6 kWh. No
#   FZSoNick module exceeds this, so the 19.2 kWh unit is two modules: 2x118 W.
#
#   Leonardo PRO X 8000/48 Li electrical characteristics: 
#   the inverter itself idles at 35 W
ZEBRA_MODULES_PER_UNIT   = 2       # 48TL200 modules per 19.2 kWh unit
ZEBRA_HEATER_KW_MODULE   = 0.118   # kW per module  [Horien 48TL200 §5.3]
INVERTER_STANDBY_KW      = 0.035   # kW per unit    [Leonardo PRO X 8000/48 Li]

ZEBRA_STANDBY_KW = (ZEBRA_MODULES_PER_UNIT * ZEBRA_HEATER_KW_MODULE
                    + INVERTER_STANDBY_KW)          # = 0.271 kW per unit

#   The inverter's charge rating, per unit (one inverter per unit). The preset
#   4.8 kW charge is the modules' datasheet maximum (2 x 50 A at the 48 V
#   nominal voltage), which lies below this ceiling; a charge-power sensitivity
#   up to here is physically available, beyond it the hardware cannot take the
#   power and run_sim refuses the setting. Note that the preset is a constant
#   ceiling: the real BMS tapers the current towards full charge, which a
#   linear model does not represent, so the ZEBRA charging is an upper bound.
ZEBRA_INVERTER_CHARGE_KW = 5.5    # kW per unit    [Leonardo PRO X 8000/48 Li]

###############################################################################
# Local services (self-consumption, peak limits)

@dataclass
class LocalServiceConfiguration:
    '''Parameter for local optimization'''

    # Self-Consumption
    self_consumption_toggle: bool   = True      # Turn on/off self-consumpion

    #   HOW HARD the self-consumption priority order is enforced.
    #
    #     "epsilon"  tie-break only.
    #
    #     "price"    priced ordering. The two weights below become real
    #                magnitudes, so the ordering can outbid wear but can itself
    #                be outbid by a market opportunity worth more per kWh.
    #
    #     "strict"   greedy rule. Exporting is permitted only when the battery
    #                genuinely cannot absorb more. Exact, price-independent,
    #                and it OVERRIDES the market by construction.
    #
    #   Whichever is chosen, neither weight ever enters a reported ledger: both
    #   are steering terms in the objective, exactly like the peak penalty.
    sc_enforcement: str             = "price"

    #   Used by "price" only; ignored otherwise.
    #     sc_charge_incentive  bonus per kWh taken in through the LOCAL channel.
    #                          the marginal comparison is:
    #                          -price_export  vs.  dispatch_cost - incentive.
    #                          incentive must be > degredation cost of both 
    #                          chemistries (0.0278 / 0.0208)  
    #                          — storing beats exporting at feed_in = 0
    #
    #     curtailment_cost     penalty per kWh shed at the inverter. inside the
    #                          feed_in scenario band (-0.15..-0.05)
    #                          — curtailing stays cheaper than exporting there
    #                          but more expensive for feed_in = 0.0
    
    sc_charge_incentive_eur_per_kwh: float = 0.03    
    curtailment_cost_eur_per_kwh: float    = 0.04    

    # Peak Shaving
    #   Switching one direction off leaves the other one binding; switching both
    #   off pins both slacks to zero and removes the penalty from the objective.
    peak_import_toggle: bool        = True      # limit the IMPORT direction
    peak_limit_import_kw: float     = 110.0     # max. grid import  [kW]
    peak_export_toggle: bool        = True      # limit the EXPORT direction
    peak_limit_export_kw: float     = 110.0     # max. grid export  [kW]

    # ── No-battery REFERENCE behaviour (affects the yardstick, not the run) ──
    #   True  : the reference site sheds PV surplus whenever the export price is
    #           negative, because feeding in there is a pure loss. This is what
    #           an inverter under a market-indexed feed-in contract does, and it
    #           is a sign test on a published price, not a control strategy.
    #   False : the reference exports everything it physically can, at whatever
    #           price, including a negative one.
    #
    #   The flag moves the DENOMINATOR of every tenant saving. Setting it True
    #   lowers reported savings in negative-price hours and only there, which is
    #   the conservative direction: the battery is no longer credited with
    #   avoiding a loss the reference would never have taken.
    baseline_curtails_at_negative_price: bool = True

    _SC_MODES = ("epsilon", "price", "strict")

    def __post_init__(self):
        if self.sc_enforcement not in self._SC_MODES:
            raise ValueError(
                f"sc_enforcement must be one of {self._SC_MODES}, "
                f"got {self.sc_enforcement!r}")
        if self.sc_charge_incentive_eur_per_kwh < 0.0:
            raise ValueError("sc_charge_incentive_eur_per_kwh must be >= 0")
        if self.curtailment_cost_eur_per_kwh < 0.0:
            raise ValueError("curtailment_cost_eur_per_kwh must be >= 0")
        if (self.sc_enforcement == "price"
                and self.sc_charge_incentive_eur_per_kwh == 0.0
                and self.curtailment_cost_eur_per_kwh == 0.0):
            #   Fails loudly rather than silently degrading to no ordering at
            #   all: "price" with both weights at zero is strictly weaker than
            #   "epsilon", which at least breaks ties, and nothing in the
            #   results would reveal that the mode did nothing.
            raise ValueError(
                "sc_enforcement='price' needs at least one non-zero weight: "
                "set sc_charge_incentive_eur_per_kwh (orders storing before "
                "exporting) or curtailment_cost_eur_per_kwh (orders exporting "
                "before curtailing), otherwise use 'epsilon'.")

###############################################################################
# Net-metering policy (Dutch "salderingsregeling" and its successors)
#
#   Dutch terms used below, kept because they are the legal names:
#     salderen / salderingsregeling   net metering: exports are netted against
#                                     imports on the annual meter reading
#     energiebelasting                energy tax on electricity
#     kale leveringsprijs             bare supply price, i.e. the commodity
#                                     price excluding energy tax and VAT
#     terugleverkosten                feed-in charges a supplier levies on
#                                     exported kWh
#     Eerste Kamer                    the Dutch Senate

#   Energiebelasting (energy tax) on electricity, EUR/kWh EXCLUDING VAT. Bracketed by annual
#   offtake per connection, which matters here: a stairwell meter sits in the
#   first bracket, an aggregated building meter usually does not, and the
#   bracket sets how much of a retail kWh is tax — i.e. how much of it salderen
#   hands back and the end of salderen takes away.
ENERGY_TAX_2026_BRACKET_1 = 0.09161    # <= 10,000 kWh/a
ENERGY_TAX_2026_BRACKET_2 = 0.06671    # 10,001 - 50,000 kWh/a
ENERGY_TAX_2026_BRACKET_3 = 0.03735    # 50,001 - 10,000,000 kWh/a
ENERGY_TAX_2025_BRACKET_1 = 0.10154    # for reproducing a 2025 price basis
VAT_NL = 0.21


@dataclass
class NetMeteringPolicy:
    """
    The Dutch feed-in regime as a PRICE, derived rather than assumed.

    WHY DERIVED. Under a dual tariff the retail price is, for a small
    connection, commodity + energy tax, plus VAT on the sum — network charges
    are capacity-based and do not scale with the kWh. So

        kale leveringsprijs  =  price_all_in / (1 + vat)  -  energy_tax

    With price_high = 0.221 and the 2026 first bracket that is 0.0910 EUR/kWh:
    roughly HALF of a retail kWh is tax and VAT. That decomposition is the
    whole story of this policy question — salderen hands the tax back on every
    exported kWh, its successor does not — and it cannot be told with a single
    hard-coded feed-in number.

    THE THREE REGIMES, and they are not a glide path. The 2025-2031 percentage
    schedule belonged to a bill that failed in the Eerste Kamer; what passed on
    17 December 2024 is a clean break at 1 January 2027.

      "salderen"        until 31.12.2026. Export is netted against offtake on
                        the annual meter reading, so an exported kWh buys back
                        a full retail kWh including tax and VAT. Modelled as
                        export price = import price of the same register, less
                        a token spread (see netting_spread).

                        LIMITED TO ANNUAL OFFTAKE in the law, and that cap is
                        NOT yet in this class -- see netting_share below. For a
                        net exporter the regime here is still too generous.

      "minimum_floor"   1.1.2027 - 31.12.2029. A statutory minimum of
                        feedin_share_of_bare (0.50 by law) of the AGREED
                        SUPPLY PRICE excluding VAT and energy tax, i.e. of the
                        kale leveringsprijs above. Terugleverkosten stay legal
                        and are judged together with the compensation, so they
                        belong in the same number: subtract them and a 50 %
                        floor of ~5.5 ct arrives near zero, which is where the
                        market sat in 2026.

      "none"           from 2030, when the floor lapses, and for every
                        contract that was never inside the scheme. The export
                        price is whatever RetailConfiguration.feed_in says,
                        which is how the base case and the 0 / negative
                        scenarios already worked. Unchanged.

    NON-NEGATIVITY. The 2027-2029 compensation may not be negative -- an
    amendment, not a rounding convention. A negative export price is therefore
    only reachable under a DYNAMIC contract, not under the statutory regime,
    and allow_negative_compensation exists to be able to say so in a run rather
    than to be switched on casually.
    """

    #   "salderen" | "minimum_floor" | "none"
    regime: str = "none"

    # ── the decomposition ────────────────────────────────────────────────────
    energy_tax_eur_per_kwh: float = ENERGY_TAX_2026_BRACKET_1
    vat_rate: float               = VAT_NL

    # ── the 2027-2029 parameters ─────────────────────────────────────────────
    #   The statutory floor. Swept as the policy variable: 1.0 is "compensation
    #   equals the bare supply price", 0.5 the law, 0.0 no compensation at all.
    feedin_share_of_bare: float        = 0.50
    #   Terugleverkosten. The volumetric part changes the dispatch and belongs
    #   in the price; the fixed monthly part does NOT -- it is the same number
    #   whatever the battery does -- so it is carried for the bill and kept out
    #   of the optimisation on purpose.
    feed_in_cost_eur_per_kwh: float    = 0.0
    feed_in_cost_eur_per_month: float  = 0.0
    allow_negative_compensation: bool  = False
    #   One flat compensation rather than one per tariff register. Suppliers
    #   quote a single terugleververgoeding, and a register-split one would
    #   hand the optimiser a day/night export spread that does not exist and
    #   let it "arbitrage" the feed-in tariff. Derived from the time-weighted
    #   mean import price over the run.
    flat_compensation: bool            = True

    # ── the annual netting cap ───────────────────────────────────────────────
    #   Salderen nets only up to the connection's OWN annual offtake. Everything
    #   above it earns the ordinary compensation, so for a site that exports
    #   more than it takes off over the year the regime is worth much less than
    #   the retail price it appears to pay. The share that is actually netted is
    #
    #       sigma = min(1, annual offtake kWh / annual feed-in kWh)
    #
    #   read off the METERED no-battery flows over a FULL YEAR — not over a
    #   spring window, where a PV-heavy site looks like a far bigger exporter
    #   than it is over twelve months. The blended price
    #
    #       p_export = sigma * p_import + (1 - sigma) * p_compensation
    #
    #   is exact in annual expectation and linear, so it costs the solver
    #   nothing.
    #
    #   sigma = 1 (the default) is the right value for any site that is a net
    #   CONSUMER over the year: it nets everything it exports and the cap never
    #   binds. It is decidedly wrong for a net exporter, and structurally wrong
    #   for a site with no offtake at all, where sigma is 0 and salderen is
    #   worth nothing whatsoever.
    #
    #   netting_share            fleet default. None = 1.0.
    #   netting_share_by_site    per-site overrides, keyed by EnergySystem.name.
    #                            Takes precedence over the default.
    netting_share: float | None = None
    netting_share_by_site: dict | None = None

    # ── numerical ────────────────────────────────────────────────────────────
    #   See RetailConfiguration.net_metering_spread: an exactly equal price
    #   pair leaves the household import/export legs undetermined.
    netting_spread: float = 1e-4

    _REGIMES = ("salderen", "minimum_floor", "none")

    def __post_init__(self):
        reg = str(self.regime).lower()
        if reg not in self._REGIMES:
            raise ValueError(
                f"NetMeteringPolicy.regime must be one of {self._REGIMES}, "
                f"got {self.regime!r}.")
        self.regime = reg
        if not 0.0 <= float(self.feedin_share_of_bare) <= 1.0:
            raise ValueError(
                "NetMeteringPolicy.feedin_share_of_bare is a share of the bare "
                f"supply price and must lie in [0, 1], got "
                f"{self.feedin_share_of_bare}.")
        if float(self.netting_spread) < 0.0:
            raise ValueError("NetMeteringPolicy.netting_spread must be >= 0.")
        if self.netting_share is not None and not 0.0 <= float(self.netting_share) <= 1.0:
            raise ValueError(
                "NetMeteringPolicy.netting_share is min(1, offtake/export) and "
                f"must lie in [0, 1], got {self.netting_share}.")
        for _n, _s in (self.netting_share_by_site or {}).items():
            if not 0.0 <= float(_s) <= 1.0:
                raise ValueError(
                    f"NetMeteringPolicy.netting_share_by_site[{_n!r}] = {_s} is "
                    f"outside [0, 1]. It is min(1, offtake/feed-in).")

    # ── derivation ───────────────────────────────────────────────────────────
    def bare_tariff(self, price_all_in):
        """Kale leveringsprijs from an all-in retail price, excl. VAT."""
        bare = np.asarray(price_all_in, dtype=float) / (1.0 + self.vat_rate) \
               - self.energy_tax_eur_per_kwh
        if np.any(bare < 0.0):
            #   A retail price below tax + VAT is not a tariff, it is a wrong
            #   tax bracket or a price entered excluding VAT. Loud, because the
            #   resulting export price would silently be negative.
            raise ValueError(
                "NetMeteringPolicy: the derived bare supply price is negative "
                f"(min {float(np.min(bare)):.4f} EUR/kWh). Check the energy-tax "
                f"bracket ({self.energy_tax_eur_per_kwh} EUR/kWh) against the "
                f"all-in price; a building meter is not in bracket 1.")
        return bare

    def compensation(self, price_import):
        """
        The terugleververgoeding as a series, all-in (VAT included, so it is
        comparable with the import price and with feed_in).
        """
        pi = np.asarray(price_import, dtype=float)
        bare = self.bare_tariff(pi)
        if self.flat_compensation:
            bare = np.full_like(bare, float(np.mean(bare)))
        comp = (self.feedin_share_of_bare * bare * (1.0 + self.vat_rate)
                - self.feed_in_cost_eur_per_kwh)
        if not self.allow_negative_compensation:
            comp = np.maximum(comp, 0.0)
        return comp

    def share_for(self, site_name=None) -> float:
        """
        The netting share that applies to one site: the per-site override if
        there is one, otherwise the fleet default, otherwise 1.0 (full
        netting, which is correct for any net consumer and is what every run
        before this layer assumed for everybody).
        """
        by_site = self.netting_share_by_site or {}
        if site_name is not None and site_name in by_site:
            s = float(by_site[site_name])
        elif self.netting_share is not None:
            s = float(self.netting_share)
        else:
            return 1.0
        if not 0.0 <= s <= 1.0:
            raise ValueError(
                f"NetMeteringPolicy: netting share for {site_name!r} is "
                f"{s}, outside [0, 1]. It is min(1, offtake/feed-in).")
        return s

    def export_price(self, price_import, feed_in_fallback=0.0, site_name=None):
        """
        The export price series this regime implies for one site, all-in.

        `site_name` selects the netting share; left at None the fleet default
        applies, which keeps every call site that does not know about sites
        working unchanged.
        """
        pi = np.asarray(price_import, dtype=float)
        if self.regime == "salderen":
            p_exp = pi - self.netting_spread
        elif self.regime == "minimum_floor":
            p_exp = self.compensation(pi)
        else:
            return np.full_like(pi, float(feed_in_fallback))
        s = self.share_for(site_name)
        if s < 1.0:
            #   Blend to the annual netting cap. Under "minimum_floor" the two
            #   legs are identical and the blend is a no-op, which is correct:
            #   there is no netting left to be capped.
            p_exp = s * p_exp + (1.0 - s) * self.compensation(pi)
        return p_exp

    def describe(self, price_import) -> str:
        """One line for the run header, so a report states its own policy."""
        pi = np.asarray(price_import, dtype=float)
        pe = self.export_price(pi)
        bare = float(np.mean(self.bare_tariff(pi)))
        return (f"net metering: {self.regime} | import "
                f"{float(np.mean(pi)):.4f} | export {float(np.mean(pe)):.4f} "
                f"| bare {bare:.4f} | tax {self.energy_tax_eur_per_kwh:.5f} "
                f"| share {self.feedin_share_of_bare:.2f} "
                f"| terugleverkosten {self.feed_in_cost_eur_per_kwh:.4f} "
                f"EUR/kWh"
                + (f" | sigma(fleet) {self.netting_share:.3f}"
                   if self.netting_share is not None else "")
                + (f" | sigma per site: "
                   + ", ".join(f"{k}={float(v):.3f}"
                               for k, v in self.netting_share_by_site.items())
                   if self.netting_share_by_site else ""))

    # ── the policy scenarios used in the thesis ──────────────────────────────
    @classmethod
    def salderen_2026(cls, **kw):
        """S0 — the regime in force until 31.12.2026."""
        return cls(regime="salderen", **kw)

    #   NOTE: S1 and S2 decompose the retail price with vat_rate = 0 and the
    #   2025 first-bracket energy tax, i.e. they treat price_high / price_low
    #   as prices EXCLUDING VAT on a 2025 tax basis. The class defaults (and
    #   the worked example in the class docstring) use 21 % VAT and the 2026
    #   bracket instead. Pass vat_rate / energy_tax_eur_per_kwh explicitly to
    #   change the basis.
    @classmethod
    def floor_2027(cls, vat_rate=0.0,
               energy_tax_eur_per_kwh=ENERGY_TAX_2025_BRACKET_1, **kw):
        """S1 — 2027-2029, statutory minimum only, no terugleverkosten."""
        return cls(regime="minimum_floor", feedin_share_of_bare=0.50,
               vat_rate=vat_rate,
               energy_tax_eur_per_kwh=energy_tax_eur_per_kwh, **kw)

    @classmethod
    def market_2027(cls, feed_in_cost_eur_per_kwh=0.04, vat_rate=0.0,
                    energy_tax_eur_per_kwh=ENERGY_TAX_2025_BRACKET_1, **kw):
        """
        S2 — 2027-2029 as the market actually priced it: the 50 % floor minus
        terugleverkosten, which in 2026 left a net compensation of roughly
        0.2 to 2.5 ct/kWh.
        """
        return cls(regime="minimum_floor", feedin_share_of_bare=0.50,
                   feed_in_cost_eur_per_kwh=feed_in_cost_eur_per_kwh,
                   vat_rate=vat_rate,
                   energy_tax_eur_per_kwh=energy_tax_eur_per_kwh, **kw)

    @classmethod
    def post_2030(cls, **kw):
        """
        S3 — the floor lapses on 1.1.2030 and the compensation is whatever the
        supplier offers. Modelled as the flat RetailConfiguration.feed_in, so
        the existing 0 and negative scenarios ARE this regime.
        """
        return cls(regime="none", **kw)


###############################################################################
@dataclass
class RetailConfiguration:
    """Retail options: - dual_tariff
                       - dynamic_tariff
    """
    
    scenario: str | None = None 
    
    # dual-tariff parameters
    price_high: float    = 0.221          # €/kWh at day-hours
    price_low : float    = 0.198          # €/kWh at night-hours
    feed_in   : float    = 0.0            # €/kWh flat feed-in tariff
    high_start: int      = 7              # high tariff from this hour (incl.)
    low_start : int      = 23             # low tariff from this hour (incl.)

    # Net metering (salderingsregeling), dual_tariff only
    #   False : export is settled at the flat feed_in above. This is the
    #           post-2027 regime and covers the 0 and negative feed-in
    #           scenarios (base case, F1, F2) unchanged.
    #   True  : export is settled at the IMPORT price of the same register
    #           (price_high in high hours, price_low otherwise), and feed_in
    #           is ignored. This is the 2025 regime: energiebelasting is
    #           levied on the annual NET volume, so an exported kWh buys back
    #           a full retail kWh including tax.
    #
    #   Simplification: exact only for a site that stays a net importer over
    #   the year. A net exporter (a large-PV site, a PV-only site) pays no
    #   energy tax on the margin, so its absolute baseline is overstated by
    #   the tax; import and export stay equal, so dispatch is unaffected.
    net_metering: bool   = False

    #   Token spread subtracted from the export leg under net metering.
    #
    #   WHY IT EXISTS. The house balance fixes only the DIFFERENCE of the two
    #   household legs (optimizer.py, constraint 3a):
    #
    #       p_house_imp - p_house_exp = (load - PV) + p_in_local - p_out_local
    #
    #   Nothing forbids both legs being positive at once; that they are not is
    #   an ECONOMIC result, not a constraint — as long as price_import >
    #   price_export, adding the same amount to both legs strictly costs money
    #   and the optimum sets one of them to zero. Under salderen the two prices
    #   are exactly equal, the wash becomes exactly free, and the optimum is a
    #   whole family of solutions. The solver then returns an arbitrary member
    #   of it: observed at up to 138 kW of simultaneous import and export on a
    #   24.15 kW connection, i.e. 42x the site's own PV generation looping
    #   through the meter in both directions at once. Every NET figure stays
    #   correct (the ledger only ever sees the difference); every GROSS figure —
    #   SCR, SSR, PV exported, house import, peak-violation counts — becomes
    #   meaningless.
    #
    #   A token spread restores strict preference for one direction per step
    #   without moving the economics: at 1e-4 EUR/kWh a site exporting
    #   3,300 kWh over the run loses 0.33 EUR. It is also not unphysical — no
    #   supplier settles both directions at an identical rate, and from 2027 the
    #   spread is large and real anyway.
    #
    #   This is ONE of two independent guards. The other is in optimizer.py,
    #   which re-derives the household pair from its net before any result
    #   leaves the solver, so the reporting layer no longer depends on the
    #   solver having picked a sensible vertex. Keep both: the spread keeps the
    #   SOLVER honest, the re-derivation keeps the REPORT honest.
    #
    #   Set to 0.0 only to reproduce the exactly-equal pair of earlier runs.
    net_metering_spread: float = 1e-4     # EUR/kWh

    #   The policy layer. When set it REPLACES both net_metering and feed_in as
    #   the source of the export price, and the export price is then derived
    #   from the tariff decomposition rather than assumed — which is what makes
    #   a sensitivity on the policy parameters (the 50 % share, the energy-tax
    #   bracket, the terugleverkosten) possible at all.
    #
    #   Left at None, nothing changes: net_metering picks salderen and feed_in
    #   picks the flat tariff, exactly as before. Every existing scenario,
    #   snapshot and regression fixture therefore still reproduces.
    #
    #       policy = NetMeteringPolicy.salderen_2026()   # S0, until 2026
    #       policy = NetMeteringPolicy.floor_2027()      # S1, statutory floor
    #       policy = NetMeteringPolicy.market_2027()     # S2, floor minus costs
    #       policy = None, feed_in = 0.0                 # S3, post-2030 / base
    policy: "NetMeteringPolicy | None" = None
    
    # dynamic-tariff parameters
    markup_buy: float    = 0.15           # €/kWh added to DAM
    markdown_sell: float = 0.02           # €/kWh subtracted from DAM for sell
    sell_floor: float    = 0.00           # €/kWh sell floor (0 = forbid negative)

    def __post_init__(self):
        if self.net_metering and self.scenario != "dual_tariff":
            #   Fails loudly: under dynamic_tariff the flag would otherwise be
            #   silently ignored and the run labelled as something it is not.
            raise ValueError(
                "net_metering=True is only defined for scenario='dual_tariff', "
                f"got scenario={self.scenario!r}.")
        spread = float(self.net_metering_spread)
        if spread < 0.0:
            #   A negative spread would pay MORE for export than import costs
            #   and make the wash profitable rather than merely free — the same
            #   degeneracy, now with an unbounded incentive behind it.
            raise ValueError(
                "RetailConfiguration.net_metering_spread must be >= 0, got "
                f"{spread}. It is a tie-breaker, not a tariff component.")
        if self.net_metering and spread > 1e-3:
            #   Above ~0.1 ct/kWh the tie-breaker starts to be a price change:
            #   it is no longer salderen that is being modelled. Warned, not
            #   raised, because a deliberate sensitivity run may want it.
            print(f"  ! RetailConfiguration: net_metering_spread={spread:.5f} "
                  f"EUR/kWh is large for a tie-breaker; at this size it is a "
                  f"tariff assumption and should be reported as one.")
        self.net_metering_spread = spread
        if self.policy is not None:
            if self.scenario != "dual_tariff":
                #   Same argument as for net_metering: under dynamic_tariff the
                #   export price comes from the DAM and the policy would be
                #   silently ignored, labelling the run as something it is not.
                raise ValueError(
                    "RetailConfiguration.policy is only defined for "
                    f"scenario='dual_tariff', got scenario={self.scenario!r}.")
            if self.net_metering and self.policy.regime != "salderen":
                #   Two switches disagreeing about the same thing. The policy
                #   wins in retail_prices, so a silent contradiction here would
                #   produce a run whose label and whose prices differ.
                raise ValueError(
                    "RetailConfiguration: net_metering=True contradicts "
                    f"policy.regime={self.policy.regime!r}. Set net_metering="
                    "False and let the policy decide, or use regime="
                    "'salderen'.")
            #   One spread, not two. The policy carries its own so it can be
            #   used standalone; here the RetailConfiguration value is the one
            #   the run is configured with.
            self.policy.netting_spread = spread

###############################################################################
# Market Parameter

@dataclass
class DayAheadMarketConfiguration:
    '''Day-Ahead-Market'''

    toggle: bool                    = True      # Turn on/off Day-Ahead-Market
    #   0.1 MW is the exchange's volume step for orders, NOT a balancing-market
    #   threshold. The positions are held in the portfolio of a balance
    #   responsible party (BRP); see the reserve-providing-group note in
    #   FCRConfiguration for FCR and aFRR.
    # semicontinuous floor computational far cheaper (volume_tick_mw = 0)
    volume_tick_mw: float           = 0.1       # grid resolution [MW]; 0 = off
    min_bid_mw: float               = 0.1       # semicontinuous floor [MW]
    product_length_h: float         = 0.25      # 15-minute products [h]

@dataclass
class IntradayConfiguration:
    '''Intraday-Market'''

    toggle: bool                    = True      # Turn on/off Intraday-Market
    #   0.1 MW is the exchange's volume step for orders, NOT a balancing-market
    #   threshold. The positions are held in the portfolio of a balance
    #   responsible party (BRP).
    # semicontinuous floor computational far cheaper (volume_tick_mw = 0)
    volume_tick_mw: float           = 0.1       # grid resolution [MW]; 0 = off
    min_bid_mw: float               = 0.1       # semicontinuous floor [MW]
    product_length_h: float         = 0.25      # 15-minute products [h]
    gate_closure_h: float | None    = None      # Gate Closure

     

@dataclass
class FCRConfiguration:
    '''Frequency Containment Reserve'''

    toggle: bool                    = True      # Turn on/off FCR-Market

    # ── HOW the aggregate offer is split over the fleet ──────────────────────
    #   The offer that leaves the fleet (p_fcr_agg_block[b]) is the same in
    #   both modes; what differs is WHO backs it and who therefore has to obey
    #   the FCR SoC window and the market exclusivity.
    #
    #   "free"  : p_fcr_site[i, b] is a FREE decision variable summing to the
    #             aggregate, with its own per-site gate z_fcr_site[i, b]. Only
    #             the units that actually reserve are held in the FCR SoC band
    #             and locked out of DAM/IDM/aFRR; the rest keep trading. This
    #             is the two-level VPP -> BSP view: the fleet owes the BSP a
    #             number of kW and picks internally which cabinet supplies them.
    #
    #   "share" : p_fcr_site,i = s_i^dis * p_fcr_agg_block[b] with the fixed
    #             capacity-proportional share, gated by the fleet-wide
    #             z_fcr_block[b] (the legacy formulation). ANY FCR offer then
    #             drags EVERY system into the FCR SoC band and out of DAM/IDM
    #             for the whole 4 h block. Cheaper in binaries (one per block
    #             instead of n_bat per block), but structurally pessimistic —
    #             keep it for regression runs and A/B comparisons.
    allocation_mode: str            = "free"    # "free" | "share"

    #   The lot the VPP must serve towards its counterparty.
    #   0.1 MW is the minimum size of a RESERVE-PROVIDING GROUP prequalified
    #   behind an existing BSP, NOT the auction's minimum bid. The FCR and aFRR
    #   auctions require bids of at least 1 MW; that minimum is met by the BSP
    #   that submits the bid, with its whole portfolio. The fleet is modelled
    #   as one such group: it must clear 0.1 MW itself, and its volume is
    #   expressed in 0.1 MW steps (the prequalification granularity).
    #
    #   0.10 = the fleet aggregates internally and hands its BSP whole
    #          0.10 MW lots (the contracted case).
    #   1.0  = bidding directly into the TenneT auction.
    #   0.0  = no lot at all; the BSP absorbs any remainder. Cheapest for the
    #          solver, but no longer a contracted aggregation.
    min_bid_mw: float               = 0.1       # reserve-providing group [MW]
    symmetric: bool                 = True      # Up/Down Regulation (one bid var)
    fcr_activation: float           = 0.25      # 25% troughput of FCR bid

    # ── SoC Window for FCR participation ─────────────────────────────────────
    #   Two modes, selectable via soc_window_mode:
    #     "fixed"          : the legacy fixed band [soc_fcr_min, soc_fcr_max].
    #     "tennet_formula" : soc_min = P·Δt_FAT / C , soc_max = 1 − soc_min
    soc_window_mode: str            = "fixed"   # "fixed" | "tennet_formula"

    # "fixed" mode parameters
    soc_fcr_min: float              = 0.30      # Lower Limit for FCR [%]
    soc_fcr_max: float              = 0.70      # Upper Limit for FCR [%]

    # "tennet_formula" mode parameter
    dt_fat_h: float                 = 1.0 / 12.0   # 5 min = 1/12 h = Δt_FAT

    # ── FCR exclusivity during active FCR block───────────────────────────────
    #
    #   True  (STRICT)  : NO dispatch activity at all is permitted 
    #                     — local self-consumption + peak shaving + DAM + IDM +
    #                     aFRR-energy
    #
    #   False (MARKET)  : only MARKET dispatch is blocked:
    #                     DAM + IDM + aFRR-energy
    exclusivity_hard: bool        = False

    # ── Granularity of the AGGREGATE offer (Rule "0.10 MW steps") ────────────
    #   Applies to the offer that leaves the fleet, and only when
    #   min_bid_mw == 0. With a lot in force the lot already discretises the
    #   offer and this flag is a no-op.
    #
    #   NOTE  This used to impose the 0.10 MW grid on each SITE, which is not a
    #   market rule: granularity is a property of the BSP contract, not of an
    #   individual cabinet. Its max(1, ...) floor also handed every ZEBRA
    #   cabinet a full 100 kW step it cannot physically sustain, while the SoC
    #   rules went on using the fixed shares — so the two allocations described
    #   different splits and never agreed. The internal split is governed by
    #   allocation_mode above (p_fcr_site in optimizer.py); granularity here
    #   always refers to the AGGREGATE offer, in both modes.
    enforce_allocation_granularity: bool = False
    allocation_step_mw: float            = 0.10   # allocation resolution [MW]

    # ── Symmetry-breaking on the per-site FCR gate (OFF by default) ──────────
    #   Orders z_fcr_site within groups of identical hardware. ONLY valid if
    #   those units are interchangeable in every respect, INCLUDING their PV
    #   and load profiles. Cabinets sharing a model but sitting under different
    #   rooftops are not, and the cut would remove valid optima. For a
    #   heterogeneous fleet set Gurobi's Symmetry=2 instead.
    #   No-op in allocation_mode = "share" (there is no per-site gate there).
    break_site_symmetry: bool            = False

    def __post_init__(self) -> None:
        mode = str(self.allocation_mode).lower()
        if mode not in ("free", "share"):
            raise ValueError(
                f"FCRConfiguration.allocation_mode must be 'free' or 'share', "
                f"got {self.allocation_mode!r}")
        self.allocation_mode = mode
        if str(self.soc_window_mode).lower() not in ("fixed", "tennet_formula"):
            raise ValueError(
                f"FCRConfiguration.soc_window_mode must be 'fixed' or "
                f"'tennet_formula', got {self.soc_window_mode!r}")


@dataclass
class aFRRConfiguration:
    '''Automatic Frequency Restoration Reserve'''

    toggle: bool                    = True      # Turn on/off aFRR-Market

    # ── Minimum sizes [MW] ───────────────────────────────────────────────────
    #   As for FCR: 0.1 MW is the minimum size of a reserve-providing group
    #   behind an existing BSP, not the auction's minimum bid of 1 MW, which
    #   the BSP meets with its whole portfolio. 0 = no group threshold.
    min_bid_cap_mw: float           = 0.1       # group threshold capacity [MW]
    min_bid_ene_mw: float | None    = 0.1       # group threshold energy   [MW]

    capacity_price_euro_per_mw: float = 3.0     # Capacity Price         [€/MW]

    # ── aFRR sub-mode toggles ─────────────────────────────────────────────────
    energy_toggle: bool             = True     # for voluntary aFRR energy bids
    capacity_toggle: bool           = False    # APFAS capacity contract
                                               # + contracted aFRR energy bids

    # ── HOW the CAPACITY reservation is split over the fleet ─────────────────
    #   Applies only to the capacity (reservation) sub-product. aFRR ENERGY is
    #   always freely allocated, like DAM and IDM — a voluntary energy bid
    #   carries no unit-level promise, so that split is not configurable.
    #
    #   "share" : p_afrr_cap_up,i(t) = s_i^dis * p_afrr_up_block[b] and
    #             p_afrr_cap_down,i(t) = s_i^ch * p_afrr_down_block[b] with the
    #             fixed capacity-proportional shares (the legacy formulation).
    #             A reservation is read as a promise about a NAMED unit, so the
    #             split is a substitution and no per-site variable exists.
    #             Note the side effect: through the direction coupling b_dir,
    #             any up-reservation puts EVERY site into discharge mode for
    #             that ISP, and any down-reservation every site into charge
    #             mode — so up and down can never be reserved in the same step.
    #
    #   "free"  : p_afrr_cap_up_site[i, b] / p_afrr_cap_down_site[i, b] are
    #             free per-battery variables summing to the block offer, each
    #             bounded by that unit's own rating. The fleet owes the TSO/BSP
    #             a block MW and decides internally which cabinet carries it,
    #             so one unit can back the up-reservation while another backs
    #             the down-reservation in the same ISP. Continuous only — no
    #             extra binaries — because the aFRR reservation has no SoC
    #             window and no exclusivity of its own.
    #
    #   The obligation floor (delivered >= reserved on activation) stays
    #   PER SITE in both modes; only the reserved quantity it refers to changes.
    capacity_allocation_mode: str   = "free"  # "free" | "share"

    def __post_init__(self) -> None:
        mode = str(self.capacity_allocation_mode).lower()
        if mode not in ("free", "share"):
            raise ValueError(
                f"aFRRConfiguration.capacity_allocation_mode must be 'free' or "
                f"'share', got {self.capacity_allocation_mode!r}")
        self.capacity_allocation_mode = mode

@dataclass
class ImbalanceConfiguration:
    """
    Passive imbalance — DELIBERATE deviation from the E-programme.

    Structurally unlike every other market in this model: there is no bid and
    no clearing. TenneT settles a BRP's open position per ISP against two
    published prices, and the four regulation states decide whether those two
    prices are equal (RS 0, +1, -1) or differ (RS 2).

        RS +1  TenneT regulated UP only    -> system SHORT
               helping = inject more       -> BRP surplus, paid Price Surplus
        RS -1  TenneT regulated DOWN only  -> system LONG
               helping = withdraw more     -> BRP shortage, at Price Shortage
        RS  0  no activation               -> mid-price, no system need
        RS  2  both directions within ISP  -> dual pricing, no helpful direction

    THE NOMINATION ASSUMPTION, stated once so it is not buried in the code:
    the E-programme is the site's position WITHOUT any battery action, and the
    BRP nominates it exactly. Every deviation the model settles is therefore
    deliberate. There is no involuntary imbalance from forecast error in this
    formulation, by construction rather than by omission.

    PV curtailment is deliberately NOT part of the settled position. Shedding
    PV does move the site away from that nomination, but curtailment is also
    forced by the connection limit, and folding it into a position that the
    regulation-state gate can block would let a price rule veto a physically
    required action. Named as a scope limitation instead.
    """

    #   On by default, as in the thesis base case. Switching it off changes
    #   every market result, so compare runs only at the same setting.
    toggle: bool                    = True

    #   Imbalance settles at BRP level. Without a supply contract that passes
    #   the exposure through to the housing association, this revenue is
    #   unreachable no matter what the battery can do. False returns 0.0 and
    #   adds nothing to the model — the contractual barrier as a switch rather
    #   than as a sentence in the limitations chapter.
    pass_through_contract: bool     = True

    #   "system_aligned"  only the direction that REDUCES system imbalance, and
    #                     no deliberate position at all in RS 0 or RS 2. This is
    #                     passive balancing as the Dutch incentive scheme
    #                     intends it, and it excludes the dual-priced ISPs by
    #                     RULE rather than by perfect foresight.
    #   "avoid_rs2"       both directions free, RS 2 still blocked.
    #   "free"            no gate. Pure price-taker upper bound; the optimiser
    #                     will dodge RS 2 only because it can see the prices.
    rs_policy: str                  = "system_aligned"

    #   Risk limit on the deliberately open position [MW]. 0 = no limit.
    #   A BRP caps this in practice; it is also the honest answer to "what if
    #   the whole fleet leans on one ISP".
    max_open_position_mw: float     = 0.0

    _RS_POLICIES = ("system_aligned", "avoid_rs2", "free")

    def __post_init__(self):
        if self.rs_policy not in self._RS_POLICIES:
            raise ValueError(
                f"imbalance.rs_policy must be one of {self._RS_POLICIES}, "
                f"got {self.rs_policy!r}")
        if self.max_open_position_mw < 0.0:
            raise ValueError("imbalance.max_open_position_mw must be >= 0")


@dataclass
class MarketConfiguration:
    '''Container for all Market Configurations'''

    # ── Master switch: market participation on/off ───────────────────────────
    #   "no market revenue in objective" is NOT the same as "no market participation"
    enabled: bool                   = True

    day_ahead: DayAheadMarketConfiguration = field(default_factory=DayAheadMarketConfiguration)
    intraday: IntradayConfiguration = field(default_factory=IntradayConfiguration)
    imbalance: ImbalanceConfiguration = field(default_factory=ImbalanceConfiguration)
    fcr: FCRConfiguration           = field(default_factory=FCRConfiguration)
    afrr: aFRRConfiguration         = field(default_factory=aFRRConfiguration)


###############################################################################
# Objective formulation

@dataclass
class ObjectiveConfiguration:
    """
    How the local and market objectives are combined:
    
    ONE LEDGER
    ---------------
    mode = "cooperative"
        min  household_cost + peak_penalty + degradation − market_revenue
        The housing association is ONE entity: tenant cost and market revenue
        net into a single ledger, both at full weight. This is the base case.
    
    SENSIBILITY
    ---------------
    mode = "epsilon"
        min  household_cost + peak_penalty + degradation
        s.t. market_revenue ≥ epsilon_market_eur
        Market revenue leaves the objective and becomes a floor. Sweep the floor
        upward to trace the Pareto front; every point returned is Pareto-optimal,
        including the ones a weighted sum can never reach.

        UNITS AND SCOPE — read carefully: epsilon is € of net market revenue per
        rolling-horizon window, not per year and not per run but PER WINDOW.
        the same floor is demanded of every window regardless of whether that
        window's prices make it cheap or expensive to earn.

        INFEASIBILITY IS INFORMATION: a floor above what the fleet can physically
        earn in a window makes that window infeasible. That locates the right
        endpoint of the front — the last feasible epsilon is the fleet's maximum
        achievable market revenue under this configuration.

    TWO LEDGERS
    ---------------
    The two modes below work on an explicit split of the same costs by who bears
    them, computed in optimizer.py:

        LOCAL (tenants)   = baseline_cost − household_cost − peak_penalty − deg_local
        MARKET (operator) = market_revenue − deg_market

    mode = "share"
        max  t   s.t.   L ≥ tenant_share·t ,   M ≥ (1−tenant_share)·t

        The percentage lever. tenant_share = 0.8 means the tenants get 80 % of
        the total benefit and the housing association 20 %

        Difference to ε-constraint: the split produced cannot be predicted;
                                    here the split is the input.

        Like epsilon, the share is enforced PER WINDOW. 

    mode = "lexicographic"
        stage 1:  the same window with the market pinned off  →  L*
        stage 2:  max M   s.t.   L ≥ L* − delta

        Tenants first, operator second: every building first extracts everything
        it can from its own PV and battery, and the VPP then earns whatever
        flexibility is genuinely left over. It is the mirror of epsilon — that
        one floors M and optimises L, this floors L and optimises M

        delta is the concession allowed against the pure-local optimum, as a
        FRACTION of L* (0.02 = the tenants may end up 2 % worse off than they
        would have been alone, in exchange for market revenue).
    """

    mode: str = "cooperative" # "cooperative"|"epsilon"|"share"|"lexicographic"
    epsilon_market_eur: float | None = None   # € NET market revenue per window

    # 0.8 = 80 % tenants / 20 % housing association.
    tenant_share: float = 0.5

    # 0.0 = the tenants must not be worse off at all. 0.02 = 2 % worse
    lexicographic_delta: float = 0.0

    #   Numerical slack added to the stage-1 floor on top of delta
    lexicographic_numeric_slack: float = 1e-4

    # ── WHERE the reference L* comes from ────────────────────────────────────
    #   "window"  (default, legacy)
    #       Each window runs its own market-off stage 1 from the state the
    #       MARKET run left, and that window's committed-prefix ledger is the
    #       reference. The guarantee it produces is per window and re-based
    #       every window: "not worse than local-only FROM HERE".
    #
    #       The catch: market dispatch changes the state handed to the next
    #       window, so the reference itself moves with it. Summed over a run,
    #       the tenants can end up far below what a pure `markets = 0` run
    #       would have delivered while every single window reports its floor
    #       as satisfied. The per-window guarantee is real; it just does not
    #       compose into a run-level one.
    #
    #   "run"
    #       ONE market-off rolling-horizon pass is executed first, from the
    #       same initial state and with the same horizon/commitment, and its
    #       per-window committed-prefix ledgers become a FIXED reference
    #       series. The delta run is then held against that series, so
    #       delta = 0 means "the tenants end up no worse than in the
    #       `markets = 0` run" — a statement about the whole run.
    #
    #       Costs one extra pass over the horizon. The reference pass is the
    #       cheap pure-local MILP, so it is far less than doubling the runtime.
    #
    #       NOT free of assumptions: the reference trajectory and the delta
    #       trajectory diverge in SoC after the first window, so a window's
    #       reference value can become unreachable from where the delta run
    #       actually is. See lexicographic_carryover and the shortfall
    #       diagnostic the orchestrator prints.
    lexicographic_reference: str = "window"   # "window" | "run"

    # ── Whether tenant surplus carries forward across windows ────────────────
    #   False : each window must meet its own floor on its own.
    #   True  : the floor is applied to the RUNNING TOTAL — surplus earned in
    #           earlier windows offsets a later shortfall, so the guarantee
    #           binds over the run rather than window by window. This is the
    #           form that actually matches "no worse over the whole run", and
    #           it is what makes reference="run" robust: without it, a single
    #           window whose reference is unreachable forces a relaxation.
    #
    #           It is strictly weaker per window and strictly more faithful per
    #           run. State which one the reported figure used.
    lexicographic_carryover: bool = False

    # ── Terminal SoC coupling to the reference trajectory ────────────────────
    #   THE GAP THIS CLOSES
    #   The value floor binds PER WINDOW; the reference it is held against is
    #   computed over the WHOLE RUN. A market sale in window 7 violates no floor
    #   in window 7, but it removes the stored energy that window 9's reference
    #   value assumed was there. The guarantee is myopic, the claim is not —
    #   which is why a delta of 0.0 still produced a run-level concession and
    #   why the last windows of a run were the ones that turned infeasible.
    #
    #   THE FIX
    #   Carry the STATE across the boundary, not just the value: at the end of
    #   every committed prefix, each battery must hold at least as much energy
    #   as it held at the same point in the market-off reference run.
    #
    #       E_soc[i, commit] >= E_soc_ref[i, commit]
    #
    #   Per battery, never fleet-aggregate: an aggregate lets a utility-scale
    #   battery's charge stand in for a residential cabinet's, which is exactly the
    #   substitution the tenant guarantee has to forbid.
    #
    #   WHY IT DOES NOT SIMPLY MAKE WINDOWS INFEASIBLE
    #   The reference trajectory itself satisfies the constraint, and the main
    #   run enters each window at or above the reference's entry state (by
    #   induction from window 1, where the two start identically). Reaching a
    #   floor from a higher starting point is easier, not harder. The fallback
    #   ladder stays in place as a safety net, and a window that has to release
    #   the coupling is counted and reported rather than absorbed.
    #
    #   COST: this is a real restriction on trading and it WILL lower market
    #   revenue. That is the price of the guarantee, and reporting the two
    #   figures side by side is the point of the exercise.
    #
    #   Requires lexicographic_reference = "run"; there is no cross-window claim
    #   to protect when the reference is re-based every window.
    lexicographic_soc_coupling: bool = False

    #   Relative tolerance on the terminal floor, as a fraction of nameplate.
    #   The reference value comes out of a MIP that stopped at a gap, so a bit
    #   of slack keeps a rounding difference from being read as a violation.
    lexicographic_soc_tolerance: float = 1e-4

    # ── WHAT the tenant ledger (and therefore the guarantee) measures ────────
    #   "bill"         (default)
    #       L = electricity bill saving of the tenants (baseline bill − bill
    #       with battery). M = gross market revenue. Battery wear is a pure
    #       STEERING term: it stays in every objective at full weight, so the
    #       dispatch is still wear-aware, but it enters neither ledger, neither
    #       report total nor the lexicographic floor. delta = 0 then means
    #       "the tenants' bill is no higher than in the markets = 0 run", and
    #       delta > 0 is a concession in € of that bill saving.
    #
    #   "net_of_wear"  (legacy, thesis)
    #       L = bill saving − wear on local throughput (plus the peak penalty
    #       inside the floor), M = market revenue − residual wear. The floor can
    #       then be held by dropping local kWh whose saving is no larger than
    #       their wear rate, so the bill may rise while L stays constant. Kept
    #       only to reproduce thesis results and regression snapshots.
    tenant_ledger_basis: str = "bill"   # "bill" | "net_of_wear"

    # ── WHO the lexicographic guarantee protects ─────────────────────────────
    #   "fleet"  one floor on the SUM over all sites. Tenant value may move
    #            between buildings as long as the total holds, so single
    #            communities can end up below their markets = 0 saving.
    #   "site"   one floor PER SITE with a local ledger: every tenant community
    #            keeps (1 − delta) of its own markets = 0 value. Carryover and
    #            delta apply per site. Pure-market batteries have no ledger and
    #            no floor; PV-only sites are held to their (usually negative,
    #            standby-driven) reference, i.e. the market may not make their
    #            common-area electricity more expensive.
    lexicographic_floor_scope: str = "fleet"   # "fleet" | "site"

    def __post_init__(self) -> None:
        basis = str(self.tenant_ledger_basis).lower()
        if basis not in ("bill", "net_of_wear"):
            raise ValueError(
                f"ObjectiveConfiguration.tenant_ledger_basis must be 'bill' or "
                f"'net_of_wear', got {self.tenant_ledger_basis!r}")
        self.tenant_ledger_basis = basis
        scope = str(self.lexicographic_floor_scope).lower()
        if scope not in ("fleet", "site"):
            raise ValueError(
                f"ObjectiveConfiguration.lexicographic_floor_scope must be "
                f"'fleet' or 'site', got {self.lexicographic_floor_scope!r}")
        self.lexicographic_floor_scope = scope
        ref = str(self.lexicographic_reference).lower()
        if ref not in ("window", "run"):
            raise ValueError(
                f"ObjectiveConfiguration.lexicographic_reference must be "
                f"'window' or 'run', got {self.lexicographic_reference!r}")
        self.lexicographic_reference = ref
        if self.lexicographic_soc_coupling and ref != "run":
            raise ValueError(
                "lexicographic_soc_coupling needs lexicographic_reference="
                "'run': the coupling is defined against the market-off "
                "reference TRAJECTORY, and in 'window' mode no such trajectory "
                "exists — the reference is re-based from the current state "
                "every window, so there is no cross-window claim to protect.")


###############################################################################
# Output / reporting

@dataclass
class OutputConfiguration:

    # ── Interactive time-series plots (plots.py) ─────────────────────────────
    plots_timeseries: bool  = True      # plot_local + plot_vpp (per-market rows)
    plots_auto_open: bool   = False     # open the Plotly HTML files in the browser

    # ── Aggregated reporting charts (weekly / monthly bar charts) ────────────
    plots_report: bool      = True
    report_figure_dpi: int  = 200
    #   PDF next to PNG because a figure that has to be re-rendered at print
    #   size must be vector.
    report_figure_formats: tuple = ("png", "pdf")

    # ── Console summary (the stdout block at the END of the rolling horizon) ─
    report_console: bool    = True

    # ── Data-loading console blocks (printed BEFORE the first solve) ─────────
    #   The DATA QUALITY tables, the MEASURED LOAD COVERAGE table, and the
    #   site-classification lines (pure-market / PV-only / retail scenario).
    report_data_quality: bool = False

    # ── Per-window progress and solve timing (printed DURING the run) ────────
    progress: bool          = True

    # ── Structured report file ───────────────────────────────────────────────
    report_file: bool       = True
    report_format: str      = "both"    # "xlsx" | "html" | "both"

    # ── Period-resolved KPI report (kpi_report.py) ────────────────────────────
    #   The per-market and per-site tables, resolved in time. Off means the run
    #   reports whole-horizon scalars only, as it did before.
    report_kpi: bool        = True
    #   Supported: "ISO_WEEK", "MONTH", "SEASON", "DAY", "ALL".
    #
    #   "DAY" over a full year is 365 x every table; useful for a
    #   representative-week deep dive, wasteful otherwise.
    report_periods: tuple   = ("ISO_WEEK", "MONTH", "ALL")

    #   False = self-consumption + peak-shaving + period-KPI not in consol output
    console_kpi_sections: bool = False

    #   Which resolutions to PRINT when console_kpi_sections is on, by short tag:
    #   "week" | "month" | "season" | "day" | "run". Deliberately narrower than
    #   report_periods: 52 weekly rows per market per side is a spreadsheet, not
    #   a console report.
    report_periods_console: tuple = ("month", "run")

    #   Add a DJF(Winter)/MAM(Spring)/JJA(Summer)/SON(Autumn)
    #   column to every period row
    report_season_column: bool = False

    # ── Shadow prices ────────────────────────────────────────────────────────
    #   Adds ONE LP re-solve per rolling-horizon window (cheap next to the MILP,
    #   but not free: a full year is ~730 windows). Off by default; switch on for
    #   a representative-period deep-dive, or set extract_duals_every to sample.
    extract_duals: bool     = False
    extract_duals_every: int = 1        # 1 = every window, 4 = every 4th, …

    # ── How much the run RETURNS ─────────────────────────────────────────────
    #   "summary" : scalars and small dicts only. Totals, the market-revenue
    #               breakdown, per-site KPIs (savings, SCR/SSR, peak stats) and
    #               the run metadata. A few dozen numbers — readable in a Spyder
    #               variable explorer without scrolling through 288-element
    #               arrays for eight sites. THE DEFAULT.
    #
    #   "full"    : everything, including every per-step array: per-site
    #               dispatch, SoC trajectories, grid and household flows, the
    #               VPP market series and the per-step cost decomposition.
    #
    #               REQUIRED BY regression_check.py — the harness compares every
    #               numeric leaf it can reach, so under "summary" it would be
    #               comparing a handful of scalars and would silently stop
    #               detecting the array-level drift it exists to catch. The
    #               harness sets this itself; do not rely on the default there.
    #
    #   "none"    : returns None. For batch sweeps that write their own output
    #               and do not want the payload held in memory per scenario.
    return_detail: str      = "none"

    # ── Where output lands ───────────────────────────────────────────────────
    output_dir: str         = "results"
    run_tag: str | None     = None      # subfolder name; None → UTC timestamp


###############################################################################
# Solver

@dataclass
class SolverConfiguration:
    """
    Which solver to use and which of its features the formulation may exploit.

    Kept separate from the model configuration on purpose: nothing here changes
    what the model MEANS. Every setting alters how the same optimum is reached.
    A result that moves when one of these changes is a bug, not a finding — which
    is exactly what regression_check.py at --rtol 1e-6 is for.
    """

    # ── Backend ──────────────────────────────────────────────────────────────
    #   Gurobi is the REFERENCE solver: every published result was produced
    #   with it.
    #
    #   "gurobi"            rebuilds and re-translates the model each window.
    #   "gurobi_persistent" keeps ONE solver instance alive across
    #                       rolling-horizon windows and re-attaches each
    #                       window's model to it — one licence handshake per
    #                       run instead of per window. The default.
    #   "highs"             OPTIONAL open-source fallback (HiGHS via Pyomo), so
    #                       the demo can be run without a Gurobi licence. It is
    #                       never selected automatically by the model itself;
    #                       see solver_backend.py for what differs.
    solver: str = "gurobi_persistent"

    # ── Semi-continuous minimum bids ─────────────────────────────────────────
    #   A minimum-bid rule says "zero, or at least P_min". Gurobi encodes that
    #   natively as a semi-continuous variable. Switching this off falls back to
    #   the participation binary plus two big-M rows per bid per step — same
    #   feasible set, weaker relaxation, more integers.
    #
    #   Requires the persistent interface: the domain is set through gurobipy
    #   on the attached model, which only exists when the solver instance owns
    #   one. With solver="gurobi" this is a no-op and the bid keeps its
    #   continuous domain, so the MINIMUM-BID RULE IS NOT ENFORCED. With
    #   solver="highs" the binary + big-M encoding is used instead.
    use_semicontinuous: bool = True

    # ── Structural pre-check ─────────────────────────────────────────────────
    #   Before declaring a market's discrete variables, test whether its minimum
    #   lot is reachable AT ALL given the fleet's aggregate power.
    #
    #   discards several hundred pointless discrete variables per window.
    prune_unreachable_markets: bool = True

    # ── Search control ───────────────────────────────────────────────────────
    threads: int | None = 8
    mip_gap: float      = 0.005
    time_limit: float   = 300.0

    #   MIPFocus (Gurobi only):
    #   2 = prioritise proving optimality
    #   1 = prioritise finding good feasible solutions
    #   (the right emphasis for a rolling horizon that stops at a gap anyway)
    #   0 = balanced.
    mip_focus: int = 1

    # ── Failure diagnosis ────────────────────────────────────────────────────
    #   Gurobi reports INFEASIBLE_OR_UNBOUNDED whenever its presolve cannot tell
    #   the two apart, and that status is useless: an unbounded model is a
    #   FORMULATION BUG (a variable missing an upper bound), while an infeasible
    #   one is usually a genuinely over-tight constraint. The rolling-horizon
    #   fallback ladder treats both the same way and carries on, so a real bug
    #   can hide inside a run that looks merely conservative.
    #
    #   True  : on that ambiguous status, re-solve the window ONCE with
    #           DualReductions=0, which forces Gurobi to commit to one answer.
    #           Costs one extra solve per FAILED window only. Gurobi only; with
    #           HiGHS the window fails with the status HiGHS reported.
    diagnose_infeasible: bool = True

    #   On a confirmed infeasibility, compute an Irreducible Inconsistent
    #   Subsystem and print which constraint families it touches. This is what
    #   names the conflict — e.g. the tenant floor against a SoC band — instead
    #   of leaving it to be guessed at. It can take minutes on a full window, so
    #   it is opt-in and meant for a diagnostic run, not for production.
    iis_on_infeasible: bool = False

    #   How many IIS constraint names to print per family before truncating.
    iis_max_names: int = 8

    #   Extra solver options, passed straight through. Use for a tuned parameter
    #   set once grbtune has been run on a representative window. Option names
    #   are Gurobi's; for HiGHS, MIPGap / TimeLimit / Threads / Seed are
    #   translated and the remaining Gurobi tuning parameters are dropped.
    extra_options: dict = field(default_factory=dict)


###############################################################################
# Total Configuration Container

@dataclass
class Configuration:
    """Central container for all configurations."""
    battery: BatteryConfiguration = field(default_factory=BatteryConfiguration)
    local: LocalServiceConfiguration = field(default_factory=LocalServiceConfiguration)
    market: MarketConfiguration = field(default_factory=MarketConfiguration)
    objective: ObjectiveConfiguration = field(default_factory=ObjectiveConfiguration)
    output: OutputConfiguration = field(default_factory=OutputConfiguration)
    solver: SolverConfiguration = field(default_factory=SolverConfiguration)
