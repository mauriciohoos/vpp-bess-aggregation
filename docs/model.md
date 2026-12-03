# Model description

This page summarises the optimisation model behind `vpp_model`: what is decided,
under which rules, and how the result is judged. It is written to be read
alongside the code; every section names the module where the details live.
Symbols are kept to the minimum needed to state each rule precisely.

## 1. The question

A housing association owns batteries in several of its buildings. Each battery
sits behind its own grid connection, next to the PV panels and the tenants'
consumption of that building. The model asks: **how should these batteries be
dispatched, step by step, so that they serve their own buildings and, with
whatever flexibility is left, earn money on the electricity markets as one
virtual power plant (VPP)?**

Two parties have a stake in the answer, and the model keeps them apart:

* **the tenants**, who pay a retail tariff for the energy their building draws
  from the grid and benefit from self-consumption and lower peaks, and
* **the housing association**, which operates the fleet and collects the
  market revenue.

## 2. Two levels, one solve (`optimizer.py`)

Every rolling-horizon window is one mixed-integer linear program (MILP) with
two levels that are solved together:

| Level  | Scope      | Decisions                                                                 |
|--------|------------|---------------------------------------------------------------------------|
| local  | per site *i* | charge/discharge for the building, household import/export, PV curtailment |
| market | the fleet  | DAM and IDM positions, FCR and aFRR capacity per 4-h block, aFRR energy per step |

The fleet faces every market as **one composite battery**. Reserve capacity
(FCR, aFRR capacity) is split onto the sites in fixed proportion to their power
ratings, because a reservation is a promise about a named unit. Energy (DAM,
IDM, aFRR energy) is allocated freely across sites, because an energy bid says
nothing about which battery delivers it. The per-site power and energy limits
of every battery are always enforced, so the composite never promises more than
the sum of its parts can deliver.

At each site three flows are distinguished:

```
p_grid_net = (p_house_import − p_house_export)  +  (p_in_market − p_out_market)
             └──── household flow, retail ─────┘    └── market flow, wholesale ──┘
```

The household flow is settled at the retail tariff and is what the peak limits
bind. The market flow is settled at wholesale prices and is outside the peak
rule. The **physical** connection rating bounds the sum of both.

## 3. Battery physics (`mixi_generator.py`)

Each battery *i* is written in the compact form **M<sub>i</sub> x<sub>i</sub> ≤ m<sub>i</sub>**:
power limits for charging and discharging, a state-of-charge (SoC) window
[SoC<sub>min</sub>, SoC<sub>max</sub>], the energy balance with charge and
discharge efficiencies,

E<sub>i,t+1</sub> = E<sub>i,t</sub> + η<sup>ch</sup> p<sup>in</sup><sub>i,t</sub> Δt − p<sup>out</sup><sub>i,t</sub> Δt / η<sup>dis</sup>,

and an optional cap on equivalent full cycles per day. Reserve capacity enters
these rows as headroom: an FCR or aFRR reservation must be deliverable from the
SoC and power the battery actually has.

A battery never charges and discharges in the same step. This is enforced with
one binary per site and step (`b_dir`).

Two chemistries are pre-configured (`configurations.CHEMISTRY_PRESETS`):

| Preset | Unit      | Notes                                                                 |
|--------|-----------|-----------------------------------------------------------------------|
| `LFP`  | 35 kWh    | Woehler (depth-dependent) wear pricing by default                     |
| `ZEBRA`| 19.2 kWh  | Na-NiCl<sub>2</sub>; asymmetric power (4.8 kW charge, 6 kW discharge); a constant standby draw for cell heating and inverter idle (`ZEBRA_STANDBY_KW`) |

The standby draw is part of the physical load the dispatch must serve, but it
is kept **out of the no-battery baseline**: without the battery it would not
exist, and charging it to the tenants' reference would inflate every saving.

## 4. Local services

**Self-consumption.** The priority order for a PV surplus is (1) serve the
load, (2) charge the battery, (3) export, (4) curtail. Levels (2)–(4) are
ordered by small steering terms in the objective, never by hard rules, so that
a genuinely better market opportunity can still win. With
`sc_enforcement="price"` the steering terms are real magnitudes
(`sc_charge_incentive_eur_per_kwh`, `curtailment_cost_eur_per_kwh`); with
`"epsilon"` they are tie-breakers only. They appear in no reported ledger.

**Peak shaving.** Import and export limits are two independent one-sided
constraints on the household flow, each with its own toggle and limit. They are
soft, with a slack priced at `ZETA_PEAK` = 100 EUR per kW of overshoot per
step. That price is a numerical dominance device rather than a tariff: it makes
the soft constraint behave like a hard one while the model stays feasible.
Breaches are therefore reported as counts, kWh and timing, never as euros.

**Retail tariff and feed-in.** The household flow is settled either at a dual
tariff (day / night-and-weekend) or at a DAM-linked tariff. The export price
follows one of the Dutch feed-in regimes (`configurations.NetMeteringPolicy`):
net metering ("salderen", until 2026), the 2027–2029 statutory minimum of 50 %
of the bare supply price (optionally minus the supplier's feed-in charges), or
a flat feed-in price from 2030. The export price is derived from the tariff
decomposition (supply price, energy tax, VAT) rather than assumed, and under
net metering it can differ per site because netting is capped at the annual
offtake.

**Site types** are detected from the data (`dataclass_collection.EnergySystem`):

* a site with load is a normal tenant connection;
* a `pv_only` site (PV and battery, no metered load) may charge from its own PV
  or from a market purchase and discharge only to the market;
* a `pure_market` site (no load, no PV) has no local problem at all.

## 5. Markets (`markets.py`, `market_reachability.py`)

| Market | Product | Resolution | Settlement in the model |
|--------|---------|------------|-------------------------|
| Day-ahead (DAM) | energy, buy or sell | per step | price × energy |
| Intraday (IDM) | energy, buy or sell | per step, optional gate closure | price × energy |
| FCR | symmetric capacity | 4-h blocks | price per MW per block; a share of the reservation is assumed to be activated as throughput. The fleet bids one aggregate offer; with `allocation_mode="free"` the model decides per block which batteries back it, and only those are held in the FCR state-of-charge window |
| aFRR capacity | up/down capacity | 4-h blocks | optional (`capacity_toggle`), with a delivery obligation when activated |
| aFRR energy | up/down energy | per step | only where the TSO activated that direction (α = 1); up is paid at the up price, down is paid **by** the BSP at a positive down price and **to** it at a negative one |
| Imbalance (passive) | deliberate deviation from the nominated position | per step (ISP) | settled at the surplus or shortage price; with `rs_policy="system_aligned"` only in the direction that helps the system (inject in regulation state +1, withdraw in −1) and never in RS 0 or the dual-priced RS 2 |

Minimum bid sizes and volume ticks are optional. Before a window is built,
`market_reachability.py` checks whether a market's minimum lot is reachable at
all with the fleet's aggregate power; an unreachable market gets no discrete
variables, which removes hundreds of pointless binaries per window without
changing the result.

## 6. Battery wear (`degradation.py`)

Each battery chooses one of three modes:

* `linear` – a flat price per kWh of throughput;
* `wohler` – a depth-dependent cost following the S-N (Woehler) power law of
  Brinkel et al. (2020): the cost of one cycle of depth *d* is
  Φ(d) = K<sub>w</sub> d<sup>k<sub>p</sub></sup> with k<sub>p</sub> ≥ 1. Φ is
  convex, so it is represented exactly by the upper envelope of a few tangent
  lines – continuous variables and inequalities only, no binaries. Depth is
  measured as the SoC range within a sub-period (`sub_period_h`);
* `none` – no wear term.

The flat rate and the Woehler curve are calibrated to cost the same at a
reference depth (`reference_dod`), so a "Woehler premium" above or below 1
shows directly whether a site cycled deeper or shallower than that point.

## 7. The two ledgers and four objectives

With the baseline cost *B* (what the tenants would pay with no battery), the
model defines per window, by default (`tenant_ledger_basis="bill"`),

* **L** (tenants) = *B* − household electricity bill with the battery
* **M** (housing association) = gross market revenue

Battery wear and the peak-penalty slack are **steering terms**: they stay in
every objective at full weight, so the dispatch remains wear-aware, but they
appear in neither ledger. The standby draw of the ZEBRA units is reported as a
cost of the housing association. The legacy definition
(`tenant_ledger_basis="net_of_wear"`) charges the local share of wear to L at
the site's flat reference rate and the depth-dependent remainder to M. Four
objective modes (`configurations.ObjectiveConfiguration`) scalarise the pair:

| Mode | What is optimised | Reading |
|------|-------------------|---------|
| `cooperative` | max L + M | one netted ledger; the association as one entity |
| `epsilon` | min local cost s.t. market revenue ≥ ε | traces the Pareto front by sweeping ε (EUR per window) |
| `share` | max t s.t. L ≥ s·t, M ≥ (1−s)·t | the split of the benefit is the input |
| `lexicographic` | stage 1: L* with markets off; stage 2: max M s.t. L ≥ L* − δ·\|L*\| | tenants first, the VPP uses what is left |

In lexicographic mode the floor is measured on the **committed** part of the
window only. Measured over the full look-ahead, stage 2 could satisfy the floor
by booking value into steps that are discarded and re-planned by the next
window.

Three options turn the per-window floor into a guarantee about the whole run:

* `lexicographic_reference="run"` – one market-off rolling-horizon pass is run
  first, and its committed-prefix ledgers become a fixed reference series, so
  δ = 0 means "the tenants end up no worse than in the run without the VPP";
* `lexicographic_carryover=True` – the floor applies to the running total, so
  a surplus earned in earlier windows can cover a later shortfall;
* `lexicographic_soc_coupling=True` – at every commitment boundary each battery
  must hold at least the energy it held at the same point of the reference
  run, so a market sale cannot spend stored energy that a later window's
  reference value relies on.

With `lexicographic_floor_scope="site"` the floor holds per site rather than
for the fleet total, so value cannot move from one building's tenants to
another's. A window that cannot meet its floor walks a fallback ladder
(market-off MIP start, relaxed floor) and every relaxation is counted and
reported.

## 8. Rolling horizon (`orchestrator.py`)

A run is solved window by window: each window looks `HORIZON` steps ahead
(default 112 steps = 28 h at 15 min) and commits the first `COMMITMENT` steps
(default 96 = 24 h, six 4-h blocks). The SoC at the end of the committed part becomes the
initial SoC of the next window, and the previous solution warm-starts the next
solve. The commitment is kept a multiple of 16 steps so that no window boundary
cuts through a 4-h reserve block.

## 9. Solvers (`solver_backend.py`)

Gurobi, through Pyomo's persistent interface, is the reference solver: one
solver instance is kept alive across all windows. HiGHS is an optional
open-source fallback so that the model can be run and tested without a
licence. The choice is made once per run (`solver="auto"` probes for a usable
Gurobi licence) and printed as a banner. The formulation is the same for both,
with one exception: semicontinuous minimum bids are a Gurobi feature, and under
HiGHS the minimum-bid rule is encoded with a binary and big-M rows instead. The
two solvers agree within the MIP gap; they are not bit-identical. When a window
fails, the Gurobi path re-solves it once to tell "infeasible" from "unbounded"
(an unbounded window is a formulation bug, not a tight constraint) and can
optionally compute an IIS that names the conflicting constraint families.

## 10. Reporting (`kpi_report.py`, `reporting.py`, `plots.py`)

Every metric is re-derived from the per-step arrays and checked to sum back to
the whole-run totals at every resolution (day, ISO week, month, season, run).
See [outputs.md](outputs.md) for what a run writes to disk.

## References

* Brinkel, N.B.G., Schram, W.L., AlSkaif, T.A., Lampropoulos, I., van Sark,
  W.G.J.H.M. (2020). Should we reinforce the grid? Cost and emission
  optimization of electric vehicle charging under different transformer limits.
  *Applied Energy* 276, 115285. https://doi.org/10.1016/j.apenergy.2020.115285
* TenneT. Product information and manuals for FCR and aFRR balancing service
  providers.
