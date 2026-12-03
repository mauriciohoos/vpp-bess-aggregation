# vpp-bess-aggregation

**A rolling-horizon MILP for aggregating residential battery storage into a
virtual power plant on the Dutch electricity markets.**

[![tests](https://github.com/mauriciohoos/vpp-bess-aggregation/actions/workflows/tests.yml/badge.svg)](https://github.com/mauriciohoos/vpp-bess-aggregation/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Batteries in apartment buildings are usually installed for one purpose: to
store the building's own PV and to keep its grid connection below its limit.
Most of the time that leaves a large part of their power and energy unused.
This model asks how much of that idle flexibility a housing association could
sell on the electricity markets if it operated all of its batteries together,
as one **virtual power plant (VPP)**, and what that does to the tenants who
depend on the same batteries.

Each battery serves its own building first (self-consumption, peak shaving) and
the fleet offers the remaining flexibility on the **day-ahead (DAM), intraday
(IDM), FCR and aFRR** markets and through **passive imbalance** settlement.
Tenants and the housing association are kept on **separate ledgers**, and four
objective modes decide how the two are traded off, from "one netted wallet" to
"tenants first, the VPP uses what is left".

The code was developed for my master's thesis in Energy Science at Utrecht
University and continues the case-study work of Coccato et al. (2026) on
residential batteries in Dutch social housing. The thesis case study is based
on measured data that cannot be published; this repository therefore ships a
**synthetic demo fleet** that exercises every feature of the model.

![Dispatch snapshot of the demo fleet](docs/figures/dispatch_snapshot.png)

*One week of the demo base case. (a) Block B stores PV it may not export and
keeps the grid flow inside its 48.3 kW limit. (b)–(d) Zoom on the two busiest
market days: the imbalance price and TenneT's regulation state (b), the
fleet's market position by product in response (c) – imbalance positions only
where they help the system: injecting when it is short, withdrawing when it is
long – and the resulting state of charge (d).*

## Features

* **Two levels in one MILP** – per-site local dispatch and fleet-level market
  participation, solved together in Pyomo.
* **Markets** – DAM and IDM energy, symmetric FCR in 4-h blocks (the fleet
  bids one aggregate offer and decides internally which batteries back it),
  aFRR energy gated by the TSO's activations, optional aFRR capacity, and
  passive imbalance settlement gated by TenneT's regulation state; minimum
  bids, volume ticks and a structural reachability check that removes markets
  the fleet cannot enter.
* **Local services** – PV self-consumption with an explicit priority order
  (load → battery → export → curtail) and independent import and export peak
  limits on the household flow.
* **Retail and feed-in** – a dual (day/night) or DAM-linked tariff, and the
  Dutch feed-in regimes from net metering ("salderen", until 2026) through the
  2027–2029 statutory minimum to a flat feed-in price, with the export price
  derived from the tariff decomposition.
* **Battery wear** – linear, or depth-dependent following a Woehler curve
  (Brinkel et al., 2020), represented exactly by a tangent envelope without
  binaries. Per-battery chemistry presets for LFP and Na-NiCl<sub>2</sub>
  (ZEBRA), including the ZEBRA's standby heating.
* **Two ledgers, four objectives** – cooperative, ε-constraint, fixed share and
  lexicographic (tenants first). The lexicographic guarantee can be held per
  site and over the whole run: against a market-off reference run, with
  surplus carried across windows and each battery's state of charge coupled to
  the reference at every commitment boundary.
* **Rolling horizon** – 28-h look-ahead, 24-h commitment by default, aligned
  with the 4-h reserve blocks; warm starts, a persistent Gurobi session across
  windows, and a diagnosis (infeasible vs. unbounded, optional IIS) when a
  window fails.
* **Reporting** – interactive Plotly dispatch views, three Excel workbooks with
  live formulas, about 35 publication figures, and a reconciliation check that every
  period table sums back to the run total.
* **Input audit** – negative readings, gaps, missing timestamps and frozen
  meters are found, corrected where defensible and reported (`vpp-audit`).
* **Tested** – 85+ tests, including hand-checkable KPI cases, run in CI on the
  open-source HiGHS solver on Linux and Windows.

## Quick start

```bash
git clone https://github.com/mauriciohoos/vpp-bess-aggregation.git
cd vpp-bess-aggregation
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[highs]"          # or ".[gurobi]" with a Gurobi licence

vpp-run                            # one week of June on the demo fleet
```

The run prints a console report and writes its results to `results/demo/`
(see [docs/outputs.md](docs/outputs.md)), including two interactive HTML plots.
A one-week window takes a few minutes with Gurobi and up to about ten minutes
with HiGHS.

Other entry points:

```bash
vpp-run --start 2025-01-13 --end 2025-01-20       # a winter week
vpp-run --retail dynamic_tariff                   # DAM-linked retail tariff
vpp-run --no-markets --tag local_only             # the batteries without the VPP
vpp-run --policy floor_2027                       # 2027-2029 feed-in regime
vpp-run --net-metering --tag salderen             # net metering as until 2026
python examples/scenario_tour.py                  # twelve scenarios side by side
python examples/run_demo.py --export-figures      # refresh the README figures
vpp-audit --all                                   # audit the input data only
pytest                                            # run the test suite
```

or from Python:

```python
from vpp_model import run_sim
result = run_sim(begin="2025-06-02", end="2025-06-09", solver="auto")
print(result["totals"])
```

## Solvers: Gurobi and HiGHS

**Gurobi is the reference solver**; every result in the thesis was produced
with it, through Pyomo's persistent interface. Academic licences are free. The
`gurobipy` package from pip on its own is size-limited and cannot solve this
model.

**HiGHS is an optional open-source fallback** so that the model can be run and
tested without a licence. With `solver="auto"` (the default) the model uses
Gurobi when a full licence is found and HiGHS otherwise, decides this once
before the first solve and says so in a banner. The formulation is identical
except for minimum-bid rules, which use Gurobi's semicontinuous variables and
fall back to a binary with big-M rows under HiGHS. Results agree within the MIP
gap but are not bit-identical. The diagnosis of a failed window (resolving
"infeasible or unbounded", optional IIS) is Gurobi-only.

The figures in this README were produced with the solver named in their
caption line (see [docs/figures/PROVENANCE.txt](docs/figures/PROVENANCE.txt)).

## The demo fleet

| System | Role in the demo |
|--------|------------------|
| Block A / Stairwell 1–3 | apartments (20, 18 and 24 households) behind one 3×35 A connection each; winter evening peaks above the limit |
| Block A / Stairwell 4 (PV only) | PV and a battery, but no metered load |
| Block B / Facilities | a large roof array whose midday output exceeds the export limit |
| Community battery | no load, no PV: a pure market asset |

**Key data** (synthetic demo year 2025):

| System | Battery | Usable energy | Charge / discharge | Round trip | PV | Load per year | Grid limit import / export | Wear pricing |
|--------|---------|--------------:|-------------------:|-----------:|----|--------------:|---------------------------:|--------------|
| Block A / Stairwell 1–3 (each) | 1 × ZEBRA, 19.2 kWh | 15.4 kWh | 4.8 / 6 kW | 85 % | 12 kWp, 11 MWh | 49–82 MWh | 24.15 / 24.15 kW | flat (linear) |
| Block A / Stairwell 4 | 1 × ZEBRA, 19.2 kWh | 15.4 kWh | 4.8 / 6 kW | 85 % | 12 kWp, 11 MWh | – | – / 24.15 kW | flat (linear) |
| Block B / Facilities | 2 × LFP, 70 kWh | 56 kWh | 60 / 60 kW | 85 % | 78 kWp, 73 MWh | 49 MWh | 48.3 / 48.3 kW | Woehler (depth-dependent) |
| Community battery | LFP, 430 kWh | 344 kWh | 250 / 250 kW | 88 % | – | – | – | Woehler (depth-dependent) |
| **Fleet** | 6 batteries, 577 kWh | **461 kWh** | **329 / 334 kW** | | 126 kWp | | | |

All batteries are held between 10 % and 90 % state of charge. Each ZEBRA unit
also draws 0.271 kW standby power to keep its cells at operating temperature
(about 2.4 MWh per unit and year), which the housing association pays for.
No single battery could take part in the balancing markets on its own, and
the fleet could not either as a stand-alone balancing service provider (BSP):
FCR and aFRR bids must reach at least 1 MW, and the fleet's pooled power stays
below that. The model therefore assumes the fleet is prequalified as a
**reserve-providing group behind an existing BSP**. Three quantities apply at
different levels:

* **Minimum bid size, 1 MW** – met by the BSP that submits the bid to the
  auction, with its whole portfolio.
* **Minimum size of a reserve-providing group, 0.1 MW** – the threshold the
  fleet itself has to clear. No single residential battery reaches it, the
  aggregated fleet does.
* **Volume granularity, 0.1 MW** – the step in which prequalified capacity and
  bid volumes are expressed.

Day-ahead, intraday and imbalance positions are held in the portfolio of a
balance responsible party (BRP). Most of the pooled power sits in the
community battery, which holds three quarters of the fleet's energy.

The profiles and prices are synthetic and reproducible from a seed
([data/demo/README.md](data/demo/README.md)). They resemble Dutch conditions so
that the dispatch looks familiar, but **no number they produce is an empirical
finding**. Market revenue in particular depends strongly on the assumed aFRR
activation pattern and prices.

### The demo base case: tenants first, zero concession

The default run answers one question: **what can the VPP earn if the tenants
give up nothing at all?** It uses the lexicographic objective at δ = 0, after
the end of Dutch net metering and with no feed-in compensation, so exported PV
is worth nothing and every kWh kept in the building is worth the full retail
price.

"Zero concession" is easy to claim and hard to make true in a rolling horizon.
A per-window floor only protects the tenants *from the state the market left
behind*: a market sale today can empty a battery that tomorrow's local value
relied on, and a fleet-wide floor lets value move from one building to
another. The base case therefore

1. runs the whole period once **without** markets and freezes the tenants'
   value per committed day as the reference;
2. holds every **site** to its own reference, on the running total;
3. requires every battery to end each committed day with **at least the energy
   it had in the reference run**, so no later day is starved.

The console block `LEXICOGRAPHIC — tenants first` prints the reference, the
realised value and the difference per site, the number of windows in which the
guarantee had to be relaxed, and whether the state coupling held. The only
allowance is a numerical tolerance of 0.01 % (`lexicographic_numeric_slack`),
so a zero concession shows up as a difference of at most 0.01 % per site and no
relaxed window. The comparison runs are one flag away:

```bash
vpp-run --no-markets --tag local_only     # the reference: batteries without the VPP
vpp-run --delta 0.10 --tag delta_10       # tenants concede up to 10 %
```

### Reading the figures (demo week 2–9 June 2025)

* **Market revenue by market** – passive imbalance earns most, followed by aFRR
  energy. FCR and the day-ahead market stay at or near zero in this week: the
  optimiser found it more valuable to keep the fleet's flexibility for the two
  products whose prices move most within a day. aFRR capacity is switched off
  in the base case (`capacity_toggle=False`), so its bar is empty by design.
* **From gross value to the two ledgers** – the tenants' value is small next
  to the market revenue. That follows from the fleet, not from the objective:
  three quarters of the energy sits in the pure-market community battery, and
  the stairwell batteries charge at only 4.8 kW. The tenants still receive
  exactly what they would have had without the VPP.
* **What happened to the PV** – Block B's 78 kWp array produces more at noon
  than its 48.3 kW export limit allows; the battery takes in the part above
  the limit, so in this week nothing has to be curtailed. The stairwell arrays
  are small next to their load and are mostly used on site.
* **Peak levels** – in June the binding limit is Block B's export. The import
  peaks of the stairwells above 24.15 kW occur in winter evenings; the
  `winter` scenario of `examples/scenario_tour.py` shows them.

<p align="center">
  <img src="docs/figures/market_01_revenue_by_market.png" width="48%" alt="Market revenue by market">
  <img src="docs/figures/local_12_ledger_split.png" width="48%" alt="From gross value to the two net ledgers">
</p>
<p align="center">
  <img src="docs/figures/local_04b_pv_fate_by_site.png" width="48%" alt="What happened to the PV">
  <img src="docs/figures/peak_02b_peak_level_by_site.png" width="48%" alt="Peak levels against the connection limits">
</p>

## Using your own data

Write a site file (`<site>_pv`, `<site>_load` in kW) and a price file in the
format of [docs/data_format.md](docs/data_format.md), describe your batteries
in `build_fleet()` in `src/vpp_model/run_simulation.py`, and run
`vpp-run --data-dir path/to/folder`. Keep real meter data out of version
control; `data/private/` is ignored by git.

## Repository layout

```
src/vpp_model/
    configurations.py        every tunable parameter (dataclasses)
    dataclass_collection.py  EnergySystem, MarketPrices, result containers
    optimizer.py             one rolling-horizon window: the MILP
    markets.py               DAM, IDM, FCR, aFRR and imbalance constraint blocks
    mixi_generator.py        battery constraints in M_i x_i <= m_i form
    degradation.py           linear and Woehler wear pricing
    market_reachability.py   structural minimum-bid check
    solver_backend.py        Gurobi / HiGHS selection and solver plumbing
    orchestrator.py          the rolling horizon, KPIs, console report
    kpi_report.py            metric definitions per period
    reporting.py             Excel workbooks and the figure set
    plots.py                 interactive Plotly views
    data_checking.py         input audit (`vpp-audit`)
    loading_data.py          CSV readers
    run_simulation.py        the demo fleet (`vpp-run`)
data/demo/                   synthetic demo dataset
scripts/                     demo-data generator, regression snapshots
examples/                    demo run with figure export, scenario tour
tests/                       pytest suite
docs/                        model description, data format, outputs
```

A short description of the formulation is in [docs/model.md](docs/model.md).

## Testing

```bash
pip install -e ".[dev]"
pytest
```

Tests that need a MILP solver use Gurobi when a full licence is available and
HiGHS otherwise; without either they are skipped. `scripts/regression_check.py`
stores a numerical snapshot of a reference run and compares later runs against
it, bit for bit or within a tolerance.

## Citation

The model is described in the following article, which is the reference for
this model:

> Coccato, S., Barhmi, K., Hoos, M., Lampropoulos, I., van Sark, W. (in preparation).
> Aggregation of Distributed Batteries into a Virtual Power Plant - A Dutch case study.

If you use this code, please cite it via the "Cite this repository" button on
GitHub ([CITATION.cff](CITATION.cff)). A Zenodo DOI will be added with the
first release.

> Coccato, S., Bontekoe, E., Lampropoulos, I., van Sark, W. (2026). Unlocking
> flexibility in buildings through batteries: a case study of the Netherlands.
> *Applied Energy* 427, 129215. https://doi.org/10.1016/j.apenergy.2026.129215

The Woehler wear model follows:

> Brinkel, N.B.G., Schram, W.L., AlSkaif, T.A., Lampropoulos, I., van Sark,
> W.G.J.H.M. (2020). Should we reinforce the grid? Cost and emission
> optimization of electric vehicle charging under different transformer limits.
> *Applied Energy* 276, 115285. https://doi.org/10.1016/j.apenergy.2020.115285

## Licence and acknowledgements

Released under the [MIT licence](LICENSE). Developed as part of a master's
thesis at the Copernicus Institute of Sustainable Development, Utrecht
University, under the supervision of Simone Coccato. This work was supported by
the ARV project, which has received funding from the European Union's Horizon
2020 research and innovation programme under grant agreement No. 101036723.
Hardware parameters of the ZEBRA and LFP units are taken from public manufacturer datasheets.
