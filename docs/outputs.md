# What a run produces

Every run writes into `results/<run_tag>/` (a UTC time stamp when no tag is
given). Nothing in it is needed to re-run the model; everything in it can be
regenerated.

| File | Content |
|------|---------|
| `report.html` | the console report of the run, verbatim |
| `Optimization_Result(LOCAL).html` | interactive per-site dispatch: PV used/curtailed, battery activity split into local and market use, state of charge, cycle depth, household flow against the peak limits (one dropdown entry per site) |
| `Optimization_Result(VPP).html` | interactive fleet view, one row per active market: positions, prices, activation flags and revenue notes |
| `market_results.xlsx` | market results at run, month, ISO-week and season resolution, the per-side audit table, run setup and definitions |
| `local_results.xlsx` | tenant cost and savings, self-consumption and self-sufficiency, battery utilisation, wear, peak and grid limits, and the two-ledger sheet |
| `report.xlsx` | the raw KPI frames behind both workbooks, one sheet each |
| `figures/*.png`, `figures/*.pdf` | the static figure set (about 35 charts) |

Three conventions hold throughout:

* **Every figure can be rebuilt from a sheet.** The *Figure Index* sheet names
  the sheet and columns behind each PNG.
* **Derived cells are Excel formulas** with their value cached, so a reader sees
  the arithmetic, not only the number.
* **Totals are re-derived, not averaged.** A fleet self-consumption ratio is
  fleet self-consumed PV over fleet PV, never a mean of site ratios.

The console report, the workbooks and the figures all draw their numbers from
`kpi_report.py`, and a reconciliation check confirms that the period tables sum
back to the whole-run totals. A mismatch is written to the *Run Setup* sheet.

`OutputConfiguration` (in `configurations.py`) switches each part on or off,
for example `plots_timeseries=False` for parameter sweeps or
`return_detail="full"` to receive every per-step array from `run_sim()`.
