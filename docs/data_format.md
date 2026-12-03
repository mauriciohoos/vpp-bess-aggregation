# Input data format

The model reads two CSV files. Both have one `timestamp` column in naive local
time (no time-zone suffix) and one row per 15-minute step. The demo files in
[`data/demo/`](../data/demo) are the reference example.

## `site_profiles.csv` — PV and load per site

| column            | unit | meaning                                              |
|-------------------|------|------------------------------------------------------|
| `timestamp`       | –    | start of the step, e.g. `2025-06-02 13:15`           |
| `<site>_pv`       | kW   | average PV output over the step                      |
| `<site>_load`     | kW   | average metered household (or facility) load         |

A site is identified by the prefix before `_pv` / `_load`. Either column may be
missing and is then read as zero: a PV-only connection has no `_load` column, a
facility without panels has no `_pv` column. A battery with neither (a
stand-alone community battery) needs no column at all.

## `market_prices.csv` — market prices and activations

| column                  | unit             | meaning                                         |
|-------------------------|------------------|-------------------------------------------------|
| `timestamp`             | –                | start of the step                               |
| `dam_eur_per_mwh`       | EUR/MWh          | day-ahead price                                 |
| `idm_eur_per_mwh`       | EUR/MWh          | intraday price                                  |
| `afrr_up_eur_per_mwh`   | EUR/MWh          | aFRR energy price, upward regulation            |
| `afrr_down_eur_per_mwh` | EUR/MWh          | aFRR energy price, downward regulation          |
| `afrr_alpha_up`         | 0/1              | 1 if upward aFRR was activated in the step      |
| `afrr_alpha_down`       | 0/1              | 1 if downward aFRR was activated in the step    |
| `fcr_eur_per_mw_block`  | EUR/MW per block | FCR capacity price of the 4-h block the step belongs to |
| `imb_surplus_eur_per_mwh`  | EUR/MWh       | imbalance price paid to a BRP with a surplus     |
| `imb_shortage_eur_per_mwh` | EUR/MWh       | imbalance price paid by a BRP with a shortage    |
| `regulation_state`      | −1/0/1/2         | TenneT regulation state of the step: 1 up only (system short), −1 down only (system long), 0 none, 2 both (dual pricing) |

Only the columns of the markets switched on in `MarketConfiguration` are
required. An hourly price is simply repeated on its four quarter-hours. The
aFRR capacity price is not read from the file; it is the constant
`aFRRConfiguration.capacity_price_euro_per_mw`.

## What happens on load

Both loaders (`vpp_model.loading_data`) reindex every series onto the same
`(start, end, dt)` grid, so all arrays have the same length by construction.
The audit in `vpp_model.data_checking` then

* clips negative PV and load readings to zero and reports how much energy that
  removed (prices are **never** altered — negative prices are real);
* interpolates gaps of up to one hour and **raises** on longer ones instead of
  inventing data;
* flags runs of identical non-zero values as a possible frozen meter, without
  correcting them;
* reports missing and duplicate timestamps.

The audit can be run on its own, before any model run:

```bash
vpp-audit --all                                   # both demo files
vpp-audit --file my_sites.csv --timestamp-col timestamp
vpp-audit --file my_prices.csv --timestamp-col timestamp --keep-negatives
```

## Using your own data

1. Write the two files in the format above, into one folder.
2. Edit `build_fleet()` in `src/vpp_model/run_simulation.py` so that every
   `EnergySystem` reads the site key of your file and carries your battery,
   connection rating and number of households.
3. Run `vpp-run --data-dir path/to/folder --start ... --end ...`, or point the
   environment variable `VPP_DATA_DIR` at the folder.

Keep real smart-meter data out of the repository: the `.gitignore` already
excludes `data/private/`, which is a convenient place for it.
