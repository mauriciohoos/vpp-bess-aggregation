# Demo dataset (synthetic)

`site_profiles.csv` and `market_prices.csv` are a **synthetic** stand-in year
(2025, 15-minute steps, naive local standard time). They are written by
[`scripts/generate_demo_data.py`](../../scripts/generate_demo_data.py) from a
fixed random seed and are reproducible byte for byte:

```bash
python scripts/generate_demo_data.py            # seed 2025, the committed files
python scripts/generate_demo_data.py --seed 7   # a different synthetic year
```

No value in these files is a measurement, and no result computed from them is
an empirical finding. They are shaped after Dutch conditions so that every
feature of the model has something to act on:

| Site key      | Represents                                    | Exercises |
|---------------|-----------------------------------------------|-----------|
| `block_a_sw1` | 20 apartments, 6 heat pumps, one EV, 12 kWp   | winter evening import peaks above the 24.15 kW limit |
| `block_a_sw2` | 18 apartments, no heat pumps, 12 kWp          | a connection that rarely binds |
| `block_a_sw3` | 24 apartments, 3 heat pumps, 12 kWp           | occasional import peaks |
| `block_a_sw4` | 12 kWp, no metered load                       | the PV-only dispatch rules |
| `block_b_fac` | building services, 78 kWp                     | midday export above the 48.3 kW limit, curtailment |

Market prices: an hourly day-ahead price with seasonal fuel level, a daily wind
index, morning and evening peaks and midday solar cannibalisation (about 500
negative hours); an intraday price with heavier-tailed deviations; aFRR
activation flags and prices driven by a latent imbalance state; one FCR price
per 4-hour block; and imbalance settlement prices with TenneT's regulation state
(+1 / −1 / 0 / 2), derived from the same imbalance state.

A few defects are injected on purpose so that the input audit has something to
report: negative night-time PV readings, a two-cell blank in one load column
and two missing timestamps (some of them inside the default demo week).
