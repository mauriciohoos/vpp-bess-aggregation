"""
generate_demo_data.py
=====================

Write the synthetic demo dataset to data/demo/:

    site_profiles.csv    PV and load of every demo site       [kW, 15 min]
    market_prices.csv    DAM, IDM, aFRR, FCR and imbalance series [15 min]

    python scripts/generate_demo_data.py            # default seed
    python scripts/generate_demo_data.py --seed 7   # a different synthetic year

WHY SYNTHETIC
-------------
The model was developed on measured smart-meter data of a Dutch housing
association and on licensed market data. Neither can be published, so the demo
runs on a stand-in year built from simple, documented physical and statistical
rules. The goal is not realism in every detail but that every model feature has
something to act on: evening import peaks above a connection limit, midday PV
surplus above an export limit, negative day-ahead prices, an intraday spread,
aFRR activations in both directions, a 4-hour FCR auction and imbalance prices
with a regulation state.

Every component (weather, each PV array, each load, the prices) draws from its
own child stream of ONE seed, so the dataset is byte-for-byte reproducible from
the seed, and re-tuning one component leaves every other series unchanged.
Nothing in it is a measurement, and no result computed from it is a finding.

THE YEAR
--------
Calendar year 2025 on a regular 15-minute grid in naive local standard time
(no daylight-saving shifts), 35 040 steps.

Weather      a daily clearness index (AR(1), seasonal mean) and a daily mean
             temperature (seasonal cosine plus AR(1) anomaly) shared by all
             sites; within-day cloud flicker per step.
PV           clear-sky irradiance from solar geometry at 52.1 N, 5.1 E
             (Haurwitz model) times the clearness index, scaled to a specific
             yield of about 900 kWh/kWp.
Households   a diversified per-dwelling profile (night base, morning and
             evening peaks, weekend shift, winter lighting) plus heat pumps that
             respond to temperature, one EV that charges on random evenings,
             and AR(1) noise that shrinks with the number of dwellings.
Facilities   lifts, pumps, ventilation and lighting: a base load, a daytime
             block, winter lighting and random pump cycles.
DAM          hourly: seasonal fuel level, daily wind index, a morning and an
             evening peak, solar cannibalisation at midday (stronger at
             weekends) and rare winter scarcity spikes.
IDM          15 min: DAM plus a quarter-hour ramp shape and heavy-tailed
             forecast-error noise.
aFRR         15 min: a latent system-imbalance state drives the probability of
             an upward and a downward activation; the activation prices sit
             above (up) and below (down) the DAM price, with heavy tails, and
             the down price can turn negative.
FCR          one capacity price per 4-hour block [EUR/MW per block].
Imbalance    15 min: a regulation state per ISP (+1 / -1 / 0 / 2) read off the
             same latent imbalance state and the aFRR flags, and the two
             settlement prices that go with it (single price in RS -1, 0, +1;
             dual price in RS 2). Derived from series above without new random
             draws, so adding it left every other column unchanged.

INJECTED DEFECTS
----------------
A handful of defects are written on purpose, so the input audit
(data_checking.py) has something to report:

    * a few small negative PV readings at night       -> clipped to zero
    * two missing timestamps (rows absent)             -> interpolated
    * a two-step blank in one load column              -> interpolated

Some of them fall inside the default demo week (2-9 June) so that a normal demo
run shows the audit at work.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT    = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "demo"

YEAR      = 2025
DT        = 0.25                         # [h]
LAT, LON  = 52.1, 5.1                    # [deg]
UTC_OFFS  = 1.0                          # local standard time = UTC+1 [h]


# ═══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════
def ar1(rng, n, phi, sigma):
    """Stationary AR(1) series with innovation scale sigma."""
    x = np.empty(n)
    x[0] = rng.normal(0.0, sigma / np.sqrt(1.0 - phi ** 2))
    eps = rng.normal(0.0, sigma, n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    return x


def bump(hour, centre, width):
    """Gaussian bump on the clock, wrapped around midnight."""
    d = np.abs(hour - centre)
    d = np.minimum(d, 24.0 - d)
    return np.exp(-0.5 * (d / width) ** 2)


def per_day(daily, steps_per_day):
    """Repeat one value per day onto the step grid."""
    return np.repeat(np.asarray(daily, dtype=float), steps_per_day)


# ═══════════════════════════════════════════════════════════════════════════
#  WEATHER AND SOLAR
# ═══════════════════════════════════════════════════════════════════════════
def weather(rng, idx):
    n_days = len(idx) // 96
    doy = np.arange(1, n_days + 1)

    #   Clearness index: sunnier in late spring and summer, persistent over a
    #   few days. Mapped through a logistic so it stays inside (0.1, 0.95).
    season = -0.6 * np.cos(2 * np.pi * (doy - 15) / 365.0)
    latent = 0.15 + season + ar1(rng, n_days, 0.55, 0.9)
    k_day = 0.10 + 0.85 / (1.0 + np.exp(-1.6 * latent))

    #   Daily mean temperature [deg C]: about 3 in January, 18 in July.
    t_day = 10.5 - 7.5 * np.cos(2 * np.pi * (doy - 20) / 365.0) \
        + ar1(rng, n_days, 0.8, 1.6)

    k = per_day(k_day, 96)
    #   Within-day cloud flicker: strongest on partly cloudy days.
    partly = 4.0 * k * (1.0 - k)
    flicker = np.exp(ar1(rng, len(idx), 0.85, 0.18) * partly)
    k_step = np.clip(k * flicker, 0.03, 1.0)

    hour = idx.hour + idx.minute / 60.0
    t_step = per_day(t_day, 96) + 3.0 * np.cos(2 * np.pi * (hour - 15.0) / 24.0)
    return k_step, k_day, t_step, t_day


def clear_sky_ghi(idx):
    """Haurwitz clear-sky global horizontal irradiance [W/m2]."""
    doy = idx.day_of_year.to_numpy()
    hour = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0 + DT / 2.0
    decl = np.deg2rad(23.45) * np.sin(2 * np.pi * (284 + doy) / 365.0)
    solar_time = hour - UTC_OFFS + LON / 15.0
    omega = np.deg2rad(15.0 * (solar_time - 12.0))
    phi = np.deg2rad(LAT)
    cos_z = (np.sin(phi) * np.sin(decl)
             + np.cos(phi) * np.cos(decl) * np.cos(omega))
    cos_z = np.clip(cos_z, 0.0, None)
    with np.errstate(divide="ignore", over="ignore"):
        ghi = np.where(cos_z > 0.01,
                       1098.0 * cos_z * np.exp(-0.057 / np.maximum(cos_z, 1e-3)),
                       0.0)
    return ghi


def pv_profile(ghi, k_step, kwp, yield_kwh_per_kwp=900.0):
    """PV output [kW], scaled to a target specific yield."""
    raw = ghi * k_step
    scale = yield_kwh_per_kwp * kwp / (raw.sum() * DT)
    return raw * scale


# ═══════════════════════════════════════════════════════════════════════════
#  LOADS
# ═══════════════════════════════════════════════════════════════════════════
def household_shape(idx):
    """Diversified average demand of ONE dwelling [kW], before seasonality."""
    hour = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
    weekend = idx.day_of_week.to_numpy() >= 5
    morning = np.where(weekend, bump(hour, 9.5, 1.6), bump(hour, 7.6, 1.0))
    midday  = np.where(weekend, 0.16 * bump(hour, 13.0, 2.5), 0.05)
    evening = bump(hour, 19.0, 2.0)
    return 0.12 + 0.22 * morning + midday + 0.45 * evening


def residential_load(rng, idx, t_step, households, n_heat_pumps, n_ev):
    """One stairwell's aggregate demand [kW]."""
    n = len(idx)
    doy = idx.day_of_year.to_numpy()
    hour = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0

    #   Lighting and indoor time: about +25 % in midwinter, -15 % in midsummer.
    season = 1.05 + 0.20 * np.cos(2 * np.pi * (doy - 10) / 365.0)
    base = households * household_shape(idx) * season

    #   Heat pumps: proportional to the heating degree below 16 deg C, with a
    #   morning and an evening boost when the setpoint is raised.
    hdd = np.clip(16.0 - t_step, 0.0, None)
    boost = 1.0 + 0.35 * bump(hour, 6.5, 1.2) + 0.25 * bump(hour, 18.0, 1.5)
    hp = n_heat_pumps * 0.075 * hdd * boost

    #   EVs: on about 30 % of evenings, one 7.4 kW charge of 1.5-3.5 h starting
    #   between 17:30 and 21:30.
    ev = np.zeros(n)
    for _ in range(n_ev):
        for day in range(n // 96):
            if rng.random() < 0.30:
                start = day * 96 + int(rng.integers(70, 87))
                length = int(rng.integers(6, 15))
                ev[start:start + length] += 7.4

    #   Aggregation noise: relative scatter shrinks with the number of dwellings.
    rel = 0.55 / np.sqrt(max(households, 1))
    noise = np.exp(ar1(rng, n, 0.7, rel) - 0.5 * rel ** 2)
    #   Occasional short appliance spikes (oven, kettle, washing machine).
    spikes = (rng.random(n) < 0.015) * rng.uniform(1.5, 3.5, n)

    return np.clip(base * noise + hp + ev + spikes, 0.05, None)


def facility_load(rng, idx, t_step):
    """Building services: lifts, pumps, ventilation, lighting [kW]."""
    n = len(idx)
    hour = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
    weekday = idx.day_of_week.to_numpy() < 5
    dark = np.clip((12.0 - np.abs(hour - 12.5)) < 4.0, 0, 1)   # early / late
    winter = np.clip(14.0 - t_step, 0.0, None) / 14.0
    day_block = np.where(weekday, 3.0, 1.8) * ((hour > 7) & (hour < 20))
    lighting = 2.0 * dark * (0.5 + winter)
    pumps = 2.2 * (rng.random(n) < 0.18)
    noise = ar1(rng, n, 0.6, 0.35)
    return np.clip(3.2 + day_block + lighting + pumps + noise, 0.5, None)


# ═══════════════════════════════════════════════════════════════════════════
#  MARKET PRICES
# ═══════════════════════════════════════════════════════════════════════════
def market_prices(rng, idx, ghi, k_day):
    n = len(idx)
    n_days = n // 96
    doy = np.arange(1, n_days + 1)
    hours = pd.date_range(idx[0], periods=n_days * 24, freq="h")
    h = hours.hour.to_numpy()
    d = np.repeat(np.arange(n_days), 24)
    weekend = hours.day_of_week.to_numpy() >= 5

    # -- Day-ahead, hourly [EUR/MWh] -------------------------------------------
    fuel = 82.0 + 22.0 * np.cos(2 * np.pi * (doy - 15) / 365.0) \
        + ar1(rng, n_days, 0.92, 4.0)
    wind = ar1(rng, n_days, 0.6, 1.0)
    winter = 0.5 + 0.5 * np.cos(2 * np.pi * (doy - 15) / 365.0)

    #   National solar index for the hour: clear-sky shape times the day's
    #   clearness, normalised so a clear June noon is about 1.
    ghi_h = ghi.reshape(-1, 4).mean(axis=1)
    solar = ghi_h / ghi_h.max() * np.repeat(k_day, 24) / 0.95

    dam = (fuel[d]
           - 14.0 * wind[d]
           + 14.0 * bump(h, 8.0, 1.3)
           + (22.0 + 18.0 * winter[d]) * bump(h, 19.0, 1.6)
           - 16.0 * bump(h, 3.5, 2.0)
           - np.where(weekend, 145.0, 115.0) * solar ** 1.4
           - np.where(weekend, 8.0, 0.0)
           + rng.normal(0.0, 6.0, len(hours)))
    #   Rare scarcity spikes on cold, calm winter evenings.
    spike = ((rng.random(len(hours)) < 0.004 * (1.0 + 3.0 * winter[d]))
             & (h >= 17) & (h <= 20))
    dam = dam + spike * rng.uniform(80.0, 250.0, len(hours))
    dam = np.clip(dam, -120.0, 600.0)
    dam_q = np.repeat(dam, 4)

    # -- Intraday, 15 min [EUR/MWh] --------------------------------------------
    q = idx.minute.to_numpy() // 15
    ramp = (q - 1.5) / 1.5                                    # -1 ... +1
    slope = np.gradient(np.repeat(dam, 4))                    # sign of the ramp
    tails = rng.standard_t(4, n) * 7.0
    idm = dam_q + 6.0 * ramp * np.sign(slope) + ar1(rng, n, 0.5, 6.0) + tails
    idm = np.clip(idm, -200.0, 800.0)

    # -- aFRR, 15 min -------------------------------------------------------------
    state = ar1(rng, n, 0.8, 0.6)                             # system imbalance
    #   The flags mean "activated AND a mid-merit bid of a small BSP would have
    #   been dispatched", so they are set less often than the TSO activates at
    #   all.
    p_up = 1.0 / (1.0 + np.exp(-(1.8 * state - 0.6)))
    p_dn = 1.0 / (1.0 + np.exp(-(-1.8 * state - 0.6)))
    alpha_up = (rng.random(n) < p_up).astype(int)
    alpha_dn = (rng.random(n) < p_dn).astype(int)
    prem_up = 10.0 + 30.0 * np.exp(rng.normal(0.0, 0.6, n)) * (1 + np.clip(state, 0, None))
    disc_dn = 5.0 + 18.0 * np.exp(rng.normal(0.0, 0.6, n)) * (1 + np.clip(-state, 0, None))
    afrr_up = np.clip(dam_q + prem_up, 0.0, 1500.0)
    afrr_dn = np.clip(dam_q - disc_dn, -600.0, None)

    # -- FCR, per 4-hour block [EUR/MW per block] ----------------------------------
    n_blocks = n // 16
    block_of_day = np.arange(n_blocks) % 6
    shape = np.array([0.85, 0.95, 1.05, 1.05, 1.10, 1.00])[block_of_day]
    level = 15.0 + 5.0 * np.repeat(winter, 6)                  # EUR/MW/h
    fcr_block = 4.0 * level * shape * np.exp(ar1(rng, n_blocks, 0.7, 0.18))
    fcr = np.repeat(fcr_block, 16)

    # -- Imbalance settlement, 15 min -----------------------------------------------
    #   Regulation state (TenneT convention):
    #     +1  upward regulation only   -> system short
    #     -1  downward regulation only -> system long
    #      0  no regulation
    #      2  both directions within the ISP (dual pricing)
    #   Read off the latent imbalance state that drives the aFRR flags, so a
    #   short system and an upward aFRR activation tend to coincide, as they do
    #   in the real data. No new random draws: every other column is unchanged.
    both = (alpha_up == 1) & (alpha_dn == 1)
    rs = np.where(both, 2,
         np.where(state > 0.3, 1,
         np.where(state < -0.3, -1, 0))).astype(int)
    #   Settlement prices: the marginal aFRR price of the regulating direction,
    #   the day-ahead price as mid-price when nothing was regulated, and the
    #   two directional prices apart in RS 2 (surplus is paid the lower one,
    #   shortage pays the higher one).
    imb_surplus  = np.select([rs == 1, rs == -1, rs == 2], [afrr_up, afrr_dn, afrr_dn], dam_q)
    imb_shortage = np.select([rs == 1, rs == -1, rs == 2], [afrr_up, afrr_dn, afrr_up], dam_q)

    return pd.DataFrame({
        "dam_eur_per_mwh"      : dam_q,
        "idm_eur_per_mwh"      : idm,
        "afrr_up_eur_per_mwh"  : afrr_up,
        "afrr_down_eur_per_mwh": afrr_dn,
        "afrr_alpha_up"        : alpha_up,
        "afrr_alpha_down"      : alpha_dn,
        "fcr_eur_per_mw_block" : fcr,
        "imb_surplus_eur_per_mwh" : imb_surplus,
        "imb_shortage_eur_per_mwh": imb_shortage,
        "regulation_state"     : rs,
    }, index=idx)


# ═══════════════════════════════════════════════════════════════════════════
#  ASSEMBLY
# ═══════════════════════════════════════════════════════════════════════════
STREAMS = ("weather", "pv_a1", "pv_a2", "pv_a3", "pv_a4", "pv_b",
           "load_a1", "load_a2", "load_a3", "load_b", "prices", "defects")


def build(seed: int):
    #   One independent child generator per component, in a FIXED order. The
    #   order is part of the dataset definition: append new streams at the end.
    children = np.random.SeedSequence(seed).spawn(len(STREAMS))
    rng = {name: np.random.default_rng(c) for name, c in zip(STREAMS, children)}
    idx = pd.date_range(f"{YEAR}-01-01", f"{YEAR + 1}-01-01",
                        freq="15min", inclusive="left")

    k_step, k_day, t_step, _ = weather(rng["weather"], idx)
    ghi = clear_sky_ghi(idx)

    def pv(stream, kwp, y=900.0):
        #   Each array sees the shared weather plus its own small mismatch
        #   (orientation, shading, inverter).
        own = np.clip(1.0 + ar1(rng[stream], len(idx), 0.95, 0.01), 0.9, 1.1)
        return pv_profile(ghi, k_step, kwp, y) * own

    sites = pd.DataFrame(index=idx)
    #   Block A: four stairwells of one building, 12 kWp on each roof section.
    #   Stairwell 1 has more heat pumps and an EV, stairwell 2 none, stairwell 3
    #   is the largest. Stairwell 4 has panels and a battery but no metered load.
    sites["block_a_sw1_pv"]   = pv("pv_a1", 12.0)
    sites["block_a_sw1_load"] = residential_load(rng["load_a1"], idx, t_step, 20, 6, 1)
    sites["block_a_sw2_pv"]   = pv("pv_a2", 12.0)
    sites["block_a_sw2_load"] = residential_load(rng["load_a2"], idx, t_step, 18, 0, 0)
    sites["block_a_sw3_pv"]   = pv("pv_a3", 12.0)
    sites["block_a_sw3_load"] = residential_load(rng["load_a3"], idx, t_step, 24, 3, 0)
    sites["block_a_sw4_pv"]   = pv("pv_a4", 12.0)
    #   Block B: a large array on the facilities roof, sized above the export
    #   limit of its two 3x35 A connections.
    sites["block_b_fac_pv"]   = pv("pv_b", 78.0, 930.0)
    sites["block_b_fac_load"] = facility_load(rng["load_b"], idx, t_step)

    prices = market_prices(rng["prices"], idx, ghi, k_day)

    # -- injected defects ---------------------------------------------------
    night = (idx.hour < 4) | (idx.hour >= 23)
    for day in ("2025-03-18", "2025-06-04", "2025-06-04", "2025-10-09"):
        cand = np.flatnonzero(night & (idx.normalize() == pd.Timestamp(day)))
        pick = rng["defects"].choice(cand, size=2, replace=False)
        sites.iloc[pick, sites.columns.get_loc("block_b_fac_pv")] = \
            -rng["defects"].uniform(0.02, 0.15, size=2)
    #   A two-step blank in one load column (not a missing row).
    for ts in ("2025-06-05 03:00", "2025-06-05 03:15",
               "2025-11-20 14:30", "2025-11-20 14:45"):
        sites.loc[pd.Timestamp(ts), "block_a_sw2_load"] = np.nan
    #   Two missing timestamps: the rows are absent from BOTH files.
    drop = pd.DatetimeIndex(["2025-06-06 10:00", "2025-06-06 10:15"])
    sites = sites.drop(drop)
    prices = prices.drop(drop)
    return sites, prices


def describe(sites: pd.DataFrame, prices: pd.DataFrame) -> None:
    """Print the statistics that matter for whether the demo exercises the model."""
    lim = 24.15
    print("\n  site profiles")
    for c in sites.columns:
        s = sites[c]
        e = s.sum() * DT / 1000.0
        line = f"    {c:<20} {e:8.1f} MWh/yr   max {s.max():6.1f} kW"
        if c.endswith("_load") and c.startswith("block_a"):
            line += f"   steps > {lim} kW: {int((s > lim).sum())}"
        print(line)
    net_b = sites["block_b_fac_pv"] - sites["block_b_fac_load"]
    print(f"    block_b export > {2*lim:.1f} kW: {int((net_b > 2*lim).sum())} steps")
    dam = prices["dam_eur_per_mwh"]
    print("\n  prices")
    print(f"    DAM mean {dam.mean():6.1f}  min {dam.min():7.1f}  max {dam.max():6.1f}"
          f"  negative hours {int((dam < 0).sum() / 4)}")
    idm = prices["idm_eur_per_mwh"]
    print(f"    IDM mean {idm.mean():6.1f}  std(IDM-DAM) {(idm - dam).std():5.1f}")
    a_u, a_d = prices["afrr_alpha_up"], prices["afrr_alpha_down"]
    print(f"    aFRR activated up {a_u.mean()*100:4.1f} %, down {a_d.mean()*100:4.1f} %,"
          f" neither {((a_u == 0) & (a_d == 0)).mean()*100:4.1f} %")
    print(f"    aFRR down price < 0 in {(prices['afrr_down_eur_per_mwh'] < 0).mean()*100:4.1f} % of ISPs")
    print(f"    FCR block price mean {prices['fcr_eur_per_mw_block'].mean():5.1f} EUR/MW")
    rs = prices["regulation_state"]
    print("    regulation state  " + "  ".join(
        f"RS {k:+d}: {(rs == k).mean()*100:4.1f} %" for k in (1, -1, 0, 2)))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write the synthetic demo dataset.")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args(argv)

    sites, prices = build(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fmt = "%Y-%m-%d %H:%M"
    sites.index.name = prices.index.name = "timestamp"
    sites.to_csv(out / "site_profiles.csv", float_format="%.3f",
                 date_format=fmt)
    prices.to_csv(out / "market_prices.csv", float_format="%.2f",
                  date_format=fmt)
    print(f"  written {out / 'site_profiles.csv'}  ({len(sites):,} rows)")
    print(f"  written {out / 'market_prices.csv'}  ({len(prices):,} rows)")
    describe(sites, prices)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
