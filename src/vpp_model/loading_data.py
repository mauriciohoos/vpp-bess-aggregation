"""
loading_data.py
===============

Read the model inputs off disk and put them on one common time grid.

    load_site_profiles(start, end, path)   per-site PV and load profiles for the
                                           requested window, plus the step
                                           count, the timestamp index and a
                                           data-quality report
    load_market_prices(start, end, path)   every market price series the
                                           configuration switches on, as a
                                           MarketPrices container

FILE FORMAT
-----------
Both inputs are plain CSV files with one `timestamp` column (naive local time,
one row per 15-minute step) and one column per series. The demo dataset in
data/demo/ is the reference example; scripts/generate_demo_data.py writes it.

Site profiles, in kW (average power over the step):

    timestamp, <site>_pv, <site>_load, <other site>_pv, ...

A site is identified by the prefix before "_pv" / "_load". A site may have only
one of the two columns: a missing column is read as zero (a PV-only connection
has no "_load" column, a facility without panels has no "_pv" column). A battery
with neither -- a community battery that exists purely for aggregation -- needs
no column at all; it is built from zeros in run_simulation.py.

Market prices:

    dam_eur_per_mwh          day-ahead price                    [EUR/MWh]
    idm_eur_per_mwh          intraday price                     [EUR/MWh]
    afrr_up_eur_per_mwh      aFRR energy price, upward          [EUR/MWh]
    afrr_down_eur_per_mwh    aFRR energy price, downward        [EUR/MWh]
    afrr_alpha_up            1 if the TSO activated upward aFRR in the step
    afrr_alpha_down          1 if the TSO activated downward aFRR in the step
    fcr_eur_per_mw_block     FCR capacity price per 4-hour block [EUR/MW]
    imb_surplus_eur_per_mwh  imbalance price paid to a BRP with a SURPLUS
                                                                [EUR/MWh]
    imb_shortage_eur_per_mwh imbalance price paid by a BRP with a SHORTAGE
                                                                [EUR/MWh]
    regulation_state         TenneT regulation state of the ISP: +1 (up
                             only, system short), -1 (down only, system
                             long), 0 (none), 2 (both directions)

Only the columns of the markets switched on in MarketConfiguration are needed.

Every series is reindexed onto the same (start, end, dt) grid before it is
returned, so n_t is identical across all inputs by construction. A length
mismatch between a measurement array and a price array would not raise anywhere
downstream -- it would misalign every subsequent step by one and produce results
that look entirely plausible -- so it is ruled out here, at the door.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data_checking import (audit_frame, QualityPolicy, PRICE_POLICY,
                            ACTIVATION_COLUMNS, REGULATION_STATE_COLUMN,
                            default_data_dir)
from .dataclass_collection import MarketPrices


SITE_FILE   = "site_profiles.csv"
PRICE_FILE  = "market_prices.csv"
TIMESTAMP   = "timestamp"


# ═════════════════════════════════════════════════════════════════════════════
#  SHARED HELPERS
# ═════════════════════════════════════════════════════════════════════════════
def _grid(start, end, dt: float) -> pd.DatetimeIndex:
    """
    The complete step grid of the window. `end` is EXCLUSIVE: a request for
    2025-06-01 -> 2025-06-02 at dt = 0.25 h yields 96 steps, not 97.

    Built from the requested dates, not from the file, so a gap in the file
    becomes a visible missing timestamp rather than a quietly shorter array.
    """
    step_min = int(round(dt * 60))
    begin = pd.to_datetime(start)
    last  = pd.to_datetime(end) - pd.Timedelta(minutes=step_min)
    if last < begin:
        raise ValueError(f"empty window: start={start!r}, end={end!r}")
    return pd.date_range(start=begin, end=last, freq=f"{step_min}min")


def _read(path, timestamp_col: str = TIMESTAMP) -> pd.DataFrame:
    """Read one CSV with a timestamp index, sorted, with stripped headers."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Generate the demo data with "
            f"`python scripts/generate_demo_data.py`, or pass the path to "
            f"your own file.")
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    if timestamp_col not in df.columns:
        raise KeyError(f"{path.name}: no '{timestamp_col}' column; "
                       f"found {list(df.columns)[:8]}...")
    df.index = pd.to_datetime(df.pop(timestamp_col))
    return df.sort_index()


def _resolve(path, filename: str) -> Path:
    """An explicit path wins; otherwise the default data folder."""
    if path is None:
        return default_data_dir() / filename
    p = Path(path)
    return p / filename if p.is_dir() else p


def _print_quality_default() -> bool:
    """
    print_quality=None means "ask the configuration", so the switch has ONE
    home: OutputConfiguration.report_data_quality in configurations.py.

    The CLASS default is read, not a live instance: the loaders are called
    before any per-run configuration exists and must not depend on one.
    Passing True or False explicitly still wins.
    """
    try:
        from .configurations import OutputConfiguration
        return bool(OutputConfiguration().report_data_quality)
    except Exception:
        #   A missing switch should never mean "print nothing".
        return True


# ═════════════════════════════════════════════════════════════════════════════
#  SITE PROFILES
# ═════════════════════════════════════════════════════════════════════════════
def site_keys(columns) -> list[str]:
    """
    The site keys present in a header, in order of first appearance.

    "block_a_sw1_pv", "block_a_sw1_load", "block_b_fac_pv" ->
    ["block_a_sw1", "block_b_fac"]
    """
    keys = []
    for c in columns:
        for suffix in ("_pv", "_load"):
            if str(c).endswith(suffix):
                k = str(c)[: -len(suffix)]
                if k not in keys:
                    keys.append(k)
    return keys


def load_site_profiles(start: str,
                       end: str,
                       path=None,
                       *,
                       dt: float = 0.25,
                       policy: QualityPolicy | None = None,
                       print_quality: bool | None = None,
                       timestamp_col: str = TIMESTAMP):
    """
    Load every site's PV and load profile for one window.

    Every column is audited before it is returned (see data_checking.py):
    negative readings are clipped to zero, gaps of up to one hour are linearly
    interpolated, and a longer gap RAISES instead of being invented. The audit
    is printed when print_quality is True and summarised to its warnings
    otherwise.

    Parameters
        start, end     window; `end` is exclusive
        path           a CSV file or a folder holding site_profiles.csv;
                       None = the demo data folder
        dt             step length [h]
        policy         QualityPolicy; None = the default (clip, raise on long gap)

    Returns
        sites      : {site_key: (pv_kw, load_kw)}, both numpy arrays of length n_t
        n_t        : number of steps
        timestamps : list of pandas Timestamps
        quality    : {"sites": DataQualityReport}
    """
    if print_quality is None:
        print_quality = _print_quality_default()

    file = _resolve(path, SITE_FILE)
    raw = _read(file, timestamp_col)
    expected = _grid(start, end, dt)

    keys = site_keys(raw.columns)
    if not keys:
        raise ValueError(
            f"{file.name}: no '<site>_pv' or '<site>_load' columns found.")
    channels = [c for c in raw.columns if c.endswith(("_pv", "_load"))]

    window = raw.loc[expected[0]:expected[-1], channels]
    clean, report = audit_frame(
        window, columns=channels, dt=dt,
        source=f"site profiles ({file.name})",
        policy=policy, expected_index=expected)
    #   quiet=True keeps the ⚠ lines (unfilled gaps, frozen meters) and drops
    #   only the table -- see DataQualityReport.print_summary.
    report.print_summary(quiet=not print_quality)

    n_t = len(expected)
    zeros = np.zeros(n_t, dtype=float)
    sites = {}
    for k in keys:
        pv   = clean[f"{k}_pv"].to_numpy(float)   if f"{k}_pv"   in clean else zeros.copy()
        load = clean[f"{k}_load"].to_numpy(float) if f"{k}_load" in clean else zeros.copy()
        sites[k] = (pv, load)

    return sites, n_t, list(expected), {"sites": report}


# ═════════════════════════════════════════════════════════════════════════════
#  MARKET PRICES
# ═════════════════════════════════════════════════════════════════════════════
def load_market_prices(start: str,
                       end: str,
                       path=None,
                       market_config=None,
                       *,
                       dt: float = 0.25,
                       print_quality: bool | None = None,
                       timestamp_col: str = TIMESTAMP) -> MarketPrices:
    """
    Load the price series of every market the configuration switches on.

    Prices are audited with PRICE_POLICY: negative prices are counted and
    reported but NEVER altered, because negative day-ahead and imbalance prices
    are real and are exactly the hours a battery earns most in.

    The aFRR activation flags (alpha) are not prices and are not interpolated:
    a step the file does not cover is read as "not activated", i.e. no bid can
    be delivered there. That is the conservative reading -- it can only remove
    revenue, never invent it. The imbalance regulation state is treated the
    same way: an uncovered step is regulation state 0, in which the default
    system-aligned rule takes no deliberate position.

    The aFRR CAPACITY price is not read from the file; it is the constant
    MarketConfiguration.afrr.capacity_price_euro_per_mw, as the capacity
    product is only modelled when capacity_toggle is switched on.

    Parameters
        start, end      window; `end` is exclusive
        path            a CSV file or a folder holding market_prices.csv;
                        None = the demo data folder
        market_config   MarketConfiguration; None = every market on. The
                        per-market toggles decide what is loaded.

    Returns
        MarketPrices with every switched-on series of length n_t
    """
    if print_quality is None:
        print_quality = _print_quality_default()
    if market_config is None:
        from .configurations import MarketConfiguration
        market_config = MarketConfiguration()

    file = _resolve(path, PRICE_FILE)
    raw = _read(file, timestamp_col)
    expected = _grid(start, end, dt)
    n_t = len(expected)
    prices = MarketPrices()
    #   Selection follows the per-market TOGGLES, not MarketConfiguration.enabled.
    #   enabled=False pins every market variable to zero inside the optimiser,
    #   but the products are still declared there and their price series still
    #   validated, so they are loaded either way.

    want = []
    if market_config.day_ahead.toggle:
        want.append("dam_eur_per_mwh")
    if market_config.intraday.toggle:
        want.append("idm_eur_per_mwh")
    if market_config.fcr.toggle:
        want.append("fcr_eur_per_mw_block")
    if market_config.afrr.toggle:
        want += ["afrr_up_eur_per_mwh", "afrr_down_eur_per_mwh"]
    imb_on = bool(getattr(getattr(market_config, "imbalance", None),
                          "toggle", False))
    if imb_on:
        want += ["imb_surplus_eur_per_mwh", "imb_shortage_eur_per_mwh"]

    indicators = ((list(ACTIVATION_COLUMNS) if market_config.afrr.toggle else [])
                  + ([REGULATION_STATE_COLUMN] if imb_on else []))
    missing = [c for c in want + indicators if c not in raw.columns]
    if missing:
        raise KeyError(
            f"{file.name}: the configuration switches on markets whose columns "
            f"are missing: {missing}. Either add them to the file or switch "
            f"the market off in MarketConfiguration.")

    if want:
        window = raw.loc[expected[0]:expected[-1], want]
        clean, report = audit_frame(
            window, columns=want, dt=dt,
            source=f"market prices ({file.name})",
            policy=PRICE_POLICY, expected_index=expected)
        report.print_summary(quiet=not print_quality)
        unfilled = [c for c in want if clean[c].isna().any()]
        if unfilled:
            raise ValueError(
                f"{file.name}: price series {unfilled} do not cover the window "
                f"{expected[0]} → {expected[-1]}. Choose a covered window.")
    else:
        clean = pd.DataFrame(index=expected)

    if market_config.day_ahead.toggle:
        prices.Day_Ahead = clean["dam_eur_per_mwh"].to_numpy(float)
    if market_config.intraday.toggle:
        prices.Intraday = clean["idm_eur_per_mwh"].to_numpy(float)
    if market_config.fcr.toggle:
        prices.FCR = clean["fcr_eur_per_mw_block"].to_numpy(float)
    if market_config.afrr.toggle:
        alpha = (raw.loc[expected[0]:expected[-1], list(ACTIVATION_COLUMNS)]
                    .reindex(expected).fillna(0.0))
        covered = int(raw.index.isin(expected).sum())
        if covered < n_t:
            print(f"  aFRR: file covers {covered}/{n_t} steps of the requested "
                  f"window; the rest is treated as non-activated.")
        #   Any non-zero entry counts as an activation; the optimiser expects
        #   a clean 0/1 indicator.
        prices.aFRR_alpha_up   = (alpha["afrr_alpha_up"].to_numpy(float)   > 0.5).astype(float)
        prices.aFRR_alpha_down = (alpha["afrr_alpha_down"].to_numpy(float) > 0.5).astype(float)
        prices.aFRR_Energy_up   = clean["afrr_up_eur_per_mwh"].to_numpy(float)
        prices.aFRR_Energy_down = clean["afrr_down_eur_per_mwh"].to_numpy(float)
        prices.aFRR_Capacity = np.full(
            n_t, float(market_config.afrr.capacity_price_euro_per_mw))
    if imb_on:
        rs = (raw.loc[expected[0]:expected[-1], REGULATION_STATE_COLUMN]
                 .reindex(expected).fillna(0.0).round().astype(int))
        bad = sorted(set(rs.unique()) - {-1, 0, 1, 2})
        if bad:
            raise ValueError(f"{file.name}: regulation_state must be one of "
                             f"-1, 0, 1, 2; found {bad}.")
        prices.Imb_Surplus      = clean["imb_surplus_eur_per_mwh"].to_numpy(float)
        prices.Imb_Shortage     = clean["imb_shortage_eur_per_mwh"].to_numpy(float)
        prices.Regulation_State = rs.to_numpy(int)

    return prices
