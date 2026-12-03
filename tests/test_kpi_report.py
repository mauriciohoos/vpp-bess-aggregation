"""
Verify the period KPI report against inputs whose answers are known by hand.

The period tables re-derive every number from the raw arrays instead of
re-slicing the orchestrator's sums. That is what makes them worth having -- and
also what makes them capable of being confidently wrong. A capture rate with the
ratio upside down, a week label off by one, an FCR block counted in the wrong
period: each produces a plausible table that no reviewer would catch, and each
is caught here by constructing input whose correct output is arithmetic rather
than a matter of opinion.

The reconciliation test is the important one: it proves that the sum over
periods returns the whole-run scalar, which is the only property a results
section leans on when it quotes a weekly figure next to an annual one.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vpp_model import kpi_report as K
from vpp_model import reporting
from vpp_model.configurations import (BatteryConfiguration, LocalServiceConfiguration,
                                      MarketConfiguration, FCRConfiguration,
                                      aFRRConfiguration, OutputConfiguration,
                                      ObjectiveConfiguration, SolverConfiguration,
                                      RetailConfiguration)
from vpp_model.dataclass_collection import EnergySystem, MarketPrices

DT     = 0.25
DAYS   = 10
N_T    = int(DAYS * 24 / DT)          # 10 days = 960 steps
START  = "2024-09-01"                 # a Sunday: ISO week 35 holds ONE day
STEPS_PER_BLOCK = 16


# ═══════════════════════════════════════════════════════════════════════════════
#  FIXTURES
# ═══════════════════════════════════════════════════════════════════════════════
def _timestamps():
    return pd.date_range(START, periods=N_T, freq="15min").tolist()


def _profiles(seed=5, pv_scale=1.0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(START, periods=N_T, freq="15min")
    h   = idx.hour.values + idx.minute.values / 60.0
    pv   = pv_scale * np.clip(70 * np.sin(np.pi * (h - 6) / 12), 0, None)
    load = 30 + 14 * np.exp(-0.5 * ((h - 19) / 2.0) ** 2)
    load = load * (1 + 0.02 * rng.standard_normal(N_T))
    return pv, load


def _system(name="Site A", households=58, residential=True, limit=50.0,
            shaving=True):
    pv, load = _profiles()
    return EnergySystem(
        name           = name,
        load_name      = f"P_{name}",
        battery_config = BatteryConfiguration(capacity_kwh=100.0),
        local_config   = LocalServiceConfiguration(
            peak_limit_import_kw = limit, peak_import_toggle = shaving,
            peak_limit_export_kw = limit, peak_export_toggle = shaving),
        pv_profile     = pv,
        load_profile   = load,
        households     = households,
        residential    = residential)


def _site_result(system, house_imp=None, house_exp=None,
                 grid_imp=None, grid_exp=None):
    """
    A site_results entry as the orchestrator builds it.

    Defaults: the household flow is the no-battery flow (so tenant cost equals
    the baseline and savings are exactly zero -- a fixture whose expected answer
    is a number, not an approximation), and the physical flow equals it.
    """
    pv, load = np.asarray(system.pv_profile), np.asarray(system.load_profile)
    net = load - pv
    h_i = np.maximum(net, 0.0)  if house_imp is None else house_imp
    h_e = np.maximum(-net, 0.0) if house_exp is None else house_exp
    return {
        "name": system.name, "pv": pv, "load": load,
        "house_import": h_i, "house_export": h_e,
        "grid_import": h_i if grid_imp is None else grid_imp,
        "grid_export": h_e if grid_exp is None else grid_exp,
        # Market flows default to zero; a test that cares overrides them.
        "p_in_market": np.zeros(N_T), "p_out_market": np.zeros(N_T),
        "p_afrr_egy_down": np.zeros(N_T),
    }


def _prices(flat_afrr_cap=True):
    rng   = np.random.default_rng(3)
    hours = np.arange(N_T) * DT
    dam   = 70 + 50 * np.sin(2 * np.pi * (hours - 4) / 24) + 6 * rng.standard_normal(N_T)
    return MarketPrices(
        FCR              = np.full(N_T, 12.0),
        aFRR_Capacity    = (np.full(N_T, 20.0) if flat_afrr_cap
                            else 20.0 + 4.0 * rng.standard_normal(N_T)),
        aFRR_Energy_up   = dam + 60,
        aFRR_Energy_down = dam - 140,
        aFRR_alpha_up    = (rng.random(N_T) > 0.5).astype(float),
        aFRR_alpha_down  = (rng.random(N_T) > 0.5).astype(float),
        Day_Ahead        = dam,
        Intraday         = dam + 4 * rng.standard_normal(N_T),
    )


def _vpp_series(**over):
    base = {k: np.zeros(N_T) for k in (
        "p_fcr_up", "p_fcr_down", "p_afrr_up", "p_afrr_down",
        "p_afrr_egy_up", "p_afrr_egy_down",
        "p_dam_sell", "p_dam_buy", "p_idm_sell", "p_idm_buy")}
    base.update(over)
    return base


def _periods(freq="ISO_WEEK"):
    return K.build_periods(_timestamps(), N_T, DT, freq)


def _dam_only():
    cfg = MarketConfiguration(fcr=FCRConfiguration(toggle=False),
                              afrr=aFRRConfiguration(toggle=False))
    cfg.intraday.toggle = False
    return cfg


# ═══════════════════════════════════════════════════════════════════════════════
#  PERIOD AXIS
# ═══════════════════════════════════════════════════════════════════════════════
def test_iso_weeks_start_on_monday_and_report_coverage():
    f = _periods("ISO_WEEK").frame.set_index("period")
    # 2024-09-01 is a Sunday -> ISO week 35 holds exactly that one day.
    assert list(f.index) == ["2024-W35", "2024-W36", "2024-W37"]
    assert f.loc["2024-W35", "n_steps"] == 96
    assert f.loc["2024-W36", "n_steps"] == 672                 # a full week
    assert f.loc["2024-W36", "coverage"] == pytest.approx(1.0, abs=1e-12)
    assert not bool(f.loc["2024-W36", "partial"])
    assert bool(f.loc["2024-W35", "partial"])
    assert f.loc["2024-W35", "coverage"] == pytest.approx(96 / 672, abs=1e-12)
    assert f.loc["2024-W36", "season"] == "2024-SON"
    assert int(f["n_steps"].sum()) == N_T, "periods do not partition the horizon"


@pytest.mark.parametrize("freq", ["ISO_WEEK", "MONTH", "DAY", "SEASON", "ALL"])
def test_every_step_lands_in_exactly_one_period(freq):
    seen = np.concatenate([pos for _, pos in _periods(freq)])
    assert np.array_equal(np.sort(seen), np.arange(N_T))


def test_missing_timestamps_raise_rather_than_invent_a_calendar():
    with pytest.raises(ValueError, match="timestamps"):
        K.build_periods(None, N_T, DT, "ISO_WEEK")
    with pytest.raises(ValueError, match="n_t"):
        K.build_periods(_timestamps()[:10], N_T, DT, "ISO_WEEK")
    with pytest.raises(ValueError, match="Unknown report period"):
        K.build_periods(_timestamps(), N_T, DT, "fortnightly")


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP PRODUCTS
# ═══════════════════════════════════════════════════════════════════════════════
def test_vwap_and_capture_are_hand_checkable():
    """
    Two active steps, chosen so every statistic is arithmetic:
        step 0: 100 kW at 200 EUR/MWh
        step 1: 300 kW at 100 EUR/MWh
    energy  = (100+300)*0.25 = 100 kWh = 0.1 MWh
    VWAP    = (200*25 + 100*75) / 100 = 125 EUR/MWh
    revenue = 200*0.025 + 100*0.075 = 12.5 EUR
    """
    price = np.full(N_T, 100.0)
    price[0] = 200.0
    sell = np.zeros(N_T)
    sell[0], sell[1] = 100.0, 300.0
    prices = _prices()
    prices.Day_Ahead = price
    prods = K.collect_products(_dam_only(), prices,
                               _vpp_series(p_dam_sell=sell), N_T, DT)
    tbl = K.market_step_table(prods, _periods("ALL"))
    row = tbl[(tbl["market"] == "DAM") & (tbl["side"] == "sell")].iloc[0]

    assert row["steps_active"] == 2
    assert row["energy_kwh"] == pytest.approx(100.0, abs=1e-9)
    assert row["vwap_eur_per_mwh"] == pytest.approx(125.0, abs=1e-9)
    assert row["revenue_eur"] == pytest.approx(12.5, abs=1e-9)
    assert row["max_position_kw"] == pytest.approx(300.0, abs=1e-9)
    assert row["best_price_eur_per_mwh"] == pytest.approx(200.0, abs=1e-9)
    mean_col = ("mean_price_active_eur_mwh" if "mean_price_active_eur_mwh" in row
                else "mean_price_active_eur_per_mwh")
    assert row[mean_col] == pytest.approx(150.0, abs=1e-9)
    # benchmark = mean over ALL steps (the product was available in each)
    bench = float(price.mean())
    assert row["market_avg_eur_per_mwh"] == pytest.approx(bench, abs=1e-9)
    assert row["capture_pct"] == pytest.approx(100.0 * 125.0 / bench, abs=1e-9)
    assert row["capture_pct"] > 100.0, "sold above the average but capture < 100 %"


def test_capture_orientation_per_product_family():
    """>100 % must mean 'better than the period average' for every family."""
    price = np.full(N_T, 100.0)
    price[0] = 50.0                      # bought at half the average
    cheap = np.zeros(N_T)
    cheap[0] = 100.0

    prices = _prices()
    prices.Day_Ahead = price
    prods = K.collect_products(_dam_only(), prices,
                               _vpp_series(p_dam_buy=cheap), N_T, DT)
    tbl = K.market_step_table(prods, _periods("ALL"))
    #   The sell row exists too, with zero volume: the market WAS modelled and
    #   the fleet chose not to sell, which is not the same as "not modelled".
    buy = tbl[tbl["side"] == "buy"].iloc[0]
    assert buy["capture_pct"] == pytest.approx(
        100.0 * float(price.mean()) / 50.0, abs=1e-9)
    assert 199.0 < buy["capture_pct"] < 200.0
    assert buy["revenue_eur"] < 0, "a purchase must enter the ledger as a cost"

    # aFRR down: revenue = -price*E, so a MORE NEGATIVE price is better.
    dn_price = np.full(N_T, -30.0)
    dn_price[0] = -60.0
    dn_power = np.zeros(N_T)
    dn_power[0] = 100.0
    prices2 = _prices()
    prices2.aFRR_Energy_down = dn_price
    prices2.aFRR_alpha_down  = np.ones(N_T)
    cfg2 = MarketConfiguration(fcr=FCRConfiguration(toggle=False))
    cfg2.day_ahead.toggle = cfg2.intraday.toggle = False
    prods2 = K.collect_products(cfg2, prices2,
                                _vpp_series(p_afrr_egy_down=dn_power), N_T, DT)
    dn = [r for _, r in K.market_step_table(prods2, _periods("ALL")).iterrows()
          if r["side"] == "down"][0]
    assert dn["revenue_eur"] > 0, "paid-to-absorb must earn, not cost"
    #   capture = (-achieved) / (-benchmark)
    assert dn["capture_pct"] == pytest.approx(
        100.0 * 60.0 / -float(dn_price.mean()), abs=1e-9)
    assert 199.0 < dn["capture_pct"] < 200.0


def test_flat_benchmark_suppresses_the_capture_rate():
    """A constant price cannot be beaten; 100 % there is arithmetic, not a result."""
    prices = _prices(flat_afrr_cap=True)
    cap = np.zeros(N_T)
    cap[:64] = 500.0
    cfg = MarketConfiguration(fcr=FCRConfiguration(toggle=False),
                              afrr=aFRRConfiguration(capacity_toggle=True))
    cfg.day_ahead.toggle = cfg.intraday.toggle = False
    prods = K.collect_products(cfg, prices, _vpp_series(p_afrr_up=cap), N_T, DT)
    up = K.market_block_table(prods, _periods("ALL"))
    up = up[up["side"] == "up"].iloc[0]
    assert np.isnan(up["capture_pct"])
    assert up["vw_price"] == pytest.approx(20.0, abs=1e-9)


def test_afrr_energy_denominator_is_the_activation_not_the_period():
    gamma = np.zeros(N_T)
    gamma[:100] = 1.0                    # TSO called in 100 steps
    power = np.zeros(N_T)
    power[:40] = 200.0                   # delivered in 40 of them
    prices = _prices()
    prices.aFRR_alpha_up = gamma
    cfg = MarketConfiguration(fcr=FCRConfiguration(toggle=False))
    cfg.day_ahead.toggle = cfg.intraday.toggle = False
    prods = K.collect_products(cfg, prices, _vpp_series(p_afrr_egy_up=power),
                               N_T, DT, alpha_up=gamma, alpha_down=gamma)
    up = [r for _, r in K.market_step_table(prods, _periods("ALL")).iterrows()
          if r["side"] == "up"][0]
    assert up["steps_in_period"] == N_T
    assert up["steps_available"] == 100
    assert up["steps_active"] == 40
    assert up["active_pct_of_available"] == pytest.approx(40.0, abs=1e-9)


# ═══════════════════════════════════════════════════════════════════════════════
#  BLOCK PRODUCTS
# ═══════════════════════════════════════════════════════════════════════════════
def _fcr_only():
    cfg = MarketConfiguration(afrr=aFRRConfiguration(toggle=False))
    cfg.day_ahead.toggle = cfg.intraday.toggle = False
    return cfg


def test_fcr_blocks_are_counted_as_blocks():
    """
    Three 4-h blocks won at 1000 kW out of 60 available in 10 days.
    FCR price 12 EUR/MW per block -> revenue = 3 * 1 MW * 12 = 36 EUR.
    """
    p = np.zeros(N_T)
    for b in (0, 5, 11):
        p[b * STEPS_PER_BLOCK:(b + 1) * STEPS_PER_BLOCK] = 1000.0
    prods = K.collect_products(_fcr_only(), _prices(),
                               _vpp_series(p_fcr_up=p), N_T, DT)
    row = K.market_block_table(prods, _periods("ALL")).iloc[0]

    assert row["blocks_available"] == DAYS * 6 == 60
    assert row["blocks_won"] == 3
    assert row["block_win_pct"] == pytest.approx(5.0, abs=1e-9)
    assert row["blocks_split"] == 0
    assert row["revenue_eur"] == pytest.approx(36.0, abs=1e-9)
    assert row["capacity_mwh"] == pytest.approx(3 * 1.0 * 4.0, abs=1e-9)
    assert row["max_awarded_mw"] == pytest.approx(1.0, abs=1e-9)
    assert row["volume_unit"] == "MWh (capacity)"
    assert "energy_kwh" not in row.index, "capacity and energy share a column"


def test_a_block_cut_by_a_window_boundary_is_flagged():
    """The diagnostic that catches a commitment which is not a multiple of 16."""
    p = np.zeros(N_T)
    p[0:8]  = 800.0        # first half of block 0 ...
    p[8:16] = 400.0        # ... re-planned to another volume mid-product
    prods = K.collect_products(_fcr_only(), _prices(),
                               _vpp_series(p_fcr_up=p), N_T, DT)
    row = K.market_block_table(prods, _periods("ALL")).iloc[0]
    assert row["blocks_won"] == 1
    assert row["blocks_split"] == 1


# ═══════════════════════════════════════════════════════════════════════════════
#  SITES
# ═══════════════════════════════════════════════════════════════════════════════
def test_savings_pct_survives_a_negative_net_baseline():
    """
    The failure the import-cost denominator exists for. A PV-heavy site earns
    more from feed-in than it pays for import, so the NET baseline is negative
    while the import cost stays positive and the percentage stays meaningful.

    Peak shaving is OFF so no export limit binds: this isolates the DENOMINATOR
    question from the export-clipping question, which has its own test below.
    """
    system = _system(shaving=False)
    system = EnergySystem(**{**system.__dict__,
                             "pv_profile": system.pv_profile * 6.0})
    res = _site_result(system)
    pi = np.full(N_T, 0.30)
    pe = np.full(N_T, 0.10)
    imp_cost = K.baseline_import_cost(system.pv_profile, system.load_profile, pi, DT)
    net_base = K.compute_baseline_tenant_cost(system.pv_profile,
                                              system.load_profile, pi, pe, DT)
    assert net_base < 0.0, "fixture is not a net exporter -- test proves nothing"
    res["house_import"] = res["house_import"] * 0.9        # 10 % less import

    row = K.site_table([res], [system], _periods("ALL"), pi, pe).iloc[0]
    assert row["baseline_cost_eur"] < 0.0
    assert row["baseline_import_cost_eur"] > 0.0
    assert row["savings_pct_of_import_cost"] == pytest.approx(
        100.0 * (0.1 * imp_cost) / imp_cost, abs=1e-6)


@pytest.mark.parametrize("pe_val", [0.10, -0.15])
def test_baseline_export_is_clipped_to_the_connection_limit(pe_val):
    """
    The no-battery reference cannot export more than the connection can carry.

      1. NO LIMIT reproduces the unclipped number exactly.
      2. The clipped reference differs from the unclipped one by EXACTLY the
         shed energy times the export price.
      3. The SIGN of the effect follows the tariff: at a positive feed-in the
         clipped baseline is more expensive (income the cable could never have
         earned is removed), at a negative feed-in it is cheaper (a cost that
         could never have been incurred is removed).
    """
    system = _system()                       # 50 kW export limit
    pv = system.pv_profile * 6.0             # deliberately oversized array
    load = system.load_profile
    lim = system.local_config.peak_limit_export_kw
    pi = np.full(N_T, 0.30)
    pe = np.full(N_T, pe_val)

    surplus = np.maximum(pv - load, 0.0)
    shed_kwh = float(np.sum(np.maximum(surplus - lim, 0.0)) * DT)
    assert shed_kwh > 0.0, "fixture never reaches the limit -- test proves nothing"

    free = K.compute_baseline_tenant_cost(pv, load, pi, pe, DT)
    assert K.compute_baseline_tenant_cost(
        pv, load, pi, pe, DT, peak_limit_export_kw=None) == free
    clipped = K.compute_baseline_tenant_cost(pv, load, pi, pe, DT,
                                             peak_limit_export_kw=lim)
    assert clipped - free == pytest.approx(pe_val * shed_kwh, abs=1e-9)
    assert (clipped > free) if pe_val > 0 else (clipped < free)


def test_violations_split_into_local_and_market_caused():
    system = _system(limit=50.0)
    res = _site_result(system)
    # The household flow already breaches in 3 steps; market dispatch adds 2.
    res["house_import"] = res["house_import"].copy()
    res["house_import"][[10, 11, 12]] = 60.0              # 10 kW over, 3 steps
    grid = res["house_import"].copy()
    grid[[20, 21]] = 70.0                                 # 20 kW over, 2 steps
    res["grid_import"] = grid

    row = K.site_table([res], [system], _periods("ALL"),
                       np.full(N_T, 0.3), np.full(N_T, 0.1)).iloc[0]
    #   The PRIMARY columns report the household flow, which is what the
    #   optimiser constrains. The physical meter flow is the diagnostic.
    assert row["viol_import_steps"] == 3
    assert row["viol_import_steps_physical"] == 5
    assert row["viol_import_steps_market"] == 2
    assert row["viol_import_kwh_market"] == pytest.approx(2 * 20.0 * DT, abs=1e-9)
    assert row["viol_import_mean_kw"] == pytest.approx(10.0, abs=1e-9)
    assert row["viol_import_max_kw"] == pytest.approx(10.0, abs=1e-9)


def test_facilities_units_stay_out_of_the_per_apartment_denominator():
    apt = _system("Apartments", households=58, residential=True)
    fac = _system("Facilities", households=2,  residential=False)
    per = _periods("ALL")
    sites = K.site_table([_site_result(apt), _site_result(fac)], [apt, fac], per,
                         np.full(N_T, 0.30), np.full(N_T, 0.10))
    sell = np.zeros(N_T)
    sell[:96] = 100.0
    prods = K.collect_products(_dam_only(), _prices(),
                               _vpp_series(p_dam_sell=sell), N_T, DT)
    vpp = K.vpp_table(prods, sites, per).iloc[0]
    assert vpp["apartments"] == 58
    assert vpp["market_eur_per_apartment"] == pytest.approx(
        vpp["market_total_eur"] / 58, abs=1e-9)
    assert len(sites) == 2, "the facilities site must still be reported per site"


def test_no_market_euros_are_attributed_to_a_site():
    """
    Market REVENUE must never be split per site. Market VOLUMES may appear,
    because each is that site's own dispatch as the solver decided it -- no
    attribution key is involved.
    """
    apt = _system()
    sites = K.site_table([_site_result(apt)], [apt], _periods("ALL"),
                         np.full(N_T, 0.3), np.full(N_T, 0.1))
    forbidden = [c for c in sites.columns
                 if any(k in c for k in ("revenue", "vwap", "capture",
                                         "market_total", "market_eur"))]
    assert not forbidden, f"market revenue leaked into the site table: {forbidden}"
    #   peak_max_kw_market is a kW difference (meter maximum minus household
    #   maximum), not an attributed euro, so it belongs on the allowed side.
    allowed = {"market_import_kwh", "market_export_kwh", "market_net_kwh",
               "peak_max_kw_market"}
    present = {c for c in sites.columns if "market" in c and "viol" not in c}
    assert present == allowed
    assert "markup_exposure_eur" in sites.columns


def test_market_flow_and_exposure_columns():
    """
    200 kWh bought through market positions, 50 kWh sold back: a net buyer of
    150 kWh. The exposure bound is 150 kWh x eta_ch x eta_dis x markup -- the
    round trip read off the battery configuration, so a change of the default
    efficiency cannot make this test lie.
    """
    system = _system()
    res = _site_result(system)
    mkt_in = np.zeros(N_T)
    mkt_in[:100] = 8.0                   # 100 x 8 kW x 0.25 h
    mkt_out = np.zeros(N_T)
    mkt_out[200:225] = 8.0
    res["p_in_market"], res["p_out_market"] = mkt_in, mkt_out

    row = K.site_table([res], [system], _periods("ALL"),
                       np.full(N_T, 0.30), np.full(N_T, 0.10),
                       retail_markup=0.15).iloc[0]
    assert row["market_import_kwh"] == pytest.approx(200.0, abs=1e-9)
    assert row["market_export_kwh"] == pytest.approx(50.0, abs=1e-9)
    assert row["market_net_kwh"] == pytest.approx(150.0, abs=1e-9)
    eta = system.battery_config.eta_charge * system.battery_config.eta_discharge
    assert row["markup_exposure_eur"] == pytest.approx(150.0 * eta * 0.15, abs=1e-9)

    # A net SELLER has no retail substitution to expose -> zero, not negative.
    res2 = _site_result(_system())
    res2["p_in_market"], res2["p_out_market"] = mkt_out, mkt_in
    row2 = K.site_table([res2], [system], _periods("ALL"),
                        np.full(N_T, 0.30), np.full(N_T, 0.10),
                        retail_markup=0.15).iloc[0]
    assert row2["market_net_kwh"] == -150.0
    assert row2["markup_exposure_eur"] == 0.0


def test_the_ledger_sums_savings_and_market_revenue():
    """
    With no grid tariff in the model, the VPP ledger is tenant savings plus net
    market revenue -- and per apartment divides only by the dwellings.
    """
    apt = _system()
    res = _site_result(apt)
    mkt_in = np.zeros(N_T)
    mkt_in[:100] = 8.0
    res["p_in_market"], res["p_out_market"] = mkt_in, np.zeros(N_T)
    per = _periods("ALL")
    sites = K.site_table([res], [apt], per, np.full(N_T, 0.3), np.full(N_T, 0.1),
                         retail_markup=0.15)
    sell = np.zeros(N_T)
    sell[:96] = 100.0
    prods = K.collect_products(_dam_only(), _prices(),
                               _vpp_series(p_dam_sell=sell), N_T, DT)
    vpp = K.vpp_table(prods, sites, per).iloc[0]

    assert "grid_tariff_eur" not in vpp.index
    assert vpp["total_benefit_eur"] == pytest.approx(
        vpp["tenant_savings_eur"] + vpp["market_total_eur"], abs=1e-9)
    assert vpp["market_eur_per_apartment"] == pytest.approx(
        vpp["market_total_eur"] / 58, abs=1e-9)
    assert vpp["markup_exposure_eur"] > 0.0


# ═══════════════════════════════════════════════════════════════════════════════
#  RECONCILIATION
# ═══════════════════════════════════════════════════════════════════════════════
def _reconciling_case():
    """
    Two sites, every market active, and the orchestrator's own arithmetic as
    the reference. Returns (tables, totals, market_revenue).
    """
    apt = _system("Apartments", households=58)
    fac = _system("Facilities", households=2, residential=False, limit=40.0)
    systems = [apt, fac]
    results = [_site_result(apt), _site_result(fac)]
    pi, pe  = np.full(N_T, 0.30), np.full(N_T, 0.10)
    prices  = _prices(flat_afrr_cap=False)

    rng = np.random.default_rng(9)
    fcr = np.zeros(N_T)
    for b in (0, 3, 7, 20):
        fcr[b * 16:(b + 1) * 16] = 1000.0
    vpp = _vpp_series(
        p_fcr_up   = fcr,
        p_afrr_up  = np.where(np.arange(N_T) // 16 % 5 == 0, 300.0, 0.0),
        p_afrr_egy_up   = np.where(prices.aFRR_alpha_up   > 0, 150.0, 0.0),
        p_afrr_egy_down = np.where(prices.aFRR_alpha_down > 0, 120.0, 0.0),
        p_dam_sell = np.clip(rng.normal(40, 60, N_T), 0, None),
        p_dam_buy  = np.clip(rng.normal(30, 50, N_T), 0, None),
        p_idm_sell = np.clip(rng.normal(20, 40, N_T), 0, None),
        p_idm_buy  = np.clip(rng.normal(25, 40, N_T), 0, None),
    )
    vpp["alpha_up"], vpp["alpha_down"] = prices.aFRR_alpha_up, prices.aFRR_alpha_down
    cfg = MarketConfiguration(afrr=aFRRConfiguration(capacity_toggle=True))

    #   A real per-site market import, so the market-flow diagnostics are
    #   populated rather than uniformly zero.
    for res in results:
        res["p_in_market"] = np.clip(rng.normal(15, 25, N_T), 0, None)
        res["p_out_market"] = np.zeros(N_T)

    fcr_rev = float(np.sum((prices.FCR / 16000.0) * fcr))
    cap_rev = float(np.sum((prices.aFRR_Capacity / 1000.0)
                           * (vpp["p_afrr_up"] + vpp["p_afrr_down"]) * DT))
    egy_rev = float(np.sum((prices.aFRR_Energy_up / 1000.0) * vpp["p_afrr_egy_up"] * DT)
                    - np.sum((prices.aFRR_Energy_down / 1000.0)
                             * vpp["p_afrr_egy_down"] * DT))
    dam_net = float(np.sum((prices.Day_Ahead / 1000.0)
                           * (vpp["p_dam_sell"] - vpp["p_dam_buy"]) * DT))
    idm_net = float(np.sum((prices.Intraday / 1000.0)
                           * (vpp["p_idm_sell"] - vpp["p_idm_buy"]) * DT))
    market_revenue = fcr_rev + cap_rev + egy_rev + dam_net + idm_net

    tenant = baseline = 0.0
    lim_by_name = {sy.name: (sy.local_config.peak_limit_export_kw
                             if sy.local_config.peak_export_toggle else None)
                   for sy in systems}
    for res in results:
        tenant += float(np.sum(pi * res["house_import"] * DT
                               - pe * res["house_export"] * DT))
        baseline += K.compute_baseline_tenant_cost(
            res["pv"], res["load"], pi, pe, DT,
            peak_limit_export_kw=lim_by_name.get(res["name"]))
    totals = {"tenant_cost": tenant, "baseline_cost": baseline,
              "tenant_savings": baseline - tenant,
              "market_revenue": market_revenue,
              "total_benefit": (baseline - tenant) + market_revenue}

    tables = K.build_kpi_report(
        timestamps=_timestamps(), n_t=N_T, dt=DT, commitment=64,
        energysystems=systems, site_results=results,
        price_import=pi, price_export=pe,
        market_config=cfg, market_prices=prices, vpp_series=vpp,
        retail_markup=0.15,
        periods=("ISO_WEEK", "MONTH", "DAY", "ALL"))
    return tables, totals, market_revenue


@pytest.fixture(scope="module")
def reconciling_case():
    return _reconciling_case()


def test_periods_sum_back_to_the_whole_run(reconciling_case):
    """
    A weekly figure and the whole-run figure are the same number at two
    resolutions. Checked at every resolution against the same whole-run
    scalars, and against the arithmetic the orchestrator itself uses for
    market revenue.
    """
    tables, totals, market_revenue = reconciling_case
    problems = K.reconcile(tables, totals)
    assert not problems, "\n".join(problems)

    for tag in ("week", "month", "day", "run"):
        s = (tables[tag]["market_steps"]["revenue_eur"].sum()
             + tables[tag]["market_blocks"]["revenue_eur"].sum())
        assert abs(s - market_revenue) / max(1.0, abs(market_revenue)) < 1e-9, tag
    assert tables["_meta"]["block_aligned"] is True


def test_misalignment_is_detected():
    tables = K.build_kpi_report(
        timestamps=_timestamps(), n_t=N_T, dt=DT, commitment=72,
        energysystems=[_system()], site_results=[_site_result(_system())],
        price_import=np.full(N_T, 0.3), price_export=np.full(N_T, 0.1),
        market_config=MarketConfiguration(), market_prices=_prices(),
        vpp_series=_vpp_series(), periods=("ALL",))
    assert tables["_meta"]["block_aligned"] is False      # 72 mod 16 = 8


def test_workbook_gets_one_sheet_group_per_resolution(reconciling_case):
    """
    The last link in the chain, checked without a solver: tables -> payload ->
    report.xlsx -> readable sheets. reporting.py swallows its own exceptions on
    purpose (a finished run must not die while being written down), so a broken
    sheet name would show up as a MISSING tab and nothing else. This notices.
    """
    tables, _, _ = reconciling_case
    payload = reporting.build_payload(
        market_config=MarketConfiguration(),
        objective_config=ObjectiveConfiguration(),
        solver_config=SolverConfiguration(),
        retail_config=RetailConfiguration(scenario="dynamic_tariff"),
        n_t=N_T, dt=DT, horizon=96, commitment=64,
        window_seconds=[1.0, 2.0], window_gaps=[0.001, 0.02],
        site_results=[], scr_by_name={}, shave_by_name={},
        totals={"tenant_savings": 1.0}, kpi_tables=tables)

    assert payload["kpi_sheets"], "kpi sheets never reached the payload"
    with tempfile.TemporaryDirectory() as tmp:
        path = reporting.write_xlsx_report(Path(tmp), payload)
        assert path is not None and path.exists(), "workbook not written"
        sheets = pd.read_excel(path, sheet_name=None)
    for tag in ("week", "month", "day", "run"):
        for kind in ("periods", "vpp", "blocks", "steps", "sites"):
            assert f"{kind}_{tag}" in sheets, f"missing sheet {kind}_{tag}"
    assert {"run", "totals", "systems", "windows"} <= set(sheets)
    assert len(sheets["vpp_run"]) == 1
    assert len(sheets["sites_week"]) == 2 * 3          # 2 sites x 3 ISO weeks


def test_curated_workbooks_and_figures_are_written(reconciling_case, tmp_path):
    """The two curated workbooks and the figure set, from the same tables."""
    tables, totals, _ = reconciling_case
    payload = reporting.build_payload(
        market_config=MarketConfiguration(),
        objective_config=ObjectiveConfiguration(),
        solver_config=SolverConfiguration(),
        retail_config=RetailConfiguration(scenario="dynamic_tariff"),
        n_t=N_T, dt=DT, horizon=96, commitment=64,
        window_seconds=[1.0, 2.0], window_gaps=[0.001, 0.02],
        site_results=[], scr_by_name={}, shave_by_name={},
        totals=totals, kpi_tables=tables, timestamps=_timestamps())
    assert "tables_error" not in payload, payload.get("tables_error")
    out = OutputConfiguration(report_format="xlsx", report_figure_formats=("png",))
    written = reporting.write_run_report(tmp_path, out, "", payload)
    names = {Path(p).name for p in written}
    assert {"report.xlsx", "market_results.xlsx", "local_results.xlsx"} <= names
    assert any((tmp_path / "figures").glob("market_01_*.png"))


def test_metrics_are_reachable_from_the_orchestrator():
    """
    The metric functions live in kpi_report and are re-exported from
    orchestrator, so code importing them from there keeps working.
    """
    orchestrator = pytest.importorskip("vpp_model.orchestrator")
    for name in ("compute_baseline_tenant_cost", "count_peak_violations",
                 "compute_self_consumption", "compute_peak_shaving_activity"):
        assert getattr(orchestrator, name) is getattr(K, name), name


# ═══════════════════════════════════════════════════════════════════════════════
#  FIGURE-ONLY LOCATION GROUPING
# ═══════════════════════════════════════════════════════════════════════════════
def test_location_grouping_uses_the_separator_and_never_sums_peaks():
    assert reporting._base_location("Block A / Stairwell 1") == "Block A"
    assert reporting._base_location("Community battery") == "Community battery"
    assert reporting._base_location("TOTALS") == "TOTALS"
    df = pd.DataFrame({
        "Location": ["Block A / S1", "Block A / S2", "Block B / F", "TOTALS"],
        "Energy shaved [kWh]": [1.0, 2.0, 3.0, 6.0],
        "Peak import [kW]": [20.0, 25.0, 30.0, 30.0]})
    out = reporting._group_by_location(df, "Location",
                                       max_cols=("Peak import [kW]",))
    out = out.set_index("Location")
    assert list(out.index) == ["Block A", "Block B"]
    assert out.loc["Block A", "Energy shaved [kWh]"] == 3.0     # summed
    assert out.loc["Block A", "Peak import [kW]"] == 25.0       # NOT 45
