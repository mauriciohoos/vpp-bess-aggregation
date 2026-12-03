"""
The demo dataset and the path from CSV files to a finished run.

    * the generator is deterministic for a given seed
    * the loaders put every series on one grid and the audit catches the
      defects injected on purpose
    * one short rolling-horizon run on the demo fleet completes and its totals
      add up (needs a solver)
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from vpp_model.data_checking import default_data_dir
from vpp_model.loading_data import load_site_profiles, load_market_prices, site_keys
from vpp_model.configurations import MarketConfiguration, aFRRConfiguration

ROOT = Path(__file__).resolve().parents[1]
DATA = default_data_dir()
needs_data = pytest.mark.skipif(
    not (DATA / "site_profiles.csv").exists(),
    reason="demo data not generated (python scripts/generate_demo_data.py)")

#   A window that contains every injected defect class: negative PV readings
#   on 4 June, a two-cell blank on 5 June and two missing rows on 6 June.
START, END = "2025-06-03", "2025-06-07"


def _generator():
    spec = importlib.util.spec_from_file_location(
        "generate_demo_data", ROOT / "scripts" / "generate_demo_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generator_is_deterministic():
    gen = _generator()
    a_sites, a_prices = gen.build(seed=123)
    b_sites, b_prices = gen.build(seed=123)
    assert a_sites.equals(b_sites) and a_prices.equals(b_prices)
    c_sites, _ = gen.build(seed=124)
    assert not a_sites.equals(c_sites)


def test_site_keys_are_read_from_the_header():
    cols = ["block_a_sw1_pv", "block_a_sw1_load", "block_a_sw4_pv",
            "block_b_fac_load", "comment"]
    assert site_keys(cols) == ["block_a_sw1", "block_a_sw4", "block_b_fac"]


@needs_data
def test_site_profiles_are_on_one_grid_and_audited():
    sites, n_t, ts, quality = load_site_profiles(START, END, print_quality=False)
    assert n_t == 4 * 96 and len(ts) == n_t
    assert set(sites) == {"block_a_sw1", "block_a_sw2", "block_a_sw3",
                          "block_a_sw4", "block_b_fac"}
    for pv, load in sites.values():
        assert len(pv) == len(load) == n_t
        assert np.all(pv >= 0) and np.all(load >= 0) and np.isfinite(load).all()
    #   The PV-only stairwell has no load column, so its load is exactly zero.
    assert not sites["block_a_sw4"][1].any()
    rep = quality["sites"]
    assert rep.n_missing_timestamps == 2
    assert rep.columns["block_b_fac_pv"].n_negative > 0
    assert rep.columns["block_a_sw2_load"].n_interpolated >= 2


@needs_data
def test_market_prices_follow_the_configuration():
    full = load_market_prices(START, END, print_quality=False)
    n_t = 4 * 96
    for name in ("Day_Ahead", "Intraday", "FCR", "aFRR_Energy_up",
                 "aFRR_Energy_down", "aFRR_alpha_up", "aFRR_alpha_down",
                 "aFRR_Capacity"):
        arr = getattr(full, name)
        assert arr is not None and len(arr) == n_t and np.isfinite(arr).all(), name
    assert set(np.unique(full.aFRR_alpha_up)) <= {0.0, 1.0}
    #   Negative prices survive: they are information, not defects.
    assert (full.Day_Ahead < 0).any()

    no_afrr = load_market_prices(START, END, market_config=MarketConfiguration(
        afrr=aFRRConfiguration(toggle=False)), print_quality=False)
    assert no_afrr.aFRR_alpha_up is None and no_afrr.Day_Ahead is not None
    #   enabled=False pins the markets to zero in the optimiser, but the toggled
    #   products are still declared there, so their prices are still loaded.
    off = load_market_prices(START, END, print_quality=False,
                             market_config=MarketConfiguration(enabled=False))
    assert off.Day_Ahead is not None and off.aFRR_Energy_up is not None


@needs_data
def test_one_day_on_the_demo_fleet(solver_name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from vpp_model import run_simulation as rs
    monkeypatch.setattr(rs, "OUTPUT", replace(
        rs.OUTPUT, plots_timeseries=False, plots_report=False,
        report_file=False, report_console=False, progress=False,
        return_detail="summary"))
    res = rs.run_sim(begin="2025-06-04", end="2025-06-05", solver=solver_name)
    t = res["totals"]
    #   The battery standby is carried by the housing association, so it comes
    #   off the total; and the total is exactly the sum of the two ledgers.
    assert t["total_benefit"] == pytest.approx(
        t["tenant_savings"] + t["market_revenue"] - t["standby_cost"], abs=1e-6)
    assert t["total_benefit"] == pytest.approx(
        t["ledger_local"] + t["ledger_market"], abs=1e-6)
    assert set(res["systems"]) == {
        "Block A / Stairwell 1", "Block A / Stairwell 2", "Block A / Stairwell 3",
        "Block A / Stairwell 4 (PV only)", "Block B / Facilities",
        "Community battery"}
    #   With the lexicographic objective at delta = 0 the tenants never pay
    #   for the VPP.
    assert t["tenant_savings"] >= -1e-6


@needs_data
def test_imbalance_series_are_loaded_with_a_valid_regulation_state():
    prices = load_market_prices(START, END)
    n_t = len(prices.Day_Ahead)
    assert len(prices.Imb_Surplus) == len(prices.Imb_Shortage) == n_t
    assert set(np.unique(prices.Regulation_State)) <= {-1, 0, 1, 2}
    #   Single price outside RS 2, the shortage price never below the surplus
    #   price inside it.
    single = prices.Regulation_State != 2
    assert np.allclose(prices.Imb_Surplus[single], prices.Imb_Shortage[single])
    assert np.all(prices.Imb_Shortage[~single] >= prices.Imb_Surplus[~single])

