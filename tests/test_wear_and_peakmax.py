"""
Checks on the Woehler wear calibration and on the peak-maximum reporting that a
capacity (transport) tariff is billed from.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vpp_model.configurations import BatteryConfiguration, DegradationConfiguration
from vpp_model.degradation import build_wear, cost_from_trajectory
from vpp_model.kpi_report import peak_extremes, build_periods


@pytest.fixture(scope="module")
def wear_model():
    bat = BatteryConfiguration(capacity_kwh=200.0, soc_min=0.10, soc_max=0.90,
                               degradation=DegradationConfiguration(
                                   mode="wohler", reference_dod=0.80,
                                   sub_period_h=16.0, n_tangents=8))
    return build_wear(bat, "LFP")


# ═══════════════════════════════════════════════════════════════════════════
#  WOEHLER WEAR
# ═══════════════════════════════════════════════════════════════════════════
def test_calibration_point_reproduces_the_reference_rate(wear_model):
    """delta_eff(d_ref) == reference_rate is the whole point of the calibration."""
    wm = wear_model
    assert not hasattr(wm, "flat_rate"), "flat_rate must be gone"
    assert float(wm.effective_rate(wm.reference_dod)) == pytest.approx(
        wm.reference_rate, abs=1e-12)


def test_effective_rate_increases_with_depth(wear_model):
    """Deeper cycles must cost strictly more per kWh of throughput."""
    r = wear_model.effective_rate(np.array([0.2, 0.4, 0.6, 0.8]))
    assert np.all(np.diff(r) > 0), f"effective rate not increasing: {r}"


def test_tangent_envelope_error_is_small(wear_model):
    assert wear_model.max_pwl_error() < 0.05


def test_trajectory_cost_has_no_flat_share(wear_model):
    e = np.concatenate([np.linspace(160, 40, 33), np.linspace(40, 160, 32)])
    p = np.full(len(e) - 1, 30.0)
    split = cost_from_trajectory(e, p, np.zeros_like(p), wear_model, 0.25)
    assert "flat" not in split, "cost_from_trajectory still reports a flat share"
    assert split["total"] == pytest.approx(split["depth"], abs=1e-12)
    assert split["total"] > 0.0


# ═══════════════════════════════════════════════════════════════════════════
#  PEAK MAXIMA
# ═══════════════════════════════════════════════════════════════════════════
N = 96 * 3
IDX = pd.date_range("2025-01-30 00:00", periods=N, freq="15min")


def _flows():
    imp = np.zeros(N)
    exp = np.zeros(N)
    imp[10] = 42.0                 # Jan 30, import
    exp[100] = 55.0                # Jan 31, export, bigger
    imp[200] = 31.0                # Feb 1
    exp[250] = 12.0
    return imp, exp


def test_each_month_reports_its_own_maximum():
    """The run straddles a month boundary, so each month gets its OWN maximum."""
    imp, exp = _flows()
    per = build_periods(IDX, N, 0.25, "month")
    assert per.index is not None, "Periods must carry the timestamp index"
    expect = {"2025-01": (55.0, "export", 100),
              "2025-02": (31.0, "import", 200)}
    seen = set()
    for label, pos in per:
        ext = peak_extremes(imp[pos], exp[pos], 0.25, per.index[pos])
        kw, direction, i = expect[label]
        assert ext["peak_kw"] == pytest.approx(kw, abs=1e-9), label
        assert ext["direction"] == direction, label
        assert ext["at_peak"] == IDX[i], label
        seen.add(label)
    assert seen == set(expect)


def test_import_dominated_window_flips_the_direction():
    imp, exp = _flows()
    ext = peak_extremes(imp[:50], exp[:50], 0.25, IDX[:50])
    assert ext["direction"] == "import"
    assert ext["peak_kw"] == pytest.approx(42.0, abs=1e-9)


def test_idle_window_reports_no_direction():
    ext = peak_extremes(np.zeros(20), np.zeros(20), 0.25)
    assert ext["direction"] == "none" and ext["peak_kw"] == 0.0
