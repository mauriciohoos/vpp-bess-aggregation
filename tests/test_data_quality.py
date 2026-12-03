"""
Verify the data-quality audit against DELIBERATELY corrupted input.

An auditor that has only ever been run on clean data is untested: a bug in the
negative-handling path would sit there silently until the first dirty export
arrives -- at which point it would be corrupting results rather than reporting
on them. These tests build frames with each defect injected at a known
magnitude and check that the audit recovers exactly that magnitude.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vpp_model.data_checking import audit_frame, audit_series, QualityPolicy

DT = 0.25


def _clean_frame(n=192, start="2025-06-20", seed=3):
    """
    Two days of plausible, defect-free 15-minute PV and load.

    The load carries small multiplicative noise on purpose. A perfectly constant
    baseload is not "clean" data -- it is indistinguishable from a stuck meter,
    and the flat-run detector correctly flags it. Real 15-minute smart-meter
    aggregates always vary step to step, so the fixture must too.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="15min")
    h = idx.hour + idx.minute / 60.0
    pv = np.clip(80 * np.sin(np.pi * (h - 6) / 12), 0, None)
    load = (30 + 15 * np.exp(-0.5 * ((h - 19) / 2.0) ** 2)) \
        * (1 + 0.02 * rng.standard_normal(n))
    return pd.DataFrame({"pv": pv, "load": load}, index=idx), idx


def test_clean_data_reports_clean():
    df, idx = _clean_frame()
    out, rep = audit_frame(df, ["pv", "load"], DT, expected_index=idx)
    assert rep.is_clean, "clean data flagged as dirty"
    assert rep.columns["pv"].n_negative == 0
    assert np.allclose(out["pv"], df["pv"])


def test_negatives_are_clipped_and_quantified():
    df, idx = _clean_frame()
    # Inject 5 negatives totalling a known 40 kW of magnitude.
    pos = [10, 40, 77, 120, 165]
    mags = [-2.0, -8.0, -5.0, -20.0, -5.0]
    for p, m in zip(pos, mags):
        df.iloc[p, df.columns.get_loc("load")] = m

    out, rep = audit_frame(df, ["pv", "load"], DT, expected_index=idx)
    q = rep.columns["load"]

    assert q.n_negative == 5
    assert q.energy_removed_kwh == pytest.approx(40.0 * DT, abs=1e-9)
    assert q.worst_negative_kw == pytest.approx(-20.0, abs=1e-9)
    assert (out["load"] >= 0).all(), "negatives survived the clip"
    assert q.pct_negative == pytest.approx(100 * 5 / 192, abs=1e-9)
    # The other column must be untouched by a defect in this one.
    assert rep.columns["pv"].n_negative == 0


def test_float_noise_is_not_counted_as_a_defect():
    df, idx = _clean_frame()
    df.iloc[5, df.columns.get_loc("pv")] = -1e-15      # dust around zero
    out, rep = audit_frame(df, ["pv", "load"], DT, expected_index=idx)
    assert rep.columns["pv"].n_negative == 0, \
        "float noise wrongly counted as a negative reading"
    assert out["pv"].iloc[5] == 0.0, "noise not folded to exact zero"


def test_short_gap_is_interpolated():
    df, idx = _clean_frame()
    df.iloc[50:52, df.columns.get_loc("load")] = np.nan   # 2 steps = 30 min
    out, rep = audit_frame(df, ["pv", "load"], DT, expected_index=idx)
    q = rep.columns["load"]
    assert (q.n_nan_original, q.n_interpolated, q.n_unfilled) == (2, 2, 0)
    assert not np.isnan(out["load"]).any()


def test_long_gap_raises_rather_than_inventing_data():
    df, idx = _clean_frame()
    df.iloc[60:70, df.columns.get_loc("load")] = np.nan   # 10 steps = 2.5 h
    with pytest.raises(ValueError, match="fabricate"):
        audit_frame(df, ["pv", "load"], DT, expected_index=idx)

    # ...and can be explicitly accepted, leaving the gap visible in the report.
    pol = QualityPolicy(raise_on_long_gap=False)
    _, rep = audit_frame(df, ["pv", "load"], DT, policy=pol, expected_index=idx)
    q = rep.columns["load"]
    assert q.n_unfilled > 0 and q.longest_gap_steps == 10


def test_missing_timestamps_are_detected_not_silently_shortened():
    df, idx = _clean_frame()
    # Drop 3 rows entirely -- the defect that would shorten the array.
    broken = df.drop(df.index[[80, 81, 82]])
    assert len(broken) == 189

    out, rep = audit_frame(broken, ["pv", "load"], DT, expected_index=idx)
    assert rep.n_missing_timestamps == 3
    assert len(out) == 192, "array not restored to the expected grid length"
    assert rep.n_rows_in_file == 189


def test_duplicate_timestamps_are_removed():
    df, idx = _clean_frame()
    dup = pd.concat([df, df.iloc[[30, 31]]]).sort_index()
    out, rep = audit_frame(dup, ["pv", "load"], DT, expected_index=idx)
    assert rep.n_duplicate_timestamps == 2
    assert len(out) == 192


def test_frozen_meter_is_detected_but_not_corrected():
    df, idx = _clean_frame()
    df.iloc[100:112, df.columns.get_loc("load")] = 33.3    # 12 identical steps
    out, rep = audit_frame(df, ["pv", "load"], DT, expected_index=idx)
    q = rep.columns["load"]
    assert q.longest_flat_run >= 12
    assert np.allclose(out["load"].iloc[100:112], 33.3), \
        "flat run was altered -- detection must not correct"


def test_night_zeros_are_not_false_positives():
    """PV is zero for hours every night. That must not read as a frozen meter."""
    df, idx = _clean_frame()
    _, rep = audit_frame(df, ["pv", "load"], DT, expected_index=idx)
    assert rep.columns["pv"].longest_flat_run == 0, \
        "overnight PV zeros wrongly flagged as a frozen meter"


def test_period_breakdown_locates_defects_in_time():
    df, _ = _clean_frame(n=192 * 7)                       # 2 weeks
    idx = df.index
    # Concentrate every defect in the second week.
    col = df.columns.get_loc("load")
    for p in range(900, 940):
        df.iloc[p, col] = -3.0

    _, rep = audit_frame(df, ["pv", "load"], DT, expected_index=idx)
    wk = rep.by_period("W-MON")
    wk = wk[wk["column"] == "load"]
    assert len(wk) >= 2
    assert wk.loc[wk["negative_steps"].idxmax(), "negative_steps"] == 40
    # The other weeks must be genuinely clean, i.e. the defect is localised.
    assert (wk["negative_steps"] == 0).any(), \
        "defects not localised to a period -- breakdown is not discriminating"


def test_policies_behave_as_documented():
    x = np.array([5.0, -3.0, 7.0])
    for pol, expect in [("clip", 0.0), ("keep", -3.0)]:
        out, q = audit_series(x, "t", DT, QualityPolicy(negative_policy=pol))
        assert out[1] == expect, (pol, out[1])
        assert q.n_negative == 1, "the audit must count the defect under every policy"
    out, _ = audit_series(x, "t", DT, QualityPolicy(negative_policy="nan"))
    assert np.isnan(out[1])
    with pytest.raises(ValueError):
        audit_series(x, "t", DT, QualityPolicy(negative_policy="bogus"))


def test_summary_renders_with_every_defect_at_once(capsys):
    """The console block must render, not merely the numbers behind it."""
    df, idx = _clean_frame()
    c_load, c_pv = df.columns.get_loc("load"), df.columns.get_loc("pv")
    for p, m in [(10, -2.0), (40, -8.0), (77, -5.0)]:
        df.iloc[p, c_load] = m
    df.iloc[55, c_pv] = -1.5
    df.iloc[50:52, c_load] = np.nan
    df.iloc[100:112, c_load] = 33.3
    df = df.drop(df.index[[130, 131]])
    _, rep = audit_frame(df, ["pv", "load"], DT,
                         source="synthetic (all defects injected)",
                         expected_index=idx)
    rep.print_summary()
    text = capsys.readouterr().out
    assert "DATA QUALITY" in text and "frozen meter" in text
    assert "missing timestamps    : 2" in text
