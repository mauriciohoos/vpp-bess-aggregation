"""
data_checking.py
================

Audit and correct raw time-series input, report what was changed, and drive
that audit from a preset, a file path or the command line.

    LIBRARY
        audit_frame(df, columns, dt)  -> (clean_df, report)
        audit_file(filepath, ...)     -> (clean_df, report)
        audit_series(values, ...)     -> (clean_values, ColumnQuality)
        compare_reports({...})        -> one table across several audits
        report.print_summary()           console block
        report.to_frame()                one row per column, for the report file
        report.by_period(freq=...)       breakdown for data-quality charts

    TOOL
        audit_preset("demo_sites")       -> (df, report)
        compare_presets([...])           -> one table across several presets
        list_presets()                   -> what is available

From a terminal (after `pip install -e .`):

    vpp-audit demo_sites
    vpp-audit --all
    vpp-audit --list
    vpp-audit --file path/to/x.csv --timestamp-col timestamp

or, equivalently, `python -m vpp_model.data_checking ...`.

CORRECTIONS. Two are applied. Negative values in PV and load columns are clipped
to zero, and gaps are closed by reindexing onto the complete 15-minute grid,
interpolating short ones and refusing long ones rather than inventing them. The
report states how much of the input was altered, per column.

The clipping policy assumes separately metered, unidirectional PV and load
channels: a negative reading there cannot be a real reversed flow. On a shared
bidirectional meter that assumption fails -- small negative PV at night is
genuine inverter self-consumption, and a negative in a load column usually
signals an upstream sign error that clipping would hide. Revisit the negative
policy before using this on a dataset metered differently.

Prices are never clipped. Each preset carries its own negative-value policy:
measurement channels (PV, load) are physically non-negative, so a negative is a
defect and is clipped, while price presets use negative_policy="keep" because
negative day-ahead and imbalance prices are real, common in the Dutch market,
and are the hours a battery earns most in. They are counted and reported, never
altered.

WHY LIBRARY AND TOOL LIVE IN ONE FILE. The audit logic and the audit presets are
the same statement about the data made twice -- the presets mirror the paths and
parsing options loading_data.py uses, so an audit sees exactly the bytes the
model would. Splitting them would let a preset drift away from the policy it was
written against without anything failing. loading_data.py imports only
audit_frame and QualityPolicy from here; nothing in the model path touches the
preset or CLI half.
"""

from __future__ import annotations

import argparse
import os
import sys

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════════
#  POLICY
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class QualityPolicy:
    """
    How aggressively the audit corrects what it finds. Every threshold here is a
    modelling decision that belongs in a methodology section, so they are named
    and defaulted in one place rather than scattered as literals.
    """

    # -- Negative values ------------------------------------------------------
    #   "clip"   : set to 0 (default; see the module docstring for the physical
    #              justification and when it does NOT apply)
    #   "nan"    : treat as missing and hand to the gap machinery instead
    #   "keep"   : leave untouched -- audit only, correct nothing
    negative_policy: str = "clip"

    # Values in (-tolerance, 0) are floating-point noise around a true zero, not
    # data defects. Counting them as corrections would inflate the reported
    # defect rate with meaningless hits.
    negative_tolerance_kw: float = 1e-9

    # -- Missing timestamps ---------------------------------------------------
    #   Gaps up to this many consecutive steps are linearly interpolated. Four
    #   steps = one hour, short enough that a linear ramp through a residential
    #   load profile is a defensible reconstruction.
    max_interpolate_steps: int = 4

    #   Longer gaps raise. A silently invented multi-hour stretch of load is not
    #   a rounding error, and a run that quietly contains one cannot be defended.
    #   Set to False only for exploratory work, never for reported results.
    raise_on_long_gap: bool = True

    # -- Frozen meter detection -----------------------------------------------
    #   A run of identical non-zero values this long or longer is flagged as a
    #   probable stuck meter. Eight steps = two hours; genuine residential load
    #   varies at 15-minute resolution, so a flat two-hour stretch is suspicious.
    #   DETECTION ONLY -- nothing is corrected, because the right correction
    #   depends on why the meter froze and cannot be guessed here.
    flat_run_steps: int = 8


# ═══════════════════════════════════════════════════════════════════════════════
#  PER-COLUMN RESULT
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class ColumnQuality:
    """Audit result for one measured channel."""

    name              : str
    n_steps           : int

    # -- Negatives ------------------------------------------------------------
    n_negative        : int     = 0
    worst_negative_kw : float   = 0.0     # most negative single reading
    energy_removed_kwh: float   = 0.0     # sum |min(x,0)|*dt -- the correction size
    positive_energy_kwh: float  = 0.0     # sum max(x,0)*dt on the CLEANED series

    # -- Missing / gaps -------------------------------------------------------
    n_nan_original    : int     = 0       # NaN present before any correction
    n_interpolated    : int     = 0
    n_unfilled        : int     = 0       # still NaN after correction
    longest_gap_steps : int     = 0

    # -- Frozen meter (detected, not corrected) -------------------------------
    longest_flat_run  : int     = 0
    n_in_flat_runs    : int     = 0

    # -- Per-step arrays, kept so the reporting layer can aggregate by week or
    #    month without re-running the audit. Not printed.
    negative_magnitude: np.ndarray | None = field(default=None, repr=False)
    was_corrected     : np.ndarray | None = field(default=None, repr=False)

    # -- Derived rates --------------------------------------------------------
    @property
    def pct_negative(self) -> float:
        """Share of TIMESTEPS carrying a negative reading."""
        return 100.0 * self.n_negative / self.n_steps if self.n_steps else 0.0

    @property
    def pct_energy_removed(self) -> float:
        """
        Removed energy as a share of the retained positive energy.

        This is the number that actually answers "how much did the correction
        distort the data". The timestep share (pct_negative) can look alarming
        while the energy share is negligible -- many tiny negatives near zero --
        or the reverse, a handful of large negatives that matter. Report both;
        neither alone is interpretable.
        """
        if self.positive_energy_kwh <= 1e-12:
            return float("nan")
        return 100.0 * self.energy_removed_kwh / self.positive_energy_kwh

    @property
    def is_clean(self) -> bool:
        return (self.n_negative == 0 and self.n_nan_original == 0
                and self.n_unfilled == 0 and self.longest_flat_run == 0)


# ═══════════════════════════════════════════════════════════════════════════════
#  FULL REPORT
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class DataQualityReport:
    """Audit result for a whole dataset over one requested window."""

    source              : str
    start               : pd.Timestamp
    end                 : pd.Timestamp
    dt                  : float
    timestamps          : pd.DatetimeIndex
    policy              : QualityPolicy
    columns             : dict[str, ColumnQuality] = field(default_factory=dict)

    # -- Index-level defects (apply to the whole frame, not one column) -------
    n_expected_steps    : int = 0
    n_rows_in_file      : int = 0
    n_missing_timestamps: int = 0
    n_duplicate_timestamps: int = 0

    # -- Rendering ------------------------------------------------------------
    def to_frame(self) -> pd.DataFrame:
        """One row per column -- the table that goes into the report file."""
        rows = []
        for c in self.columns.values():
            rows.append({
                "column"                : c.name,
                "steps"                 : c.n_steps,
                "negative_steps"        : c.n_negative,
                "negative_steps_pct"    : c.pct_negative,
                "worst_negative_kW"     : c.worst_negative_kw,
                "energy_removed_kWh"    : c.energy_removed_kwh,
                "energy_removed_pct"    : c.pct_energy_removed,
                "positive_energy_kWh"   : c.positive_energy_kwh,
                "nan_in_source"         : c.n_nan_original,
                "interpolated_steps"    : c.n_interpolated,
                "unfilled_steps"        : c.n_unfilled,
                "longest_gap_steps"     : c.longest_gap_steps,
                "longest_flat_run_steps": c.longest_flat_run,
                "steps_in_flat_runs"    : c.n_in_flat_runs,
            })
        return pd.DataFrame(rows).set_index("column")

    def by_period(self, freq: str = "W-MON") -> pd.DataFrame:
        """
        Correction magnitude aggregated per period -- feeds a weekly/monthly
        transparency chart.

        Reporting data quality per period rather than as one whole-year figure
        matters because meter defects cluster in time. A single annual "0.4 % of
        readings corrected" hides the case where every one of those corrections
        fell in one month, which would make results for that month far less
        trustworthy than the annual figure suggests.
        """
        if len(self.timestamps) == 0:
            return pd.DataFrame()

        frames = []
        for c in self.columns.values():
            if c.negative_magnitude is None:
                continue
            s = pd.DataFrame(
                {"energy_removed_kWh": np.asarray(c.negative_magnitude) * self.dt,
                 "negative_steps": (np.asarray(c.negative_magnitude) > 0).astype(int),
                 "corrected_steps": (np.asarray(c.was_corrected).astype(int)
                                     if c.was_corrected is not None else 0)},
                index=self.timestamps)
            g = s.groupby(pd.Grouper(freq=freq)).sum()
            g["steps"] = s.groupby(pd.Grouper(freq=freq)).size()
            g["column"] = c.name
            frames.append(g.reset_index().rename(columns={"index": "period"}))

        if not frames:
            return pd.DataFrame()

        out = pd.concat(frames, ignore_index=True)
        out["negative_steps_pct"] = 100.0 * out["negative_steps"] / out["steps"]
        return out

    @property
    def is_clean(self) -> bool:
        return (all(c.is_clean for c in self.columns.values())
                and self.n_missing_timestamps == 0
                and self.n_duplicate_timestamps == 0)

    def _print_warnings_only(self) -> None:
        """
        The two lines that survive a suppressed report: an interpolation gap
        too long to fill, and a run of identical values long enough to suggest
        a frozen meter. Neither is corrected, both can change a result, and
        both are one line -- so there is no version of "quiet" worth having
        that drops them.
        """
        unfilled = sum(c.n_unfilled for c in self.columns.values())
        if unfilled:
            print(f" ⚠  [{self.source}] {unfilled} step(s) remain UNFILLED "
                  f"(gap longer than the "
                  f"{self.policy.max_interpolate_steps}-step interpolation "
                  f"limit).")
        flat = sum(c.n_in_flat_runs for c in self.columns.values())
        if flat:
            print(f" ⚠  [{self.source}] {flat} step(s) lie inside a flat run "
                  f"of ≥{self.policy.flat_run_steps} identical values — "
                  f"possible frozen meter. Detected only; NOT corrected.")

    def print_summary(self, force: bool = False, quiet: bool = False) -> None:
        """
        Console summary. Silent when the data is clean unless force=True -- a
        quality report that prints "all clear" on every run trains the reader to
        skip it, which is exactly when a real warning gets missed.

        quiet=True suppresses the TABLE but not the WARNINGS. The distinction
        matters: the table is a description of the input that is identical
        across every run of a parameter sweep, whereas an unfilled gap or a
        frozen-meter flag is a defect that could invalidate the run it appears
        in. One switch hiding both would mean the only way to stop reading the
        same table in every run of a sweep is to stop being told when the data
        is broken.

        Wording and units adapt to the policy. Under "keep" nothing is altered,
        so the columns are labelled as observations rather than corrections and
        no physical unit is asserted: the same figures describe kW for a
        measurement channel and EUR/MWh for a price series, and printing "kWh
        removed" over a column of untouched negative prices would be wrong twice
        over.
        """
        if quiet and not force:
            self._print_warnings_only()
            return
        if self.is_clean and not force:
            print(f"  data quality [{self.source}]: clean "
                  f"({self.n_expected_steps} steps, no corrections)")
            return

        altering = self.policy.negative_policy != "keep"

        print()
        print("=" * 78)
        print(f" DATA QUALITY — {self.source}")
        print(f" window: {self.start} → {self.end}   ({self.dt*60:.0f}-min steps)")
        print(f" negative-value policy: {self.policy.negative_policy.upper()}"
              f"{' (values altered)' if altering else ' (report only, values untouched)'}")
        print("=" * 78)

        if self.n_missing_timestamps or self.n_duplicate_timestamps:
            print(" INDEX:")
            print(f"   expected steps        : {self.n_expected_steps}")
            print(f"   rows in source file   : {self.n_rows_in_file}")
            print(f"   missing timestamps    : {self.n_missing_timestamps}")
            print(f"   duplicate timestamps  : {self.n_duplicate_timestamps}")
            print("-" * 78)

        if altering:
            h3, h4, h5 = "worst kW", "kWh rm", "% energy"
        else:
            h3, h4, h5 = "min value", "sum |neg|", "% of pos"

        print(f" {'column':<22}{'neg':>6}{'neg %':>8}{h3:>11}"
              f"{h4:>11}{h5:>10}{'gap':>6}{'flat':>6}")
        print("-" * 78)
        for c in self.columns.values():
            pct_e = ("  n/a" if c.pct_energy_removed != c.pct_energy_removed
                     else f"{c.pct_energy_removed:9.4f}")
            # Under "keep" the stored integral is a magnitude, not an energy, so
            # it is shown without the dt scaling that would imply kWh.
            mag = (c.energy_removed_kwh if altering
                   else c.energy_removed_kwh / self.dt)
            print(f" {c.name[:22]:<22}{c.n_negative:>6}{c.pct_negative:>8.3f}"
                  f"{c.worst_negative_kw:>11.3f}{mag:>11.2f}"
                  f"{pct_e:>10}{c.longest_gap_steps:>6}{c.longest_flat_run:>6}")
        print("-" * 78)

        worst = max((c.pct_energy_removed for c in self.columns.values()
                     if c.pct_energy_removed == c.pct_energy_removed), default=0.0)

        if altering:
            print(f" Largest single-column energy correction: {worst:.4f} % of "
                  f"that column's retained energy.")
            if self.policy.negative_policy == "clip":
                print(" Negative readings were CLIPPED TO ZERO. This assumes the PV and")
                print(" load channels are separately and unidirectionally metered — state")
                print(" that assumption alongside any result computed from this data.")
        else:
            print(" Negative values were REPORTED ONLY — nothing in this dataset was")
            print(" altered. For price series this is the correct treatment: negative")
            print(" day-ahead and imbalance prices are real and are exactly the hours a")
            print(" battery earns most in.")

        unfilled = sum(c.n_unfilled for c in self.columns.values())
        if unfilled:
            print(f" ⚠  {unfilled} step(s) remain UNFILLED (gap longer than the "
                  f"{self.policy.max_interpolate_steps}-step interpolation limit).")
        flat = sum(c.n_in_flat_runs for c in self.columns.values())
        if flat:
            print(f" ⚠  {flat} step(s) lie inside a flat run of "
                  f"≥{self.policy.flat_run_steps} identical values — possible "
                  f"frozen meter. Detected only; NOT corrected.")
        print("=" * 78)
        print()


# ═══════════════════════════════════════════════════════════════════════════════
#  CORE AUDIT
# ═══════════════════════════════════════════════════════════════════════════════
def _longest_run(mask: np.ndarray) -> int:
    """Length of the longest consecutive True run in a boolean array."""
    if mask.size == 0 or not mask.any():
        return 0
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def _flat_runs(values: np.ndarray, min_len: int) -> tuple[int, int]:
    """
    Find runs of identical consecutive values (a frozen meter signature).

    Zero runs are EXCLUDED. A long stretch of exact zeros is normal and expected
    -- PV at night, an unoccupied facility -- so counting it as a frozen meter
    would flood the report with false positives and bury the real ones.

    Returns (longest_run_length, total_steps_inside_qualifying_runs).
    """
    v = np.asarray(values, dtype=float)
    if v.size < min_len:
        return 0, 0

    same = np.isclose(v[1:], v[:-1], rtol=0.0, atol=1e-12) & (np.abs(v[1:]) > 1e-12)

    longest = 0
    total = 0
    run = 1
    for s in same:
        if s:
            run += 1
        else:
            if run >= min_len:
                longest = max(longest, run)
                total += run
            run = 1
    if run >= min_len:                       # trailing run
        longest = max(longest, run)
        total += run
    return longest, total


def audit_series(values, name: str, dt: float,
                 policy: QualityPolicy | None = None) -> tuple[np.ndarray, ColumnQuality]:
    """
    Audit and correct one channel.

    Returns (cleaned_values, ColumnQuality). The input is never modified.
    """
    policy = policy or QualityPolicy()
    x = np.asarray(values, dtype=float).copy()
    n = x.size

    q = ColumnQuality(name=name, n_steps=n)

    # -- Missing values present in the source ---------------------------------
    nan_mask = np.isnan(x)
    q.n_nan_original = int(nan_mask.sum())
    q.longest_gap_steps = _longest_run(nan_mask)

    if q.n_nan_original:
        if q.longest_gap_steps > policy.max_interpolate_steps:
            if policy.raise_on_long_gap:
                raise ValueError(
                    f"Column '{name}' contains a gap of {q.longest_gap_steps} "
                    f"consecutive missing steps "
                    f"({q.longest_gap_steps * dt:.2f} h), longer than the "
                    f"{policy.max_interpolate_steps}-step interpolation limit. "
                    f"Interpolating across it would fabricate measurement data. "
                    f"Either restrict the simulation window to a covered period, "
                    f"or set QualityPolicy(raise_on_long_gap=False) to accept "
                    f"unfilled steps and have them reported.")
            # Accepted: interpolate only what is short enough, leave the rest.
            s = pd.Series(x).interpolate(
                method="linear", limit=policy.max_interpolate_steps,
                limit_direction="both", limit_area="inside")
            x = s.to_numpy()
        else:
            x = pd.Series(x).interpolate(
                method="linear", limit_direction="both").to_numpy()

        still_nan = np.isnan(x)
        q.n_unfilled = int(still_nan.sum())
        q.n_interpolated = q.n_nan_original - q.n_unfilled

    # -- Negatives ------------------------------------------------------------
    neg_mask = x < -abs(policy.negative_tolerance_kw)
    q.n_negative = int(neg_mask.sum())
    if q.n_negative:
        q.worst_negative_kw = float(np.nanmin(x))
    neg_mag = np.where(neg_mask, -x, 0.0)
    neg_mag = np.nan_to_num(neg_mag, nan=0.0)
    q.energy_removed_kwh = float(np.sum(neg_mag) * dt)
    q.negative_magnitude = neg_mag
    q.was_corrected = neg_mask.copy()

    if policy.negative_policy == "clip":
        x = np.where(neg_mask, 0.0, x)
    elif policy.negative_policy == "nan":
        x = np.where(neg_mask, np.nan, x)
    elif policy.negative_policy != "keep":
        raise ValueError(
            f"negative_policy must be 'clip', 'nan' or 'keep', "
            f"got {policy.negative_policy!r}")

    # Also fold sub-tolerance negative noise to exactly zero. Not counted as a
    # correction -- it is float dust around a true zero, and counting it would
    # inflate the reported defect rate with meaningless hits.
    x = np.where((x < 0) & (x >= -abs(policy.negative_tolerance_kw)), 0.0, x)

    q.positive_energy_kwh = float(np.nansum(np.maximum(x, 0.0)) * dt)

    # -- Frozen meter (detection only) ----------------------------------------
    q.longest_flat_run, q.n_in_flat_runs = _flat_runs(x, policy.flat_run_steps)

    return x, q


def audit_frame(df: pd.DataFrame,
                columns: Sequence[str],
                dt: float,
                source: str = "input data",
                policy: QualityPolicy | None = None,
                expected_index: pd.DatetimeIndex | None = None,
                ) -> tuple[pd.DataFrame, DataQualityReport]:
    """
    Audit and correct a whole measurement frame.

    expected_index
        The complete timestamp grid the window SHOULD contain. When supplied the
        frame is reindexed onto it, so a dropped ISP in the source becomes an
        explicit NaN handled by the gap machinery instead of a silently shorter
        array. Passing it is strongly recommended: a length mismatch between the
        measurement arrays and the market-price arrays does not raise anywhere
        -- it just misaligns every subsequent step by one, and the results look
        entirely plausible.
    """
    policy = policy or QualityPolicy()
    out = df.copy()

    n_rows_in_file = len(out)

    # -- Duplicate timestamps -------------------------------------------------
    dup = int(out.index.duplicated(keep="first").sum())
    if dup:
        out = out[~out.index.duplicated(keep="first")]

    # -- Reindex onto the expected grid ---------------------------------------
    n_missing = 0
    if expected_index is not None:
        n_missing = int((~expected_index.isin(out.index)).sum())
        out = out.reindex(expected_index)

    idx = out.index
    report = DataQualityReport(
        source                 = source,
        start                  = idx[0] if len(idx) else pd.NaT,
        end                    = idx[-1] if len(idx) else pd.NaT,
        dt                     = dt,
        timestamps             = idx,
        policy                 = policy,
        n_expected_steps       = len(idx),
        n_rows_in_file         = n_rows_in_file,
        n_missing_timestamps   = n_missing,
        n_duplicate_timestamps = dup,
    )

    for col in columns:
        if col not in out.columns:
            raise KeyError(
                f"Column '{col}' not present in the source frame. "
                f"Available: {list(out.columns)}")
        cleaned, q = audit_series(out[col].to_numpy(), col, dt, policy)
        out[col] = cleaned
        report.columns[col] = q

    return out, report


# ═══════════════════════════════════════════════════════════════════════════════
#  FILE-LEVEL AUDIT
# ═══════════════════════════════════════════════════════════════════════════════
def audit_file(filepath: str,
               timestamp_col: str,
               columns: Sequence[str] | None = None,
               start: str | None = None,
               end: str | None = None,
               dt: float = 0.25,
               sep: str = ",",
               dayfirst: bool = False,
               policy: QualityPolicy | None = None,
               source: str | None = None,
               reindex: bool = True,
               ) -> tuple[pd.DataFrame, DataQualityReport]:
    """
    Audit any CSV or Excel export directly, without running the model.

    This is the tool for checking a dataset BEFORE committing a simulation to
    it -- comparing several yearly exports against each other, or confirming a
    market-price file actually covers the window you intend to simulate.

    filepath
        .csv (optionally .csv.gz), .xlsx or .xls. Read with `sep` for CSV;
        Excel ignores `sep`.

    timestamp_col
        Column holding the timestamps. Becomes the index.

    columns
        Channels to audit. None audits every numeric column in the file.

    start / end
        Optional window. `end` is EXCLUSIVE, matching the loaders (a request for
        2025-01-01 -> 2025-01-02 yields 96 steps, not 97).

    dt
        Step length in hours. Only affects the energy figures (kWh = kW * dt) and
        the expected grid spacing.

    reindex
        Reindex onto the complete grid implied by start/end/dt, turning a missing
        timestamp into a visible gap. Leave True for measurement data. Set False
        when auditing a file whose native resolution is not dt -- an hourly DAM
        export audited at dt=0.25 would otherwise report three quarters of its
        rows as missing, which is an artefact of the question, not a defect in
        the file.

    ⚠  POLICY WARNING FOR PRICE DATA
       The default policy CLIPS NEGATIVES TO ZERO. That is correct for physically
       non-negative channels (PV, load) and WRONG for prices: negative day-ahead
       and imbalance prices are real, frequent in the Dutch market, and central to
       storage arbitrage. Auditing a price file with the default policy would
       silently destroy exactly the hours the battery earns most in. Always pass
       QualityPolicy(negative_policy="keep") for prices -- the audit then still
       COUNTS and REPORTS the negatives, it simply does not alter them.
       The presets in the second half of this file set it automatically.
    """
    policy = policy or QualityPolicy()

    lower = str(filepath).lower()
    if lower.endswith((".xlsx", ".xls")):
        df = pd.read_excel(filepath)
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], dayfirst=dayfirst)
        df = df.set_index(timestamp_col)
    else:
        df = pd.read_csv(filepath, sep=sep,
                         parse_dates=[timestamp_col],
                         index_col=timestamp_col,
                         dayfirst=dayfirst)

    df = df.sort_index()

    if columns is None:
        columns = [c for c in df.columns
                   if pd.api.types.is_numeric_dtype(df[c])]
        if not columns:
            # Numbers stored as text (a common export defect) would otherwise
            # leave nothing to audit and look like an empty file.
            for c in df.columns:
                conv = pd.to_numeric(df[c], errors="coerce")
                if conv.notna().any():
                    df[c] = conv
                    columns.append(c)
    columns = list(columns)
    if not columns:
        raise ValueError(f"No numeric columns found in {filepath}")

    # -- Window ---------------------------------------------------------------
    expected = None
    if start is not None or end is not None:
        lo = pd.to_datetime(start) if start else df.index.min()
        hi = (pd.to_datetime(end) - pd.Timedelta(hours=dt)) if end \
            else df.index.max()
        df = df.loc[lo:hi]
        if reindex:
            expected = pd.date_range(start=lo, end=hi,
                                     freq=f"{int(round(dt * 60))}min")
    elif reindex:
        expected = pd.date_range(start=df.index.min(), end=df.index.max(),
                                 freq=f"{int(round(dt * 60))}min")

    if len(df) == 0:
        raise ValueError(
            f"The requested window is empty for {filepath}. The file spans "
            f"a different period — check the start/end against the file's own "
            f"coverage before assuming the data is missing.")

    return audit_frame(
        df, columns=columns, dt=dt,
        source=source or f"{filepath}",
        policy=policy, expected_index=expected)


def compare_reports(reports: dict[str, DataQualityReport]) -> pd.DataFrame:
    """
    Put several audits side by side -- one row per (dataset, column).

    The intended use is comparing the same channels across datasets or years. A
    single dataset's defect rate is hard to judge in isolation; the same channel
    scoring 0.02 % in one year and 3.1 % in another is immediately
    interpretable, and is the evidence for choosing one year as the
    representative baseline over another.
    """
    frames = []
    for label, rep in reports.items():
        f = rep.to_frame().reset_index()
        f.insert(0, "dataset", label)
        f.insert(2, "coverage_start", rep.start)
        f.insert(3, "coverage_end", rep.end)
        f.insert(4, "missing_timestamps", rep.n_missing_timestamps)
        f.insert(5, "duplicate_timestamps", rep.n_duplicate_timestamps)
        frames.append(f)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# =============================================================================
#  PRESETS AND CLI
# =============================================================================
def default_data_dir() -> Path:
    """
    Where the demo data lives, resolved in this order:

        1. the VPP_DATA_DIR environment variable, if set
        2. <repository root>/data/demo, found relative to this file

    The second rule works for a cloned repository and an editable install
    (`pip install -e .`), which is the intended way to run the demo.
    """
    env = os.environ.get("VPP_DATA_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data" / "demo"


#   raise_on_long_gap is FALSE for the presets, and that difference from the
#   loader is deliberate. The two contexts want opposite behaviour:
#
#     loading_data.py   ENFORCES. A long gap there would be interpolated into the
#                       arrays the optimiser actually consumes, so fabricated
#                       load would enter the results. Raising is correct: refuse
#                       to run rather than run on invented data.
#
#     the preset audit  INSPECTS. Nothing here feeds the model -- the whole point
#                       is to see every defect in a file at once. Raising on the
#                       first long gap would hide every defect after it, which is
#                       precisely the information the tool was opened to get.
MEASUREMENT_POLICY = QualityPolicy(negative_policy="clip",
                                   raise_on_long_gap=False)

#   Prices: report negatives, never alter them. Also relax the frozen-meter
#   detector -- an hourly day-ahead price legitimately repeats across the four
#   quarters of an hour, so the measurement threshold would fire constantly.
PRICE_POLICY = QualityPolicy(negative_policy="keep",
                             flat_run_steps=24,
                             raise_on_long_gap=False)

#   Column names of the demo price file. Kept here, next to the policy that
#   audits them, and imported by loading_data.py so the two cannot drift apart.
PRICE_COLUMNS = ("dam_eur_per_mwh", "idm_eur_per_mwh",
                 "afrr_up_eur_per_mwh", "afrr_down_eur_per_mwh",
                 "fcr_eur_per_mw_block",
                 "imb_surplus_eur_per_mwh", "imb_shortage_eur_per_mwh")
#   Indicator columns: not prices, never interpolated. A step the file does not
#   cover is read as "no activation" / regulation state 0, which the model can
#   only treat as a missed opportunity, never as an invented one.
ACTIVATION_COLUMNS = ("afrr_alpha_up", "afrr_alpha_down")
REGULATION_STATE_COLUMN = "regulation_state"


def _presets() -> dict[str, dict]:
    """
    The named audits. Built on call rather than at import so a change of
    VPP_DATA_DIR inside a session is honoured.
    """
    d = default_data_dir()
    return {
        "demo_sites": dict(
            filepath=str(d / "site_profiles.csv"),
            timestamp_col="timestamp", dt=0.25, policy=MEASUREMENT_POLICY,
            columns=None),
        "demo_prices": dict(
            filepath=str(d / "market_prices.csv"),
            timestamp_col="timestamp", dt=0.25, policy=PRICE_POLICY,
            columns=list(PRICE_COLUMNS)),
    }


def list_presets() -> None:
    print()
    print("=" * 78)
    print(" AVAILABLE PRESETS")
    print("=" * 78)
    for name, cfg in _presets().items():
        path = cfg["filepath"]
        mark = "   " if os.path.exists(path) else " ! "
        pol = cfg.get("policy", MEASUREMENT_POLICY).negative_policy
        print(f"{mark}{name:<16} {path}")
        print(f"   {'':<16} dt={cfg.get('dt', 0.25)}  negatives={pol}")
    print("-" * 78)
    print(" '!' marks a file that was not found. Generate the demo data with")
    print("   python scripts/generate_demo_data.py")
    print(" or point VPP_DATA_DIR at a folder holding the two CSV files.")
    print("=" * 78)
    print()


# ═══════════════════════════════════════════════════════════════════════════════
#  AUDIT
# ═══════════════════════════════════════════════════════════════════════════════
def audit_preset(name: str,
                 start: str | None = None,
                 end: str | None = None,
                 verbose: bool = True) -> tuple[pd.DataFrame, DataQualityReport]:
    """Audit one named preset."""
    presets = _presets()
    if name not in presets:
        raise KeyError(f"Unknown preset {name!r}. Available: {list(presets)}")

    cfg = dict(presets[name])
    path = cfg["filepath"]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Generate it with "
            f"`python scripts/generate_demo_data.py`, or set VPP_DATA_DIR.")

    cfg.setdefault("source", name)
    df, rep = audit_file(start=start, end=end, **cfg)

    if verbose:
        rep.print_summary(force=True)
    return df, rep


def compare_presets(names: Sequence[str] | None = None,
                    save_xlsx: bool = False) -> pd.DataFrame:
    """
    Audit several presets and lay the results side by side.

    With real data this is the check that justifies choosing a representative
    year: a defect rate is hard to judge in isolation, while the same channel
    scoring 0.02 % in one year and 3 % in another makes the choice self-evident
    and citable.
    """
    presets = _presets()
    names = list(names or presets)
    reports: dict[str, DataQualityReport] = {}
    for name in names:
        path = presets[name]["filepath"]
        if not os.path.exists(path):
            print(f"  skipped {name}: {path} not found")
            continue
        try:
            _, rep = audit_preset(name, verbose=False)
            reports[name] = rep
            flag = "clean" if rep.is_clean else "DEFECTS FOUND"
            print(f"  audited {name:<16} {rep.n_expected_steps:>6} steps   {flag}")
        except Exception as e:
            print(f"  FAILED  {name}: {type(e).__name__}: {e}")

    if not reports:
        print("  nothing to compare — no preset files found.")
        return pd.DataFrame()

    table = compare_reports(reports)

    print()
    print("=" * 100)
    print(" PRESETS COMPARED")
    print("=" * 100)
    cols = ["dataset", "column", "steps", "negative_steps", "negative_steps_pct",
            "energy_removed_kWh", "energy_removed_pct", "nan_in_source",
            "longest_gap_steps", "longest_flat_run_steps"]
    show = table[[c for c in cols if c in table.columns]]
    with pd.option_context("display.width", 200,
                           "display.max_columns", 40,
                           "display.float_format", lambda v: f"{v:,.4f}"):
        print(show.to_string(index=False))
    print("=" * 100)
    print(" Read the '%' columns, not the counts: a longer dataset will naturally")
    print(" show more defects in absolute terms. energy_removed_pct is the one that")
    print(" says how much the correction actually distorted the data.")
    print("=" * 100)
    print()

    if save_xlsx:
        out = "data_quality_presets.xlsx"
        table.to_excel(out, index=False)
        print(f"  → written {out}")

    return table


def audit_custom(filepath: str, timestamp_col: str, sep: str = ",",
                 clip_negatives: bool = True, dt: float = 0.25,
                 start=None, end=None):
    """Audit an arbitrary file not covered by a preset."""
    policy = MEASUREMENT_POLICY if clip_negatives else PRICE_POLICY
    df, rep = audit_file(filepath=filepath, timestamp_col=timestamp_col,
                         sep=sep, dt=dt, policy=policy,
                         start=start, end=end, source=os.path.basename(filepath))
    rep.print_summary(force=True)
    return df, rep


def _write_xlsx(rep: DataQualityReport, label: str) -> None:
    out = f"data_quality_{label}.xlsx"
    with pd.ExcelWriter(out) as xl:
        rep.to_frame().to_excel(xl, sheet_name="by_column")
        wk = rep.by_period("W-MON")
        if not wk.empty:
            wk.to_excel(xl, sheet_name="by_week", index=False)
        mo = rep.by_period("MS")
        if not mo.empty:
            mo.to_excel(xl, sheet_name="by_month", index=False)
    print(f"  → written {out}")


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════
def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="vpp-audit",
        description="Audit PV, load and price time series before a model run.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preset", nargs="?", default=None,
                    help="preset name (see --list)")
    ap.add_argument("--list", action="store_true", help="show available presets")
    ap.add_argument("--all", action="store_true",
                    help="audit every preset and compare them")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None, help="EXCLUSIVE upper bound")
    ap.add_argument("--xlsx", action="store_true", help="write the tables to xlsx")
    ap.add_argument("--file", default=None, help="audit an arbitrary file")
    ap.add_argument("--timestamp-col", default=None)
    ap.add_argument("--sep", default=",")
    ap.add_argument("--keep-negatives", action="store_true",
                    help="report negatives without clipping (use for prices)")
    args = ap.parse_args(argv)

    if args.list:
        list_presets()
        return 0

    if args.all:
        compare_presets(save_xlsx=args.xlsx)
        return 0

    if args.preset:
        _, rep = audit_preset(args.preset, start=args.start, end=args.end)
        if args.xlsx:
            _write_xlsx(rep, args.preset)
        return 0

    if args.file:
        if not args.timestamp_col:
            ap.error("--file also requires --timestamp-col")
        _, rep = audit_custom(args.file, args.timestamp_col, sep=args.sep,
                              clip_negatives=not args.keep_negatives,
                              start=args.start, end=args.end)
        if args.xlsx:
            _write_xlsx(rep, os.path.splitext(os.path.basename(args.file))[0])
        return 0

    list_presets()
    print(" Nothing to do. Name a preset, pass --all, or use --file.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
