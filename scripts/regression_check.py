"""
regression_check.py
===================

Snapshot a run's numbers and diff a later run against them.

    python scripts/regression_check.py capture --tag baseline
    python scripts/regression_check.py compare --tag baseline
    python scripts/regression_check.py compare --tag baseline --rtol 1e-6
    python scripts/regression_check.py inspect --tag baseline

Compares every ndarray and float in the orchestrator's result dict: per-site
dispatch, SoC trajectories, grid and household flows, per-step market series,
the market-revenue breakdown and the aggregate totals.

Two tolerance regimes:

    STRICT (default, atol=0, rtol=0)
        For changes that must not move a bit: moving code between modules,
        renaming, deleting dead code, rewriting comments. A failure means
        something changed that was not meant to.

    NUMERIC (--rtol 1e-6)
        For changes that alter the solver path but not the model: a solver
        version bump, big-M to indicator, binary to semi-continuous, a different
        thread count -- or a different solver altogether. These reach the same
        optimum by a different route and may land on a different optimal vertex.
        Read the report, not just PASS/FAIL.

⚠ A SNAPSHOT IS NOT PORTABLE ACROSS A RENAMED RESULT DICT. Removing or renaming
  a key shows up as "REMOVED from the result dict" and fails STRICT even when
  every number is unchanged -- correct behaviour, but it means a stored baseline
  has to be re-captured after such a change.

A MILP stopped at mip_gap > 0 is not deterministic across formulations, so the
reference scenario pins mip_gap = 0 and uses a short window.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
#  REFERENCE SCENARIO
#  Deliberately small: a regression check that takes 40 minutes will not be run.
#  Long enough to exercise several rolling-horizon windows (so the warm start
#  and the SoC hand-over between windows are covered).
# ═══════════════════════════════════════════════════════════════════════════════
REF_START = "2025-06-04"
REF_END   = "2025-06-07"          # 3 days = 288 steps = 5 windows at commit 64

RUN_KWARGS = dict(
    threads    = 8,
    mip_gap    = 0.0,      # pinned: see the tolerance note above
    time_limit = 600.0,
)

SNAP_DIR = Path(__file__).resolve().parents[1] / "_regression"


# ═══════════════════════════════════════════════════════════════════════════════
#  FLATTENING
# ═══════════════════════════════════════════════════════════════════════════════
def _flatten(obj, prefix="", out=None):
    """
    Walk the result dict and collect every comparable leaf into a flat
    {dotted.path: value} map.

    Collected : ndarray, float, int
    Skipped   : dataclasses (configurations are inputs, not outputs), strings,
                timestamps, DataFrames and anything else that cannot drift
                numerically. Skipping them keeps the diff readable; a
                configuration change is a deliberate act, not a regression.
    """
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _flatten(v, f"{prefix}[{i}]", out)
    elif isinstance(obj, np.ndarray):
        if obj.dtype.kind in "fiub":
            out[prefix] = np.asarray(obj, dtype=float)
    elif isinstance(obj, (float, int, np.floating, np.integer)) \
            and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  RUN
# ═══════════════════════════════════════════════════════════════════════════════
def _run_scenario(retail: str, solver: str):
    """
    Execute the reference scenario through run_simulation's own configuration
    objects, restoring them afterwards. Two settings are forced:

      * return_detail = "full". Under "summary" the harness would compare a few
        dozen scalars, miss all per-step drift, and still report PASS.
      * mip_gap = 0.0. A MILP stopped at a 1 % gap may return any solution
        within 1 % of optimal, and which one can change with the thread count
        or the solver version. Comparing two 1 %-gap runs proves almost nothing.
    """
    from vpp_model import run_simulation as rs
    from vpp_model.configurations import OutputConfiguration

    saved = (rs.OUTPUT, rs.SOLVER)
    try:
        rs.OUTPUT = OutputConfiguration(
            plots_timeseries=False, plots_report=False,
            report_console=False, report_file=False,
            progress=True, return_detail="full", extract_duals=False)
        rs.SOLVER = replace(rs.SOLVER, **RUN_KWARGS)
        return rs.run_sim(retail=retail, begin=REF_START, end=REF_END,
                          solver=solver)
    finally:
        rs.OUTPUT, rs.SOLVER = saved


def run_reference(retail: str = "dual_tariff", solver: str = "auto") -> dict:
    """Execute the reference scenario and return the flattened snapshot."""
    from vpp_model.solver_backend import choose_solver
    solver = choose_solver(solver)
    print(f"  running reference scenario: {REF_START} → {REF_END} "
          f"(retail = {retail}, solver = {solver})")
    result = _run_scenario(retail, solver)
    flat = _flatten(result)
    print(f"  captured {len(flat)} numeric leaves")
    return {"solver": solver, "data": flat}


# ═══════════════════════════════════════════════════════════════════════════════
#  COMPARE
# ═══════════════════════════════════════════════════════════════════════════════
def compare(ref: dict, new: dict, rtol: float, atol: float) -> bool:
    """Diff two flattened snapshots. Returns True when they agree."""
    ref_keys, new_keys = set(ref), set(new)
    missing = sorted(ref_keys - new_keys)
    added   = sorted(new_keys - ref_keys)
    shared  = sorted(ref_keys & new_keys)

    failures, shape_mismatch = [], []
    for k in shared:
        a, b = ref[k], new[k]
        if isinstance(a, np.ndarray) != isinstance(b, np.ndarray):
            shape_mismatch.append((k, type(a).__name__, type(b).__name__))
            continue
        if isinstance(a, np.ndarray):
            if a.shape != b.shape:
                shape_mismatch.append((k, str(a.shape), str(b.shape)))
                continue
            if not np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True):
                d = np.abs(a - b)
                denom = np.maximum(np.abs(a), 1e-12)
                failures.append((k, float(d.max()), float((d / denom).max()),
                                 int(np.sum(d > atol + rtol * np.abs(a)))))
        elif not np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True):
            failures.append((k, abs(a - b), abs(a - b) / max(abs(a), 1e-12), 1))

    print()
    print("═" * 78)
    print(f" REGRESSION COMPARISON   (rtol={rtol:g}, atol={atol:g})")
    print("═" * 78)
    print(f" leaves compared : {len(shared)}")
    print(f" only in ref     : {len(missing)}")
    print(f" only in new     : {len(added)}")
    print(f" shape mismatch  : {len(shape_mismatch)}")
    print(f" value mismatch  : {len(failures)}")
    print("-" * 78)
    for title, items, mark in ((" REMOVED from the result dict:", missing, "−"),
                               (" ADDED to the result dict:", added, "+")):
        if items:
            print(title)
            for k in items[:20]:
                print(f"   {mark} {k}")
            if len(items) > 20:
                print(f"   … and {len(items) - 20} more")
            print("-" * 78)
    if shape_mismatch:
        print(" SHAPE / TYPE MISMATCH:")
        for k, a, b in shape_mismatch[:20]:
            print(f"   ! {k}:  ref={a}  new={b}")
        print("-" * 78)
    if failures:
        failures.sort(key=lambda r: -r[2])          # worst relative first
        print(" VALUE MISMATCH (worst relative deviation first):")
        print(f"   {'leaf':<52}{'max abs':>10}{'max rel':>10}{'n':>6}")
        for k, dabs, drel, n in failures[:30]:
            print(f"   {k[:52]:<52}{dabs:>10.3e}{drel:>10.3e}{n:>6}")
        if len(failures) > 30:
            print(f"   … and {len(failures) - 30} more")
        print("-" * 78)

    ok = not (missing or shape_mismatch or failures)
    #   `added` alone is NOT a failure: a reporting change may deliberately add
    #   new keys. Removals and value drift are what matter.
    print(f" RESULT: {'PASS' if ok else 'FAIL'}")
    print("═" * 78)
    return ok


# ═══════════════════════════════════════════════════════════════════════════════
#  SNAPSHOT I/O
# ═══════════════════════════════════════════════════════════════════════════════
def _path(tag: str) -> Path:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    return SNAP_DIR / f"{tag}.pkl"


def save(tag: str, snap: dict) -> None:
    p = _path(tag)
    with open(p, "wb") as fh:
        pickle.dump({"scenario": {"start": REF_START, "end": REF_END,
                                  "solver": snap["solver"], **RUN_KWARGS},
                     "data": snap["data"]}, fh)
    print(f"  snapshot written → {p}")


def load(tag: str) -> dict:
    p = _path(tag)
    if not p.exists():
        raise FileNotFoundError(
            f"No snapshot '{tag}' at {p}. Run `capture --tag {tag}` first.")
    with open(p, "rb") as fh:
        blob = pickle.load(fh)
    print(f"  snapshot loaded ← {p}")
    print(f"  scenario: {blob['scenario']}")
    return blob


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["capture", "compare", "inspect"])
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--retail", default="dual_tariff",
                    choices=["dual_tariff", "dynamic_tariff"])
    ap.add_argument("--solver", default="auto",
                    choices=["auto", "gurobi_persistent", "gurobi", "highs"])
    ap.add_argument("--rtol", type=float, default=0.0,
                    help="relative tolerance; 0 = STRICT")
    ap.add_argument("--atol", type=float, default=0.0,
                    help="absolute tolerance; 0 = STRICT")
    args = ap.parse_args(argv)

    if args.command == "capture":
        save(args.tag, run_reference(args.retail, args.solver))
        return 0
    if args.command == "inspect":
        blob = load(args.tag)
        for k in sorted(blob["data"]):
            v = blob["data"][k]
            print(f"    {k:<60} {v.shape if isinstance(v, np.ndarray) else 'scalar'}")
        return 0

    blob = load(args.tag)
    new = run_reference(args.retail, args.solver)
    if new["solver"] != blob["scenario"].get("solver"):
        print(f"  ⚠  snapshot solver {blob['scenario'].get('solver')!r} differs "
              f"from this run's {new['solver']!r}: expect NUMERIC, not STRICT, "
              f"agreement.")
    return 0 if compare(blob["data"], new["data"], args.rtol, args.atol) else 1


if __name__ == "__main__":
    sys.exit(main())
