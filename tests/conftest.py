"""
Shared pytest fixtures.

Tests that need a MILP solver request the `solver_name` fixture. It resolves,
once per session, to

    1. the value of the VPP_TEST_SOLVER environment variable, if set
    2. "gurobi_persistent", if a usable (full) Gurobi licence is present
    3. "highs", if the highspy package is installed

and SKIPS the test otherwise, so the solver-free part of the suite (data audit,
KPI arithmetic, reporting, solver dispatch) runs on any machine, including CI.
"""

from __future__ import annotations

import importlib.util
import os

import pytest


def _available_solver() -> str | None:
    forced = os.environ.get("VPP_TEST_SOLVER")
    if forced:
        return forced
    try:
        from vpp_model.solver_backend import probe_gurobi
        ok, _ = probe_gurobi()
        if ok:
            return "gurobi_persistent"
    except Exception:
        pass
    if importlib.util.find_spec("highspy") is not None:
        return "highs"
    return None


_SOLVER = _available_solver()


@pytest.fixture(scope="session")
def solver_name() -> str:
    if _SOLVER is None:
        pytest.skip("no MILP solver available (install highspy, or Gurobi "
                    "with a full licence)")
    return _SOLVER


def pytest_report_header(config):
    return f"vpp_model test solver: {_SOLVER or 'none (solver tests skipped)'}"
