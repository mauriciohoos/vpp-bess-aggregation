"""
The solver layer, exercised WITHOUT a solver.

A fake solver object records what it was called with, so the interfaces can be
told apart. These tests prove the DISPATCH is right, not that a solver is; the
solver-backed tests live in test_model_smoke.py.

Worth having because the persistent and the shell interface take DIFFERENT
solve() argument lists, and a wrong signature would otherwise surface only on
the one run that was supposed to be fast.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from vpp_model.configurations import SolverConfiguration
from vpp_model.solver_backend import (PersistentSession, solve_model,
                                      build_solver, choose_solver, is_highs,
                                      SUPPORTED_SOLVERS)


class FakeOpt:
    def __init__(self):
        self.calls, self.instances, self.closed = [], 0, 0

    def set_instance(self, model):
        self.instances += 1

    def solve(self, *a, **kw):
        self.calls.append((a, kw))

    def close(self):
        self.closed += 1


PERSISTENT = SolverConfiguration(solver="gurobi_persistent")
SHELL      = SolverConfiguration(solver="gurobi")
HIGHS      = SolverConfiguration(solver="highs")


@pytest.mark.parametrize("persistent, warmstart, expect", [
    (True,  True,  ((), {"load_solutions": True, "warmstart": True})),
    (True,  False, ((), {"load_solutions": True})),
    (False, True,  (("M",), {"warmstart": True})),
    (False, False, (("M",), {})),
])
def test_solve_signatures(persistent, warmstart, expect):
    """A persistent solver takes NO model argument; the shell one always does."""
    opt = FakeOpt()
    solve_model(opt, "M", persistent, warmstart=warmstart)
    assert opt.calls[-1] == expect


def test_one_session_reuses_one_solver_object():
    sess = PersistentSession(PERSISTENT)
    sess._milp = FakeOpt()
    first  = sess.milp_solver("window_1")
    second = sess.milp_solver("window_2")
    assert first is second, "session built a second solver -- no reuse"
    assert first.instances == 2
    assert sess.n_attach == 2
    sess.close()
    assert first.closed == 1
    sess.close()                      # idempotent: it is called from a finally:


@pytest.mark.parametrize("cfg", [SHELL, HIGHS])
def test_non_persistent_sessions_are_inert(cfg):
    """An inert session lets the orchestrator create one unconditionally."""
    assert PersistentSession(cfg).active is False


def test_semicontinuous_support_is_persistent_only():
    assert PersistentSession(
        replace(PERSISTENT, use_semicontinuous=True)).supports_semicontinuous
    assert not PersistentSession(
        replace(SHELL, use_semicontinuous=True)).supports_semicontinuous
    assert not PersistentSession(
        replace(HIGHS, use_semicontinuous=True)).supports_semicontinuous


def test_unknown_solver_is_refused_not_substituted():
    with pytest.raises(ValueError, match="must be one of"):
        build_solver(SolverConfiguration(solver="cplex"))
    with pytest.raises(ValueError):
        choose_solver("cplex", verbose=False)


def test_explicit_choice_is_never_probed_or_replaced():
    for name in SUPPORTED_SOLVERS:
        assert choose_solver(name, verbose=False) == name
    assert is_highs(HIGHS) and not is_highs(PERSISTENT)


def test_auto_resolves_to_a_supported_solver():
    assert choose_solver("auto", verbose=False) in ("gurobi_persistent", "highs")


def test_highs_drops_gurobi_only_options():
    """Gurobi tuning parameters must not reach HiGHS, which rejects them."""
    pytest.importorskip("highspy")
    cfg = SolverConfiguration(solver="highs", mip_gap=0.01, time_limit=5.0,
                              extra_options={"MIPFocus": 3, "Cuts": 1,
                                             "Seed": 7})
    opt = build_solver(cfg)
    keys = set(opt.options.keys())
    assert {"mip_rel_gap", "time_limit", "random_seed"} <= keys
    assert not keys & {"MIPFocus", "Cuts", "Seed"}


def test_highs_reports_an_infeasible_window_instead_of_raising():
    """
    Pyomo's HiGHS interface raises a bare RuntimeError when asked to load a
    solution that does not exist. solve_model must hand back the status, so
    the optimiser can raise WindowSolveFailed with the real reason.
    """
    pytest.importorskip("highspy")
    import pyomo.environ as pyo
    from vpp_model.solver_backend import solve_status, has_incumbent
    m = pyo.ConcreteModel()
    m.x = pyo.Var(within=pyo.Binary)
    m.c = pyo.Constraint(expr=m.x >= 2)
    m.o = pyo.Objective(expr=m.x)
    opt = build_solver(SolverConfiguration(solver="highs", time_limit=5.0))
    res = solve_model(opt, m, persistent=False)
    assert solve_status(res) == "infeasible"
    assert not has_incumbent(opt, res, persistent=False)
