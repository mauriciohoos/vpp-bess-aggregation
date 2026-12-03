"""
solver_backend.py
=================

The solver layer: one place that knows how the model is handed to a solver.

    build_solver(...)          a configured solver for one solve
    solve_model(...)           solve, with warm start where the interface takes one
    extract_solve_stats(...)   solve QUALITY (gap, bound, nodes) after a solve
    format_solve_stats(...)    one-line rendering for the per-window progress output
    PersistentSession          one solver object re-used across all windows
    open_session(...)          the session the orchestrator opens once per run
    has_incumbent(...)         did a solve end with at least one feasible point?
    diagnose_failed_solve(...) resolve INFEASIBLE_OR_UNBOUNDED, optionally an IIS
    WindowSolveFailed          the exception a failed window raises
    probe_gurobi()             can a full (not size-limited) Gurobi licence be used?
    choose_solver(...)         explicit, up-front solver choice for scripts

GUROBI IS THE REFERENCE SOLVER. Every result reported in the thesis and in the
repository's demo figures was produced with Gurobi. HiGHS is offered as an
OPTIONAL, open-source fallback so that the demo can be run without a licence.

The fallback is deliberately explicit and never silent:

    * The model never switches solver on its own. SolverConfiguration.solver
      defaults to "gurobi_persistent"; "highs" has to be requested by name.
      Scripts may call choose_solver("auto"), which decides ONCE, before the
      first solve, prints a banner, and records the choice in the run setup.
      A run never degrades from one solver to another halfway through, and a
      missing licence under an explicit Gurobi request still surfaces as an
      error at the first solve rather than as a quiet change of model.

    * The two backends solve the same formulation with one exception:
      semi-continuous minimum bids. Gurobi encodes "zero, or at least P_min"
      natively; with HiGHS the same rule is re-encoded as a participation binary
      plus two big-M rows (identical feasible set, weaker relaxation, more
      integers). In the default configuration (min_bid_ene_mw = 0) that branch
      is not used at all, and the two models are identical.

    * MIPFocus and the other Gurobi tuning parameters have no HiGHS
      counterpart. Both solvers stop at the same relative MIP gap, so results
      agree within that gap but are not bit-identical: a MILP can have several
      near-optimal schedules of practically the same cost.

    * The failure diagnosis (DualReductions re-solve, IIS) is Gurobi-only. A
      failed HiGHS window still raises WindowSolveFailed, with the status
      HiGHS reported.

Interfaces:

    gurobi_persistent   one solver object for the whole run; each window's model
                        is attached to it with set_instance()
    gurobi              a fresh solver per solve; the model goes in through
                        solve(model)
    highs               a fresh HiGHS solver per solve (Pyomo "appsi_highs")

PersistentSession owns one solver for the whole run and re-attaches each
window's model to it. That gives one licence handshake per run instead of per
window, transmits the MIP start (a plain solve() never does), and lets the
shadow-price LP pass re-use the same session. It does NOT skip the model BUILD;
that would require the per-window data to enter through mutable Params.
"""

from __future__ import annotations

from pyomo.opt import SolverFactory


SUPPORTED_SOLVERS = ("gurobi_persistent", "gurobi", "highs")


# ═══════════════════════════════════════════════════════════════════════════════
#  SOLVER CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════════
def _solver_name(solver_config) -> str:
    return str(getattr(solver_config, "solver", "gurobi_persistent"))


def _is_persistent(solver_config) -> bool:
    """Whether the configured interface owns the model between solves."""
    return _solver_name(solver_config) == "gurobi_persistent"


def is_highs(solver_config) -> bool:
    """Whether the configured backend is the open-source HiGHS fallback."""
    return _solver_name(solver_config) == "highs"


def _highs_factory():
    """
    The Pyomo HiGHS interface. "appsi_highs" is used where available; newer
    Pyomo releases expose the same solver as "highs".
    """
    for name in ("appsi_highs", "highs"):
        try:
            opt = SolverFactory(name)
            if opt is not None and opt.available(exception_flag=False):
                return opt
        except Exception:
            continue
    raise RuntimeError(
        "solver='highs' was requested but HiGHS is not available to Pyomo. "
        "Install it with:  pip install highspy")


#   Gurobi parameter names that have a direct HiGHS counterpart. Everything else
#   in extra_options is Gurobi tuning (MIPFocus, Cuts, Presolve, ...) and is
#   dropped for HiGHS rather than passed through, because HiGHS rejects unknown
#   option names.
_GUROBI_TO_HIGHS = {"MIPGap": "mip_rel_gap", "TimeLimit": "time_limit",
                    "Threads": "threads", "Seed": "random_seed"}


def build_solver(solver_config, model=None):
    """
    Construct and configure a solver instance.

    For the persistent interface the model is attached here, since a persistent
    solver is bound to one model for its lifetime.

    An unknown solver name is rejected rather than coerced. Naming a solver this
    module cannot drive is a configuration error, and running something else
    instead is exactly the silent substitution this layer exists to prevent.
    """
    name = _solver_name(solver_config)
    if name not in SUPPORTED_SOLVERS:
        raise ValueError(
            f"SolverConfiguration.solver must be one of {SUPPORTED_SOLVERS}; "
            f"got {name!r}. Gurobi is the reference solver, 'highs' the "
            f"optional open-source fallback — see solver_backend.py.")

    threads    = getattr(solver_config, "threads", None)
    mip_gap    = getattr(solver_config, "mip_gap", 0.01)
    time_limit = getattr(solver_config, "time_limit", 330.0)
    extra      = dict(getattr(solver_config, "extra_options", {}) or {})

    if name == "highs":
        opt  = _highs_factory()
        opts = {"mip_rel_gap": mip_gap, "time_limit": time_limit}
        if threads:
            opts["threads"] = int(threads)
        for k, v in extra.items():
            if k in _GUROBI_TO_HIGHS:
                opts[_GUROBI_TO_HIGHS[k]] = v
            elif k[:1].islower():           # already a HiGHS option name
                opts[k] = v
        for k, v in opts.items():
            opt.options[k] = v
        #   Marker for solve_model(): HiGHS is solved without automatic loading
        #   so that a window with no solution reaches the status checks instead
        #   of raising inside Pyomo.
        opt._vpp_backend = "highs"
        return opt

    opt = SolverFactory(name)

    opts = {"MIPGap": mip_gap, "TimeLimit": time_limit,
            "MIPFocus": int(getattr(solver_config, "mip_focus", 1))}
    if threads:
        opts["Threads"] = int(threads)
    opts.update(extra)
    for k, v in opts.items():
        opt.options[k] = v

    if name == "gurobi_persistent" and model is not None:
        opt.set_instance(model)

    return opt


# ═══════════════════════════════════════════════════════════════════════════════
#  EXPLICIT SOLVER CHOICE  (scripts only — the model never calls this)
# ═══════════════════════════════════════════════════════════════════════════════
def probe_gurobi() -> tuple[bool, str]:
    """
    Whether a Gurobi licence that can solve this model is available.

    The gurobipy wheel on PyPI ships with a size-limited licence (2000
    variables / 2000 constraints). That licence is enough to import gurobipy
    and to create an environment, but far too small for one rolling-horizon
    window of this model, so it is treated as "not usable" here. The test is a
    throw-away LP just above the size limit: cheap, and it fails exactly where
    a real window would. An expired licence fails here too.

    Returns (usable, reason).
    """
    try:
        import gurobipy as gp
    except Exception as exc:                          # not installed
        return False, f"gurobipy not importable ({type(exc).__name__})"
    try:
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            with gp.Model(env=env) as m:
                x = m.addVars(2100, lb=0.0, ub=1.0)
                m.setObjective(x.sum(), gp.GRB.MAXIMIZE)
                m.optimize()
        return True, "Gurobi licence available"
    except Exception as exc:
        return False, f"Gurobi licence not usable ({exc})"


def choose_solver(preferred: str = "auto", verbose: bool = True) -> str:
    """
    Resolve a solver request ONCE, before the first solve.

    preferred
        "auto"               Gurobi (persistent) if a usable licence exists,
                             otherwise the HiGHS fallback.
        any SUPPORTED name   used as given; no probing, no substitution.

    The decision is printed as a banner so that a fallback run can never be
    mistaken for a reference run.
    """
    if preferred != "auto":
        if preferred not in SUPPORTED_SOLVERS:
            raise ValueError(f"unknown solver {preferred!r}; "
                             f"expected 'auto' or one of {SUPPORTED_SOLVERS}")
        return preferred

    ok, reason = probe_gurobi()
    if ok:
        if verbose:
            print(f" Solver: gurobi_persistent  ({reason})")
        return "gurobi_persistent"

    if verbose:
        print("=" * 78)
        print(" SOLVER FALLBACK: HiGHS (open source)")
        print(f"   {reason}.")
        print("   The demo runs with HiGHS instead. Gurobi is the reference solver:")
        print("   results agree within the MIP gap but are not bit-identical to")
        print("   the published figures. Pass --solver gurobi_persistent to")
        print("   require Gurobi.")
        print("=" * 78)
    return "highs"


# ═══════════════════════════════════════════════════════════════════════════════
#  PERSISTENT SESSION
# ═══════════════════════════════════════════════════════════════════════════════
class PersistentSession:
    """
    One solver instance held open for a whole rolling-horizon run.

    Created once by the orchestrator, passed into every call of
    unified_optimization(), closed at the end. With the plain `gurobi`
    interface or with `highs`, every method degrades to a fresh solver per
    window, so the session can be created unconditionally and the callers need
    no branch.

    USAGE (the orchestrator side is three lines)

        session = open_session(solver_config)
        try:
            for window in ...:
                unified_optimization(..., session=session)
        finally:
            session.close()

    THREAD SAFETY: not thread-safe, and deliberately so. One session belongs to
    one rolling horizon. A scenario sweep runs scenarios in separate PROCESSES,
    so each gets its own session and its own solver; sharing one across threads
    would serialise them behind a single Gurobi model anyway.
    """

    def __init__(self, solver_config):
        self.solver_config = solver_config
        self.name  = _solver_name(solver_config)
        self._milp = None       # the long-lived MILP solver object
        self._lp   = None       # the long-lived LP solver for the dual pass
        self.n_attach  = 0      # windows attached (for the run summary)
        self.n_lp_pass = 0

    # ── state ───────────────────────────────────────────────────────────────
    @property
    def active(self) -> bool:
        """
        True only when the configured interface really is persistent.

        Everything below still works when this is False; it just rebuilds,
        which is the correct behaviour for the `gurobi` and `highs` interfaces.
        """
        return _is_persistent(self.solver_config)

    @property
    def supports_semicontinuous(self) -> bool:
        """
        Whether a native semi-continuous domain can actually be applied.

        Setting one goes through gurobipy on the ATTACHED model, which only
        exists on the persistent interface. On the shell interface the model is
        translated inside solve() and there is nothing to reach into, so the
        minimum-bid rule silently would not be enforced — hence the flag rather
        than a try/except that swallows it.
        """
        return self.active and bool(
            getattr(self.solver_config, "use_semicontinuous", False))

    def __str__(self):
        if not self.active:
            label = (f"{self.name} (open-source fallback)" if self.name == "highs"
                     else self.name)
            return f"{label} (no persistent session)"
        return (f"{self.name} persistent session — "
                f"{self.n_attach} window(s), {self.n_lp_pass} LP pass(es)")

    # ── MILP pass ───────────────────────────────────────────────────────────
    def milp_solver(self, model):
        """
        Return a solver bound to `model`.

        Persistent interface: the SAME solver object is kept and the new
        window's model is attached to it with set_instance(). The Gurobi
        environment and the licence check survive; the model translation does
        not.

        ⚠ set_instance() re-translates the model, because the model handed in is
          a new object every window. Eliminating that translation is NOT
          possible from this side: it needs optimizer.py to build the model once
          and then only move numbers (PV, load, initial SoC, prices) through
          mutable Params. That is a change to the model builder, not to the
          solver layer. Until then the honest description of this class is "one solver,
          many models", not "one model, many solves".
        """
        if not self.active:
            return build_solver(self.solver_config, model=model)

        if self._milp is None:
            self._milp = build_solver(self.solver_config, model=model)
        else:
            self._milp.set_instance(model)
        self.n_attach += 1
        return self._milp

    # ── LP dual pass ────────────────────────────────────────────────────────
    def lp_solver(self, lp_config, model):
        """
        Return the solver for the fix-and-solve shadow-price pass.

        A SEPARATE object from the MILP one on purpose. The dual pass fixes every
        integer, relaxes its domain and deactivates the redundant SoC rows; a
        persistent solver tracks its attached model incrementally, so feeding
        those edits back through the MILP instance would mean a long list of
        update_var()/remove_constraint() calls that must be undone afterwards to
        keep extract_duals read-only. Attaching the already-modified model to a
        second instance expresses the same thing in one call and cannot leak
        state back into the MILP solve.
        """
        if not self.active:
            return build_solver(lp_config, model=model)

        if self._lp is None:
            self._lp = build_solver(lp_config, model=model)
        else:
            self._lp.set_instance(model)
        self.n_lp_pass += 1
        return self._lp

    # ── teardown ────────────────────────────────────────────────────────────
    def close(self):
        """
        Release both solver objects and their Gurobi models.

        Called from a finally: block, so it must never raise — a run that
        produced valid results must not fail on the way out because a licence
        token was already gone.
        """
        for attr in ("_milp", "_lp"):
            opt = getattr(self, attr, None)
            if opt is None:
                continue
            try:
                if hasattr(opt, "close"):
                    opt.close()
            except Exception:
                pass
            setattr(self, attr, None)


def open_session(solver_config) -> PersistentSession:
    """Wrap one run's solver configuration in a session."""
    return PersistentSession(solver_config)


# ═══════════════════════════════════════════════════════════════════════════════
#  SOLVE
# ═══════════════════════════════════════════════════════════════════════════════
def solve_model(solver, model, persistent: bool, warmstart: bool = False):
    """
    Call solve() with the argument list the interface actually accepts.

    The interfaces disagree about this, which is why it lives in one place:

        gurobi_persistent   solve()               — the model is already attached
        gurobi (shell)      solve(model)          — warmstart writes a .mst file
        highs               solve(model)          — no MIP start is transmitted

    warmstart
        Pass True only when variable values were actually set.

        ⚠ Setting a value on a Pyomo Var does NOT give the solver a MIP start —
          it only parks a number on the model. Each interface needs to be told
          to transmit it:

            gurobi shell/direct   writes a .mst file only when warmstart=True
            gurobi_persistent     sets the Gurobi Start attribute only when asked

          Without this flag, the rolling-horizon warm-start cache in
          optimizer.py — the block that slices the previous window's binaries
          and writes them onto this window's model — would be computed and then
          discarded on every solve.

        CONSEQUENCE FOR RESULTS: because the run stops at mip_gap > 0, a better
        incumbent found earlier is a DIFFERENT incumbent, still inside the same
        gap. That is a genuine improvement, not a formulation change, but it
        means runs with and without a warm start are not bit-comparable.
    """
    if persistent:
        return solver.solve(load_solutions=True,
                            **({"warmstart": True} if warmstart else {}))

    if getattr(solver, "_vpp_backend", "") == "highs":
        #   Pyomo's HiGHS interface raises a bare RuntimeError when asked to
        #   load a solution that does not exist (infeasible window, or a time
        #   limit hit before the first incumbent). Solving without loading and
        #   loading only when there is something to load lets the caller's
        #   status checks raise WindowSolveFailed with the real reason instead.
        res = solver.solve(model, load_solutions=False)
        if (solve_status(res) not in _NO_SOLUTION
                and has_incumbent(solver, res, persistent=False)):
            solver.load_vars()
        return res

    if warmstart:
        try:
            return solver.solve(model, warmstart=True)
        except (TypeError, ValueError):
            pass            # interface without MIP-start support — solve plainly

    return solver.solve(model)


# ═══════════════════════════════════════════════════════════════════════════════
#  FAILURE DIAGNOSIS
# ═══════════════════════════════════════════════════════════════════════════════
class WindowSolveFailed(RuntimeError):
    """
    A window that produced no usable solution, with a DIAGNOSED reason.

    Raised instead of letting the caller discover the failure by reading an
    uninitialised variable. That path produced pages of
    `No value for uninitialized VarData object p_dam_in[0,0]` and told nobody
    anything: the exception came from the value lookup, not from the solve, so
    the reason never reached the log.

    .status  the resolved Gurobi status string ("infeasible", "unbounded", ...)
    .iis     list of constraint names in the conflict, or None
    """

    def __init__(self, message, status=None, iis=None):
        super().__init__(message)
        self.status = status
        self.iis    = iis


#   Pyomo termination conditions that mean "no solution was loaded".
_NO_SOLUTION = {
    "infeasible", "infeasibleOrUnbounded", "unbounded",
    "error", "internalSolverError", "noSolution",
}


def solve_status(results) -> str:
    """Termination condition as a plain string, '' when unavailable."""
    try:
        return str(results.solver.termination_condition)
    except Exception:
        return ""


#   Status carried by WindowSolveFailed when the solver stopped at a LIMIT
#   (time, nodes, ...) before finding ANY feasible point.
#
#   This is not an infeasibility and must never be read as one. The window may
#   be perfectly feasible; the search budget simply ran out before the first
#   incumbent. The fallback ladder in orchestrator.py treats it differently
#   from "infeasible": it retries the SAME floor with a market-off MIP start
#   (see unified_optimization(mip_start=...)) instead of stepping down.
NO_INCUMBENT = "no_incumbent"


def has_incumbent(solver, results, persistent: bool):
    """
    Did the solve end with at least one feasible solution?

    Returns True / False, or None when it cannot be told.

    WHY THIS EXISTS
    ---------------
    A Gurobi solve that hits TimeLimit before its first incumbent returns the
    Pyomo termination condition `maxTimeLimit` with solver status `aborted` —
    the SAME pair as a time-limited solve that DID find a solution. Pyomo then
    prints "Loading a SolverResults object with an 'aborted' status, but
    containing a solution" in both cases, and loads nothing in the first. The
    termination condition alone therefore cannot separate the two, and the
    failure surfaced much later as

        No value for uninitialized VarData object p_dam_in[0,0]

    which the fallback ladder then misread as "the tenant floor was too tight".

    Persistent interface : gurobipy SolCount, which is exact.
    Shell interface/HiGHS: the incumbent bound. For a minimisation with no
                           feasible point Pyomo reports upper_bound = +inf.
    """
    if persistent:
        gm = _gurobi_model(solver)
        if gm is not None:
            try:
                return int(gm.SolCount) > 0
            except Exception:
                pass
    try:
        ub = results.problem.upper_bound
        if ub is None:
            return None
        ub = float(ub)
        return not (ub == float("inf") or ub != ub)
    except Exception:
        return None


def _gurobi_model(solver):
    """The raw gurobipy model, for the persistent interface only."""
    gm = getattr(solver, "_solver_model", None)
    return gm if gm is not None and hasattr(gm, "SolCount") else None


def diagnose_failed_solve(solver, model, persistent: bool, solver_config,
                          label: str = "window"):
    """
    Turn INFEASIBLE_OR_UNBOUNDED into a definitive answer, and say which.

    WHY THIS IS NOT OPTIONAL BOOKKEEPING
    ------------------------------------
    Gurobi's presolve can prove that a model has no optimal solution without
    establishing WHICH of the two reasons applies, and reports the ambiguous
    status rather than guessing. The two reasons could not be more different
    for this model:

        infeasible   a constraint is genuinely too tight for this window —
                     typically the lexicographic tenant floor against a SoC
                     band the run's own trajectory cannot reach. A fallback is
                     the right response.

        unbounded    a decision variable is missing an upper bound and the
                     objective runs away along it. NO fallback is correct here;
                     the result of every OTHER window is suspect too, because
                     the same formulation produced them.

    Re-solving with DualReductions=0 disables exactly the presolve reductions
    that create the ambiguity, so Gurobi must commit. One extra solve, only on a
    window that already failed.

    Returns (status, iis_names). status is "infeasible", "unbounded",
    "diagnosis_unavailable", or whatever the re-solve reported.
    """
    if not bool(getattr(solver_config, "diagnose_infeasible", True)):
        return "diagnosis_disabled", None
    if is_highs(solver_config):
        #   DualReductions and computeIIS are Gurobi features. HiGHS reports a
        #   definite status in most cases anyway; the window still fails loudly.
        return "diagnosis_unavailable (HiGHS)", None

    prev = solver.options.get("DualReductions", None)
    status = "diagnosis_unavailable"
    try:
        solver.options["DualReductions"] = 0
        #   load_solutions stays off: there is nothing to load, and asking for it
        #   is what produced the uninitialised-variable errors in the first
        #   place.
        if persistent:
            res = solver.solve(load_solutions=False)
        else:
            res = solver.solve(model, load_solutions=False)
        status = solve_status(res) or "diagnosis_unavailable"
    except Exception as exc:
        status = f"diagnosis_failed ({type(exc).__name__})"
    finally:
        if prev is None:
            solver.options.pop("DualReductions", None)
        else:
            solver.options["DualReductions"] = prev

    iis_names = None
    if (status == "infeasible"
            and bool(getattr(solver_config, "iis_on_infeasible", False))):
        iis_names = _compute_iis(solver, solver_config)

    print(f"  🔍 {label}: solver status resolved to {status.upper()}")
    if status == "unbounded":
        print("     ⚠  UNBOUNDED is a FORMULATION bug, not a tight constraint. "
              "A variable is missing an upper bound and the objective runs "
              "away along it. Do NOT accept the fallback result for this run — "
              "every other window came out of the same formulation.")
    if iis_names:
        _print_iis(iis_names, solver_config)
    return status, iis_names


def _compute_iis(solver, solver_config):
    """
    Irreducible Inconsistent Subsystem: the smallest set of constraints that
    cannot all hold. Names the conflict instead of leaving it to be guessed.
    """
    gm = _gurobi_model(solver)
    if gm is None:
        print("     (IIS needs the persistent interface — skipped)")
        return None
    try:
        print("     computing IIS (this can take a while) …")
        gm.computeIIS()
        return [c.ConstrName for c in gm.getConstrs() if c.IISConstr]
    except Exception as exc:
        print(f"     IIS unavailable ({type(exc).__name__})")
        return None


def _print_iis(names, solver_config):
    """
    Group IIS members by constraint family so the output is readable.

    A raw IIS on a rolling-horizon window is hundreds of names like
    `bat_mixi_3(412)`. Grouped by the part before the index it becomes one line
    per family, which is the level the conflict actually lives at.
    """
    from collections import Counter
    fam = Counter(n.split("(")[0].rsplit("_", 1)[0] if "(" in n else n
                  for n in names)
    cap = int(getattr(solver_config, "iis_max_names", 8))
    print(f"     IIS: {len(names)} constraint(s) in conflict, by family:")
    for family, count in fam.most_common():
        print(f"       {family:<32} {count:>5}")
    print("     first members:")
    for n in names[:cap]:
        print(f"       {n}")
    if len(names) > cap:
        print(f"       … and {len(names) - cap} more")


def extract_solve_stats(solver, results) -> dict:
    """
    Pull the solve-QUALITY numbers off the solver.

    WHY THIS MATTERS MORE THAN WALL-CLOCK TIME
    ------------------------------------------
    When every window stops at the time limit, the run duration is just
    time_limit x n_windows and says nothing about the model. The number that
    carries the information is the MIP GAP AT ABORT: the distance between the
    solution being reported and the best bound the solver could prove.

        gap ~ 1 %    the reported dispatch is essentially the optimum
        gap ~ 30 %   the reported dispatch is one feasible schedule out of many,
                     and could be far from the best one

    Without this, a formulation change cannot be evaluated at all — both the
    before and the after take exactly time_limit seconds, and the only visible
    difference is an objective that may have moved for reasons nobody can see.

    The Gurobi model is read first because it carries everything, including the
    node count. The Pyomo-shaped path below is the fallback for the shell
    interface, where `_solver_model` may not be exposed, and for HiGHS.

    Returns a dict with whatever was exposed; missing keys are None rather than
    absent, so callers can format without guarding every field.
    """
    stats = {"status": None, "objective": None, "bound": None,
             "gap": None, "nodes": None, "hit_limit": None}

    gm = getattr(solver, "_solver_model", None)
    if gm is not None and hasattr(gm, "MIPGap"):
        try:
            stats["objective"] = float(gm.ObjVal)
            stats["bound"]     = float(gm.ObjBound)
            stats["gap"]       = float(gm.MIPGap)
            stats["nodes"]     = float(gm.NodeCount)
            stats["status"]    = int(gm.Status)
            stats["hit_limit"] = (int(gm.Status) == 9)      # GRB.TIME_LIMIT
            return stats
        except Exception:
            pass

    try:
        prob = results.problem
        lo = getattr(prob, "lower_bound", None)
        up = getattr(prob, "upper_bound", None)
        lo = None if lo is None else float(lo)
        up = None if up is None else float(up)
        stats["bound"], stats["objective"] = lo, up
        if (lo is not None and up is not None and abs(up) > 1e-9
                and abs(lo) != float("inf") and abs(up) != float("inf")):
            stats["gap"] = abs(up - lo) / abs(up)
    except Exception:
        pass

    try:
        tc = results.solver.termination_condition
        stats["status"] = str(tc)
        stats["hit_limit"] = str(tc).lower() in ("maxtimelimit", "maxiterations")
    except Exception:
        pass

    return stats


def format_solve_stats(stats: dict) -> str:
    """One-line rendering for the per-window progress output."""
    if not stats:
        return ""
    g = stats.get("gap")
    gap_s = "gap    n/a" if g is None else f"gap {100*g:6.2f} %"
    n = stats.get("nodes")
    node_s = "" if not n else f"  {int(n):>8,d} nodes"
    warn = "  ⚠ TIME LIMIT" if stats.get("hit_limit") else ""
    return f"{gap_s}{node_s}{warn}"
