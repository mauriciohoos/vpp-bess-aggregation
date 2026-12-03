"""
vpp_model
=========

A rolling-horizon MILP model for aggregating residential battery energy storage
into a virtual power plant (VPP). Each battery serves its own building first
(self-consumption, peak shaving) and offers its remaining flexibility to the
Dutch electricity markets (day-ahead, intraday, FCR, aFRR) as part of a pooled
fleet. Two ledgers -- the tenants' and the operator's -- are kept separate, and
the objective decides how they are traded off.

Typical use:

    from vpp_model import run_sim
    result = run_sim(begin="2025-06-02", end="2025-06-09", solver="auto")

or, from a terminal, `vpp-run --start 2025-06-02 --end 2025-06-09`.

Module map
    configurations        every tunable parameter, as dataclasses
    dataclass_collection  EnergySystem, MarketPrices and the result containers
    mixi_generator        battery constraint matrices M_i x_i <= m_i
    markets               FCR, aFRR, DAM and IDM constraint blocks
    degradation           linear and Woehler (depth-dependent) wear pricing
    market_reachability   structural pre-check of minimum bid sizes
    solver_backend        Gurobi / HiGHS selection and solver plumbing
    optimizer             one optimisation window (the MILP itself)
    orchestrator          the rolling horizon around it
    kpi_report            metric definitions, per period
    reporting             workbooks and figures
    plots                 interactive Plotly dispatch views
    data_checking         input-data audit (also the `vpp-audit` command)
    loading_data          CSV readers for profiles and prices
    run_simulation        the demo fleet and the `vpp-run` command
"""

__version__ = "1.0.0"

from .configurations import (BatteryConfiguration, NetMeteringPolicy,
                             ImbalanceConfiguration,
                             DegradationConfiguration,
                             LocalServiceConfiguration,
                             RetailConfiguration,
                             DayAheadMarketConfiguration,
                             IntradayConfiguration,
                             FCRConfiguration,
                             aFRRConfiguration,
                             MarketConfiguration,
                             ObjectiveConfiguration,
                             OutputConfiguration,
                             SolverConfiguration,
                             ZEBRA_STANDBY_KW)
from .dataclass_collection import EnergySystem, MarketPrices

__all__ = [
    "__version__",
    "BatteryConfiguration", "DegradationConfiguration",
    "LocalServiceConfiguration", "RetailConfiguration",
    "DayAheadMarketConfiguration", "IntradayConfiguration",
    "FCRConfiguration", "aFRRConfiguration", "ImbalanceConfiguration",
    "MarketConfiguration", "NetMeteringPolicy",
    "ObjectiveConfiguration", "OutputConfiguration", "SolverConfiguration",
    "ZEBRA_STANDBY_KW", "EnergySystem", "MarketPrices",
    "run_rolling_horizon", "run_sim", "choose_solver",
    "load_site_profiles", "load_market_prices",
]


def __getattr__(name):
    #   The solver-facing entry points import Pyomo. They are resolved on first
    #   use so that `import vpp_model` stays cheap for the configuration and
    #   data-audit tools, which need neither Pyomo nor a solver.
    if name == "run_rolling_horizon":
        from .orchestrator import run_rolling_horizon
        return run_rolling_horizon
    if name == "run_sim":
        from .run_simulation import run_sim
        return run_sim
    if name == "choose_solver":
        from .solver_backend import choose_solver
        return choose_solver
    if name in ("load_site_profiles", "load_market_prices"):
        from . import loading_data
        return getattr(loading_data, name)
    raise AttributeError(f"module 'vpp_model' has no attribute {name!r}")
