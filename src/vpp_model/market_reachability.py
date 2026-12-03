"""
market_reachability.py
======================

Decide, before the model is built, which markets the fleet can physically reach.

    assess_markets(market_config, systems) -> ReachabilityReport
    report.is_reachable(name)                 per-market verdict
    report.print_summary()                    the numbers behind each verdict

FCR and aFRR trade in whole-megawatt lots (TenneT). A fleet below one lot has no
valid bid, so its bid counters and participation binaries have exactly one
feasible value. Declaring them anyway leaves the solver to rediscover that by
branch-and-bound in every window — roughly 210 integers and 210 binaries per
24 h window — and their big-M rows weaken the LP relaxation while they do it.
Where a lot cannot be met, this module marks the market unreachable so the
discrete machinery is never declared and the position is pinned to zero.

This does not change any result. The pruned variables could only be zero.

FCR is symmetric: one bid commits the fleet to up and down regulation together,
so the tighter of charge and discharge power is the test. aFRR capacity and aFRR
energy are separate up and down products, each with its own reachability, so
they carry per-direction verdicts. An asymmetric fleet can clear the lot in one
direction and not the other.

To value an unreachable market, lower min_bid_mw and report it as a labelled
sensitivity, not as the base case.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MarketReachability:
    """
    Whether one market's minimum lot is attainable by this fleet.

    For SYMMETRIC products (FCR) there is one verdict: `reachable`, tested
    against the tighter of charge/discharge power. `up_reachable` and
    `down_reachable` mirror it (both equal to `reachable`) purely so callers can
    use one interface for every market without a symmetric/asymmetric branch.

    For DIRECTIONAL products (aFRR capacity, aFRR energy) the two directions are
    independent products with independent bids, so they get independent
    verdicts: `up_reachable` tests discharge power (an up-regulation bid is a
    commitment to discharge), `down_reachable` tests charge power. `reachable`
    is then True if EITHER direction can bid — the market as a whole is not shut
    out just because one side of it is. Consumers that need to know about a
    single direction (declaring that direction's discrete variables) read
    `up_reachable` / `down_reachable` directly rather than `reachable`.
    """

    market        : str
    up_reachable  : bool
    down_reachable: bool
    min_lot_kw    : float
    up_available_kw  : float
    down_available_kw: float
    reason        : str = ""

    @property
    def reachable(self) -> bool:
        """True if the market can be bid into AT ALL, in either direction."""
        return self.up_reachable or self.down_reachable

    @property
    def symmetric(self) -> bool:
        """True for FCR-like products where both directions share one verdict."""
        return self.up_reachable == self.down_reachable \
            and self.up_available_kw == self.down_available_kw

    def _shortfall(self, available_kw: float) -> float:
        return max(0.0, self.min_lot_kw - available_kw)

    @property
    def shortfall_up_kw(self) -> float:
        return self._shortfall(self.up_available_kw)

    @property
    def shortfall_down_kw(self) -> float:
        return self._shortfall(self.down_available_kw)

    # ── Legacy-shaped accessors: the worse of the two directions ─────────────
    #   Kept so a caller that only wants "how far off is this market" (a report
    #   line, not a per-direction pruning decision) still gets a single number —
    #   the harder-to-meet direction, which is the honest headline figure.
    @property
    def available_kw(self) -> float:
        return min(self.up_available_kw, self.down_available_kw)

    @property
    def shortfall_kw(self) -> float:
        return max(self.shortfall_up_kw, self.shortfall_down_kw)

    @property
    def shortfall_pct(self) -> float:
        if self.min_lot_kw <= 0:
            return 0.0
        return 100.0 * self.shortfall_kw / self.min_lot_kw

    @property
    def scale_factor_needed(self) -> float:
        """Multiple of its current size the WORSE direction would have to be."""
        worst = self.available_kw
        if worst <= 0:
            return float("inf")
        return self.min_lot_kw / worst


@dataclass
class ReachabilityReport:
    """Reachability of every market for one fleet."""

    total_charge_kw   : float
    total_discharge_kw: float
    markets           : dict = field(default_factory=dict)

    def __getitem__(self, market: str) -> MarketReachability:
        return self.markets[market]

    def is_reachable(self, market: str) -> bool:
        """True if EITHER direction of this market can be bid at all."""
        r = self.markets.get(market)
        return True if r is None else r.reachable

    def up_reachable(self, market: str) -> bool:
        """
        True if up-regulation / discharge-side dispatch for this market can be
        bid. This is the one to use when deciding whether to DECLARE a
        direction's discrete variables — not is_reachable(), which is true if
        either direction works and would wrongly keep a genuinely unreachable
        direction's variables in the model.
        """
        r = self.markets.get(market)
        return True if r is None else r.up_reachable

    def down_reachable(self, market: str) -> bool:
        """True if down-regulation / charge-side dispatch can be bid. See
        up_reachable()."""
        r = self.markets.get(market)
        return True if r is None else r.down_reachable

    @property
    def any_unreachable(self) -> bool:
        return any(not r.reachable for r in self.markets.values())

    @property
    def any_direction_unreachable(self) -> bool:
        """True if EITHER direction of ANY market is pruned — the trigger for
        printing the summary, since a partial prune (one direction only) is
        just as worth surfacing as a full one."""
        return any((not r.up_reachable) or (not r.down_reachable)
                  for r in self.markets.values())

    def to_rows(self) -> list[dict]:
        """
        Flat rows for the report file — ONE ROW PER DIRECTION for asymmetric
        products, so a partial prune (one direction reachable, the other not)
        is visible in the table rather than averaged away into a single verdict.
        """
        rows = []
        for r in self.markets.values():
            if r.symmetric:
                rows.append({
                    "market"            : r.market,
                    "direction"         : "symmetric",
                    "reachable"         : r.reachable,
                    "min_lot_kW"        : r.min_lot_kw,
                    "fleet_available_kW": r.up_available_kw,
                    "shortfall_kW"      : r.shortfall_up_kw,
                    "shortfall_pct"     : r.shortfall_pct,
                    "reason"            : r.reason,
                })
            else:
                for direction, avail, ok, short in [
                    ("up (discharge)",   r.up_available_kw,   r.up_reachable,   r.shortfall_up_kw),
                    ("down (charge)",    r.down_available_kw, r.down_reachable, r.shortfall_down_kw),
                ]:
                    rows.append({
                        "market"            : r.market,
                        "direction"         : direction,
                        "reachable"         : ok,
                        "min_lot_kW"        : r.min_lot_kw,
                        "fleet_available_kW": avail,
                        "shortfall_kW"      : short,
                        "shortfall_pct"     : (100.0 * short / r.min_lot_kw
                                              if r.min_lot_kw > 0 else 0.0),
                        "reason"            : r.reason,
                    })
        return rows

    def print_summary(self) -> None:
        if not self.any_direction_unreachable:
            return
        print()
        print("=" * 78)
        print(" MARKET REACHABILITY — minimum lot vs. fleet aggregate power")
        print("=" * 78)
        print(f" fleet charge {self.total_charge_kw:8.1f} kW"
              f"   discharge {self.total_discharge_kw:8.1f} kW")
        print("-" * 78)
        for r in self.markets.values():
            if r.reachable and r.symmetric:
                continue

            if r.symmetric:
                if r.reachable:
                    continue
                print(f" {r.market:<18} UNREACHABLE  (symmetric — needs both directions)")
                print(f"   {'minimum lot':<24}{r.min_lot_kw:10.1f} kW")
                print(f"   {'fleet can offer':<24}{r.up_available_kw:10.1f} kW")
                print(f"   {'shortfall':<24}{r.shortfall_up_kw:10.1f} kW "
                      f"({r.shortfall_pct:.1f} % of the lot)")
                print(f"   {'fleet would need to be':<24}"
                      f"{r.scale_factor_needed:10.2f}x its current size")
            else:
                # Asymmetric product: report whichever direction(s) are pruned,
                # and say explicitly when only one side is affected.
                if r.up_reachable and r.down_reachable:
                    continue
                tag = ("BOTH DIRECTIONS UNREACHABLE" if not (r.up_reachable or r.down_reachable)
                      else "ONE DIRECTION UNREACHABLE — the other still trades")
                print(f" {r.market:<18} {tag}")
                print(f"   {'minimum lot':<24}{r.min_lot_kw:10.1f} kW")
                for label, avail, ok, short in [
                    ("up (discharge)", r.up_available_kw, r.up_reachable, r.shortfall_up_kw),
                    ("down (charge)",  r.down_available_kw, r.down_reachable, r.shortfall_down_kw),
                ]:
                    status = "OK" if ok else f"short by {short:.1f} kW"
                    print(f"     {label:<16}{avail:9.1f} kW   {status}")
        print("-" * 78)
        print(" A direction marked UNREACHABLE has its discrete variables PINNED and")
        print(" NOT declared — the solver was reaching that same zero by branching,")
        print(" once per window; results are unchanged. A direction marked reachable")
        print(" is fully biddable and unaffected by its partner direction's prune.")
        print(" This is a minimum-size barrier to residential aggregation, and where")
        print(" it applies to only one direction it is a genuine asymmetric-fleet")
        print(" finding, not a modelling artefact. To value the missing direction")
        print(" under a larger pooled portfolio, lower min_bid_mw / min_bid_cap_mw /")
        print(" min_bid_ene_mw and report it as a labelled sensitivity case.")
        print("=" * 78)
        print()


def assess_markets(market_config, systems, prune: bool = True) -> ReachabilityReport:
    """
    Test every minimum lot against the fleet's aggregate power.

    FCR is tested symmetrically (needs both directions). aFRR capacity and aFRR
    energy are tested PER DIRECTION — up-regulation against discharge power,
    down-regulation against charge power — so an asymmetric fleet (materially
    more charge than discharge power, or vice versa) can have one direction
    pruned while the other stays fully biddable. See the module docstring.

    prune=False returns a report in which everything is marked reachable, so the
    pre-check can be switched off to demonstrate its effect without changing any
    other setting.
    """
    total_ch = sum(s.battery_config.max_charge_kw for s in systems)
    total_dis = sum(s.battery_config.max_discharge_kw for s in systems)
    rep = ReachabilityReport(total_charge_kw=total_ch, total_discharge_kw=total_dis)

    def add_symmetric(market, min_lot_kw, active):
        """FCR: one bid, both directions required, one verdict."""
        if not active:
            return
        available = min(total_ch, total_dis)
        ok = (not prune) or (min_lot_kw <= available + 1e-9) or min_lot_kw <= 0
        reason = "" if ok else (
            f"minimum lot {min_lot_kw:.0f} kW exceeds the {available:.0f} kW "
            f"the fleet can offer in its tighter direction, so no valid bid exists")
        rep.markets[market] = MarketReachability(
            market=market, up_reachable=ok, down_reachable=ok,
            min_lot_kw=min_lot_kw,
            up_available_kw=available, down_available_kw=available,
            reason=reason)

    def add_directional(market, min_lot_kw, active):
        """aFRR capacity / aFRR energy: up and down are independent bids."""
        if not active:
            return
        up_ok = (not prune) or (min_lot_kw <= total_dis + 1e-9) or min_lot_kw <= 0
        down_ok = (not prune) or (min_lot_kw <= total_ch + 1e-9) or min_lot_kw <= 0

        parts = []
        if not up_ok:
            parts.append(f"up-regulation needs {min_lot_kw:.0f} kW of discharge "
                        f"power, fleet offers {total_dis:.0f} kW")
        if not down_ok:
            parts.append(f"down-regulation needs {min_lot_kw:.0f} kW of charge "
                        f"power, fleet offers {total_ch:.0f} kW")
        reason = "; ".join(parts)

        rep.markets[market] = MarketReachability(
            market=market, up_reachable=up_ok, down_reachable=down_ok,
            min_lot_kw=min_lot_kw,
            up_available_kw=total_dis, down_available_kw=total_ch,
            reason=reason)

    fcr = market_config.fcr
    afrr = market_config.afrr

    # FCR is a SYMMETRIC product: the band must be deliverable in both
    # directions, so the binding limit is the tighter of charge and discharge.
    add_symmetric("FCR", fcr.min_bid_mw * 1000.0, fcr.toggle)

    # aFRR capacity: up and down are separate bids against separate directions.
    add_directional("aFRR_capacity", afrr.min_bid_cap_mw * 1000.0,
                    afrr.toggle and afrr.capacity_toggle)

    # aFRR energy carries its own minimum, which may be None (rule disabled).
    if afrr.toggle and afrr.energy_toggle and afrr.min_bid_ene_mw is not None:
        add_directional("aFRR_energy", afrr.min_bid_ene_mw * 1000.0, True)

    # DAM and IDM have a volume TICK, not a minimum bid. A tick is a resolution:
    # any multiple is valid, including zero, so a fleet smaller than one tick can
    # still trade — it simply trades nothing at that step. Never unreachable.
    return rep
