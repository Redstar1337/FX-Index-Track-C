"""Research assumptions for crossing MNQ and MES through IBKR."""

from __future__ import annotations

from dataclasses import dataclass


FEE_VINTAGE = "2026-11-22"
TICK_POINTS = .25
IBKR_COMMISSION_CENTS = 25
CME_FEE_CENTS = 35
NFA_FEE_CENTS = 1


@dataclass(frozen=True, slots=True)
class Contract:
    symbol: str
    proxy: str
    point_value_usd: int

    @property
    def tick_value_usd(self) -> float:
        return self.point_value_usd * TICK_POINTS


CONTRACTS = {"MNQ": Contract("MNQ", "NQ", 2), "MES": Contract("MES", "ES", 5)}


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    spread_ticks: int
    slippage_ticks_per_side: int

    def __post_init__(self) -> None:
        if self.spread_ticks < 1 or self.slippage_ticks_per_side < 0:
            raise ValueError("use a positive quoted spread and nonnegative slippage")


SCENARIOS = {item.name: item for item in (Scenario("tight", 1, 0), Scenario("base", 1, 1), Scenario("stress", 2, 1))}


@dataclass(frozen=True, slots=True)
class FuturesExecution:
    contract: Contract
    scenario: Scenario

    @property
    def spread_points(self) -> float:
        return self.scenario.spread_ticks * TICK_POINTS

    @property
    def fee_usd_per_side(self) -> float:
        return (IBKR_COMMISSION_CENTS + CME_FEE_CENTS + NFA_FEE_CENTS) / 100

    @property
    def round_trip_usd(self) -> float:
        ticks = self.scenario.spread_ticks + 2 * self.scenario.slippage_ticks_per_side
        return round(ticks * self.contract.tick_value_usd + 2 * self.fee_usd_per_side, 2)

    def quote(self, midpoint: float, *, buy: bool) -> float:
        return midpoint + self.spread_points / 2 if buy else midpoint - self.spread_points / 2

    def aggressive_price(self, midpoint: float, *, buy: bool) -> float:
        pad = self.scenario.slippage_ticks_per_side * TICK_POINTS
        quote = self.quote(midpoint, buy=buy)
        return quote + pad if buy else quote - pad

    def assumptions(self) -> dict:
        return {"contract": self.contract.symbol, "scenario": self.scenario.name,
                "proxy": self.contract.proxy, "tick_points": TICK_POINTS,
                "point_value_usd": self.contract.point_value_usd, "tick_value_usd": self.contract.tick_value_usd,
                "fee_vintage": FEE_VINTAGE, "ibkr_commission_usd_per_side": IBKR_COMMISSION_CENTS / 100,
                "cme_fee_usd_per_side": CME_FEE_CENTS / 100, "nfa_fee_usd_per_side": NFA_FEE_CENTS / 100,
                "total_fee_usd_per_side": self.fee_usd_per_side, "spread_ticks": self.scenario.spread_ticks,
                "slippage_ticks_per_side": self.scenario.slippage_ticks_per_side,
                "round_trip_usd_per_contract": self.round_trip_usd,
                "reference_price": "midpoint of the observed opening proxy candles"}
