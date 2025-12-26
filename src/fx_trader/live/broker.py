from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import pandas as pd


Side = Literal["buy", "sell"]


class Broker(Protocol):
    def get_last_price(self) -> float: ...
    def get_position(self) -> int: ...
    def place_market_order(self, *, side: Side, units: float) -> None: ...


@dataclass
class PaperBroker:
    """
    Very small paper broker:
    - single instrument
    - discrete position in {-1,0,1} controlled via `set_target_position`
    """

    prices: pd.Series  # close prices, indexed by time
    initial_cash: float = 100_000.0
    trade_size: float = 10_000.0
    position: int = 0
    cash: float = 100_000.0

    def __post_init__(self) -> None:
        self.cash = float(self.initial_cash)

    def get_last_price(self) -> float:
        return float(self.prices.iloc[-1])

    def get_position(self) -> int:
        return int(self.position)

    def set_target_position(self, target: int) -> None:
        target = int(max(-1, min(1, target)))
        self.position = target

    def mark_to_market(self, prev_price: float, new_price: float) -> float:
        ret = new_price / prev_price - 1.0
        pnl = self.position * self.trade_size * ret
        self.cash += pnl
        return pnl

