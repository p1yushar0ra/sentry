"""Portfolio state: open positions, equity tracking, and trade logging.

Used by both the backtester (in-memory, CSV logging off) and the live/paper
loop (CSV logging on).
"""
import csv
import os
from dataclasses import dataclass, field
from datetime import datetime

import config


@dataclass
class Position:
    symbol: str
    direction: str          # 'long' | 'short'
    qty: float
    entry_price: float      # fill price incl. slippage
    entry_time: datetime
    entry_atr: float
    hard_stop: float        # set at entry, never moved
    trailing_mult: float | None = None
    trailing_stop: float | None = None
    best_price: float = field(default=0.0)   # highest close (long) / lowest (short)
    last_price: float = field(default=0.0)

    def __post_init__(self):
        self.best_price = self.entry_price
        self.last_price = self.entry_price

    def update_trailing(self, price: float):
        """Ratchet the trailing stop; it only ever tightens."""
        self.last_price = price
        if self.trailing_mult is None:
            return
        dist = self.trailing_mult * self.entry_atr
        if self.direction == "long":
            if price > self.best_price:
                self.best_price = price
            candidate = self.best_price - dist
            if self.trailing_stop is None or candidate > self.trailing_stop:
                self.trailing_stop = candidate
        else:
            if price < self.best_price:
                self.best_price = price
            candidate = self.best_price + dist
            if self.trailing_stop is None or candidate < self.trailing_stop:
                self.trailing_stop = candidate

    def effective_stop(self) -> float:
        """The binding stop: hard stop, tightened by the trailing stop if set."""
        if self.trailing_stop is None:
            return self.hard_stop
        if self.direction == "long":
            return max(self.hard_stop, self.trailing_stop)
        return min(self.hard_stop, self.trailing_stop)

    def stop_hit(self, bar_low: float, bar_high: float) -> float | None:
        """Return the stop price if this bar's range touched it, else None."""
        stop = self.effective_stop()
        if self.direction == "long" and bar_low <= stop:
            return stop
        if self.direction == "short" and bar_high >= stop:
            return stop
        return None

    def unrealized_pnl(self, price: float | None = None) -> float:
        p = self.last_price if price is None else price
        if self.direction == "long":
            return (p - self.entry_price) * self.qty
        return (self.entry_price - p) * self.qty


class Portfolio:
    def __init__(self, initial_capital: float = config.INITIAL_CAPITAL, log_csv: bool = False):
        self.initial_capital = initial_capital
        self.realized_pnl = 0.0
        self.positions: dict[str, Position] = {}
        self.closed_trades: list[dict] = []
        self.log_csv = log_csv

    # ------------------------------------------------------------------
    @property
    def equity(self) -> float:
        unrealized = sum(p.unrealized_pnl() for p in self.positions.values())
        return self.initial_capital + self.realized_pnl + unrealized

    def open_directions(self) -> dict[str, str]:
        """symbol -> 'long'|'short' for the correlation filter."""
        return {sym: pos.direction for sym, pos in self.positions.items()}

    # ------------------------------------------------------------------
    def open_position(self, position: Position):
        if position.symbol in self.positions:
            raise ValueError(f"Position already open for {position.symbol}")
        self.positions[position.symbol] = position

    def close_position(self, symbol: str, exit_price: float, exit_time: datetime,
                       reason: str = "") -> dict:
        pos = self.positions.pop(symbol)
        pnl = pos.unrealized_pnl(exit_price) - config.COMMISSION
        self.realized_pnl += pnl
        trade = {
            "entry_time": pos.entry_time,
            "exit_time": exit_time,
            "symbol": symbol,
            "direction": pos.direction,
            "entry_price": pos.entry_price,
            "exit_price": exit_price,
            "qty": pos.qty,
            "pnl": pnl,
            "reason": reason,
        }
        self.closed_trades.append(trade)
        if self.log_csv:
            self._log_trade(trade)
        return trade

    # ------------------------------------------------------------------
    # CSV logging (live/paper only)
    # ------------------------------------------------------------------
    @staticmethod
    def _append_row(path: str, header: list[str], row: list):
        new_file = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(header)
            writer.writerow(row)

    def _log_trade(self, t: dict):
        self._append_row(
            config.TRADES_CSV,
            ["timestamp", "instrument", "direction", "entry_price",
             "exit_price", "pnl", "position_size"],
            [t["exit_time"].isoformat(), t["symbol"], t["direction"],
             f"{t['entry_price']:.4f}", f"{t['exit_price']:.4f}",
             f"{t['pnl']:.2f}", f"{t['qty']:.6f}"],
        )

    def log_daily_pnl(self, date, equity: float, prev_equity: float):
        self._append_row(
            config.DAILY_PNL_CSV,
            ["date", "equity", "daily_pnl", "daily_return_pct"],
            [str(date), f"{equity:.2f}", f"{equity - prev_equity:.2f}",
             f"{(equity / prev_equity - 1) * 100 if prev_equity else 0:.4f}"],
        )
