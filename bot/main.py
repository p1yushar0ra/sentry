"""Sentry live/paper trading loop.

Run with:  python -m bot.main

Behaviour:
- Each instrument is checked once per closed bar of its own timeframe
  (15m for SPY/QQQ, 1h for BTC/USD, 4h for GLD/USO).
- Equities trade only while the market is open (Alpaca clock); BTC/USD 24/7.
- Signals come from the same strategy code the backtester uses.
- The RiskManager enforces sizing, hard stops, the correlation filter,
  volatility scaling, and the 10% drawdown circuit breaker. When the
  breaker trips, everything is liquidated, a TRADING_HALTED file is
  written, and the bot refuses to trade until you delete it.
- Every closed trade appends to trades.csv; daily P&L goes to daily_pnl.csv.
- API errors are logged and retried with backoff; they never crash the loop.
"""
import logging
import os
import time
from datetime import datetime, timezone

import pandas as pd

import config
from bot.data_feed import AlpacaDataFeed
from bot.portfolio import Portfolio, Position
from bot.risk_manager import RiskManager
from bot.strategies import build_strategies

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("sentry.log")],
)
log = logging.getLogger("sentry")

# How many days of history to pull for indicator warmup per timeframe.
LOOKBACK_DAYS = {"15Min": 15, "1Hour": 45, "4Hour": 240}
# Seconds per bar for scheduling.
BAR_SECONDS = {"15Min": 900, "1Hour": 3600, "4Hour": 14400}
POLL_SECONDS = 30
ERROR_BACKOFF = 60


class SentryBot:
    def __init__(self):
        self.feed = AlpacaDataFeed()
        self.strategies = build_strategies()
        self.portfolio = Portfolio(self._account_equity(), log_csv=True)
        self.risk = RiskManager(self.portfolio.equity)
        self.last_bar_seen: dict[str, pd.Timestamp] = {}
        # Closed-bar counters for the trend strategy's re-entry cooldown.
        self.bars_processed: dict[str, int] = {}
        self.last_exit_bar: dict[str, int] = {}
        self.equity_history: list[float] = []
        self.last_day = None
        self.day_open_equity = self.portfolio.equity

    # ------------------------------------------------------------------
    def _account_equity(self) -> float:
        return float(self.feed.api.get_account().equity)

    def _order_symbol(self, symbol: str) -> str:
        # Alpaca order endpoints want BTCUSD, data endpoints BTC/USD.
        return symbol.replace("/", "")

    def _submit(self, symbol: str, side: str, qty: float):
        self.feed.api.submit_order(
            symbol=self._order_symbol(symbol),
            qty=round(qty, 6),
            side=side,
            type="market",
            time_in_force="gtc" if symbol in config.CRYPTO_SYMBOLS else "day",
        )

    # ------------------------------------------------------------------
    def _tradeable_now(self, symbol: str) -> bool:
        if symbol in config.CRYPTO_SYMBOLS:
            return True
        try:
            return self.feed.market_open()
        except Exception as e:
            log.warning("clock check failed: %s", e)
            return False

    def _halted(self) -> bool:
        return self.risk.halted or os.path.exists(config.HALT_FILE)

    def _trip_circuit_breaker(self):
        log.error("CIRCUIT BREAKER: >%.0f%% drawdown from peak equity. "
                  "Liquidating and halting.", config.MAX_PORTFOLIO_DRAWDOWN * 100)
        for sym in list(self.portfolio.positions):
            self._close(sym, "circuit_breaker")
        with open(config.HALT_FILE, "w") as f:
            f.write(
                f"Halted at {datetime.now(timezone.utc).isoformat()} — portfolio "
                f"drawdown exceeded {config.MAX_PORTFOLIO_DRAWDOWN:.0%}.\n"
                "Review the strategy before deleting this file to resume.\n"
            )

    # ------------------------------------------------------------------
    def _close(self, symbol: str, reason: str):
        pos = self.portfolio.positions.get(symbol)
        if pos is None:
            return
        side = "sell" if pos.direction == "long" else "buy"
        try:
            self._submit(symbol, side, pos.qty)
        except Exception as e:
            log.error("close order failed for %s: %s", symbol, e)
            return
        price = pos.last_price  # best local estimate; fills are logged by Alpaca
        trade = self.portfolio.close_position(
            symbol, price, datetime.now(timezone.utc), reason
        )
        self.last_exit_bar[symbol] = self.bars_processed.get(symbol, 0)
        log.info("CLOSED %s %s qty=%.6f pnl=%.2f (%s)",
                 symbol, trade["direction"], trade["qty"], trade["pnl"], reason)

    def _open(self, symbol: str, direction: str, row, ts):
        equity = self.portfolio.equity
        vix = self.feed.get_vix()
        scale = self.risk.vol_scale(vix, self.equity_history)
        strat = self.strategies[symbol]
        qty = self.risk.position_size(equity, row["atr"], scale, strat.stop_atr_mult)
        qty = min(qty, config.MAX_POSITION_NOTIONAL * equity / row["close"])
        if qty <= 0:
            return
        side = "buy" if direction == "long" else "sell"
        try:
            self._submit(symbol, side, qty)
        except Exception as e:
            log.error("entry order failed for %s: %s", symbol, e)
            return
        entry = row["close"]
        self.portfolio.open_position(Position(
            symbol=symbol, direction=direction, qty=qty, entry_price=entry,
            entry_time=ts, entry_atr=row["atr"],
            hard_stop=self.risk.hard_stop_price(
                entry, row["atr"], direction, strat.stop_atr_mult),
            trailing_mult=strat.trailing_atr_mult,
        ))
        log.info("OPENED %s %s qty=%.6f @ %.4f stop=%.4f scale=%.2f",
                 symbol, direction, qty, entry,
                 self.portfolio.positions[symbol].hard_stop, scale)

    # ------------------------------------------------------------------
    def process_symbol(self, symbol: str):
        tf = config.TIMEFRAMES[symbol]
        df = self.feed.get_latest_bars(symbol, tf, LOOKBACK_DAYS[tf])
        if len(df) < 10:
            return
        last_ts = df.index[-1]
        if self.last_bar_seen.get(symbol) == last_ts:
            return  # no new closed bar yet
        self.last_bar_seen[symbol] = last_ts
        self.bars_processed[symbol] = self.bars_processed.get(symbol, 0) + 1

        strat = self.strategies[symbol]
        df = strat.prepare(df)
        i = len(df) - 1
        row = df.iloc[i]
        pos = self.portfolio.positions.get(symbol)

        if pos is not None:
            pos.update_trailing(row["close"])
            stop = pos.stop_hit(row["low"], row["high"])
            if stop is not None:
                self._close(symbol, "stop")
            elif strat.exit_signal(df, i, pos.direction):
                self._close(symbol, "signal")

        if self._halted() or symbol in self.portfolio.positions:
            return
        bars_since = (
            self.bars_processed[symbol] - self.last_exit_bar[symbol]
            if symbol in self.last_exit_bar else None
        )
        direction = strat.entry_signal(df, i, bars_since_exit=bars_since)
        if direction is None or pd.isna(row["atr"]) or row["atr"] <= 0:
            return
        if RiskManager.correlation_blocks(
            symbol, direction, self.portfolio.open_directions()
        ):
            log.info("Correlation filter blocked %s %s (SPY & QQQ both long)",
                     symbol, direction)
            return
        self._open(symbol, direction, row, last_ts)

    # ------------------------------------------------------------------
    def _roll_daily_pnl(self):
        today = datetime.now(timezone.utc).date()
        if self.last_day is None:
            self.last_day = today
            return
        if today != self.last_day:
            eq = self.portfolio.equity
            self.portfolio.log_daily_pnl(self.last_day, eq, self.day_open_equity)
            self.day_open_equity = eq
            self.last_day = today

    def run(self):
        log.info("Sentry started. Universe: %s. Paper endpoint: %s",
                 config.ACTIVE_SYMBOLS, config.ALPACA_BASE_URL)
        if self._halted():
            log.error("%s exists — trading is halted pending manual review.",
                      config.HALT_FILE)
        next_check = {s: 0.0 for s in config.ACTIVE_SYMBOLS}
        while True:
            try:
                now = time.time()
                self.equity_history.append(self.portfolio.equity)
                if len(self.equity_history) > 5000:
                    self.equity_history = self.equity_history[-2500:]

                if not self._halted() and self.risk.check_circuit_breaker(
                    self.portfolio.equity
                ):
                    self._trip_circuit_breaker()

                for sym in config.ACTIVE_SYMBOLS:
                    if now < next_check[sym]:
                        continue
                    if not self._tradeable_now(sym):
                        next_check[sym] = now + 300  # market closed, check later
                        continue
                    self.process_symbol(sym)
                    # Re-check shortly after the next bar of this timeframe closes.
                    tf_sec = BAR_SECONDS[config.TIMEFRAMES[sym]]
                    next_check[sym] = (now // tf_sec + 1) * tf_sec + 10

                self._roll_daily_pnl()
                time.sleep(POLL_SECONDS)
            except KeyboardInterrupt:
                log.info("Stopped by user. Open positions remain on Alpaca.")
                break
            except Exception as e:
                log.error("Main loop error (retrying in %ss): %s", ERROR_BACKOFF, e)
                time.sleep(ERROR_BACKOFF)


def main():
    SentryBot().run()


if __name__ == "__main__":
    main()
