"""Risk management — the non-negotiable rules, enforced in one place.

1. ATR position sizing: a 1 ATR adverse move equals 1% of account equity
   (scaled down further by the portfolio volatility multiplier).
2. Hard stop at entry: placed 1 ATR from entry and NEVER moved, so the
   maximum loss on any trade is capped at 1% of equity at entry time.
3. Correlation filter: if SPY and QQQ are both long, no new BTC/USD longs.
4. Portfolio volatility scaling: VIX >= 25 halves all new sizes, VIX >= 35
   quarters them. Without a VIX feed, realized volatility of the bot's own
   equity curve is used instead (current 20-period vol vs trailing median).
5. Circuit breaker: a 10% drawdown from peak equity closes everything and
   halts trading until a human deletes the halt file.
"""
import numpy as np
import pandas as pd

import config


class RiskManager:
    def __init__(self, initial_capital: float = config.INITIAL_CAPITAL):
        self.peak_equity = initial_capital
        self.halted = False

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------
    def position_size(self, equity: float, atr_value: float, vol_scale: float = 1.0,
                      stop_atr_mult: float = 1.0) -> float:
        """Quantity such that a full stop-out (stop_atr_mult ATRs against us)
        loses RISK_PER_TRADE of equity, scaled by the portfolio volatility
        multiplier. With the default 1x mult this is the classic
        '1 ATR move = 1% of equity' sizing."""
        if atr_value is None or np.isnan(atr_value) or atr_value <= 0 or equity <= 0:
            return 0.0
        if stop_atr_mult <= 0:
            return 0.0
        return (config.RISK_PER_TRADE * equity * vol_scale) / (stop_atr_mult * atr_value)

    def hard_stop_price(self, entry_price: float, atr_value: float, direction: str,
                        stop_atr_mult: float = 1.0) -> float:
        """Hard stop stop_atr_mult ATRs from entry. With the sizing above,
        hitting it loses exactly RISK_PER_TRADE * vol_scale of equity
        (<= 1%) regardless of the multiple. Set at entry and never moved."""
        dist = stop_atr_mult * atr_value
        if direction == "long":
            return entry_price - dist
        return entry_price + dist

    # ------------------------------------------------------------------
    # Correlation filter
    # ------------------------------------------------------------------
    @staticmethod
    def correlation_blocks(symbol: str, direction: str, open_positions: dict) -> bool:
        """True if this entry must be blocked.

        Rule: if SPY and QQQ are both already long, block new LONG entries
        on BTC/USD (all three tend to be risk-on correlated).
        `open_positions` maps symbol -> 'long' | 'short'.
        """
        if symbol == "BTC/USD" and direction == "long":
            if open_positions.get("SPY") == "long" and open_positions.get("QQQ") == "long":
                return True
        return False

    # ------------------------------------------------------------------
    # Portfolio volatility scaling
    # ------------------------------------------------------------------
    @staticmethod
    def vol_scale_from_vix(vix: float) -> float:
        if vix >= config.VIX_EXTREME:
            return 0.25
        if vix >= config.VIX_ELEVATED:
            return 0.5
        return 1.0

    @staticmethod
    def vol_scale_from_equity_curve(equity_curve) -> float:
        """Fallback when no VIX feed is wired up: compare the current
        20-period realized vol of the portfolio's own equity returns with
        the trailing median of that vol series."""
        eq = pd.Series(equity_curve, dtype=float)
        w = config.REALIZED_VOL_WINDOW
        if len(eq) < w * 2:
            return 1.0
        rets = eq.pct_change().dropna()
        vol_series = rets.rolling(w, min_periods=w).std().dropna()
        if len(vol_series) < 2:
            return 1.0
        current = vol_series.iloc[-1]
        median = vol_series.tail(config.REALIZED_VOL_MEDIAN_WINDOW).median()
        if median <= 0 or np.isnan(median) or np.isnan(current):
            return 1.0
        ratio = current / median
        if ratio >= config.REALIZED_VOL_EXTREME_RATIO:
            return 0.25
        if ratio >= config.REALIZED_VOL_ELEVATED_RATIO:
            return 0.5
        return 1.0

    def vol_scale(self, vix: float | None, equity_curve=None) -> float:
        if vix is not None and not np.isnan(vix):
            return self.vol_scale_from_vix(vix)
        if equity_curve is not None:
            return self.vol_scale_from_equity_curve(equity_curve)
        return 1.0

    # ------------------------------------------------------------------
    # Drawdown circuit breaker
    # ------------------------------------------------------------------
    def check_circuit_breaker(self, equity: float) -> bool:
        """Update peak equity and return True if trading must halt."""
        if equity > self.peak_equity:
            self.peak_equity = equity
        if self.peak_equity > 0:
            drawdown = 1.0 - equity / self.peak_equity
            if drawdown > config.MAX_PORTFOLIO_DRAWDOWN:
                self.halted = True
        return self.halted

    def reset_halt(self):
        """Manual review hook — only call deliberately."""
        self.halted = False
