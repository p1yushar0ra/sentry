"""Strategy modules. Each strategy exposes:

- prepare(df):   add indicator columns (causal only — no lookahead)
- entry_signal(df, i): 'long' | 'short' | None at bar i
- exit_signal(df, i, direction): True if the position should close at bar i
- trailing_atr_mult: ATR multiple for the trailing stop, or None

The engine (backtest and live) owns execution, sizing, hard stops and
trailing-stop mechanics; strategies only produce signals.
"""
from bot.strategies.mean_reversion import MeanReversionStrategy
from bot.strategies.momentum_breakout import MomentumBreakoutStrategy
from bot.strategies.trend_following import TrendFollowingStrategy

__all__ = [
    "MeanReversionStrategy",
    "MomentumBreakoutStrategy",
    "TrendFollowingStrategy",
]


def build_strategies() -> dict:
    """Map each symbol to its strategy instance."""
    import config

    mapping = {}
    for sym in config.MEAN_REVERSION["symbols"]:
        mapping[sym] = MeanReversionStrategy(sym)
    for sym in config.MOMENTUM_BREAKOUT["symbols"]:
        mapping[sym] = MomentumBreakoutStrategy(sym)
    for sym in config.TREND_FOLLOWING["symbols"]:
        mapping[sym] = TrendFollowingStrategy(sym)
    return mapping
