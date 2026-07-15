"""Strategy 2 — Momentum Breakout (BTC/USD) on 1-hour candles.

Entry:
  long  when close breaks above the prior 20-period high AND volume >= 1.5x
        the 20-period average volume
  short when close breaks below the prior 20-period low with the same
        volume confirmation (this also exits an open long)
Exit: opposite breakout, or a 2x ATR trailing stop managed by the engine.
"""
import pandas as pd

import config
from bot.utils.indicators import atr, rolling_high, rolling_low, sma


class MomentumBreakoutStrategy:
    name = "momentum_breakout"

    def __init__(self, symbol: str):
        p = config.MOMENTUM_BREAKOUT
        if symbol not in p["symbols"]:
            raise ValueError(f"{symbol} is not a breakout instrument")
        self.symbol = symbol
        self.channel_period = p["channel_period"]
        self.volume_period = p["volume_period"]
        self.volume_mult = p["volume_mult"]
        self.trailing_atr_mult = p["trailing_atr_mult"]
        self.stop_atr_mult = p["stop_atr_mult"]

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["chan_high"] = rolling_high(df["high"], self.channel_period)
        df["chan_low"] = rolling_low(df["low"], self.channel_period)
        # Average volume of the PRIOR window (shifted) so the breakout bar's
        # own spike doesn't inflate its baseline.
        df["avg_volume"] = sma(df["volume"], self.volume_period).shift(1)
        df["atr"] = atr(df, config.ATR_PERIOD)
        return df

    def _volume_confirmed(self, row) -> bool:
        if pd.isna(row["avg_volume"]) or row["avg_volume"] <= 0:
            return False
        return row["volume"] >= self.volume_mult * row["avg_volume"]

    def entry_signal(self, df: pd.DataFrame, i: int,
                     bars_since_exit: int | None = None):
        row = df.iloc[i]
        if pd.isna(row["chan_high"]) or pd.isna(row["chan_low"]):
            return None
        if not self._volume_confirmed(row):
            return None
        if row["close"] > row["chan_high"]:
            return "long"
        if row["close"] < row["chan_low"]:
            return "short"
        return None

    def exit_signal(self, df: pd.DataFrame, i: int, direction: str) -> bool:
        """Opposite breakout closes the position (the engine may then flip)."""
        row = df.iloc[i]
        if pd.isna(row["chan_high"]) or pd.isna(row["chan_low"]):
            return False
        if not self._volume_confirmed(row):
            return False
        if direction == "long":
            return row["close"] < row["chan_low"]
        return row["close"] > row["chan_high"]
