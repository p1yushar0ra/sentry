"""Strategy 3 — Trend Following (GLD, USO) on 4-hour candles.

Entry:
  long  when the 50 EMA crosses above the 200 EMA (golden cross)
  short when the 50 EMA crosses below the 200 EMA (death cross);
        a cross against an open position also exits it
State-based entries: besides actual cross events, an entry may be taken
from EMA *state* (fast already above/below slow) when the instrument has
never been traded yet — a trend that began before the data window would
otherwise never produce a cross — or when at least `reentry_cooldown_bars`
have passed since the last exit. Without the latter, one early stop-out
would permanently lock the bot out of a still-intact trend.
Exit: opposite cross, or a 3x ATR trailing stop managed by the engine.
"""
import pandas as pd

import config
from bot.utils.indicators import atr, ema


class TrendFollowingStrategy:
    name = "trend_following"

    def __init__(self, symbol: str):
        p = config.TREND_FOLLOWING
        if symbol not in p["symbols"]:
            raise ValueError(f"{symbol} is not a trend-following instrument")
        self.symbol = symbol
        self.fast = p["fast_ema"]
        self.slow = p["slow_ema"]
        self.trailing_atr_mult = p["trailing_atr_mult"]
        self.stop_atr_mult = p["stop_atr_mult"]
        self.reentry_cooldown = p["reentry_cooldown_bars"]

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["ema_fast"] = ema(df["close"], self.fast)
        df["ema_slow"] = ema(df["close"], self.slow)
        diff = df["ema_fast"] - df["ema_slow"]
        prev = diff.shift(1)
        df["golden_cross"] = (prev <= 0) & (diff > 0)
        df["death_cross"] = (prev >= 0) & (diff < 0)
        df["atr"] = atr(df, config.ATR_PERIOD)
        return df

    def entry_signal(self, df: pd.DataFrame, i: int,
                     bars_since_exit: int | None = None):
        """bars_since_exit: bars since this instrument's last exit, or None
        if it has never been traded in this run."""
        row = df.iloc[i]
        if pd.isna(row["ema_slow"]):
            return None
        if row["golden_cross"]:
            return "long"
        if row["death_cross"]:
            return "short"
        if bars_since_exit is None or bars_since_exit >= self.reentry_cooldown:
            if row["ema_fast"] > row["ema_slow"]:
                return "long"
            if row["ema_fast"] < row["ema_slow"]:
                return "short"
        return None

    def exit_signal(self, df: pd.DataFrame, i: int, direction: str) -> bool:
        row = df.iloc[i]
        if pd.isna(row["ema_slow"]):
            return False
        if direction == "long":
            return bool(row["death_cross"])
        return bool(row["golden_cross"])
