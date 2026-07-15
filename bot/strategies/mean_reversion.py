"""Strategy 1 — Mean Reversion (SPY, QQQ) on 15-minute candles.

Entry (only when the ADX regime filter says the market is range-bound):
  long  when close < SMA20 - k * std20   (k = 1.5 SPY, 1.8 QQQ)
  short when close > SMA20 + k * std20
Exit: price returns to the SMA20. The regime filter never blocks exits.
"""
import pandas as pd

import config
from bot.regime_filter import RegimeFilter
from bot.utils.indicators import atr, rolling_std, sma


class MeanReversionStrategy:
    name = "mean_reversion"
    trailing_atr_mult = None  # exits on reversion to the mean, no trailing stop

    def __init__(self, symbol: str):
        p = config.MEAN_REVERSION
        if symbol not in p["symbols"]:
            raise ValueError(f"{symbol} is not a mean-reversion instrument")
        self.symbol = symbol
        self.sma_period = p["sma_period"]
        self.band_mult = p["band_mult"][symbol]
        self.stop_atr_mult = p["stop_atr_mult"]
        self.regime = RegimeFilter(p["adx_period"], p["adx_trend_threshold"])

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["sma"] = sma(df["close"], self.sma_period)
        df["std"] = rolling_std(df["close"], self.sma_period)
        df["upper"] = df["sma"] + self.band_mult * df["std"]
        df["lower"] = df["sma"] - self.band_mult * df["std"]
        df["adx"] = self.regime.adx_series(df)
        df["atr"] = atr(df, config.ATR_PERIOD)
        return df

    def entry_signal(self, df: pd.DataFrame, i: int,
                     bars_since_exit: int | None = None):
        row = df.iloc[i]
        if pd.isna(row["sma"]) or pd.isna(row["std"]) or pd.isna(row["adx"]):
            return None
        # Regime filter: ADX >= threshold means trending -> no new entries.
        if row["adx"] >= self.regime.trend_threshold:
            return None
        if row["close"] < row["lower"]:
            return "long"
        if row["close"] > row["upper"]:
            return "short"
        return None

    def exit_signal(self, df: pd.DataFrame, i: int, direction: str) -> bool:
        row = df.iloc[i]
        if pd.isna(row["sma"]):
            return False
        if direction == "long":
            return row["close"] >= row["sma"]
        return row["close"] <= row["sma"]
