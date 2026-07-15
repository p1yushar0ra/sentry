"""ADX-based market regime filter.

Mean-reversion entries are only allowed when the market is range-bound.
ADX >= threshold means the market is trending and new mean-reversion
entries are blocked; existing positions may still exit normally.
"""
import pandas as pd

import config
from bot.utils.indicators import adx


class RegimeFilter:
    def __init__(
        self,
        adx_period: int = None,
        trend_threshold: float = None,
    ):
        mr = config.MEAN_REVERSION
        self.adx_period = adx_period or mr["adx_period"]
        self.trend_threshold = (
            trend_threshold if trend_threshold is not None else mr["adx_trend_threshold"]
        )

    def adx_series(self, df: pd.DataFrame) -> pd.Series:
        return adx(df, self.adx_period)

    def is_trending(self, df: pd.DataFrame, i: int = -1) -> bool:
        """True if ADX at bar i says the market is trending (block entries)."""
        value = self.adx_series(df).iloc[i]
        if pd.isna(value):
            # Not enough data to judge the regime: be conservative, block entries.
            return True
        return value >= self.trend_threshold

    def entries_allowed(self, df: pd.DataFrame, i: int = -1) -> bool:
        return not self.is_trending(df, i)
