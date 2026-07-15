"""Technical indicators used by Sentry's strategies.

All functions are causal (each value uses only data up to and including its
own bar) so they are safe for both backtesting and live signal generation.
Inputs are pandas Series/DataFrames with OHLCV columns:
open, high, low, close, volume.
"""
import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average."""
    return series.rolling(period, min_periods=period).mean()


def rolling_std(series: pd.Series, period: int) -> pd.Series:
    """Rolling sample standard deviation."""
    return series.rolling(period, min_periods=period).std()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average (standard span parameterization)."""
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def _wilder_rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (RMA): an EMA with alpha = 1/period."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    """True range: max of (H-L, |H-prev C|, |L-prev C|)."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range with Wilder's smoothing."""
    return _wilder_rma(true_range(df), period)


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index, standard Wilder's calculation.

    +DM = up-move if it exceeds the down-move and is positive, else 0
    -DM = down-move if it exceeds the up-move and is positive, else 0
    DI+/- = 100 * RMA(DM) / RMA(TR);  DX = 100 * |DI+ - DI-| / (DI+ + DI-)
    ADX = RMA(DX)
    """
    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )

    tr_smooth = _wilder_rma(true_range(df), period)
    plus_di = 100.0 * _wilder_rma(plus_dm, period) / tr_smooth
    minus_di = 100.0 * _wilder_rma(minus_dm, period) / tr_smooth

    di_sum = plus_di + minus_di
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum.replace(0.0, np.nan)
    return _wilder_rma(dx.fillna(0.0), period)


def rolling_high(series: pd.Series, period: int) -> pd.Series:
    """Highest value of the PRIOR `period` bars (excludes the current bar,
    so a breakout of the current close above it is meaningful)."""
    return series.rolling(period, min_periods=period).max().shift(1)


def rolling_low(series: pd.Series, period: int) -> pd.Series:
    """Lowest value of the PRIOR `period` bars (excludes the current bar)."""
    return series.rolling(period, min_periods=period).min().shift(1)
