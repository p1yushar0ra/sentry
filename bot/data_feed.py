"""Market data: Alpaca historical/live bars, plus synthetic OHLCV generators
used by the smoke test so no API keys are needed to validate the code.

The alpaca import is lazy so backtests on cached/synthetic data and the smoke
test run without the dependency or credentials.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import config

_COLUMNS = ["open", "high", "low", "close", "volume"]


class AlpacaDataFeed:
    """Thin wrapper over alpaca-trade-api REST for bars and clock."""

    def __init__(self):
        import alpaca_trade_api as tradeapi  # lazy: only needed for live/API use

        if not config.ALPACA_API_KEY or not config.ALPACA_SECRET_KEY:
            raise RuntimeError(
                "Alpaca credentials missing. Copy .env.example to .env and "
                "fill in ALPACA_API_KEY / ALPACA_SECRET_KEY."
            )
        self.api = tradeapi.REST(
            config.ALPACA_API_KEY,
            config.ALPACA_SECRET_KEY,
            config.ALPACA_BASE_URL,
        )

    # ------------------------------------------------------------------
    def get_bars(self, symbol: str, timeframe: str, days: int) -> pd.DataFrame:
        """Historical bars as a DataFrame indexed by UTC timestamp."""
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days)
        is_crypto = symbol in config.CRYPTO_SYMBOLS
        if is_crypto:
            bars = self.api.get_crypto_bars(
                symbol, timeframe,
                start.isoformat(), end.isoformat(),
            ).df
        else:
            bars = self.api.get_bars(
                symbol, timeframe,
                start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"),
                adjustment="split", feed="iex",
            ).df
        if bars.empty:
            return pd.DataFrame(columns=_COLUMNS)
        bars = bars[_COLUMNS].copy()
        bars.index = pd.to_datetime(bars.index, utc=True)
        return bars.sort_index()

    def get_latest_bars(self, symbol: str, timeframe: str, lookback_days: int) -> pd.DataFrame:
        """Recent bars for live signal generation (indicator warmup included)."""
        return self.get_bars(symbol, timeframe, lookback_days)

    # ------------------------------------------------------------------
    def market_open(self) -> bool:
        return bool(self.api.get_clock().is_open)

    def get_vix(self) -> float | None:
        """Alpaca has no native VIX feed. Wire one up via config.VIX_FEED if
        you have a provider; until then the risk manager falls back to
        realized volatility of the bot's own equity curve."""
        return None


# ---------------------------------------------------------------------------
# Synthetic data (smoke test / offline development)
# ---------------------------------------------------------------------------
def _assemble(closes: np.ndarray, volumes: np.ndarray, freq: str,
              start: str = "2025-01-01", rng=None) -> pd.DataFrame:
    rng = rng or np.random.default_rng(0)
    n = len(closes)
    closes = np.maximum(closes, 1e-3)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    wick = closes * (0.0005 + np.abs(rng.normal(0, 0.001, n)))
    highs = np.maximum(opens, closes) + wick
    lows = np.minimum(opens, closes) - wick
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes,
         "volume": np.maximum(volumes, 1.0)},
        index=idx,
    )


def synthetic_trending(n: int = 500, drift: float = 0.4, noise: float = 0.3,
                       start_price: float = 100.0, freq: str = "15min",
                       seed: int = 42) -> pd.DataFrame:
    """Persistent one-way trend: should register a HIGH ADX."""
    rng = np.random.default_rng(seed)
    closes = start_price + drift * np.arange(n) + rng.normal(0, noise, n)
    volumes = rng.uniform(900, 1100, n)
    return _assemble(closes, volumes, freq, rng=rng)


def synthetic_ranging(n: int = 500, sigma: float = 0.6, theta: float = 0.25,
                      start_price: float = 100.0,
                      freq: str = "15min", seed: int = 7) -> pd.DataFrame:
    """Mean-reverting (Ornstein-Uhlenbeck) price stuck in a band around
    start_price: should register a LOW ADX."""
    rng = np.random.default_rng(seed)
    closes = np.empty(n)
    closes[0] = start_price
    shocks = rng.normal(0, sigma, n)
    for t in range(1, n):
        closes[t] = closes[t - 1] + theta * (start_price - closes[t - 1]) + shocks[t]
    volumes = rng.uniform(900, 1100, n)
    return _assemble(closes, volumes, freq, rng=rng)


def synthetic_random_walk(n: int = 1500, vol: float = 0.01,
                          start_price: float = 100.0, freq: str = "1h",
                          seed: int = 1, volume_spikes: bool = True) -> pd.DataFrame:
    """Generic random walk with occasional volume spikes, for engine tests."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0002, vol, n)
    closes = start_price * np.cumprod(1 + rets)
    volumes = rng.uniform(900, 1100, n)
    if volume_spikes:
        spikes = rng.random(n) < 0.08
        volumes[spikes] *= rng.uniform(2, 4, spikes.sum())
    return _assemble(closes, volumes, freq, rng=rng)
