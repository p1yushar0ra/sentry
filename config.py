"""Sentry trading bot — central configuration.

All strategy parameters, risk limits, and API settings live here.
API credentials are loaded from a .env file (see .env.example).
"""
import os

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Alpaca API
# ---------------------------------------------------------------------------
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "")
# Paper trading endpoint by default. Change to https://api.alpaca.markets
# only when you have deliberately decided to go live.
ALPACA_BASE_URL = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
# Optional VIX feed hook (e.g. a URL or provider name). Empty = not wired up,
# in which case the risk manager falls back to realized portfolio volatility.
VIX_FEED = os.getenv("VIX_FEED", "")

# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------
EQUITY_SYMBOLS = ["SPY", "QQQ", "GLD", "USO"]
CRYPTO_SYMBOLS = ["BTC/USD"]
ALL_SYMBOLS = EQUITY_SYMBOLS + CRYPTO_SYMBOLS

# The universe actually traded / backtested by default. SPY, QQQ and
# BTC/USD are benched (2026-07): their strategies showed clearly negative
# walk-forward Sharpe on ~2 years of data. The strategy code stays and the
# smoke test still exercises it — re-add symbols here once reworked.
ACTIVE_SYMBOLS = ["GLD", "USO"]

# Timeframe per instrument (Alpaca bar sizes)
TIMEFRAMES = {
    "SPY": "15Min",
    "QQQ": "15Min",
    "BTC/USD": "1Hour",
    "GLD": "4Hour",
    "USO": "4Hour",
}

# Approximate trading bars per year, used to annualize Sharpe ratios.
BARS_PER_YEAR = {
    "15Min": 26 * 252,      # 6.5h regular session -> 26 15-min bars/day
    "1Hour": 24 * 365,      # crypto trades around the clock
    "4Hour": 2 * 252,       # ~2 4-hour bars per equity session
}

# ---------------------------------------------------------------------------
# Strategy parameters
# ---------------------------------------------------------------------------
MEAN_REVERSION = {
    "symbols": ["SPY", "QQQ"],
    "sma_period": 20,
    "band_mult": {"SPY": 1.5, "QQQ": 1.8},   # entry threshold in std-devs
    "adx_period": 14,
    "adx_trend_threshold": 25.0,             # ADX >= this blocks new entries
    "stop_atr_mult": 1.0,                    # hard stop distance in ATRs
}

MOMENTUM_BREAKOUT = {
    "symbols": ["BTC/USD"],
    "channel_period": 20,        # 20-period high/low channel
    "volume_period": 20,
    "volume_mult": 1.5,          # breakout needs volume >= 1.5x average
    "trailing_atr_mult": 2.0,
    "stop_atr_mult": 2.0,        # hard stop distance in ATRs
}

TREND_FOLLOWING = {
    "symbols": ["GLD", "USO"],
    "fast_ema": 50,
    "slow_ema": 200,
    "trailing_atr_mult": 3.0,
    "stop_atr_mult": 3.0,        # hard stop distance in ATRs
    # After an exit, re-enter from EMA *state* (not just a fresh cross) once
    # this many bars have passed — a stop-out must not permanently lock the
    # bot out of a trend that is still intact.
    "reentry_cooldown_bars": 10,
}

# ---------------------------------------------------------------------------
# Risk management (non-negotiable — enforced in bot/risk_manager.py)
# ---------------------------------------------------------------------------
ATR_PERIOD = 14
RISK_PER_TRADE = 0.01            # 1 ATR adverse move == 1% of equity
# ATR sizing alone can imply huge notional when ATR is small relative to
# price (e.g. calm 15-min SPY bars). Cap each position's notional as a
# fraction of equity; the risk-based size is reduced to fit, never raised.
MAX_POSITION_NOTIONAL = 0.25
MAX_PORTFOLIO_DRAWDOWN = 0.10    # 10% peak-to-trough halts all trading
VIX_ELEVATED = 25.0              # size * 0.5
VIX_EXTREME = 35.0               # size * 0.25
REALIZED_VOL_WINDOW = 20         # fallback vol measure on own equity curve
REALIZED_VOL_MEDIAN_WINDOW = 100
REALIZED_VOL_ELEVATED_RATIO = 1.5   # current vol >= 1.5x median -> size * 0.5
REALIZED_VOL_EXTREME_RATIO = 2.5    # current vol >= 2.5x median -> size * 0.25

# ---------------------------------------------------------------------------
# Execution / backtest
# ---------------------------------------------------------------------------
SLIPPAGE_PCT = 0.0005            # 0.05% adverse slippage per fill
COMMISSION = 0.0
INITIAL_CAPITAL = 100_000.0
HISTORY_DAYS = 210               # ~7 months of history for backtests

# Walk-forward defaults (all in bars of each instrument's own timeframe)
WALK_FORWARD = {
    "train_bars": 400,   # warmup only: indicators need lookback (EMA200, ADX...)
    "test_bars": 200,    # trades must EXIT inside this window to count
    "step_bars": 200,    # roll the fold forward by this much
}

# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
TRADES_CSV = "trades.csv"
DAILY_PNL_CSV = "daily_pnl.csv"
HALT_FILE = "TRADING_HALTED"     # created by the circuit breaker; delete after review
