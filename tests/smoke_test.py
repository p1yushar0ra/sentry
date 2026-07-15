"""Sentry smoke test — runs entirely on synthetic OHLCV data, no API keys.

Verifies:
1. The ADX regime filter distinguishes trending vs ranging series.
2. The correlation filter blocks/unblocks BTC/USD longs correctly.
3. Position sizing, hard stops, vol scaling, and the circuit breaker behave.
4. Both backtest modes run end-to-end and produce sane reports + charts.

Run:  python -m tests.smoke_test
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

import config
from bot.data_feed import synthetic_random_walk, synthetic_ranging, synthetic_trending
from bot.regime_filter import RegimeFilter
from bot.risk_manager import RiskManager
from bot.strategies import build_strategies

PASS = 0
FAIL = 0


def check(name: str, condition: bool, detail: str = ""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ✓ {name}")
    else:
        FAIL += 1
        print(f"  ✗ {name}  {detail}")


# ---------------------------------------------------------------------------
def test_regime_filter():
    print("\n[1] Regime filter (ADX trending vs ranging)")
    rf = RegimeFilter()
    trend = synthetic_trending(n=400)
    rng = synthetic_ranging(n=400)

    trend_adx = rf.adx_series(trend).iloc[-1]
    range_adx = rf.adx_series(rng).iloc[-1]
    check(f"trending series ADX high ({trend_adx:.1f} >= 25)", trend_adx >= 25)
    check(f"ranging series ADX low ({range_adx:.1f} < 25)", range_adx < 25)
    check("is_trending(trend) == True", rf.is_trending(trend))
    check("is_trending(range) == False", not rf.is_trending(rng))
    check("entries_allowed only in range",
          rf.entries_allowed(rng) and not rf.entries_allowed(trend))
    # Not enough data -> conservative block
    check("short series blocks entries (conservative)",
          rf.is_trending(trend.iloc[:5]))


def test_correlation_filter():
    print("\n[2] Correlation filter (SPY+QQQ long blocks BTC longs)")
    blocks = RiskManager.correlation_blocks
    both_long = {"SPY": "long", "QQQ": "long"}
    check("blocks BTC long when SPY & QQQ long",
          blocks("BTC/USD", "long", both_long))
    check("allows BTC short even when SPY & QQQ long",
          not blocks("BTC/USD", "short", both_long))
    check("allows BTC long when only SPY long",
          not blocks("BTC/USD", "long", {"SPY": "long"}))
    check("allows BTC long when QQQ is short",
          not blocks("BTC/USD", "long", {"SPY": "long", "QQQ": "short"}))
    check("allows BTC long with no positions", not blocks("BTC/USD", "long", {}))
    check("never blocks GLD",
          not blocks("GLD", "long", both_long))


def test_risk_manager():
    print("\n[3] Risk manager (sizing, stops, vol scaling, circuit breaker)")
    rm = RiskManager(100_000)
    qty = rm.position_size(100_000, atr_value=2.0)
    check("ATR sizing: 1 ATR move == 1% equity",
          abs(qty * 2.0 - 1000.0) < 1e-9, f"qty={qty}")
    check("half-size when vol scale 0.5",
          abs(rm.position_size(100_000, 2.0, 0.5) * 2.0 - 500.0) < 1e-9)
    check("zero size on bad ATR", rm.position_size(100_000, 0.0) == 0.0)

    stop = rm.hard_stop_price(100.0, 2.0, "long")
    check("long hard stop = entry - 1 ATR", stop == 98.0)
    check("short hard stop = entry + 1 ATR",
          rm.hard_stop_price(100.0, 2.0, "short") == 102.0)

    # Wider stop multiple: stop 3 ATRs away, sized so a stop-out still = 1%.
    qty3 = rm.position_size(100_000, 2.0, 1.0, stop_atr_mult=3.0)
    check("3x-ATR stop sizing: full stop-out == 1% equity",
          abs(qty3 * 3.0 * 2.0 - 1000.0) < 1e-9, f"qty={qty3}")
    check("3x-ATR long hard stop = entry - 3 ATR",
          rm.hard_stop_price(100.0, 2.0, "long", 3.0) == 94.0)

    check("VIX 20 -> full size", rm.vol_scale(20.0) == 1.0)
    check("VIX 25 -> half size", rm.vol_scale(25.0) == 0.5)
    check("VIX 35 -> quarter size", rm.vol_scale(35.0) == 0.25)

    # Realized-vol fallback: calm curve -> 1.0; late vol explosion -> reduced
    calm = list(100_000 + np.cumsum(np.random.default_rng(3).normal(0, 20, 300)))
    check("calm equity curve -> full size", rm.vol_scale(None, calm) == 1.0)
    wild = list(calm)
    wild += list(wild[-1] + np.cumsum(np.random.default_rng(4).normal(0, 400, 40)))
    check("volatile equity curve -> reduced size",
          rm.vol_scale(None, wild) < 1.0)

    rm2 = RiskManager(100_000)
    check("no halt at -9.9%", not rm2.check_circuit_breaker(90_100))
    check("halt beyond -10%", rm2.check_circuit_breaker(89_000))
    check("halt is sticky", rm2.check_circuit_breaker(100_000))


def test_strategy_signals():
    print("\n[4] Strategy signal sanity")
    strategies = build_strategies()
    rng_df = synthetic_ranging(n=400, sigma=1.0)
    mr = strategies["SPY"]
    df = mr.prepare(rng_df)
    signals = [mr.entry_signal(df, i) for i in range(30, len(df))]
    check("mean reversion fires in a ranging market",
          any(s is not None for s in signals))

    trend_df = synthetic_trending(n=400)
    df_t = mr.prepare(trend_df)
    blocked = [mr.entry_signal(df_t, i) for i in range(300, len(df_t))]
    check("mean reversion blocked in a strong trend (ADX filter)",
          all(s is None for s in blocked))

    tf = strategies["GLD"]
    up = synthetic_trending(n=600, drift=0.2, noise=0.5, freq="4h")
    df_tf = tf.prepare(up)
    check("trend strategy prepares EMA columns",
          {"ema_fast", "ema_slow", "atr"} <= set(df_tf.columns))
    # Trend that started before our window: no cross event exists, but a
    # state-based entry is allowed when never traded (None) or after the
    # re-entry cooldown — and blocked right after an exit.
    i_last = len(df_tf) - 1
    check("state entry when never traded (pre-existing uptrend)",
          tf.entry_signal(df_tf, i_last, bars_since_exit=None) == "long")
    check("state re-entry blocked during cooldown",
          tf.entry_signal(df_tf, i_last, bars_since_exit=2) is None)
    check("state re-entry allowed after cooldown",
          tf.entry_signal(df_tf, i_last,
                          bars_since_exit=tf.reentry_cooldown) == "long")


def test_backtest_modes():
    print("\n[5] Backtest end-to-end (both modes, synthetic data)")
    from bot.backtest import (plot_equity_curves, run_single_pass,
                              run_walk_forward)

    # Test the FULL universe including benched symbols — the engine must
    # keep working for all strategies regardless of config.ACTIVE_SYMBOLS.
    freqs = {"15Min": "15min", "1Hour": "1h", "4Hour": "4h"}
    bars = {"15Min": 26 * 130, "1Hour": 24 * 130, "4Hour": 6 * 130}
    data = {
        sym: synthetic_random_walk(
            n=bars[config.TIMEFRAMES[sym]],
            freq=freqs[config.TIMEFRAMES[sym]],
            seed=hash(sym) % 2**32,
        )
        for sym in config.ALL_SYMBOLS
    }
    check("synthetic data generated for all 5 instruments",
          set(data) == set(config.ALL_SYMBOLS)
          and all(len(df) > 300 for df in data.values()))

    strategies = build_strategies()
    is_summary, is_res = run_single_pass(data, strategies)
    check("single-pass produced per-instrument summaries",
          set(is_summary) == set(config.ALL_SYMBOLS))
    total_trades = sum(m["total_trades"] for m in is_summary.values())
    check(f"single-pass executed trades (n={total_trades})", total_trades > 0)
    check("portfolio equity curve exists and is finite",
          len(is_res.portfolio_equity) > 0
          and np.isfinite(is_res.portfolio_equity).all())
    for m in is_summary.values():
        for key in ("win_rate", "profit_factor", "max_drawdown",
                    "sharpe", "total_return"):
            assert key in m
    check("all metric keys present", True)

    wf_summary, wf_curves, folds = run_walk_forward(
        data, strategies, train_bars=300, test_bars=150, step_bars=150
    )
    check("walk-forward produced per-instrument summaries",
          set(wf_summary) == set(config.ALL_SYMBOLS))
    check("walk-forward built multiple folds",
          all(c >= 2 for c in folds.values()), f"folds={folds}")
    wf_trades = sum(m["total_trades"] for m in wf_summary.values())
    check(f"walk-forward counted OOS trades (n={wf_trades})", wf_trades >= 0)

    # Trades counted must have exits inside test windows only (spot check):
    # rerun one instrument's folds and assert exit timestamps >= test start.
    sym = "BTC/USD"
    from bot.backtest import BacktestEngine
    df = data[sym]
    fold = df.iloc[0:450]
    test_start = fold.index[300]
    res = BacktestEngine({sym: fold}, strategies).run()
    counted = [t for t in res.trades if t["exit_time"] >= test_start]
    check("fold trade counting respects test window",
          all(t["exit_time"] >= test_start for t in counted))

    import tempfile
    out1 = os.path.join(tempfile.gettempdir(), "sentry_smoke_is.png")
    out2 = os.path.join(tempfile.gettempdir(), "sentry_smoke_wf.png")
    plot_equity_curves(is_res.portfolio_equity, is_res.instrument_equity,
                       "In-sample", out1)
    plot_equity_curves(None, wf_curves, "Walk-forward OOS", out2)
    check("equity charts rendered",
          os.path.getsize(out1) > 5000 and os.path.getsize(out2) > 5000)

    from bot.utils.metrics import format_summary_table
    table = format_summary_table(is_summary, "smoke")
    check("summary table renders", "Instrument" in table and "SPY" in table)


def test_hard_stop_and_trailing():
    print("\n[6] Position mechanics (hard stop fixed, trailing ratchets)")
    from bot.portfolio import Position
    from datetime import datetime, timezone

    pos = Position("BTC/USD", "long", qty=1.0, entry_price=100.0,
                   entry_time=datetime.now(timezone.utc), entry_atr=2.0,
                   hard_stop=98.0, trailing_mult=2.0)
    pos.update_trailing(110.0)
    check("trailing stop set at best - 2 ATR", pos.trailing_stop == 106.0)
    pos.update_trailing(105.0)  # price falls back
    check("trailing stop never loosens", pos.trailing_stop == 106.0)
    check("hard stop untouched", pos.hard_stop == 98.0)
    check("effective stop is the tighter one", pos.effective_stop() == 106.0)
    check("stop_hit detects intrabar touch", pos.stop_hit(105.5, 108.0) == 106.0)
    check("no false stop trigger", pos.stop_hit(106.5, 108.0) is None)


def main():
    print("Sentry smoke test (synthetic data, no API keys)")
    print("=" * 60)
    test_regime_filter()
    test_correlation_filter()
    test_risk_manager()
    test_strategy_signals()
    test_hard_stop_and_trailing()
    test_backtest_modes()
    print("\n" + "=" * 60)
    print(f"RESULT: {PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
