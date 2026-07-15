"""Sentry backtester — two modes, reported side by side.

1. Single-pass over the full history  -> IN-SAMPLE, don't trust alone.
2. Walk-forward with rolling folds    -> OUT-OF-SAMPLE, trust this more.

Walk-forward folds: `train_bars` are used ONLY for indicator warmup
(SMA/EMA/ATR/ADX need lookback); a trade counts toward the aggregated
metrics only if its EXIT falls inside the fold's `test_bars` window.

Both modes apply 0.05% adverse slippage per fill and $0 commission.

Usage:
    python -m bot.backtest                # pull history from Alpaca (needs .env)
    python -m bot.backtest --synthetic    # synthetic data, no keys needed
    python -m bot.backtest --days 250 --train-bars 400 --test-bars 200 --step-bars 200
"""
import argparse
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from bot.portfolio import Portfolio, Position
from bot.risk_manager import RiskManager
from bot.strategies import build_strategies
from bot.utils.metrics import format_summary_table, summarize_instrument

SLIP = config.SLIPPAGE_PCT


def buy_fill(price: float) -> float:
    return price * (1 + SLIP)


def sell_fill(price: float) -> float:
    return price * (1 - SLIP)


def entry_fill(price: float, direction: str) -> float:
    return buy_fill(price) if direction == "long" else sell_fill(price)


def exit_fill(price: float, direction: str) -> float:
    return sell_fill(price) if direction == "long" else buy_fill(price)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
@dataclass
class EngineResult:
    trades: list = field(default_factory=list)
    portfolio_equity: pd.Series = None          # merged, event-time
    instrument_equity: dict = field(default_factory=dict)  # sym -> pd.Series
    halted: bool = False


class BacktestEngine:
    """Event-driven, multi-instrument engine.

    Bars from all instruments are merged into one time-ordered stream so
    portfolio-level rules (correlation filter, volatility scaling, drawdown
    circuit breaker) operate on true shared state.
    """

    def __init__(self, data: dict, strategies: dict,
                 initial_capital: float = config.INITIAL_CAPITAL):
        self.data = {s: strategies[s].prepare(df) for s, df in data.items() if len(df)}
        self.strategies = strategies
        self.initial_capital = initial_capital

    def run(self) -> EngineResult:
        portfolio = Portfolio(self.initial_capital, log_csv=False)
        risk = RiskManager(self.initial_capital)
        result = EngineResult()

        events = []
        for sym, df in self.data.items():
            for i, ts in enumerate(df.index):
                events.append((ts, sym, i))
        events.sort(key=lambda e: e[0])

        eq_times, eq_values = [], []
        last_exit_i = {s: None for s in self.data}   # bar index of last exit
        sym_realized = {s: 0.0 for s in self.data}
        sym_eq = {s: ([], []) for s in self.data}   # (times, values)

        def record_trade(trade):
            result.trades.append(trade)
            sym_realized[trade["symbol"]] += trade["pnl"]

        for ts, sym, i in events:
            df = self.data[sym]
            row = df.iloc[i]
            strat = self.strategies[sym]
            pos = portfolio.positions.get(sym)

            # ---- manage an open position -----------------------------------
            if pos is not None:
                stop_price = pos.stop_hit(row["low"], row["high"])
                if stop_price is not None:
                    fill = exit_fill(stop_price, pos.direction)
                    record_trade(portfolio.close_position(sym, fill, ts, "stop"))
                    last_exit_i[sym] = i
                    pos = None
                elif strat.exit_signal(df, i, pos.direction):
                    fill = exit_fill(row["close"], pos.direction)
                    record_trade(portfolio.close_position(sym, fill, ts, "signal"))
                    last_exit_i[sym] = i
                    pos = None
                else:
                    pos.update_trailing(row["close"])

            # ---- circuit breaker -------------------------------------------
            if not risk.halted and risk.check_circuit_breaker(portfolio.equity):
                for open_sym in list(portfolio.positions):
                    p = portfolio.positions[open_sym]
                    fill = exit_fill(p.last_price, p.direction)
                    record_trade(
                        portfolio.close_position(open_sym, fill, ts, "circuit_breaker")
                    )
                result.halted = True

            # ---- new entries -----------------------------------------------
            if not risk.halted and sym not in portfolio.positions:
                bars_since = (None if last_exit_i[sym] is None
                              else i - last_exit_i[sym])
                direction = strat.entry_signal(df, i, bars_since_exit=bars_since)
                if direction is not None and not pd.isna(row["atr"]) and row["atr"] > 0:
                    if not RiskManager.correlation_blocks(
                        sym, direction, portfolio.open_directions()
                    ):
                        scale = risk.vol_scale(None, eq_values)
                        qty = risk.position_size(portfolio.equity, row["atr"], scale,
                                                 strat.stop_atr_mult)
                        # Sanity cap: never exceed the max notional fraction.
                        cap = (config.MAX_POSITION_NOTIONAL * portfolio.equity
                               / row["close"])
                        qty = min(qty, cap)
                        if qty > 0:
                            fill = entry_fill(row["close"], direction)
                            portfolio.open_position(Position(
                                symbol=sym, direction=direction, qty=qty,
                                entry_price=fill, entry_time=ts,
                                entry_atr=row["atr"],
                                hard_stop=risk.hard_stop_price(
                                    fill, row["atr"], direction, strat.stop_atr_mult),
                                trailing_mult=strat.trailing_atr_mult,
                            ))

            # ---- mark equity ------------------------------------------------
            eq_times.append(ts)
            eq_values.append(portfolio.equity)
            open_pos = portfolio.positions.get(sym)
            unreal = open_pos.unrealized_pnl(row["close"]) if open_pos else 0.0
            sym_eq[sym][0].append(ts)
            sym_eq[sym][1].append(self.initial_capital + sym_realized[sym] + unreal)

        result.portfolio_equity = (
            pd.Series(eq_values, index=pd.DatetimeIndex(eq_times))
            .groupby(level=0).last()
        )
        result.instrument_equity = {
            s: pd.Series(v, index=pd.DatetimeIndex(t)).groupby(level=0).last()
            for s, (t, v) in sym_eq.items()
        }
        return result


def _bars_per_year(sym: str) -> float:
    return config.BARS_PER_YEAR[config.TIMEFRAMES[sym]]


# ---------------------------------------------------------------------------
# Mode 1: single-pass (in-sample)
# ---------------------------------------------------------------------------
def run_single_pass(data: dict, strategies: dict = None):
    strategies = strategies or build_strategies()
    engine = BacktestEngine(data, strategies)
    res = engine.run()
    summary = {}
    for sym in data:
        trades = [t for t in res.trades if t["symbol"] == sym]
        summary[sym] = summarize_instrument(
            trades, res.instrument_equity.get(sym, pd.Series(dtype=float)),
            _bars_per_year(sym),
        )
    return summary, res


# ---------------------------------------------------------------------------
# Mode 2: walk-forward (out-of-sample)
# ---------------------------------------------------------------------------
def run_walk_forward(data: dict, strategies: dict = None,
                     train_bars: int = None, test_bars: int = None,
                     step_bars: int = None):
    """Rolling folds per instrument. Train window = indicator warmup only.
    Only trades whose exit falls inside the fold's test window count."""
    wf = config.WALK_FORWARD
    train_bars = train_bars or wf["train_bars"]
    test_bars = test_bars or wf["test_bars"]
    step_bars = step_bars or wf["step_bars"]
    strategies = strategies or build_strategies()

    summary, curves, fold_counts = {}, {}, {}
    for sym, df in data.items():
        n = len(df)
        counted_trades = []
        segments = []
        folds = 0
        start = 0
        while start + train_bars + test_bars <= n:
            fold_df = df.iloc[start : start + train_bars + test_bars]
            test_start_ts = fold_df.index[train_bars]
            engine = BacktestEngine({sym: fold_df}, strategies)
            res = engine.run()
            counted_trades.extend(
                t for t in res.trades
                if t["symbol"] == sym and t["exit_time"] >= test_start_ts
            )
            eq = res.instrument_equity[sym]
            seg = eq[eq.index >= test_start_ts]
            if len(seg) > 1:
                segments.append(seg.pct_change().fillna(0.0))
            folds += 1
            start += step_bars

        # Chain per-fold OOS returns into one out-of-sample equity curve.
        if segments:
            chained = pd.concat(segments)
            curve = config.INITIAL_CAPITAL * (1 + chained).cumprod()
        else:
            curve = pd.Series(dtype=float)
        curves[sym] = curve
        fold_counts[sym] = folds
        summary[sym] = summarize_instrument(counted_trades, curve, _bars_per_year(sym))
    return summary, curves, fold_counts


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_equity_curves(portfolio_curve, instrument_curves: dict, title: str,
                       outfile: str):
    n = len(instrument_curves) + (1 if portfolio_curve is not None else 0)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.6 * n), sharex=False)
    if n == 1:
        axes = [axes]
    k = 0
    if portfolio_curve is not None and len(portfolio_curve):
        axes[0].plot(portfolio_curve.index, portfolio_curve.values, lw=1.1)
        axes[0].set_title(f"{title} — portfolio")
        axes[0].grid(alpha=0.3)
        k = 1
    for j, (sym, curve) in enumerate(instrument_curves.items()):
        ax = axes[k + j]
        if len(curve):
            ax.plot(curve.index, curve.values, lw=1.0)
        ax.set_title(f"{title} — {sym}")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outfile, dpi=110)
    plt.close(fig)
    print(f"Saved chart: {outfile}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def load_data(synthetic: bool, days: int) -> dict:
    if synthetic:
        from bot.data_feed import synthetic_random_walk

        freqs = {"15Min": "15min", "1Hour": "1h", "4Hour": "4h"}
        bars = {"15Min": 26 * 130, "1Hour": 24 * 130, "4Hour": 6 * 130}
        return {
            sym: synthetic_random_walk(
                n=bars[config.TIMEFRAMES[sym]],
                freq=freqs[config.TIMEFRAMES[sym]],
                seed=hash(sym) % 2**32,
            )
            for sym in config.ACTIVE_SYMBOLS
        }
    from bot.data_feed import AlpacaDataFeed

    feed = AlpacaDataFeed()
    data = {}
    for sym in config.ACTIVE_SYMBOLS:
        print(f"Fetching {sym} ({config.TIMEFRAMES[sym]}) …")
        data[sym] = feed.get_bars(sym, config.TIMEFRAMES[sym], days)
        print(f"  {len(data[sym])} bars")
    return data


def main():
    ap = argparse.ArgumentParser(description="Sentry backtester")
    ap.add_argument("--synthetic", action="store_true",
                    help="use synthetic data (no API keys needed)")
    ap.add_argument("--days", type=int, default=config.HISTORY_DAYS)
    ap.add_argument("--train-bars", type=int, default=config.WALK_FORWARD["train_bars"])
    ap.add_argument("--test-bars", type=int, default=config.WALK_FORWARD["test_bars"])
    ap.add_argument("--step-bars", type=int, default=config.WALK_FORWARD["step_bars"])
    args = ap.parse_args()

    data = load_data(args.synthetic, args.days)
    strategies = build_strategies()

    print("\nRunning single-pass backtest …")
    is_summary, is_res = run_single_pass(data, strategies)
    print("Running walk-forward backtest …")
    wf_summary, wf_curves, folds = run_walk_forward(
        data, strategies, args.train_bars, args.test_bars, args.step_bars
    )

    print()
    print(format_summary_table(
        is_summary,
        "MODE 1 — SINGLE-PASS (IN-SAMPLE — fits the whole history; "
        "DON'T TRUST ALONE)",
    ))
    if is_res.halted:
        print("⚠ Circuit breaker tripped during the in-sample run "
              "(>10% drawdown — all positions were closed).")
    print()
    print(format_summary_table(
        wf_summary,
        f"MODE 2 — WALK-FORWARD (OUT-OF-SAMPLE — trust this more; folds: "
        f"{', '.join(f'{s}:{c}' for s, c in folds.items())})",
    ))

    neg = [s for s, m in wf_summary.items() if m["sharpe"] < 0]
    if neg:
        print(f"\n⚠ Negative out-of-sample Sharpe: {', '.join(neg)} — "
              "do not deploy these without changes.")

    plot_equity_curves(is_res.portfolio_equity, is_res.instrument_equity,
                       "In-sample", "equity_insample.png")
    plot_equity_curves(None, wf_curves, "Walk-forward OOS", "equity_walkforward.png")


if __name__ == "__main__":
    main()
