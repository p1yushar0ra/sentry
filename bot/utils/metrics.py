"""Performance metrics for backtest reporting."""
import math

import numpy as np
import pandas as pd


def compute_trade_metrics(trades: list[dict]) -> dict:
    """Aggregate stats from a list of closed trades.

    Each trade dict needs at least a 'pnl' key (net of slippage/commission).
    """
    n = len(trades)
    if n == 0:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "profit_factor": 0.0,
            "total_pnl": 0.0,
        }
    pnls = np.array([t["pnl"] for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    gross_win = wins.sum()
    gross_loss = -losses.sum()
    return {
        "total_trades": n,
        "win_rate": len(wins) / n,
        "avg_win": wins.mean() if len(wins) else 0.0,
        "avg_loss": losses.mean() if len(losses) else 0.0,
        "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else math.inf,
        "total_pnl": pnls.sum(),
    }


def max_drawdown(equity: pd.Series) -> float:
    """Maximum peak-to-trough drawdown as a positive fraction (0.12 = -12%)."""
    if len(equity) == 0:
        return 0.0
    peak = equity.cummax()
    dd = (equity - peak) / peak
    return float(-dd.min())


def sharpe_ratio(equity: pd.Series, bars_per_year: float) -> float:
    """Annualized Sharpe ratio of per-bar equity returns (rf = 0)."""
    if len(equity) < 3:
        return 0.0
    rets = equity.pct_change().dropna()
    std = rets.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return float(rets.mean() / std * math.sqrt(bars_per_year))


def total_return(equity: pd.Series) -> float:
    """Total return over the equity curve as a fraction."""
    if len(equity) < 2 or equity.iloc[0] == 0:
        return 0.0
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def summarize_instrument(
    trades: list[dict], equity: pd.Series, bars_per_year: float
) -> dict:
    """Full per-instrument report used by both backtest modes."""
    m = compute_trade_metrics(trades)
    m["max_drawdown"] = max_drawdown(equity)
    m["sharpe"] = sharpe_ratio(equity, bars_per_year)
    m["total_return"] = total_return(equity)
    return m


def format_summary_table(results: dict[str, dict], title: str) -> str:
    """Render {symbol: metrics} as a fixed-width text table."""
    header = (
        f"{'Instrument':<10} {'Trades':>6} {'Win%':>6} {'AvgWin':>10} "
        f"{'AvgLoss':>10} {'PF':>6} {'MaxDD':>7} {'Sharpe':>7} {'Return':>8}"
    )
    lines = [title, "=" * len(header), header, "-" * len(header)]
    for sym, m in results.items():
        pf = m["profit_factor"]
        pf_str = "inf" if math.isinf(pf) else f"{pf:.2f}"
        flag = "  ⚠ NEGATIVE SHARPE" if m["sharpe"] < 0 else ""
        lines.append(
            f"{sym:<10} {m['total_trades']:>6} {m['win_rate'] * 100:>5.1f}% "
            f"{m['avg_win']:>10.2f} {m['avg_loss']:>10.2f} {pf_str:>6} "
            f"{m['max_drawdown'] * 100:>6.2f}% {m['sharpe']:>7.2f} "
            f"{m['total_return'] * 100:>7.2f}%{flag}"
        )
    lines.append("=" * len(header))
    return "\n".join(lines)
