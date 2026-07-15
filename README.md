# Sentry

Multi-strategy trading bot for Alpaca Markets. Trades five instruments
simultaneously with three strategy modules, unified ATR-based risk
management, and a dual-mode backtester (in-sample + walk-forward).

| Instrument | Timeframe | Strategy | Status |
|---|---|---|---|
| SPY | 15 min | Mean reversion (±1.5σ Bollinger-style bands, ADX regime filter) | benched |
| QQQ | 15 min | Mean reversion (±1.8σ bands, ADX regime filter) | benched |
| BTC/USD | 1 hour | Momentum breakout (20-period channel, 1.5× volume confirm, 2×ATR trail) | benched |
| GLD | 4 hour | Trend following (50/200 EMA cross, 3×ATR trail) | **active** |
| USO | 4 hour | Trend following (50/200 EMA cross, 3×ATR trail) | **active** |

"Benched" means the strategy code ships and is fully covered by the smoke
test, but the symbol is excluded from `config.ACTIVE_SYMBOLS` because its
strategy showed a clearly negative walk-forward Sharpe on ~2 years of real
data (see results below). That is the framework doing its job — re-add a
symbol to the active list only after its strategy earns a positive
out-of-sample Sharpe.

Trend-following note: entries fire on actual EMA cross events, and also
from EMA *state* (fast already above/below slow) when the instrument has
never been traded yet or at least `reentry_cooldown_bars` (default 10) have
passed since the last exit. Cross-events-only sounds cleaner but fails in
practice: a trend that began before the data window never produces a cross,
and a single early stop-out would otherwise lock the bot out of a
still-intact trend forever.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env      # then edit .env with your Alpaca keys
```

Get free paper-trading keys at https://app.alpaca.markets. The default
endpoint in `.env.example` is the **paper** API — leave it that way until the
strategies have earned your trust.

> Note: `alpaca-trade-api` is Alpaca's legacy SDK (used here as specified).
> Alpaca's current SDK is `alpaca-py`; migrating later only touches
> `bot/data_feed.py` and the order calls in `bot/main.py`.

## Smoke test (no API keys needed)

```bash
python -m tests.smoke_test
```

Runs entirely on synthetic OHLCV data and verifies the ADX regime filter
(trending vs ranging), the correlation filter, sizing/stop mechanics, the
circuit breaker, and both backtest modes end-to-end. 45 checks; exits
non-zero on any failure.

## Backtesting

```bash
python -m bot.backtest                 # pulls ~7 months of history from Alpaca
python -m bot.backtest --synthetic     # no keys needed, synthetic data
python -m bot.backtest --days 250 --train-bars 400 --test-bars 200 --step-bars 200
```

Two modes are reported side by side:

1. **Single-pass (IN-SAMPLE)** — one run over the whole history. Clearly
   labeled *don't trust alone*: every parameter has seen this data.
2. **Walk-forward (OUT-OF-SAMPLE)** — rolling folds of
   `train_bars + test_bars`, stepped by `step_bars` (all in bars of each
   instrument's own timeframe). The train window is used **only for
   indicator warmup** (EMA200/ADX/ATR need lookback); a trade only counts
   if its **exit** lands inside the fold's test window. This is the number
   to trust more.

Per instrument, both modes report: total trades, win rate, average win,
average loss, profit factor, max drawdown, Sharpe ratio, and total return —
with 0.05% adverse slippage per fill and $0 commission. Any instrument with
a negative Sharpe is flagged in the table. Equity-curve charts are written
to `equity_insample.png` and `equity_walkforward.png`.

Walk-forward note: 4-hour instruments (GLD/USO) accumulate bars slowly —
with default fold sizes and ~7 months of data you may get only 1–2 folds.
Use more `--days` or smaller `--train-bars/--test-bars` for more folds.

### Sample results (real Alpaca data, ~2 years, July 2026)

Walk-forward (out-of-sample) results for the active universe:

| Instrument | Trades | Win% | Profit factor | Max DD | Sharpe | Return |
|---|---|---|---|---|---|---|
| GLD | 13 | 69.2% | 24.3 | 1.3% | **2.69** | **+12.5%** |
| USO | 19 | 63.2% | 6.1 | 1.9% | **1.53** | **+9.8%** |

The benched strategies are benched for a reason — same test, before removal:
SPY Sharpe −5.95 (−20.6%), QQQ −3.65 (−15.0%), BTC/USD −3.35 (−34.4%).
Their in-sample numbers looked merely bad; walk-forward showed them to be
unambiguously untradeable. In the full-universe portfolio run they dragged
equity to the −10% circuit breaker within four months, which (correctly)
halted everything — including the profitable trend strategy.

![Walk-forward equity curves](docs/sample_equity_walkforward.png)

Two design lessons this framework caught that a naive backtest would not:

1. **Cross-only trend entries silently miss entire trends.** GLD's golden
   cross happened before the data window; a literal "enter on cross"
   implementation sat flat through the 2025 gold rally. Fixed with
   state-based entries (see note above).
2. **A 1×ATR hard stop is incompatible with trend following.** Sizing so
   1 ATR = 1% of equity puts the stop 1 ATR from entry — trend trades died
   on routine pullbacks within days. Fixed with per-strategy stop
   multiples (1×/2×/3× ATR) sized so a stop-out always costs the same 1%.

## Paper trading

```bash
python -m bot.main
```

- Checks each instrument once per closed bar of its own timeframe.
- Equities (SPY, QQQ, GLD, USO) trade only while the market is open
  (Alpaca clock); BTC/USD trades 24/7.
- API errors and disconnections are logged and retried with backoff — the
  loop doesn't die.
- Every closed trade is appended to `trades.csv`
  (timestamp, instrument, direction, entry, exit, P&L, size);
  daily P&L rolls into `daily_pnl.csv`. Activity is logged to `sentry.log`.

## Non-negotiable risk rules (enforced in `bot/risk_manager.py`)

These are code, not suggestions — every entry passes through them in both
the backtester and the live loop:

1. **ATR position sizing.** Each strategy has a stop distance in ATRs
   (`stop_atr_mult`: mean reversion 1×, breakout 2×, trend following 3×) and
   size is set so a full stop-out costs exactly 1% of account equity.
   Wider stops therefore mean proportionally smaller positions — the
   dollar risk per trade is identical across strategies. A notional cap
   (25% of equity per position, `config.MAX_POSITION_NOTIONAL`) prevents
   calm-market ATR from implying absurd leverage; the cap can only shrink
   a position, never grow it.
2. **Hard stop at entry, never moved.** Placed `stop_atr_mult` ATRs from
   the fill, so the worst-case loss per trade is capped at 1% of equity
   (less when volatility scaling has already shrunk the size). Trailing
   stops (breakout 2×ATR, trend 3×ATR) can only tighten, never loosen, and
   never override the hard stop. Fast strategies get tight stops; slow
   strategies get room to survive normal pullbacks.
3. **Correlation filter.** If SPY and QQQ are both long, new BTC/USD longs
   are blocked until one of them closes (all three are risk-on correlated).
4. **Portfolio volatility scaling.** VIX ≥ 25 halves all new position
   sizes; VIX ≥ 35 quarters them. No VIX feed is wired by default
   (Alpaca doesn't carry it — see `AlpacaDataFeed.get_vix` to add one), so
   the fallback compares the current 20-period realized volatility of the
   bot's own equity curve to its trailing median (≥1.5× → half size,
   ≥2.5× → quarter size).
5. **10% drawdown circuit breaker.** If total equity falls more than 10%
   from its peak, every position is liquidated and a `TRADING_HALTED` file
   is written. The bot refuses to trade until a human reviews what happened
   and deletes that file. There is no automatic resume.

Mean-reversion entries are additionally gated by the ADX(14) regime filter
(Wilder's calculation): ADX ≥ 25 means the market is trending and no new
mean-reversion entries are taken — exits are never blocked.

## Project layout

```
config.py                        all parameters and risk limits
.env.example                     API key template (copy to .env)
bot/data_feed.py                 Alpaca bars + synthetic data generators
bot/regime_filter.py             ADX trending/ranging classifier
bot/risk_manager.py              sizing, stops, filters, circuit breaker
bot/portfolio.py                 positions, equity, trades.csv / daily_pnl.csv
bot/backtest.py                  dual-mode backtester + charts (CLI)
bot/main.py                      live/paper trading loop (CLI)
bot/strategies/                  the three strategy modules
bot/utils/indicators.py          SMA/EMA/ATR/ADX (Wilder), channels
bot/utils/metrics.py             win rate, PF, Sharpe, drawdown, tables
tests/smoke_test.py              45-check offline verification
```

## Honest caveats

- Backtests execute at bar close with modeled slippage; real fills differ.
  Intrabar stop fills assume the stop price was attainable — gaps through a
  stop will fill worse.
- A strategy that looks good in-sample and bad out-of-sample is curve-fit;
  believe the walk-forward column.
- Paper trade for a meaningful period before even thinking about the live
  endpoint. Past performance, synthetic or historical, guarantees nothing.
