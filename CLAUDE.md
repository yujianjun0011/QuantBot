# QuantBot

Quantitative stock analysis pipeline covering US, Singapore, A-shares, and Hong Kong markets.

## Architecture

```
refresh.py              # Entry point — runs full pipeline
config/
  symbols.json          # Market/category/ticker hierarchy (4 markets, ~100+ tickers)
  indicators.json       # Indicator pools + routing rules
skills/
  data_fetcher.py       # Fetches OHLCV from Yahoo Finance → SQLite
  cluster_synthesizer.py # Creates virtual cluster indices (V_*) from component averages
  indicator_calculator.py # Computes technical indicators per routing config
  custom_indicators.py  # Custom indicator implementations (BIAS EMA percentile)
  zigzag.py             # Weekly 10% ZigZag pivots (labels for SG bank models)
  pivot_labels.py       # Pivot-zone labels with known_date (no look-ahead)
  weekly_features.py    # Weekly features, 3y rolling percentiles, VIX/STI/dividend yield
  pivot_model.py        # Walk-forward logistic P(low)/P(high) + raw-feature P(crash)
  signal_backtest.py    # Entry-rule / cooldown backtests (`py -m skills.signal_backtest [budget|relaxed]`)
  bank_signals.py       # Live rule R4b + 13w cooldown → table weekly_signals
  signal_dashboard.py   # output/sg_banks_signal_dashboard.html
data/
  market_data.db        # SQLite: symbols, daily_prices, technical_indicators tables
```

## Pipeline

1. **Data Fetch** — Incremental download from yfinance, stores in `daily_prices`
2. **Cluster Synthesis** — Averages returns across symbol groups to create virtual indices (V_M7, V_NUCLEAR, etc.), auto-registers them in `symbols` table
3. **Indicator Calculation** — Routes each ticker to indicator pools (by ticker > category > market > default), computes RSI, EMA, MACD, Bollinger Bands, ROC, ATR, custom BIAS

## Key Design Decisions

- **Indicator routing**: Hierarchical (ticker → category → market → default) defined in `indicators.json`
- **Storage**: Long-format `technical_indicators` table (date, ticker, indicator_name, value)
- **Virtual tickers**: Prefixed with `V_`, synthesized from group component averages scaled to base 100
- **Custom indicators**: Registered in `indicators.json` with `"type": "custom"`, dispatched via `getattr()` on `custom_indicators` module

## Running

```bash
pip install -r requirements.txt
python refresh.py
```

## Commands

- `python refresh.py` — Full pipeline refresh (ends with SG bank signals + dashboard)
- `py -m skills.signal_dashboard` — Recompute SG bank signals and rebuild the dashboard only
- Individual steps can be run via module imports from `skills/`
