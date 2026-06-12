# Risk-Managed Cross-Asset Time-Series Momentum

This project studies whether a simple cross-asset time-series momentum signal becomes more robust when the portfolio is built around volatility targeting, transaction-cost-aware rebalancing, and explicit risk decomposition.

The research question is deliberately practical:

> Can a simple trend signal survive real portfolio construction constraints, or does hidden concentration dominate the result?

The project emphasizes clean backtest accounting, risk controls, regime behavior, and interpretability rather than an overfit signal.

## What It Builds

- Cross-asset ETF momentum strategies across equities, rates, credit, commodities, real estate, precious metals, and dollar proxies.
- Naive time-series momentum baselines.
- Asset-level inverse-volatility position sizing.
- Portfolio-level volatility targeting.
- Monthly/weekly rebalancing with transaction costs.
- Drawdown, turnover, exposure, and realized-volatility analytics.
- Rolling correlation, PCA, and factor-regression risk decomposition.
- Robustness sweeps across lookbacks, volatility windows, target volatility, rebalance frequency, costs, and signal type.
- A deterministic demo dataset for CI and offline smoke tests.
- A browser dashboard for replaying equity curves, drawdowns, exposures, turnover, volatility, and correlation diagnostics through time.

## Strategy Variants

The pipeline compares simple baselines against more selective variants:

- `equal_weight_buy_hold`: passive equal-weight benchmark.
- `naive_12m_time_series_momentum`: binary 12-month time-series momentum.
- `asset_vol_scaled_12m_momentum`: same signal with inverse-volatility sizing.
- `risk_managed_multi_lookback_momentum`: 3/6/12-month ensemble with volatility targeting.
- `risk_adjusted_top_trend_momentum`: continuous return-per-volatility trend scores, keeping only the strongest names.
- `quality_weighted_multi_lookback_momentum`: continuous trend-quality ensemble that rewards agreement across lookbacks and penalizes noisy trends.
- `correlation_adjusted_quality_momentum`: quality ensemble with a rolling average-correlation penalty to reduce crowded risk-on exposure.
- `market_stress_throttled_quality_momentum`: quality ensemble with a stress throttle when equity/rate trend and realized-volatility conditions deteriorate.
- `defensive_rotation_top_trends`: rotates from risky assets into defensive assets when the risky sleeve trend turns negative.
- `volatility_throttled_defensive_rotation`: adds a short-term volatility shock throttle to the defensive rotation strategy.

See [docs/strategy_intuition.md](docs/strategy_intuition.md) for the design logic behind the improved variants.

## Why It Is Interesting

The point is not to claim that a basic momentum rule predicts markets perfectly. The point is to show that systematic trading is often won or lost in the less glamorous parts of the stack:

- how positions are sized,
- how volatility regimes are handled,
- how turnover and costs are charged,
- how hidden factor concentration is detected,
- and whether conclusions survive parameter changes.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Download public ETF data through Yahoo Finance using `yfinance`:

```bash
python -m risk_momentum.cli download-data --output data/raw/yfinance_prices.csv
```

Run the research pipeline on the saved public price file:

```bash
python -m risk_momentum.cli run-backtest \
  --prices data/raw/yfinance_prices.csv \
  --output-dir reports/generated/yfinance-live
```

Run an offline demo using clearly labeled synthetic regime data:

```bash
python -m risk_momentum.cli run-demo --output-dir reports/generated/demo
```

Open the dashboard from the repository root:

```bash
python -m http.server 8000
```

Then visit:

```text
http://localhost:8000/dashboard/
```

The dashboard first tries to load `reports/generated/yfinance-live/dashboard_data.json`. If that local research artifact is not present, it uses the packaged real-results artifact at `dashboard/data/dashboard_data.json`. The synthetic demo is available only as a labeled fallback/comparison dataset.

`yfinance` is used only as an educational/public-data source. The offline demo exists so tests and CI do not depend on network access, and demo outputs are labeled as synthetic.

## Repository Hygiene

Raw data and generated report outputs are intentionally ignored by Git. The one exception is `dashboard/data/dashboard_data.json`, a dashboard-ready real-results artifact so the public static dashboard can open with real ETF backtest results.
