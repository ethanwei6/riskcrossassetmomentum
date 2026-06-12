# Dashboard

The browser dashboard is a static interface for replaying a completed backtest through time. It does not run the strategy itself; it reads the `dashboard_data.json` artifact produced by the Python research pipeline.

## Generate Data

For a public ETF backtest:

```bash
python -m risk_momentum.cli download-data --output data/raw/yfinance_prices.csv
python -m risk_momentum.cli run-backtest \
  --prices data/raw/yfinance_prices.csv \
  --output-dir reports/generated/yfinance-live
```

The command writes:

```text
reports/generated/yfinance-live/dashboard_data.json
```

For an offline synthetic smoke test:

```bash
python -m risk_momentum.cli run-demo --output-dir reports/generated/demo
```

The command writes:

```text
reports/generated/demo/dashboard_data.json
```

The dashboard loads the public ETF run from `reports/generated/yfinance-live/dashboard_data.json` first when it exists. If that local research artifact is missing, it uses the packaged real-results artifact at `dashboard/data/dashboard_data.json`. The dataset selector can switch between real and synthetic artifacts that are available locally.

## Serve Locally

From the repository root:

```bash
python -m http.server 8000
```

Then open:

```text
http://localhost:8000/dashboard/
```

## Data Contract

The dashboard expects:

```text
meta
dates
strategies
metrics
selected
pca
factor_regression
```

The `selected` block contains rolling volatility, rolling average correlation, turnover, leverage, gross exposure, weights, and principal-component exposures for the selected strategy.

## Fallback Mode

If no generated JSON is found, the dashboard renders a small embedded synthetic sample. This fallback is only for interface inspection and is labeled in the UI.
