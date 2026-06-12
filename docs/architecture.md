# Architecture

The project is intentionally split into small modules so each part of the research workflow can be inspected independently.

## Modules

```text
src/risk_momentum/config.py
```

Defines ticker universe, regime windows, strategy configs, and robustness-grid parameters.

```text
src/risk_momentum/data.py
```

Handles price loading, yfinance download, data validation, return calculation, and deterministic synthetic demo data.

```text
src/risk_momentum/signals.py
```

Computes trailing momentum, long/cash or long/short signals, ensemble signals, and rebalance schedules.

```text
src/risk_momentum/risk.py
```

Computes realized volatility, inverse-volatility weights, gross-exposure normalization, portfolio leverage, turnover, and exposures.

```text
src/risk_momentum/backtest.py
```

Runs the strategy accounting. Target weights are shifted one trading day before returns are applied.

```text
src/risk_momentum/metrics.py
```

Computes annualized return, volatility, Sharpe, drawdown, Calmar, hit rate, worst day, worst month, and regime metrics.

```text
src/risk_momentum/decomposition.py
```

Runs rolling correlation, PCA via numpy SVD, principal-component exposures, and OLS factor regression via numpy least squares.

```text
src/risk_momentum/report.py
```

Runs the full research pipeline and writes CSV/Markdown artifacts.

```text
src/risk_momentum/cli.py
```

Exposes the workflow through `run-demo`, `download-data`, and `run-backtest` commands.

## Data Flow

```text
prices
  -> returns
  -> momentum signals
  -> target weights
  -> one-day shifted tradable weights
  -> gross returns
  -> turnover costs
  -> net returns
  -> metrics, regimes, PCA, factor regression, report
```

## Correctness Boundary

The most important invariant is:

> No return is earned by a weight that required that same return to be known.

The backtest enforces this by shifting target weights before applying daily returns.
