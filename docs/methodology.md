# Methodology

## Anti-Lookahead Rule

Any position that earns return on day `t` must be known before return `t` occurs. Signals, volatility estimates, leverage estimates, and final tradable weights are shifted before being multiplied by returns.

## Return Calculation

Daily simple returns are:

```text
r[t] = P[t] / P[t-1] - 1
```

## Momentum Signal

For lookback `L`:

```text
momentum[t] = P[t-1] / P[t-L-1] - 1
```

The lagged price prevents same-day information from entering the tradable signal.

## Volatility Scaling

Annualized realized volatility:

```text
sigma_ann[t] = std(daily_returns[t-window:t-1]) * sqrt(252)
```

Asset-level scaled weight:

```text
raw_weight[t] = signal[t] * target_asset_vol / sigma_ann[t]
```

Portfolio-level leverage:

```text
leverage[t] = target_portfolio_vol / realized_strategy_vol[t]
```

Leverage and asset weights are clipped to avoid unstable exposures.

## Costs

Transaction cost is charged on one-way turnover:

```text
cost[t] = sum(abs(weight[t] - weight[t-1])) * cost_rate
```
