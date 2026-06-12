# Research Design

## Research Question

Can a simple time-series momentum strategy become materially more robust when exposures are volatility-scaled and monitored through explicit risk decomposition?

## Core Hypothesis

Volatility targeting should not magically create alpha. It should change the distribution of outcomes by reducing exposure in high-volatility regimes, stabilizing realized risk, and limiting drawdowns.

## Strategy Family

The project compares:

- Equal-weight buy-and-hold.
- Naive time-series momentum.
- Asset-level volatility-scaled momentum.
- Portfolio-level volatility-targeted momentum.
- Multi-lookback ensemble momentum.

## Interpretation Standard

The project should not rank strategies by one optimized Sharpe ratio. It should ask whether the conclusions survive:

- different momentum lookbacks,
- different volatility windows,
- different transaction costs,
- different rebalance frequencies,
- long/cash versus long/short signals,
- and different stress regimes.

## Data Policy

Production research should use adjusted prices from public market data. The included synthetic data generator is for deterministic tests, CI, and offline demonstrations only.
