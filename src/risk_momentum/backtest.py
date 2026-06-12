"""Backtest engine for risk-managed time-series momentum strategies."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from risk_momentum.config import StrategyConfig
from risk_momentum.data import compute_simple_returns, ensure_datetime_index
from risk_momentum.metrics import drawdown_series, equity_curve, summarize_performance
from risk_momentum.risk import (
    apply_correlation_penalty,
    compute_portfolio_leverage,
    compute_turnover,
    gross_exposure,
    net_exposure,
    normalize_by_gross_exposure,
    realized_volatility,
    scale_by_inverse_volatility,
)
from risk_momentum.signals import (
    apply_rebalance,
    compute_binary_signal,
    compute_defensive_rotation_signal,
    compute_ensemble_signal,
    compute_momentum,
    compute_quality_weighted_ensemble_signal,
    compute_risk_adjusted_momentum_signal,
    keep_top_n_signals,
)


@dataclass
class BacktestResult:
    """Container for one complete strategy run."""

    name: str
    config: StrategyConfig
    returns: pd.DataFrame
    target_weights: pd.DataFrame
    tradable_weights: pd.DataFrame
    leverage: pd.Series
    gross_returns: pd.Series
    costs: pd.Series
    net_returns: pd.Series
    turnover: pd.Series
    equity_curve: pd.Series
    drawdowns: pd.Series
    metrics: dict[str, float]

    def metrics_row(self) -> dict[str, object]:
        """Return a flat row suitable for a summary table."""

        return {"strategy": self.name, **self.metrics}

    def config_row(self) -> dict[str, object]:
        """Return strategy settings as a serializable dictionary."""

        return {"strategy": self.name, **asdict(self.config)}


def build_target_weights(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    config: StrategyConfig,
) -> pd.DataFrame:
    """Build target weights timestamped when information is observed."""

    config.validate()

    if config.strategy_type == "buy_hold":
        active = prices.notna().astype(float)
        raw_weights = active.div(active.sum(axis=1).where(active.sum(axis=1) > 0.0), axis=0)
        return apply_rebalance(raw_weights.fillna(0.0), config.rebalance_frequency)

    if config.strategy_type == "ensemble":
        signal = compute_ensemble_signal(prices, config.lookbacks, mode=config.signal_mode)
    elif config.strategy_type == "quality_weighted_ensemble":
        signal = compute_quality_weighted_ensemble_signal(
            prices=prices,
            returns=returns,
            lookbacks=config.lookbacks,
            vol_window=config.signal_vol_window,
            mode=config.signal_mode,
            clip=config.signal_clip,
        )
    elif config.strategy_type == "risk_adjusted_momentum":
        signal = compute_risk_adjusted_momentum_signal(
            prices=prices,
            returns=returns,
            lookbacks=config.lookbacks,
            vol_window=config.signal_vol_window,
            mode=config.signal_mode,
            clip=config.signal_clip,
        )
        signal = keep_top_n_signals(signal, config.top_n, mode=config.signal_mode)
    elif config.strategy_type == "defensive_rotation":
        signal = compute_defensive_rotation_signal(
            prices=prices,
            returns=returns,
            lookbacks=config.lookbacks,
            vol_window=config.signal_vol_window,
            risk_assets=config.risk_assets,
            defensive_assets=config.defensive_assets,
            top_n=config.top_n,
            mode=config.signal_mode,
            clip=config.signal_clip,
        )
    else:
        momentum = compute_momentum(prices, config.lookbacks[0])
        signal = compute_binary_signal(momentum, mode=config.signal_mode)

    if config.use_asset_vol_scaling:
        vol = realized_volatility(returns, window=config.asset_vol_window)
        raw_weights = scale_by_inverse_volatility(
            signal=signal,
            realized_vol=vol,
            target_vol=config.target_asset_vol,
            max_weight=config.max_asset_weight,
            min_vol=config.min_vol,
        )
    else:
        raw_weights = signal

    if config.use_correlation_penalty:
        raw_weights = apply_correlation_penalty(
            weights=raw_weights,
            returns=returns,
            window=config.correlation_window,
            strength=config.correlation_penalty_strength,
        )

    normalized = normalize_by_gross_exposure(raw_weights)
    return apply_rebalance(normalized, config.rebalance_frequency)


def run_backtest(prices: pd.DataFrame, config: StrategyConfig) -> BacktestResult:
    """Run one strategy with explicit one-day weight shifting and costs."""

    clean_prices = ensure_datetime_index(prices).dropna(how="all")
    asset_returns = compute_simple_returns(clean_prices).fillna(0.0)
    target_weights = build_target_weights(clean_prices, asset_returns, config)

    base_tradable_weights = target_weights.shift(1).fillna(0.0)
    base_returns = (base_tradable_weights * asset_returns).sum(axis=1)

    if config.use_portfolio_vol_target:
        leverage = compute_portfolio_leverage(
            base_returns=base_returns,
            target_vol=config.target_portfolio_vol,
            window=config.portfolio_vol_window,
            max_leverage=config.max_leverage,
            min_vol=config.min_vol,
        )
    else:
        leverage = pd.Series(1.0, index=asset_returns.index, name="leverage")

    if config.use_volatility_regime_filter:
        fast_vol = realized_volatility(base_returns, window=config.fast_vol_window).shift(1)
        slow_vol = realized_volatility(base_returns, window=config.slow_vol_window).shift(1)
        volatility_shock = fast_vol > config.volatility_regime_threshold * slow_vol
        throttle = pd.Series(1.0, index=asset_returns.index)
        throttle.loc[volatility_shock.fillna(False)] = config.volatility_regime_deleverage
        leverage = (leverage * throttle).rename("leverage")

    if config.use_market_stress_filter and config.stress_ticker in clean_prices.columns:
        stress_return = asset_returns[config.stress_ticker]
        stress_price = clean_prices[config.stress_ticker]
        trend_down = stress_price < stress_price.shift(config.stress_lookback)
        fast_vol = realized_volatility(stress_return, window=config.fast_vol_window).shift(1)
        slow_vol = realized_volatility(stress_return, window=config.slow_vol_window).shift(1)
        volatility_elevated = fast_vol > config.market_stress_vol_threshold * slow_vol
        market_stress = trend_down & volatility_elevated
        throttle = pd.Series(1.0, index=asset_returns.index)
        throttle.loc[market_stress.fillna(False)] = config.market_stress_deleverage
        leverage = (leverage * throttle).rename("leverage")

    tradable_weights = base_tradable_weights.mul(leverage, axis=0)
    gross_returns = (tradable_weights * asset_returns).sum(axis=1)
    turnover = compute_turnover(tradable_weights)
    costs = turnover * config.cost_rate
    net_returns = gross_returns - costs
    curve = equity_curve(net_returns)
    drawdowns = drawdown_series(curve)

    metrics = summarize_performance(
        returns=net_returns,
        turnover=turnover,
        gross_exposure=gross_exposure(tradable_weights),
        net_exposure=net_exposure(tradable_weights),
    )

    return BacktestResult(
        name=config.name,
        config=config,
        returns=asset_returns,
        target_weights=target_weights,
        tradable_weights=tradable_weights,
        leverage=leverage,
        gross_returns=gross_returns.rename(config.name),
        costs=costs.rename("costs"),
        net_returns=net_returns.rename(config.name),
        turnover=turnover.rename("turnover"),
        equity_curve=curve.rename(config.name),
        drawdowns=drawdowns.rename(config.name),
        metrics=metrics,
    )


def compare_strategies(
    prices: pd.DataFrame,
    configs: list[StrategyConfig],
) -> dict[str, BacktestResult]:
    """Run several strategy configurations on the same price matrix."""

    return {config.name: run_backtest(prices, config) for config in configs}


def summarize_results(results: dict[str, BacktestResult]) -> pd.DataFrame:
    """Create a metrics table from multiple backtest results."""

    return pd.DataFrame([result.metrics_row() for result in results.values()]).set_index("strategy")
