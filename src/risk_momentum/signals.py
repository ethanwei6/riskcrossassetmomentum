"""Momentum signals and rebalance-date utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_momentum(prices: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Compute trailing price momentum through each timestamp.

    The backtest shifts final target weights before applying returns, so a
    signal timestamped at day t is first tradable on day t+1.
    """

    if lookback <= 0:
        raise ValueError("lookback must be positive.")
    return prices / prices.shift(lookback) - 1.0


def compute_binary_signal(momentum: pd.DataFrame, mode: str = "long_cash") -> pd.DataFrame:
    """Convert momentum values into long/cash or long/short signals."""

    if mode not in {"long_cash", "long_short"}:
        raise ValueError("mode must be long_cash or long_short.")

    if mode == "long_cash":
        signal = momentum.where(momentum > 0.0, 0.0)
        signal = signal.where(momentum <= 0.0, 1.0)
    else:
        signal = momentum.copy()
        signal = signal.where(momentum >= 0.0, -1.0)
        signal = signal.where(momentum <= 0.0, 1.0)
        signal = signal.where(momentum != 0.0, 0.0)

    return signal.where(momentum.notna(), 0.0).astype(float)


def compute_ensemble_signal(
    prices: pd.DataFrame,
    lookbacks: tuple[int, ...],
    mode: str = "long_cash",
) -> pd.DataFrame:
    """Average binary signals across multiple lookback windows."""

    if not lookbacks:
        raise ValueError("At least one lookback is required.")
    signals = [
        compute_binary_signal(compute_momentum(prices, lookback), mode)
        for lookback in lookbacks
    ]
    return sum(signals) / len(signals)


def compute_risk_adjusted_momentum_signal(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    lookbacks: tuple[int, ...],
    vol_window: int,
    mode: str = "long_cash",
    clip: float = 2.0,
    annualization: int = 252,
) -> pd.DataFrame:
    """Compute continuous trend scores using return strength per unit of volatility.

    A binary momentum signal says only "up" or "down." This signal asks whether
    the trend is large enough relative to realized volatility to deserve capital.
    """

    if not lookbacks:
        raise ValueError("At least one lookback is required.")
    if vol_window <= 1:
        raise ValueError("vol_window must be greater than 1.")
    if clip <= 0:
        raise ValueError("clip must be positive.")
    if mode not in {"long_cash", "long_short"}:
        raise ValueError("mode must be long_cash or long_short.")

    realized_vol = returns.rolling(window=vol_window, min_periods=vol_window).std() * np.sqrt(
        annualization
    )
    scores = []
    for lookback in lookbacks:
        momentum = compute_momentum(prices, lookback)
        score = momentum / realized_vol.replace(0.0, np.nan)
        scores.append(score)

    signal = sum(scores) / len(scores)
    signal = signal.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    signal = signal.clip(lower=-clip, upper=clip) / clip
    if mode == "long_cash":
        signal = signal.clip(lower=0.0)
    return signal.astype(float)


def keep_top_n_signals(
    signal: pd.DataFrame,
    top_n: int | None,
    mode: str = "long_cash",
) -> pd.DataFrame:
    """Keep only the strongest trend scores in each row."""

    if top_n is None:
        return signal
    if top_n <= 0:
        raise ValueError("top_n must be positive.")
    if mode not in {"long_cash", "long_short"}:
        raise ValueError("mode must be long_cash or long_short.")

    if mode == "long_cash":
        ranks = signal.rank(axis=1, method="first", ascending=False)
        return signal.where((signal > 0.0) & (ranks <= top_n), 0.0)

    positive_ranks = signal.where(signal > 0.0).rank(axis=1, method="first", ascending=False)
    negative_ranks = signal.where(signal < 0.0).rank(axis=1, method="first", ascending=True)
    return signal.where(
        ((signal > 0.0) & (positive_ranks <= top_n))
        | ((signal < 0.0) & (negative_ranks <= top_n)),
        0.0,
    )


def compute_defensive_rotation_signal(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    lookbacks: tuple[int, ...],
    vol_window: int,
    risk_assets: tuple[str, ...],
    defensive_assets: tuple[str, ...],
    top_n: int | None,
    mode: str = "long_cash",
    clip: float = 2.0,
) -> pd.DataFrame:
    """Rotate between risky and defensive sleeves using risk-adjusted trends.

    If the risky sleeve has a positive aggregate trend, capital goes to the
    strongest risky trends. If that aggregate trend is weak, capital moves to
    the strongest defensive trends instead.
    """

    score = compute_risk_adjusted_momentum_signal(
        prices=prices,
        returns=returns,
        lookbacks=lookbacks,
        vol_window=vol_window,
        mode=mode,
        clip=clip,
    )
    risk_columns = [ticker for ticker in risk_assets if ticker in score.columns]
    defensive_columns = [ticker for ticker in defensive_assets if ticker in score.columns]
    if not risk_columns:
        raise ValueError("No configured risk_assets were found in the price data.")
    if not defensive_columns:
        raise ValueError("No configured defensive_assets were found in the price data.")

    risk_momentum = sum(
        compute_momentum(prices[risk_columns], lookback) for lookback in lookbacks
    ) / len(lookbacks)
    risk_on = risk_momentum.mean(axis=1) > 0.0

    risk_signal = keep_top_n_signals(score[risk_columns], top_n, mode=mode)
    defensive_signal = keep_top_n_signals(score[defensive_columns], top_n, mode=mode)

    combined = pd.DataFrame(0.0, index=score.index, columns=score.columns)
    combined.loc[risk_on, risk_columns] = risk_signal.loc[risk_on, risk_columns]
    combined.loc[~risk_on, defensive_columns] = defensive_signal.loc[~risk_on, defensive_columns]

    no_active_risk = combined.abs().sum(axis=1) == 0.0
    combined.loc[no_active_risk, defensive_columns] = defensive_signal.loc[
        no_active_risk, defensive_columns
    ]
    return combined.fillna(0.0)


def compute_quality_weighted_ensemble_signal(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    lookbacks: tuple[int, ...],
    vol_window: int,
    mode: str = "long_cash",
    clip: float = 2.0,
) -> pd.DataFrame:
    """Blend broad multi-lookback confirmation with continuous trend quality.

    The existing ensemble is robust because it requires multiple horizons to
    agree. The quality score adds sizing information: a barely positive trend
    receives less capital than a strong trend per unit of volatility.
    """

    ensemble = compute_ensemble_signal(prices, lookbacks, mode=mode)
    quality = compute_risk_adjusted_momentum_signal(
        prices=prices,
        returns=returns,
        lookbacks=lookbacks,
        vol_window=vol_window,
        mode=mode,
        clip=clip,
    )
    if mode == "long_cash":
        return (ensemble.clip(lower=0.0) * quality.clip(lower=0.0)).fillna(0.0)

    aligned_quality = quality.abs()
    return (ensemble * aligned_quality).fillna(0.0)


def get_rebalance_dates(index: pd.DatetimeIndex, frequency: str) -> pd.DatetimeIndex:
    """Return the last available date in each rebalance period."""

    if frequency == "D":
        return pd.DatetimeIndex(index)
    if frequency not in {"W", "M", "Q"}:
        raise ValueError("frequency must be D, W, M, or Q.")
    if len(index) == 0:
        return pd.DatetimeIndex([])

    period_alias = {"W": "W-FRI", "M": "M", "Q": "Q"}[frequency]
    index_series = pd.Series(index=index, data=index)
    rebalance_dates = index_series.groupby(index.to_period(period_alias)).max()
    return pd.DatetimeIndex(rebalance_dates.to_numpy())


def apply_rebalance(target_weights: pd.DataFrame, frequency: str) -> pd.DataFrame:
    """Update weights only on rebalance dates, then hold them between rebalances."""

    if target_weights.empty:
        return target_weights.copy()

    rebalance_dates = get_rebalance_dates(target_weights.index, frequency)
    rebalanced = pd.DataFrame(np.nan, index=target_weights.index, columns=target_weights.columns)
    rebalanced.loc[rebalance_dates] = target_weights.loc[rebalance_dates]
    return rebalanced.ffill().fillna(0.0)
