"""Volatility estimates, position scaling, leverage, and exposure helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def realized_volatility(
    returns: pd.DataFrame | pd.Series,
    window: int,
    annualization: int = 252,
) -> pd.DataFrame | pd.Series:
    """Compute annualized rolling realized volatility."""

    if window <= 1:
        raise ValueError("window must be greater than 1.")
    return returns.rolling(window=window, min_periods=window).std() * np.sqrt(annualization)


def scale_by_inverse_volatility(
    signal: pd.DataFrame,
    realized_vol: pd.DataFrame,
    target_vol: float,
    max_weight: float,
    min_vol: float = 0.01,
) -> pd.DataFrame:
    """Scale signals by inverse realized volatility with explicit clipping."""

    if target_vol <= 0:
        raise ValueError("target_vol must be positive.")
    if max_weight <= 0:
        raise ValueError("max_weight must be positive.")
    if min_vol <= 0:
        raise ValueError("min_vol must be positive.")

    vol_safe = realized_vol.where(realized_vol >= min_vol)
    weights = signal * (target_vol / vol_safe)
    weights = weights.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return weights.clip(lower=-max_weight, upper=max_weight)


def normalize_by_gross_exposure(weights: pd.DataFrame) -> pd.DataFrame:
    """Normalize rows so absolute weights sum to one when exposure exists."""

    gross = weights.abs().sum(axis=1)
    normalized = weights.div(gross.where(gross > 0.0), axis=0)
    return normalized.fillna(0.0)


def apply_correlation_penalty(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    window: int,
    strength: float,
) -> pd.DataFrame:
    """Reduce weights that duplicate already-active correlated exposure.

    This is a diversification-aware penalty, not an optimizer. An asset with a
    high average absolute correlation to the rest of the active book receives a
    lower score before gross-exposure normalization.
    """

    if window <= 1:
        raise ValueError("window must be greater than 1.")
    if strength < 0:
        raise ValueError("strength cannot be negative.")
    if strength == 0:
        return weights.copy()

    clean_returns = returns.reindex(index=weights.index, columns=weights.columns).fillna(0.0)
    penalized = weights.copy()
    for row_number in range(window, len(weights)):
        active = weights.iloc[row_number].abs() > 0.0
        active_columns = weights.columns[active]
        if len(active_columns) <= 1:
            continue

        corr = clean_returns.iloc[row_number - window : row_number][active_columns].corr().abs()
        diagonal = np.eye(len(corr), dtype=bool)
        redundancy = corr.mask(diagonal)
        average_redundancy = redundancy.mean(axis=1).fillna(0.0)
        penalty = 1.0 / (1.0 + strength * average_redundancy)
        penalized.loc[weights.index[row_number], active_columns] = (
            penalized.loc[weights.index[row_number], active_columns] * penalty
        )
    return penalized.fillna(0.0)


def compute_portfolio_leverage(
    base_returns: pd.Series,
    target_vol: float,
    window: int,
    max_leverage: float,
    min_vol: float = 0.01,
    annualization: int = 252,
) -> pd.Series:
    """Compute leverage known before each return observation."""

    if target_vol <= 0:
        raise ValueError("target_vol must be positive.")
    if max_leverage <= 0:
        raise ValueError("max_leverage must be positive.")

    realized = realized_volatility(
        base_returns,
        window=window,
        annualization=annualization,
    ).shift(1)
    vol_safe = realized.where(realized >= min_vol)
    leverage = target_vol / vol_safe
    leverage = leverage.replace([np.inf, -np.inf], np.nan).fillna(1.0)
    return leverage.clip(lower=0.0, upper=max_leverage)


def compute_turnover(weights: pd.DataFrame) -> pd.Series:
    """Compute one-way turnover from changes in tradable weights."""

    previous = weights.shift(1).fillna(0.0)
    return (weights - previous).abs().sum(axis=1)


def net_exposure(weights: pd.DataFrame) -> pd.Series:
    """Compute net exposure through time."""

    return weights.sum(axis=1)


def gross_exposure(weights: pd.DataFrame) -> pd.Series:
    """Compute gross exposure through time."""

    return weights.abs().sum(axis=1)
