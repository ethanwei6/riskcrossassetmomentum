"""Performance and risk metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def equity_curve(returns: pd.Series, initial_value: float = 1.0) -> pd.Series:
    """Convert returns into an equity curve."""

    clean = returns.fillna(0.0)
    return initial_value * (1.0 + clean).cumprod()


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Compute percentage drawdown from a positive equity curve."""

    running_max = equity.cummax()
    return equity / running_max - 1.0


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Compute compound annualized return."""

    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    total = float((1.0 + clean).prod())
    if total <= 0:
        return -1.0
    return total ** (periods_per_year / len(clean)) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Compute annualized volatility."""

    clean = returns.dropna()
    if len(clean) < 2:
        return float("nan")
    return float(clean.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Compute zero-risk-free Sharpe ratio."""

    clean = returns.dropna()
    vol = clean.std(ddof=1)
    if len(clean) < 2 or vol == 0 or pd.isna(vol):
        return float("nan")
    return float(clean.mean() / vol * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Compute max percentage drawdown from returns."""

    drawdowns = drawdown_series(equity_curve(returns))
    if drawdowns.empty:
        return float("nan")
    return float(drawdowns.min())


def calmar_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Compute annualized return divided by absolute max drawdown."""

    mdd = max_drawdown(returns)
    if pd.isna(mdd) or mdd == 0:
        return float("nan")
    return annualized_return(returns, periods_per_year) / abs(mdd)


def hit_rate(returns: pd.Series) -> float:
    """Compute the fraction of positive-return days."""

    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    return float((clean > 0.0).mean())


def worst_return(returns: pd.Series, period: str = "D") -> float:
    """Compute worst daily or monthly return."""

    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    if period == "D":
        return float(clean.min())
    if period == "M":
        monthly = (1.0 + clean).resample("ME").prod() - 1.0
        return float(monthly.min())
    raise ValueError("period must be D or M.")


def summarize_performance(
    returns: pd.Series,
    turnover: pd.Series | None = None,
    gross_exposure: pd.Series | None = None,
    net_exposure: pd.Series | None = None,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Compute the main strategy metrics."""

    summary = {
        "annualized_return": annualized_return(returns, periods_per_year),
        "annualized_volatility": annualized_volatility(returns, periods_per_year),
        "sharpe": sharpe_ratio(returns, periods_per_year),
        "max_drawdown": max_drawdown(returns),
        "calmar": calmar_ratio(returns, periods_per_year),
        "hit_rate": hit_rate(returns),
        "worst_day": worst_return(returns, "D"),
        "worst_month": worst_return(returns, "M"),
    }
    if turnover is not None:
        summary["average_turnover"] = float(turnover.mean())
    if gross_exposure is not None:
        summary["average_gross_exposure"] = float(gross_exposure.mean())
    if net_exposure is not None:
        summary["average_net_exposure"] = float(net_exposure.mean())
    return summary


def summarize_by_regime(
    returns: pd.Series,
    regimes: dict[str, tuple[str, str]],
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Compute performance metrics for named date windows."""

    rows = []
    for regime, (start, end) in regimes.items():
        window_returns = returns.loc[start:end]
        if window_returns.empty:
            continue
        row = summarize_performance(window_returns, periods_per_year=periods_per_year)
        row["regime"] = regime
        row["start"] = start
        row["end"] = end
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("regime")
