"""Correlation, PCA, and factor-regression risk decomposition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute a full-sample correlation matrix."""

    return returns.dropna(how="all").corr()


def average_pairwise_correlation(returns: pd.DataFrame, window: int = 126) -> pd.Series:
    """Compute rolling average off-diagonal correlation."""

    if window <= 1:
        raise ValueError("window must be greater than 1.")

    values: list[float] = []
    dates: list[pd.Timestamp] = []
    clean = returns.dropna(how="all").fillna(0.0)
    for end in range(window, len(clean) + 1):
        window_returns = clean.iloc[end - window : end]
        corr = window_returns.corr().to_numpy()
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        values.append(float(np.nanmean(corr[mask])))
        dates.append(clean.index[end - 1])
    return pd.Series(values, index=pd.DatetimeIndex(dates), name="average_pairwise_correlation")


@dataclass
class PCAResult:
    """Direct numpy-SVD PCA result."""

    explained_variance_ratio: pd.Series
    loadings: pd.DataFrame
    factor_returns: pd.DataFrame
    means: pd.Series
    scales: pd.Series


def run_pca(
    returns: pd.DataFrame,
    n_components: int = 5,
    standardize: bool = True,
) -> PCAResult:
    """Run PCA using numpy SVD so the core project has no sklearn hard dependency."""

    clean = returns.dropna(how="all").fillna(0.0)
    std = clean.std(ddof=1)
    usable_columns = std[std > 0.0].index
    if len(usable_columns) == 0:
        raise ValueError("No non-constant return columns available for PCA.")

    clean = clean.loc[:, usable_columns]
    means = clean.mean()
    scales = clean.std(ddof=1) if standardize else pd.Series(1.0, index=clean.columns)
    scaled = (clean - means).div(scales.replace(0.0, np.nan), axis=1).fillna(0.0)

    _, singular_values, vt = np.linalg.svd(scaled.to_numpy(), full_matrices=False)
    max_components = min(n_components, vt.shape[0])
    vt = vt[:max_components]
    singular_values = singular_values[:max_components]

    all_variance = np.linalg.svd(scaled.to_numpy(), full_matrices=False, compute_uv=False) ** 2
    total_variance = float(all_variance.sum())
    explained = (
        (singular_values**2) / total_variance
        if total_variance > 0.0
        else np.zeros(max_components)
    )

    component_names = [f"PC{i}" for i in range(1, max_components + 1)]
    loadings = pd.DataFrame(vt, index=component_names, columns=clean.columns)
    factor_returns = pd.DataFrame(
        scaled.to_numpy() @ vt.T,
        index=clean.index,
        columns=component_names,
    )

    return PCAResult(
        explained_variance_ratio=pd.Series(explained, index=component_names),
        loadings=loadings,
        factor_returns=factor_returns,
        means=means,
        scales=scales,
    )


def compute_pc_exposures(weights: pd.DataFrame, pca_result: PCAResult) -> pd.DataFrame:
    """Map portfolio weights into principal-component exposure space."""

    aligned = weights.reindex(columns=pca_result.loadings.columns).fillna(0.0)
    exposures = aligned.to_numpy() @ pca_result.loadings.T.to_numpy()
    return pd.DataFrame(exposures, index=weights.index, columns=pca_result.loadings.index)


@dataclass
class OLSResult:
    """Small OLS regression result for strategy factor decomposition."""

    coefficients: pd.Series
    t_statistics: pd.Series
    r_squared: float
    residuals: pd.Series


def run_factor_regression(
    strategy_returns: pd.Series,
    factor_returns: pd.DataFrame,
) -> OLSResult:
    """Regress strategy returns on factor returns using numpy least squares."""

    joined = pd.concat(
        [strategy_returns.rename("strategy"), factor_returns],
        axis=1,
        join="inner",
    ).dropna()
    if len(joined) < factor_returns.shape[1] + 2:
        raise ValueError("Not enough observations for factor regression.")

    y = joined["strategy"].to_numpy()
    x = joined.drop(columns=["strategy"])
    x_design = np.column_stack([np.ones(len(x)), x.to_numpy()])
    names = ["alpha", *x.columns.tolist()]

    coefficients, _, _, _ = np.linalg.lstsq(x_design, y, rcond=None)
    fitted = x_design @ coefficients
    residuals = y - fitted
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")

    dof = max(len(y) - x_design.shape[1], 1)
    sigma2 = ss_res / dof
    covariance = sigma2 * np.linalg.pinv(x_design.T @ x_design)
    standard_errors = np.sqrt(np.diag(covariance))
    t_stats = coefficients / standard_errors

    return OLSResult(
        coefficients=pd.Series(coefficients, index=names),
        t_statistics=pd.Series(t_stats, index=names),
        r_squared=r_squared,
        residuals=pd.Series(residuals, index=joined.index, name="residual"),
    )
