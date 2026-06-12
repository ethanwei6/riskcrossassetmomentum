"""Research pipeline and markdown/CSV report generation."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from risk_momentum.backtest import (
    BacktestResult,
    compare_strategies,
    run_backtest,
    summarize_results,
)
from risk_momentum.config import (
    REGIME_WINDOWS,
    RobustnessGrid,
    StrategyConfig,
    default_strategy_configs,
)
from risk_momentum.data import compute_simple_returns, validate_prices
from risk_momentum.decomposition import (
    average_pairwise_correlation,
    compute_pc_exposures,
    run_factor_regression,
    run_pca,
)
from risk_momentum.metrics import summarize_by_regime

DEFAULT_SELECTED_STRATEGY = "risk_managed_multi_lookback_momentum"


STRATEGY_NOTES: dict[str, str] = {
    "risk_adjusted_top_trend_momentum": (
        "Ranks trends by return strength per unit of realized volatility, then keeps only the "
        "strongest names. This avoids allocating equal capital to weak and strong trends."
    ),
    "defensive_rotation_top_trends": (
        "Uses the same top-trend logic, but rotates into defensive assets when the risky sleeve's "
        "aggregate trend is negative. This treats weak equity/credit momentum as a risk regime, "
        "not merely a bad single-asset signal."
    ),
    "volatility_throttled_defensive_rotation": (
        "Adds a volatility shock throttle. If short-term strategy volatility jumps above its "
        "slower baseline, leverage is cut before the portfolio-level volatility target fully "
        "reacts."
    ),
    "quality_weighted_multi_lookback_momentum": (
        "Keeps the robust multi-lookback confirmation from the best baseline, but sizes signals "
        "by trend quality so marginal positive trends receive less capital."
    ),
    "correlation_adjusted_quality_momentum": (
        "Adds a rolling correlation penalty to the quality-weighted model. Assets that duplicate "
        "already-active exposure are reduced before the portfolio is normalized."
    ),
    "market_stress_throttled_quality_momentum": (
        "Keeps the quality and correlation logic, then cuts exposure when the broad market is "
        "both below trend and experiencing elevated short-term volatility."
    ),
}


def run_robustness_grid(
    prices: pd.DataFrame,
    grid: RobustnessGrid | None = None,
) -> pd.DataFrame:
    """Run a compact robustness grid for the risk-managed momentum family."""

    grid = grid or RobustnessGrid()
    rows = []
    for lookback, vol_window, target_vol, rebalance, cost_rate, signal_mode in product(
        grid.lookbacks,
        grid.vol_windows,
        grid.target_vols,
        grid.rebalance_frequencies,
        grid.cost_rates,
        grid.signal_modes,
    ):
        config = StrategyConfig(
            name=(
                f"robust_l{lookback}_v{vol_window}_t{int(target_vol * 100)}_"
                f"{rebalance}_{int(cost_rate * 10000)}bps_{signal_mode}"
            ),
            strategy_type="momentum",
            lookbacks=(lookback,),
            signal_mode=signal_mode,
            rebalance_frequency=rebalance,
            use_asset_vol_scaling=True,
            use_portfolio_vol_target=True,
            asset_vol_window=vol_window,
            portfolio_vol_window=vol_window,
            target_portfolio_vol=target_vol,
            cost_rate=cost_rate,
        )
        result = run_backtest(prices, config)
        rows.append(
            {
                "lookback": lookback,
                "vol_window": vol_window,
                "target_vol": target_vol,
                "rebalance": rebalance,
                "cost_rate": cost_rate,
                "signal_mode": signal_mode,
                **result.metrics,
            }
        )
    return pd.DataFrame(rows)


def _format_metric(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    if abs(value) < 10:
        return f"{value:.3f}"
    return f"{value:.2f}"


def _markdown_table(frame: pd.DataFrame, max_rows: int = 20) -> str:
    if frame.empty:
        return "_No data available._"
    shown = frame.head(max_rows).copy()
    for column in shown.columns:
        if pd.api.types.is_numeric_dtype(shown[column]):
            shown[column] = shown[column].map(_format_metric)
    shown = shown.reset_index()
    columns = [str(column) for column in shown.columns]
    rows = ["| " + " | ".join(columns) + " |"]
    rows.append("| " + " | ".join("---" for _ in columns) + " |")
    for _, row in shown.iterrows():
        values = [str(row[column]) for column in shown.columns]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def _select_display_result(
    results: dict[str, BacktestResult],
    summary: pd.DataFrame,
) -> BacktestResult:
    """Select the strategy used for detailed display artifacts."""

    selected_name = (
        str(summary["sharpe"].idxmax()) if "sharpe" in summary else DEFAULT_SELECTED_STRATEGY
    )
    return results.get(selected_name) or results.get(DEFAULT_SELECTED_STRATEGY) or next(
        iter(results.values())
    )


def _latest_average_correlation(average_correlation: pd.Series) -> str:
    clean = average_correlation.dropna()
    if clean.empty:
        return "n/a"
    return _format_metric(float(clean.iloc[-1]))


def build_report_markdown(
    results: dict[str, BacktestResult],
    summary: pd.DataFrame,
    regime_summary: pd.DataFrame,
    pca_explained: pd.Series,
    factor_regression: pd.DataFrame,
    average_correlation: pd.Series,
    data_label: str,
    synthetic: bool,
) -> str:
    """Build a technical markdown research report."""

    warning = (
        "\n**Data note:** This report was generated from deterministic synthetic demo data. "
        "It is useful for smoke testing the pipeline, not for making market claims.\n"
        if synthetic
        else "\n**Data note:** This report was generated from user-supplied/public market prices.\n"
    )

    best_result = _select_display_result(results, summary)
    final_equity = best_result.equity_curve.iloc[-1]
    final_drawdown = best_result.drawdowns.min()
    average_gross_exposure = best_result.tradable_weights.abs().sum(axis=1).mean()

    return f"""# Risk-Managed Cross-Asset Momentum Report

{warning}
## Research Question

Can a simple time-series momentum signal become more stable when exposures are
volatility-scaled and monitored through risk decomposition?

## Data

Source label: `{data_label}`

The pipeline validates prices, computes adjusted-close returns, shifts weights before
applying returns, charges one-way turnover costs, and compares naive momentum against
volatility-managed variants.

## Strategy Comparison

{_markdown_table(summary)}

## Strategy Design Notes

{_markdown_table(pd.Series(STRATEGY_NOTES, name="intuition").to_frame())}

## Regime Behavior

{_markdown_table(regime_summary)}

## PCA Risk Decomposition

Explained variance by principal component:

{_markdown_table(pca_explained.to_frame("explained_variance_ratio"))}

The first principal component is a useful diagnostic for hidden concentration. When PC1
explains a large share of asset-return variance, diversified-looking positions may behave
like one macro trade.

## Factor Regression

The selected strategy is regressed on available ETF factor proxies.

{_markdown_table(factor_regression)}

## Correlation Regime Diagnostic

Latest rolling average pairwise correlation: `{_latest_average_correlation(average_correlation)}`

## Selected Strategy Snapshot

- Selected strategy: `{best_result.name}`
- Final growth of 1: `{_format_metric(float(final_equity))}`
- Max drawdown: `{_format_metric(float(final_drawdown))}`
- Average turnover: `{_format_metric(float(best_result.turnover.mean()))}`
- Average gross exposure: `{_format_metric(float(average_gross_exposure))}`

## Interpretation

This project is not trying to prove that a basic trend signal is a complete trading
system. The important result is whether risk targeting, turnover-aware construction,
and factor diagnostics make the behavior more understandable and robust. The main
technical question is when volatility targeting helps, when it does not, and when
apparent diversification collapses into a single common factor.

## Limitations

- ETF proxies are imperfect substitutes for futures and institutional instruments.
- Transaction costs are simplified.
- Slippage, borrow costs, financing, taxes, and real execution constraints are not fully modeled.
- PCA components are statistical factors, not guaranteed economic factors.
- Results should be interpreted as research infrastructure, not investment advice.
"""


def _clean_json_value(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): _clean_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json_value(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return value


def _series_values(series: pd.Series) -> list[float | None]:
    return [_clean_json_value(value) for value in series.to_numpy()]


def _frame_values(frame: pd.DataFrame) -> dict[str, list[float | None]]:
    return {str(column): _series_values(frame[column]) for column in frame.columns}


def build_dashboard_payload(
    results: dict[str, BacktestResult],
    summary: pd.DataFrame,
    pca_explained: pd.Series,
    pc_exposures: pd.DataFrame,
    factor_regression: pd.DataFrame,
    average_correlation: pd.Series,
    data_label: str,
    synthetic: bool,
) -> dict[str, object]:
    """Build a compact JSON payload consumed by the browser dashboard."""

    selected = _select_display_result(results, summary)
    index = selected.net_returns.index
    strategy_payload = {}
    for name, result in results.items():
        strategy_payload[name] = {
            "equity": _series_values(result.equity_curve.reindex(index).ffill()),
            "drawdown": _series_values(result.drawdowns.reindex(index).ffill()),
            "return": _series_values(result.net_returns.reindex(index).fillna(0.0)),
        }

    rolling_vol = selected.net_returns.rolling(63, min_periods=20).std() * np.sqrt(252)
    rolling_corr = average_correlation.reindex(index).ffill()
    weights = selected.tradable_weights.reindex(index).fillna(0.0)
    gross = weights.abs().sum(axis=1)

    payload = {
        "meta": {
            "data_label": data_label,
            "synthetic": synthetic,
            "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "selected_strategy": selected.name,
            "selection_rule": "highest_full_sample_sharpe_for_display",
        },
        "dates": [date.strftime("%Y-%m-%d") for date in index],
        "strategies": strategy_payload,
        "metrics": summary.reset_index().to_dict(orient="records"),
        "selected": {
            "name": selected.name,
            "rolling_volatility": _series_values(rolling_vol),
            "rolling_average_correlation": _series_values(rolling_corr),
            "turnover": _series_values(selected.turnover.reindex(index).fillna(0.0)),
            "leverage": _series_values(selected.leverage.reindex(index).fillna(1.0)),
            "gross_exposure": _series_values(gross),
            "weights": _frame_values(weights),
            "pc_exposures": _frame_values(pc_exposures.reindex(index).fillna(0.0)),
        },
        "pca": {
            "explained_variance_ratio": pca_explained.to_dict(),
        },
        "factor_regression": factor_regression.reset_index(names="factor").to_dict(orient="records")
        if not factor_regression.empty
        else [],
    }
    return _clean_json_value(payload)


def run_research_pipeline(
    prices: pd.DataFrame,
    output_dir: str | Path,
    data_label: str,
    synthetic: bool = False,
    include_robustness: bool = True,
) -> dict[str, Path]:
    """Run the full research workflow and write technical artifacts."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    diagnostics = validate_prices(prices)
    results = compare_strategies(prices, default_strategy_configs())
    summary = summarize_results(results)

    selected = _select_display_result(results, summary)
    regime_frames = []
    for strategy_name, result in results.items():
        regime = summarize_by_regime(result.net_returns, REGIME_WINDOWS)
        if not regime.empty:
            regime["strategy"] = strategy_name
            regime_frames.append(regime.reset_index())
    regime_summary = (
        pd.concat(regime_frames, ignore_index=True) if regime_frames else pd.DataFrame()
    )

    asset_returns = compute_simple_returns(prices).fillna(0.0)
    pca = run_pca(asset_returns, n_components=5)
    pc_exposures = compute_pc_exposures(selected.tradable_weights, pca)
    avg_corr = average_pairwise_correlation(asset_returns, window=126)

    factor_candidates = [
        ticker for ticker in ("SPY", "TLT", "GLD", "UUP", "HYG") if ticker in asset_returns
    ]
    if factor_candidates:
        ols = run_factor_regression(selected.net_returns, asset_returns[factor_candidates])
        factor_regression = pd.DataFrame(
            {
                "coefficient": ols.coefficients,
                "t_statistic": ols.t_statistics,
            }
        )
        factor_regression.loc["model", "coefficient"] = ols.r_squared
        factor_regression.loc["model", "t_statistic"] = pd.NA
        factor_regression = factor_regression.rename(index={"model": "r_squared"})
    else:
        factor_regression = pd.DataFrame()

    paths = {
        "summary_metrics": output / "summary_metrics.csv",
        "regime_summary": output / "regime_summary.csv",
        "pca_explained_variance": output / "pca_explained_variance.csv",
        "pca_loadings": output / "pca_loadings.csv",
        "pc_exposures": output / "pc_exposures.csv",
        "factor_regression": output / "factor_regression.csv",
        "average_pairwise_correlation": output / "average_pairwise_correlation.csv",
        "data_diagnostics": output / "data_diagnostics.json",
        "dashboard_data": output / "dashboard_data.json",
        "report": output / "research_report.md",
    }

    summary.to_csv(paths["summary_metrics"])
    regime_summary.to_csv(paths["regime_summary"], index=False)
    pca.explained_variance_ratio.to_frame("explained_variance_ratio").to_csv(
        paths["pca_explained_variance"]
    )
    pca.loadings.to_csv(paths["pca_loadings"])
    pc_exposures.to_csv(paths["pc_exposures"], index_label="date")
    factor_regression.to_csv(paths["factor_regression"])
    avg_corr.to_csv(paths["average_pairwise_correlation"], index_label="date")
    paths["data_diagnostics"].write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    dashboard_payload = build_dashboard_payload(
        results=results,
        summary=summary,
        pca_explained=pca.explained_variance_ratio,
        pc_exposures=pc_exposures,
        factor_regression=factor_regression,
        average_correlation=avg_corr,
        data_label=data_label,
        synthetic=synthetic,
    )
    paths["dashboard_data"].write_text(json.dumps(dashboard_payload, indent=2), encoding="utf-8")

    if include_robustness:
        robustness = run_robustness_grid(prices)
        paths["robustness"] = output / "robustness_grid.csv"
        robustness.to_csv(paths["robustness"], index=False)

    report = build_report_markdown(
        results=results,
        summary=summary,
        regime_summary=regime_summary.set_index(["strategy", "regime"])
        if not regime_summary.empty
        else regime_summary,
        pca_explained=pca.explained_variance_ratio,
        factor_regression=factor_regression,
        average_correlation=avg_corr,
        data_label=data_label,
        synthetic=synthetic,
    )
    paths["report"].write_text(report, encoding="utf-8")

    return paths
