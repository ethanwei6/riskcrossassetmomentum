"""Configuration objects for the cross-asset momentum research engine."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_TICKERS: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "EFA",
    "EEM",
    "TLT",
    "IEF",
    "SHY",
    "GLD",
    "SLV",
    "DBC",
    "UUP",
    "VNQ",
    "HYG",
    "LQD",
)


REGIME_WINDOWS: dict[str, tuple[str, str]] = {
    "Global Financial Crisis": ("2007-10-01", "2009-03-31"),
    "COVID Crash": ("2020-02-01", "2020-04-30"),
    "Inflation And Rate Shock": ("2022-01-01", "2022-12-31"),
    "Recent Period": ("2023-01-01", "2100-01-01"),
}


@dataclass(frozen=True)
class StrategyConfig:
    """Backtest settings for one strategy variant."""

    name: str
    strategy_type: str = "momentum"
    lookbacks: tuple[int, ...] = (252,)
    signal_mode: str = "long_cash"
    rebalance_frequency: str = "M"
    use_asset_vol_scaling: bool = False
    use_portfolio_vol_target: bool = False
    asset_vol_window: int = 63
    target_asset_vol: float = 0.10
    max_asset_weight: float = 1.0
    portfolio_vol_window: int = 63
    target_portfolio_vol: float = 0.10
    max_leverage: float = 2.0
    cost_rate: float = 0.0005
    min_vol: float = 0.01
    top_n: int | None = None
    signal_vol_window: int = 126
    signal_clip: float = 2.0
    risk_assets: tuple[str, ...] = ("SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "HYG")
    defensive_assets: tuple[str, ...] = ("TLT", "IEF", "SHY", "GLD", "UUP", "LQD")
    use_volatility_regime_filter: bool = False
    fast_vol_window: int = 21
    slow_vol_window: int = 126
    volatility_regime_threshold: float = 1.35
    volatility_regime_deleverage: float = 0.50
    use_correlation_penalty: bool = False
    correlation_window: int = 126
    correlation_penalty_strength: float = 1.0
    use_market_stress_filter: bool = False
    stress_ticker: str = "SPY"
    stress_lookback: int = 252
    market_stress_vol_threshold: float = 1.25
    market_stress_deleverage: float = 0.60

    def validate(self) -> None:
        """Raise a clear error for invalid strategy settings."""

        if self.strategy_type not in {
            "buy_hold",
            "momentum",
            "ensemble",
            "risk_adjusted_momentum",
            "defensive_rotation",
            "quality_weighted_ensemble",
        }:
            raise ValueError(f"Unsupported strategy_type: {self.strategy_type}")
        if self.signal_mode not in {"long_cash", "long_short"}:
            raise ValueError(f"Unsupported signal_mode: {self.signal_mode}")
        if not self.lookbacks:
            raise ValueError("At least one lookback is required.")
        if any(lookback <= 0 for lookback in self.lookbacks):
            raise ValueError("Lookbacks must be positive.")
        if self.rebalance_frequency not in {"D", "W", "M", "Q"}:
            raise ValueError("rebalance_frequency must be one of D, W, M, or Q.")
        if self.cost_rate < 0:
            raise ValueError("cost_rate cannot be negative.")
        if self.max_leverage <= 0:
            raise ValueError("max_leverage must be positive.")
        if self.max_asset_weight <= 0:
            raise ValueError("max_asset_weight must be positive.")
        if self.top_n is not None and self.top_n <= 0:
            raise ValueError("top_n must be positive when provided.")
        if self.signal_vol_window <= 1:
            raise ValueError("signal_vol_window must be greater than 1.")
        if self.signal_clip <= 0:
            raise ValueError("signal_clip must be positive.")
        if self.fast_vol_window <= 1 or self.slow_vol_window <= 1:
            raise ValueError("volatility regime windows must be greater than 1.")
        if self.volatility_regime_threshold <= 0:
            raise ValueError("volatility_regime_threshold must be positive.")
        if not 0 < self.volatility_regime_deleverage <= 1:
            raise ValueError("volatility_regime_deleverage must be in (0, 1].")
        if self.correlation_window <= 1:
            raise ValueError("correlation_window must be greater than 1.")
        if self.correlation_penalty_strength < 0:
            raise ValueError("correlation_penalty_strength cannot be negative.")
        if self.stress_lookback <= 0:
            raise ValueError("stress_lookback must be positive.")
        if self.market_stress_vol_threshold <= 0:
            raise ValueError("market_stress_vol_threshold must be positive.")
        if not 0 < self.market_stress_deleverage <= 1:
            raise ValueError("market_stress_deleverage must be in (0, 1].")


def default_strategy_configs() -> list[StrategyConfig]:
    """Return the baseline strategies used by the report pipeline."""

    return [
        StrategyConfig(
            name="equal_weight_buy_hold",
            strategy_type="buy_hold",
            use_asset_vol_scaling=False,
            use_portfolio_vol_target=False,
        ),
        StrategyConfig(
            name="naive_12m_time_series_momentum",
            strategy_type="momentum",
            lookbacks=(252,),
            signal_mode="long_cash",
            use_asset_vol_scaling=False,
            use_portfolio_vol_target=False,
        ),
        StrategyConfig(
            name="asset_vol_scaled_12m_momentum",
            strategy_type="momentum",
            lookbacks=(252,),
            signal_mode="long_cash",
            use_asset_vol_scaling=True,
            use_portfolio_vol_target=False,
        ),
        StrategyConfig(
            name="risk_managed_multi_lookback_momentum",
            strategy_type="ensemble",
            lookbacks=(63, 126, 252),
            signal_mode="long_cash",
            use_asset_vol_scaling=True,
            use_portfolio_vol_target=True,
        ),
        StrategyConfig(
            name="risk_adjusted_top_trend_momentum",
            strategy_type="risk_adjusted_momentum",
            lookbacks=(63, 126, 252),
            signal_mode="long_cash",
            top_n=5,
            signal_vol_window=126,
            signal_clip=2.0,
            use_asset_vol_scaling=True,
            use_portfolio_vol_target=True,
            max_asset_weight=0.55,
        ),
        StrategyConfig(
            name="quality_weighted_multi_lookback_momentum",
            strategy_type="quality_weighted_ensemble",
            lookbacks=(63, 126, 252),
            signal_mode="long_cash",
            signal_vol_window=126,
            signal_clip=2.0,
            use_asset_vol_scaling=True,
            use_portfolio_vol_target=True,
            max_asset_weight=0.75,
        ),
        StrategyConfig(
            name="correlation_adjusted_quality_momentum",
            strategy_type="quality_weighted_ensemble",
            lookbacks=(63, 126, 252),
            signal_mode="long_cash",
            signal_vol_window=126,
            signal_clip=2.0,
            use_asset_vol_scaling=True,
            use_portfolio_vol_target=True,
            max_asset_weight=0.75,
            use_correlation_penalty=True,
            correlation_window=126,
            correlation_penalty_strength=1.0,
        ),
        StrategyConfig(
            name="market_stress_throttled_quality_momentum",
            strategy_type="quality_weighted_ensemble",
            lookbacks=(63, 126, 252),
            signal_mode="long_cash",
            signal_vol_window=126,
            signal_clip=2.0,
            use_asset_vol_scaling=True,
            use_portfolio_vol_target=True,
            max_asset_weight=0.75,
            use_correlation_penalty=True,
            correlation_window=126,
            correlation_penalty_strength=1.0,
            use_market_stress_filter=True,
            market_stress_vol_threshold=1.25,
            market_stress_deleverage=0.60,
        ),
        StrategyConfig(
            name="defensive_rotation_top_trends",
            strategy_type="defensive_rotation",
            lookbacks=(63, 126, 252),
            signal_mode="long_cash",
            top_n=4,
            signal_vol_window=126,
            signal_clip=2.0,
            use_asset_vol_scaling=True,
            use_portfolio_vol_target=True,
            max_asset_weight=0.65,
        ),
        StrategyConfig(
            name="volatility_throttled_defensive_rotation",
            strategy_type="defensive_rotation",
            lookbacks=(63, 126, 252),
            signal_mode="long_cash",
            top_n=4,
            signal_vol_window=126,
            signal_clip=2.0,
            use_asset_vol_scaling=True,
            use_portfolio_vol_target=True,
            max_asset_weight=0.65,
            use_volatility_regime_filter=True,
            volatility_regime_threshold=1.25,
            volatility_regime_deleverage=0.45,
        ),
    ]


@dataclass(frozen=True)
class RobustnessGrid:
    """Parameter grid for robustness checks."""

    lookbacks: tuple[int, ...] = (63, 126, 189, 252)
    vol_windows: tuple[int, ...] = (21, 63, 126)
    target_vols: tuple[float, ...] = (0.08, 0.10, 0.12)
    rebalance_frequencies: tuple[str, ...] = ("W", "M")
    cost_rates: tuple[float, ...] = (0.0, 0.0005, 0.0010)
    signal_modes: tuple[str, ...] = ("long_cash", "long_short")
