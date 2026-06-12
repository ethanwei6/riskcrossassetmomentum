from __future__ import annotations

import unittest

import pandas as pd

from risk_momentum.backtest import compare_strategies, run_backtest
from risk_momentum.config import StrategyConfig, default_strategy_configs


class BacktestTests(unittest.TestCase):
    def test_strategy_does_not_capture_same_day_signal_jump(self) -> None:
        dates = pd.bdate_range("2024-01-01", periods=6)
        prices = pd.DataFrame({"A": [100.0, 100.0, 100.0, 200.0, 200.0, 200.0]}, index=dates)
        config = StrategyConfig(
            name="alignment_test",
            strategy_type="momentum",
            lookbacks=(1,),
            signal_mode="long_cash",
            rebalance_frequency="D",
            use_asset_vol_scaling=False,
            use_portfolio_vol_target=False,
            cost_rate=0.0,
        )

        result = run_backtest(prices, config)

        jump_day = dates[3]
        self.assertEqual(result.tradable_weights.loc[jump_day, "A"], 0.0)
        self.assertEqual(result.gross_returns.loc[jump_day], 0.0)

    def test_buy_hold_allocates_equal_weights_after_shift(self) -> None:
        dates = pd.bdate_range("2024-01-01", periods=5)
        prices = pd.DataFrame(
            {"A": [100, 101, 102, 103, 104], "B": [100, 99, 98, 97, 96]},
            index=dates,
            dtype=float,
        )
        config = StrategyConfig(
            name="buy_hold_test",
            strategy_type="buy_hold",
            rebalance_frequency="D",
            cost_rate=0.0,
        )

        result = run_backtest(prices, config)

        self.assertAlmostEqual(result.tradable_weights.iloc[1].sum(), 1.0)
        self.assertAlmostEqual(result.tradable_weights.iloc[1]["A"], 0.5)

    def test_default_strategy_configs_run_on_small_demo(self) -> None:
        dates = pd.bdate_range("2020-01-01", periods=320)
        prices = pd.DataFrame(
            {
                "SPY": 100.0 + pd.Series(range(320), index=dates) * 0.1,
                "TLT": 100.0 + pd.Series(range(320), index=dates) * 0.05,
                "GLD": 100.0 + pd.Series(range(320), index=dates) * 0.02,
            },
            index=dates,
        )

        results = compare_strategies(prices, default_strategy_configs())

        self.assertIn("risk_managed_multi_lookback_momentum", results)
        self.assertFalse(results["equal_weight_buy_hold"].net_returns.isna().any())

    def test_market_stress_filter_cuts_leverage_when_spy_is_below_trend_and_volatile(
        self,
    ) -> None:
        dates = pd.bdate_range("2020-01-01", periods=360)
        spy_returns = pd.Series(0.001, index=dates)
        spy_returns.iloc[260:] = [0.04, -0.05] * 50
        spy_returns.iloc[260:] -= 0.003
        prices = pd.DataFrame(
            {
                "SPY": 100.0 * (1.0 + spy_returns).cumprod(),
                "TLT": 100.0 + pd.Series(range(360), index=dates) * 0.02,
            },
            index=dates,
        )
        config = StrategyConfig(
            name="stress_filter_test",
            strategy_type="quality_weighted_ensemble",
            lookbacks=(63, 126),
            signal_mode="long_cash",
            rebalance_frequency="D",
            use_asset_vol_scaling=False,
            use_portfolio_vol_target=False,
            use_market_stress_filter=True,
            stress_lookback=126,
            fast_vol_window=21,
            slow_vol_window=63,
            market_stress_vol_threshold=1.00,
            market_stress_deleverage=0.25,
            cost_rate=0.0,
        )

        result = run_backtest(prices, config)

        self.assertLess(result.leverage.iloc[-1], 1.0)


if __name__ == "__main__":
    unittest.main()
