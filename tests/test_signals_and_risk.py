from __future__ import annotations

import unittest

import pandas as pd

from risk_momentum.risk import (
    apply_correlation_penalty,
    compute_portfolio_leverage,
    compute_turnover,
    normalize_by_gross_exposure,
    scale_by_inverse_volatility,
)
from risk_momentum.signals import (
    apply_rebalance,
    compute_binary_signal,
    compute_defensive_rotation_signal,
    compute_momentum,
    compute_quality_weighted_ensemble_signal,
    compute_risk_adjusted_momentum_signal,
    get_rebalance_dates,
    keep_top_n_signals,
)


class SignalAndRiskTests(unittest.TestCase):
    def test_momentum_and_long_cash_signal(self) -> None:
        prices = pd.DataFrame(
            {"A": [100.0, 105.0, 102.0, 110.0]},
            index=pd.date_range("2024-01-01", periods=4),
        )

        momentum = compute_momentum(prices, lookback=1)
        signal = compute_binary_signal(momentum, mode="long_cash")

        self.assertTrue(pd.isna(momentum.iloc[0, 0]))
        self.assertEqual(signal.iloc[0, 0], 0.0)
        self.assertEqual(signal.iloc[1, 0], 1.0)
        self.assertEqual(signal.iloc[2, 0], 0.0)

    def test_rebalance_dates_use_last_available_date(self) -> None:
        index = pd.bdate_range("2024-01-01", "2024-02-10")

        dates = get_rebalance_dates(index, "M")

        self.assertEqual(dates[0], pd.Timestamp("2024-01-31"))

    def test_apply_rebalance_holds_weights_between_rebalances(self) -> None:
        index = pd.bdate_range("2024-01-01", "2024-02-05")
        weights = pd.DataFrame({"A": 1.0}, index=index)

        rebalanced = apply_rebalance(weights, "M")

        self.assertEqual(rebalanced.loc["2024-01-02", "A"], 0.0)
        self.assertEqual(rebalanced.loc["2024-02-01", "A"], 1.0)

    def test_inverse_volatility_scaling_clips_weights(self) -> None:
        signal = pd.DataFrame({"A": [1.0], "B": [-1.0]})
        vol = pd.DataFrame({"A": [0.01], "B": [0.02]})

        weights = scale_by_inverse_volatility(signal, vol, target_vol=0.10, max_weight=2.0)

        self.assertEqual(weights.loc[0, "A"], 2.0)
        self.assertEqual(weights.loc[0, "B"], -2.0)

    def test_normalize_by_gross_exposure(self) -> None:
        weights = pd.DataFrame({"A": [2.0], "B": [-1.0]})

        normalized = normalize_by_gross_exposure(weights)

        self.assertAlmostEqual(normalized.abs().sum(axis=1).iloc[0], 1.0)

    def test_leverage_is_shifted_and_clipped(self) -> None:
        returns = pd.Series([0.01, -0.01] * 40, index=pd.date_range("2024-01-01", periods=80))

        leverage = compute_portfolio_leverage(
            returns,
            target_vol=0.10,
            window=20,
            max_leverage=1.5,
        )

        self.assertEqual(leverage.iloc[0], 1.0)
        self.assertLessEqual(leverage.max(), 1.5)

    def test_turnover_from_zero_initial_weights(self) -> None:
        weights = pd.DataFrame(
            {"A": [0.5, 0.25], "B": [0.5, -0.25]},
            index=pd.date_range("2024-01-01", periods=2),
        )

        turnover = compute_turnover(weights)

        self.assertAlmostEqual(turnover.iloc[0], 1.0)
        self.assertAlmostEqual(turnover.iloc[1], 1.0)

    def test_keep_top_n_signals_filters_weaker_trends(self) -> None:
        signal = pd.DataFrame({"A": [0.9], "B": [0.2], "C": [0.5], "D": [0.0]})

        filtered = keep_top_n_signals(signal, top_n=2)

        self.assertEqual(filtered.loc[0, "A"], 0.9)
        self.assertEqual(filtered.loc[0, "C"], 0.5)
        self.assertEqual(filtered.loc[0, "B"], 0.0)

    def test_risk_adjusted_signal_uses_magnitude_not_just_direction(self) -> None:
        index = pd.bdate_range("2024-01-01", periods=160)
        noise = pd.Series([0.001, -0.001] * 80, index=index)
        synthetic_returns = pd.DataFrame(
            {
                "STRONG": 0.0020 + noise,
                "WEAK": 0.0002 + noise,
            },
            index=index,
        )
        prices = 100.0 * (1.0 + synthetic_returns).cumprod()
        returns = prices.pct_change(fill_method=None).fillna(0.0)

        signal = compute_risk_adjusted_momentum_signal(
            prices=prices,
            returns=returns,
            lookbacks=(63,),
            vol_window=21,
            clip=100.0,
        )

        self.assertGreater(signal["STRONG"].iloc[-1], signal["WEAK"].iloc[-1])

    def test_defensive_rotation_moves_to_defensive_sleeve_when_risk_trend_is_negative(self) -> None:
        index = pd.bdate_range("2024-01-01", periods=180)
        prices = pd.DataFrame(
            {
                "SPY": 200.0 - pd.Series(range(180), index=index) * 0.25,
                "HYG": 100.0 - pd.Series(range(180), index=index) * 0.10,
                "TLT": 80.0 + pd.Series(range(180), index=index) * 0.20,
                "GLD": 90.0 + pd.Series(range(180), index=index) * 0.15,
            },
            index=index,
        )
        returns = prices.pct_change(fill_method=None).fillna(0.0)

        signal = compute_defensive_rotation_signal(
            prices=prices,
            returns=returns,
            lookbacks=(63,),
            vol_window=21,
            risk_assets=("SPY", "HYG"),
            defensive_assets=("TLT", "GLD"),
            top_n=1,
        )

        self.assertEqual(signal["SPY"].iloc[-1], 0.0)
        self.assertEqual(signal["HYG"].iloc[-1], 0.0)
        self.assertGreater(signal[["TLT", "GLD"]].iloc[-1].sum(), 0.0)

    def test_quality_weighted_signal_downweights_weak_confirmed_trends(self) -> None:
        index = pd.bdate_range("2024-01-01", periods=220)
        alternating_noise = pd.Series([0.001, -0.001] * 110, index=index)
        returns = pd.DataFrame(
            {
                "STRONG": 0.0020 + alternating_noise,
                "WEAK": 0.0003 + alternating_noise,
            },
            index=index,
        )
        prices = 100.0 * (1.0 + returns).cumprod()

        signal = compute_quality_weighted_ensemble_signal(
            prices=prices,
            returns=returns,
            lookbacks=(63, 126),
            vol_window=21,
            clip=100.0,
        )

        self.assertGreater(signal["STRONG"].iloc[-1], signal["WEAK"].iloc[-1])

    def test_correlation_penalty_reduces_redundant_active_weights(self) -> None:
        index = pd.bdate_range("2024-01-01", periods=140)
        base = pd.Series([0.01, -0.005] * 70, index=index)
        returns = pd.DataFrame(
            {
                "A": base,
                "B": base * 0.95,
                "C": pd.Series([0.002, -0.001] * 70, index=index),
            },
            index=index,
        )
        weights = pd.DataFrame(0.0, index=index, columns=["A", "B", "C"])
        weights.loc[index[-1], ["A", "B", "C"]] = [1.0, 1.0, 1.0]

        penalized = apply_correlation_penalty(weights, returns, window=63, strength=1.0)

        self.assertLess(penalized.loc[index[-1], "A"], weights.loc[index[-1], "A"])
        self.assertLess(penalized.loc[index[-1], "B"], weights.loc[index[-1], "B"])


if __name__ == "__main__":
    unittest.main()
