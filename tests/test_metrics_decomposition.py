from __future__ import annotations

import unittest

import pandas as pd

from risk_momentum.decomposition import average_pairwise_correlation, run_factor_regression, run_pca
from risk_momentum.metrics import (
    annualized_return,
    drawdown_series,
    equity_curve,
    max_drawdown,
    sharpe_ratio,
)


class MetricsAndDecompositionTests(unittest.TestCase):
    def test_equity_and_drawdown(self) -> None:
        returns = pd.Series([0.10, -0.10, 0.05], index=pd.date_range("2024-01-01", periods=3))

        curve = equity_curve(returns)
        drawdowns = drawdown_series(curve)

        self.assertAlmostEqual(curve.iloc[0], 1.10)
        self.assertAlmostEqual(drawdowns.iloc[1], -0.10)
        self.assertAlmostEqual(max_drawdown(returns), -0.10)

    def test_sharpe_and_annualized_return_are_finite(self) -> None:
        returns = pd.Series([0.01, -0.002, 0.004, 0.003] * 20)

        self.assertTrue(pd.notna(sharpe_ratio(returns)))
        self.assertTrue(pd.notna(annualized_return(returns)))

    def test_pca_outputs_expected_shapes(self) -> None:
        returns = pd.DataFrame(
            {
                "A": [0.01, 0.02, -0.01, 0.00, 0.03],
                "B": [0.02, 0.01, -0.02, 0.01, 0.04],
                "C": [-0.01, 0.00, 0.01, -0.02, 0.00],
            },
            index=pd.date_range("2024-01-01", periods=5),
        )

        pca = run_pca(returns, n_components=2)

        self.assertEqual(pca.loadings.shape, (2, 3))
        self.assertEqual(pca.factor_returns.shape, (5, 2))

    def test_factor_regression_recovers_linear_relationship(self) -> None:
        index = pd.date_range("2024-01-01", periods=20)
        factor = pd.Series([i / 1000 for i in range(20)], index=index, name="SPY")
        strategy = 0.001 + 2.0 * factor

        result = run_factor_regression(strategy, factor.to_frame())

        self.assertAlmostEqual(result.coefficients["alpha"], 0.001)
        self.assertAlmostEqual(result.coefficients["SPY"], 2.0)
        self.assertAlmostEqual(result.r_squared, 1.0)

    def test_average_pairwise_correlation(self) -> None:
        returns = pd.DataFrame(
            {"A": [0.01, 0.02, 0.03, 0.04], "B": [0.02, 0.04, 0.06, 0.08]},
            index=pd.date_range("2024-01-01", periods=4),
        )

        rolling_corr = average_pairwise_correlation(returns, window=3)

        self.assertAlmostEqual(rolling_corr.iloc[-1], 1.0)


if __name__ == "__main__":
    unittest.main()
