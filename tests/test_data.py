from __future__ import annotations

import unittest

import pandas as pd

from risk_momentum.data import compute_simple_returns, make_demo_prices, validate_prices


class DataTests(unittest.TestCase):
    def test_compute_simple_returns(self) -> None:
        prices = pd.DataFrame(
            {"A": [100.0, 110.0, 121.0]},
            index=pd.date_range("2024-01-01", periods=3),
        )

        returns = compute_simple_returns(prices)

        self.assertTrue(pd.isna(returns.iloc[0, 0]))
        self.assertAlmostEqual(returns.iloc[1, 0], 0.10)
        self.assertAlmostEqual(returns.iloc[2, 0], 0.10)

    def test_demo_prices_are_positive_and_multi_asset(self) -> None:
        prices = make_demo_prices(start="2020-01-01", end="2020-12-31", tickers=("SPY", "TLT"))

        self.assertEqual(list(prices.columns), ["SPY", "TLT"])
        self.assertGreater(len(prices), 200)
        self.assertTrue((prices > 0).all().all())

    def test_validate_prices_reports_columns(self) -> None:
        prices = make_demo_prices(start="2020-01-01", end="2020-03-31", tickers=("SPY", "TLT"))

        diagnostics = validate_prices(prices)

        self.assertEqual(diagnostics["columns"], ["SPY", "TLT"])
        self.assertEqual(diagnostics["non_positive_prices_by_ticker"]["SPY"], 0)


if __name__ == "__main__":
    unittest.main()
