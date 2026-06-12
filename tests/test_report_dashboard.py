from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from risk_momentum.data import make_demo_prices
from risk_momentum.report import run_research_pipeline


class DashboardReportTests(unittest.TestCase):
    def test_pipeline_writes_dashboard_payload(self) -> None:
        prices = make_demo_prices(
            start="2020-01-01",
            end="2022-12-31",
            tickers=("SPY", "TLT", "GLD"),
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            paths = run_research_pipeline(
                prices=prices,
                output_dir=tmp_dir,
                data_label="unit_test_demo",
                synthetic=True,
                include_robustness=False,
            )
            dashboard_path = Path(paths["dashboard_data"])
            payload = json.loads(dashboard_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["meta"]["data_label"], "unit_test_demo")
        self.assertIn("dates", payload)
        self.assertIn("strategies", payload)
        self.assertIn("selected", payload)
        self.assertIn("risk_managed_multi_lookback_momentum", payload["strategies"])
        self.assertEqual(len(payload["dates"]), len(payload["selected"]["gross_exposure"]))
        self.assertIn("SPY", payload["selected"]["weights"])


if __name__ == "__main__":
    unittest.main()
