import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import load

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


class IntegrationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.returns, cls.assumptions = load()
        cls.weights = pd.read_csv(
            REPORTS / "weights.csv", index_col=0
        )
        cls.risk = pd.read_csv(
            REPORTS / "portfolio_risk_summary.csv"
        ).set_index("portfolio")
        cls.attribution = pd.read_csv(
            REPORTS / "risk_attribution.csv"
        )
        cls.simulations = pd.read_csv(
            REPORTS / "bootstrap_simulations.csv"
        )
        cls.stress = pd.read_csv(
            REPORTS / "stress_results.csv"
        )
        cls.sensitivity = pd.read_csv(
            REPORTS / "backtest_sensitivity.csv"
        )

    def test_portfolio_alignment(self):
        self.assertEqual(
            set(self.weights.columns),
            set(self.risk.index)
        )

    def test_asset_alignment(self):
        self.assertEqual(
            set(self.weights.index),
            set(self.returns.columns)
        )

    def test_weight_constraints(self):
        np.testing.assert_allclose(
            self.weights.sum(), 1, atol=1e-7
        )
        self.assertTrue(
            (self.weights >= -1e-7).all().all()
        )

    def test_risk_attribution(self):
        totals = self.attribution.groupby(
            "portfolio"
        ).risk_share.sum()

        np.testing.assert_allclose(
            totals, 1, atol=1e-7
        )

    def test_portfolio_volatility(self):
        for name, w in self.weights.items():
            r = self.returns[w.index] @ w
            expected = r.std(ddof=1) * np.sqrt(12)

            self.assertAlmostEqual(
                expected,
                self.risk.loc[name, "annual_volatility"],
                places=8
            )

    def test_bootstrap_dimensions(self):
        self.assertEqual(
            self.simulations.shape, (10000, 3)
        )
        self.assertEqual(
            set(self.simulations.columns),
            set(self.weights.columns)
        )

    def test_bootstrap_quantiles(self):
        for name in self.simulations:
            values = self.simulations[name]

            for key, q in [
                ("p05", .05),
                ("median", .50),
                ("p95", .95)
            ]:
                self.assertAlmostEqual(
                    values.quantile(q),
                    self.risk.loc[name, key],
                    places=8
                )

    def test_stress_calculation(self):
        scenarios = pd.read_csv(
            REPORTS / "stress_scenarios.csv",
            index_col=0
        )

        self.assertEqual(len(self.stress), 18)

        for row in self.stress.itertuples():
            w = self.weights[row.portfolio]
            shock = scenarios.loc[row.scenario, w.index]

            self.assertAlmostEqual(
                float(w @ shock),
                row.portfolio_return,
                places=8
            )

    def test_sensitivity_dimensions(self):
        self.assertEqual(len(self.sensitivity), 72)
        self.assertFalse(
            self.sensitivity.duplicated([
                "strategy",
                "rebalance_months",
                "cost_bps"
            ]).any()
        )

    def test_transaction_costs(self):
        for _, group in self.sensitivity.groupby(
            ["strategy", "rebalance_months"]
        ):
            group = group.sort_values("cost_bps")

            self.assertTrue(
                (group.net_CAGR.diff().dropna()
                 <= 1e-10).all()
            )

    def test_backtest_consistency(self):
        comparison = pd.read_csv(
            REPORTS / "backtest_comparison.csv",
            index_col=0
        )

        base = self.sensitivity[
            (self.sensitivity.cost_bps == 10) &
            (self.sensitivity.rebalance_months == 1)
        ].set_index("strategy")

        mapping = {
            "Expanding GMV": "gmv",
            "Equal weight": "equal",
            "Money market": "money_market"
        }

        for name, strategy in mapping.items():
            self.assertAlmostEqual(
                comparison.loc[name, "net_CAGR"],
                base.loc[strategy, "net_CAGR"],
                places=8
            )

    def test_finite_results(self):
        for table in [
            self.weights,
            self.risk,
            self.attribution,
            self.simulations,
            self.stress,
            self.sensitivity
        ]:
            numeric = table.select_dtypes(
                include="number"
            )
            self.assertTrue(
                np.isfinite(numeric).all().all()
            )


if __name__ == "__main__":
    unittest.main()
