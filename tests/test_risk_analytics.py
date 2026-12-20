import unittest
import numpy as np
import pandas as pd

from risk_analytics import (
    historical_risk,
    risk_contribution,
    bootstrap_simulation
)


class RiskTests(unittest.TestCase):

    def test_constant_returns(self):
        r = np.full(12, 0.01)
        m = historical_risk(r)

        self.assertAlmostEqual(
            m["CAGR"], 1.01**12 - 1
        )
        self.assertAlmostEqual(
            m["annual_volatility"], 0
        )
        self.assertAlmostEqual(
            m["max_drawdown"], 0
        )

    def test_drawdown(self):
        m = historical_risk(
            [0.10, -0.20, 0.05]
        )
        self.assertAlmostEqual(
            m["max_drawdown"], -0.20
        )

    def test_expected_shortfall(self):
        m = historical_risk(
            [-0.30, -0.20, -0.10, 0.10],
            confidence=0.50
        )
        self.assertAlmostEqual(
            m["monthly_ES"], 0.25
        )

    def test_fractional_tail(self):
        m = historical_risk(
            [-0.30, -0.20, -0.10, 0.10],
            confidence=0.625
        )
        expected = (0.30 + 0.5 * 0.20) / 1.5

        self.assertAlmostEqual(
            m["monthly_ES"], expected
        )

    def test_es_above_var(self):
        m = historical_risk(
            np.linspace(-0.2, 0.2, 60)
        )
        self.assertGreaterEqual(
            m["monthly_ES"],
            m["monthly_VaR"]
        )

    def test_invalid_returns(self):
        for r in [
            [],
            [0.1],
            [0.1, np.nan],
            [0.1, np.inf],
            [0.1, -1.0]
        ]:
            with self.assertRaises(ValueError):
                historical_risk(r)

    def test_invalid_confidence(self):
        for c in [0, 1, -0.1, 1.1]:
            with self.assertRaises(ValueError):
                historical_risk(
                    [0.1, -0.1], confidence=c
                )

    def test_risk_contribution(self):
        x = pd.DataFrame({
            "A": [0.1, -0.1, 0.1, -0.1],
            "B": [0.1, 0.1, -0.1, -0.1]
        })
        w = pd.Series({"A": 0.5, "B": 0.5})

        c, ratio = risk_contribution(x, w)

        np.testing.assert_allclose(
            c.risk_share, [0.5, 0.5]
        )
        self.assertAlmostEqual(
            ratio, np.sqrt(2)
        )

    def test_weight_alignment(self):
        x = pd.DataFrame({
            "A": [0.1, -0.1, 0.2],
            "B": [0.2, 0.1, -0.1]
        })
        w = pd.Series({"A": 0.7, "B": 0.3})

        c1, _ = risk_contribution(x, w)
        c2, _ = risk_contribution(x, w[::-1])

        pd.testing.assert_frame_equal(c1, c2)

    def test_asset_mismatch(self):
        x = pd.DataFrame({
            "A": [0.1, -0.1],
            "B": [0.2, -0.2]
        })

        with self.assertRaises(ValueError):
            risk_contribution(
                x,
                pd.Series({"A": 0.5, "C": 0.5})
            )

    def test_bootstrap_constant_returns(self):
        t, s = bootstrap_simulation(
            [0.01, 0.01],
            simulations=100,
            horizon=12
        )

        np.testing.assert_allclose(
            t, 1.01**12 - 1
        )
        self.assertEqual(
            s["loss_probability"], 0
        )

    def test_bootstrap_reproducibility(self):
        r = [-0.05, 0.02, 0.10]

        a, _ = bootstrap_simulation(r, seed=42)
        b, _ = bootstrap_simulation(r, seed=42)

        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
