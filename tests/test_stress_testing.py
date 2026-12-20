import unittest
import numpy as np
import pandas as pd

from stress_testing import (
    build_scenarios,
    evaluate_stress,
    ASSETS
)


class StressTests(unittest.TestCase):

    def setUp(self):
        self.w = pd.Series(
            [0.6, 0.4],
            index=["A", "B"]
        )

        self.s = pd.DataFrame(
            [[-0.2, -0.1]],
            index=["Crisis"],
            columns=["A", "B"]
        )

    def test_known_portfolio_loss(self):
        result, _ = evaluate_stress(self.w, self.s)

        self.assertAlmostEqual(
            result.iloc[0]["portfolio_return"],
            -0.16
        )

    def test_capital_remaining(self):
        result, _ = evaluate_stress(self.w, self.s)

        self.assertAlmostEqual(
            result.iloc[0]["capital_remaining"],
            0.84
        )

    def test_attribution(self):
        result, detail = evaluate_stress(
            self.w, self.s
        )

        self.assertAlmostEqual(
            detail.iloc[0]["A"], -0.12
        )

        self.assertAlmostEqual(
            detail.iloc[0]["B"], -0.04
        )

        np.testing.assert_allclose(
            detail.sum(axis=1),
            result["portfolio_return"]
        )

    def test_zero_shock(self):
        result, _ = evaluate_stress(
            self.w, self.s * 0
        )

        self.assertAlmostEqual(
            result.iloc[0]["portfolio_return"], 0
        )

    def test_total_loss(self):
        result, _ = evaluate_stress(
            self.w, self.s * 0 - 1
        )

        self.assertAlmostEqual(
            result.iloc[0]["capital_remaining"], 0
        )

    def test_positive_scenario(self):
        result, _ = evaluate_stress(
            self.w, self.s.abs()
        )

        self.assertAlmostEqual(
            result.iloc[0]["portfolio_return"],
            0.16
        )

    def test_asset_alignment(self):
        result, _ = evaluate_stress(
            self.w.iloc[::-1], self.s
        )

        self.assertAlmostEqual(
            result.iloc[0]["portfolio_return"],
            -0.16
        )

    def test_invalid_weight_sum(self):
        with self.assertRaises(ValueError):
            evaluate_stress(self.w * 2, self.s)

    def test_negative_weights(self):
        w = pd.Series(
            [1.2, -0.2],
            index=["A", "B"]
        )

        with self.assertRaises(ValueError):
            evaluate_stress(w, self.s)

    def test_asset_mismatch(self):
        with self.assertRaises(ValueError):
            evaluate_stress(
                self.w,
                self.s.rename(columns={"B": "C"})
            )

    def test_nonfinite_shock(self):
        with self.assertRaises(ValueError):
            evaluate_stress(
                self.w, self.s * np.nan
            )

    def test_invalid_loss(self):
        with self.assertRaises(ValueError):
            evaluate_stress(
                self.w, self.s * 0 - 1.1
            )

    def test_duplicate_assets(self):
        w = pd.Series(
            [0.6, 0.4],
            index=["A", "A"]
        )

        with self.assertRaises(ValueError):
            evaluate_stress(w, self.s)

    def test_scenario_structure(self):
        scenarios = build_scenarios()

        self.assertEqual(scenarios.shape, (6, 9))
        self.assertEqual(list(scenarios.columns), ASSETS)
        self.assertTrue(scenarios.index.is_unique)
        self.assertTrue(
            np.isfinite(scenarios.to_numpy()).all()
        )


if __name__ == "__main__":
    unittest.main()
