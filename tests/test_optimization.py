import unittest
import numpy as np
from optimization import optimize


class OptimizationTests(unittest.TestCase):

    def setUp(self):
        self.mu = np.array([0.10, 0.20])
        self.cov = np.diag([0.04, 0.09])

    def test_equal_assets(self):
        w = optimize(
            [0.10, 0.10],
            np.diag([0.04, 0.04])
        )
        np.testing.assert_allclose(
            w, [0.5, 0.5], atol=1e-5
        )

    def test_minimum_variance(self):
        expected = np.array([9/13, 4/13])
        w = optimize(self.mu, self.cov)
        np.testing.assert_allclose(
            w, expected, atol=1e-5
        )

    def test_maximum_sharpe(self):
        rf = 0.05
        expected = np.linalg.solve(
            self.cov, self.mu - rf
        )
        expected /= expected.sum()

        w = optimize(
            self.mu, self.cov,
            kind="sharpe", rf=rf
        )

        np.testing.assert_allclose(
            w, expected, atol=1e-5
        )

    def test_target_return(self):
        w = optimize(
            self.mu, self.cov, target=0.15
        )
        np.testing.assert_allclose(
            w, [0.5, 0.5], atol=1e-6
        )
        self.assertAlmostEqual(w @ self.mu, 0.15)

    def test_infeasible_target(self):
        with self.assertRaises(ValueError):
            optimize(
                self.mu, self.cov, target=0.30
            )

    def test_invalid_covariance(self):
        with self.assertRaises(ValueError):
            optimize(
                self.mu,
                [[0.04, 0.20], [0.20, 0.09]]
            )

    def test_no_positive_excess_return(self):
        with self.assertRaises(ValueError):
            optimize(
                self.mu, self.cov,
                kind="sharpe", rf=0.25
            )

    def test_weight_constraints(self):
        w = optimize(self.mu, self.cov)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertTrue((w >= -1e-7).all())
        self.assertTrue((w <= 1 + 1e-7).all())

    def test_efficient_frontier(self):
        gmv = optimize(self.mu, self.cov)

        targets = np.linspace(
            gmv @ self.mu, self.mu.max(), 20
        )

        risks = []

        for target in targets:
            w = optimize(
                self.mu, self.cov, target=target
            )
            risks.append(w @ self.cov @ w)

        self.assertTrue(
            (np.diff(risks) >= -1e-8).all()
        )

    def test_equal_expected_returns(self):
        w = optimize(
            [0.15, 0.15],
            self.cov,
            target=0.15
        )

        np.testing.assert_allclose(
            w, [9/13, 4/13], atol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
