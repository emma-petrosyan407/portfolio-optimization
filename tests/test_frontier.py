import unittest
import numpy as np

from analysis import load
from optimization import optimize


class FrontierTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        r, a = load()
        assets = r.columns.drop("MM")

        cls.mu = a.loc[assets, "expected_return"].to_numpy()
        cls.cov = (r[assets].cov() * 12).to_numpy()

        cls.gmv = optimize(cls.mu, cls.cov)

        cls.targets = np.linspace(
            cls.gmv @ cls.mu,
            cls.mu.max(),
            30
        )

        cls.weights = np.array([
            optimize(cls.mu, cls.cov, target=t)
            for t in cls.targets
        ])

        cls.risks = np.sqrt(
            np.einsum(
                "ij,jk,ik->i",
                cls.weights,
                cls.cov,
                cls.weights
            )
        )

    def test_frontier_points(self):
        self.assertEqual(len(self.weights), 30)
        self.assertTrue(np.isfinite(self.weights).all())

    def test_budget_constraint(self):
        np.testing.assert_allclose(
            self.weights.sum(axis=1),
            1,
            atol=1e-7
        )

    def test_long_only(self):
        self.assertTrue((self.weights >= -1e-7).all())
        self.assertTrue((self.weights <= 1 + 1e-7).all())

    def test_target_returns(self):
        np.testing.assert_allclose(
            self.weights @ self.mu,
            self.targets,
            atol=1e-7,
            rtol=0
        )

    def test_monotonic_risk(self):
        self.assertTrue(
            (np.diff(self.risks) >= -1e-7).all()
        )

    def test_gmv_endpoint(self):
        expected = np.sqrt(
            self.gmv @ self.cov @ self.gmv
        )

        self.assertAlmostEqual(
            self.risks[0],
            expected,
            places=6
        )

    def test_maximum_return_endpoint(self):
        self.assertAlmostEqual(
            self.weights[-1] @ self.mu,
            self.mu.max(),
            places=7
        )


if __name__ == "__main__":
    unittest.main()
