import unittest
import numpy as np
import pandas as pd

from backtesting import walk_forward


class BacktestingTests(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)

        self.r = pd.DataFrame(
            rng.normal(.01, .025, (48, 3)),
            columns=["MM", "EQ", "GOLD"],
            index=pd.date_range(
                "2022-01-31",
                periods=48,
                freq="ME"
            )
        )

    def test_period_length(self):
        b = walk_forward(self.r)
        self.assertEqual(len(b), 24)

    def test_no_lookahead_dates(self):
        b = walk_forward(self.r)
        self.assertTrue(
            (b.train_end < b.index).all()
        )

    def test_future_data_invariance(self):
        original = walk_forward(self.r)

        changed = self.r.copy()
        changed.iloc[36:] += .10

        modified = walk_forward(changed)

        pd.testing.assert_frame_equal(
            original.iloc[:12],
            modified.iloc[:12]
        )

    def test_zero_cost(self):
        b = walk_forward(self.r, cost_bps=0)

        np.testing.assert_allclose(
            b.gross_return,
            b.net_return,
            atol=1e-12
        )

    def test_cost_reduces_wealth(self):
        free = walk_forward(self.r, cost_bps=0)
        paid = walk_forward(self.r, cost_bps=10)

        self.assertLess(
            paid.wealth.iloc[-1],
            free.wealth.iloc[-1]
        )

    def test_initial_turnover(self):
        b = walk_forward(self.r)
        self.assertAlmostEqual(
            b.turnover.iloc[0], 1
        )

    def test_money_market_turnover(self):
        b = walk_forward(
            self.r,
            strategy="money_market"
        )

        self.assertAlmostEqual(
            b.turnover.sum(), 1
        )

    def test_money_market_returns(self):
        b = walk_forward(
            self.r,
            strategy="money_market",
            cost_bps=0
        )

        np.testing.assert_allclose(
            b.net_return,
            self.r.MM.iloc[24:]
        )

    def test_rebalance_frequency(self):
        b = walk_forward(
            self.r,
            rebalance_every=3
        )

        self.assertEqual(
            b.rebalance.sum(), 8
        )

        self.assertTrue(
            (b.loc[~b.rebalance, "turnover"] == 0).all()
        )

    def test_wealth_identity(self):
        b = walk_forward(self.r)

        np.testing.assert_allclose(
            b.wealth,
            (1 + b.net_return).cumprod()
        )

    def test_manual_rebalancing(self):
        r = pd.DataFrame(
            [[0, 0], [0, 0], [.50, 0], [0, 0]],
            columns=["MM", "EQ"],
            index=pd.date_range(
                "2024-01-31",
                periods=4,
                freq="ME"
            )
        )

        b = walk_forward(
            r,
            strategy="equal",
            min_train=2,
            cost_bps=10
        )

        self.assertAlmostEqual(
            b.gross_return.iloc[0], .25
        )

        self.assertAlmostEqual(
            b.turnover.iloc[1], .20
        )

        self.assertAlmostEqual(
            b.transaction_cost.iloc[1], .0002
        )

        self.assertAlmostEqual(
            b.wealth.iloc[-1],
            .999 * 1.25 * .9998
        )

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            walk_forward(self.r, cost_bps=-1)

        with self.assertRaises(ValueError):
            walk_forward(self.r, min_train=100)

        with self.assertRaises(ValueError):
            walk_forward(self.r, rebalance_every=0)

        with self.assertRaises(ValueError):
            walk_forward(self.r, strategy="unknown")

        with self.assertRaises(ValueError):
            walk_forward(self.r.iloc[::-1])


if __name__ == "__main__":
    unittest.main()
