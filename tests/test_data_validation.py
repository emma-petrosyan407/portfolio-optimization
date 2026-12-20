import unittest
import numpy as np
import pandas as pd
from data_validation import ASSETS, validate

class DataTests(unittest.TestCase):

    def setUp(self):
        self.p = pd.DataFrame(
            np.tile(100 * 1.01 ** np.arange(30)[:, None], (1, 9)),
            index=pd.date_range(
                '2020-01-31',
                periods=30,
                freq=pd.offsets.MonthEnd()
            ),
            columns=ASSETS
        )
        self.a = pd.DataFrame(
            {'expected_return': .12, 'case_weight': 1/9},
            index=ASSETS
        )

    def test_returns(self):
        r, a = validate(self.p, self.a)
        self.assertEqual(len(r), 29)
        np.testing.assert_allclose(r, .01)

    def test_order(self):
        r, a = validate(
            self.p.iloc[:, ::-1],
            self.a.iloc[::-1]
        )
        self.assertEqual(tuple(r.columns), ASSETS)
        self.assertEqual(tuple(a.index), ASSETS)

    def test_missing_month(self):
        with self.assertRaises(ValueError):
            validate(self.p.drop(self.p.index[5]), self.a)

    def test_duplicate_date(self):
        with self.assertRaises(ValueError):
            validate(
                pd.concat([self.p, self.p.iloc[[-1]]]),
                self.a
            )

    def test_invalid_levels(self):
        for v in [0, -1, np.nan, np.inf]:
            with self.subTest(v=v):
                p = self.p.copy()
                p.iloc[0, 0] = v
                with self.assertRaises(ValueError):
                    validate(p, self.a)

    def test_weights(self):
        for v in [-.1, .5, np.nan, np.inf]:
            with self.subTest(v=v):
                a = self.a.copy()
                a.iloc[0, 1] = v
                with self.assertRaises(ValueError):
                    validate(self.p, a)

    def test_asset_mismatch(self):
        with self.assertRaises(ValueError):
            validate(
                self.p.rename(columns={'MM': 'OTHER'}),
                self.a
            )

    def test_duplicate_asset(self):
        with self.assertRaises(ValueError):
            validate(
                self.p.rename(columns={'MM': 'EQ'}),
                self.a
            )

    def test_nonfinite_expected_return(self):
        self.a.iloc[0, 0] = np.inf
        with self.assertRaises(ValueError):
            validate(self.p, self.a)

if __name__ == '__main__':
    unittest.main()
