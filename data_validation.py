"""Validate monthly asset levels and portfolio assumptions."""
from pathlib import Path
import numpy as np
import pandas as pd

ASSETS = (
    'MM', 'OFZ', 'CORP', 'INFL', 'EQ',
    'GOLD', 'SMID', 'HY', 'REAL_ESTATE'
)

def validate(levels, assumptions):
    p, a = levels.copy(), assumptions.copy()

    if (
        not isinstance(p.index, pd.DatetimeIndex)
        or p.index.hasnans
        or not p.index.is_unique
        or not p.index.is_monotonic_increasing
    ):
        raise ValueError('Invalid dates')

    if (
        len(p) < 26
        or not p.index.is_month_end.all()
        or not p.index.to_period('M').equals(
            pd.period_range(
                p.index[0], periods=len(p), freq='M'
            )
        )
    ):
        raise ValueError('Invalid monthly history')

    if (
        not p.columns.is_unique
        or not a.index.is_unique
        or set(p.columns) != set(ASSETS)
        or set(a.index) != set(ASSETS)
    ):
        raise ValueError('Invalid asset labels')

    if not {'expected_return', 'case_weight'}.issubset(a.columns):
        raise ValueError('Missing assumption columns')

    p = p.loc[:, list(ASSETS)].apply(
        pd.to_numeric, errors='raise'
    )
    a = a.loc[list(ASSETS)].copy()

    for col in ('expected_return', 'case_weight'):
        a[col] = pd.to_numeric(a[col], errors='raise')

    if not np.isfinite(p.to_numpy()).all() or (p <= 0).any().any():
        raise ValueError('Invalid asset levels')

    if not np.isfinite(
        a[['expected_return', 'case_weight']].to_numpy()
    ).all():
        raise ValueError('Invalid assumptions')

    w = a.case_weight

    if (
        (w < 0).any()
        or (w > 1).any()
        or not np.isclose(w.sum(), 1, atol=1e-8, rtol=0)
    ):
        raise ValueError('Invalid portfolio weights')

    r = p.pct_change(fill_method=None).iloc[1:]

    if not np.isfinite(r.to_numpy()).all() or (r <= -1).any().any():
        raise ValueError('Invalid returns')

    return r, a

def load_validated(root):
    root = Path(root)
    p = pd.read_csv(
        root / 'data/levels.csv',
        index_col='date',
        parse_dates=True
    )
    a = pd.read_csv(
        root / 'data/assumptions.csv',
        index_col='asset'
    )
    return validate(p, a)
