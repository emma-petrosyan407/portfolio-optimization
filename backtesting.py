import numpy as np
import pandas as pd

from optimization import optimize


def walk_forward(
    returns,
    strategy="gmv",
    min_train=24,
    rebalance_every=1,
    cost_bps=10
):
    if strategy not in ("gmv", "equal", "money_market"):
        raise ValueError("Unknown strategy")

    if min_train < 2 or len(returns) <= min_train:
        raise ValueError("Insufficient observations")

    if rebalance_every < 1:
        raise ValueError("Invalid rebalance frequency")

    if not np.isfinite(cost_bps) or not 0 <= cost_bps < 5000:
        raise ValueError("Invalid transaction cost")

    if not returns.index.is_monotonic_increasing:
        raise ValueError("Dates must be sorted")

    if not returns.index.is_unique:
        raise ValueError("Duplicate dates")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Invalid returns")

    if (returns <= -1).any().any():
        raise ValueError("Returns must exceed -100%")

    n = returns.shape[1]

    if "MM" not in returns.columns:
        raise ValueError("Missing money market asset")

    rate = cost_bps / 10000
    weights = np.zeros(n)
    wealth = 1.0
    records = []

    for i in range(min_train, len(returns)):
        train = returns.iloc[:i]
        current = returns.iloc[i].to_numpy()

        rebalance = (
            (i - min_train) % rebalance_every == 0
        )

        turnover = 0.0

        if rebalance:
            if strategy == "gmv":
                target = optimize(
                    train.mean() * 12,
                    train.cov() * 12
                )

            elif strategy == "equal":
                target = np.ones(n) / n

            else:
                target = np.zeros(n)
                target[returns.columns.get_loc("MM")] = 1

            turnover = np.abs(target - weights).sum()
            weights = target.copy()

        cost = turnover * rate
        gross_return = float(weights @ current)

        net_return = (
            (1 - cost) * (1 + gross_return) - 1
        )

        wealth *= 1 + net_return

        records.append({
            "date": returns.index[i],
            "gross_return": gross_return,
            "net_return": net_return,
            "turnover": turnover,
            "transaction_cost": cost,
            "wealth": wealth,
            "rebalance": rebalance,
            "train_end": train.index[-1]
        })

        weights = (
            weights * (1 + current)
            / (1 + gross_return)
        )

    result = pd.DataFrame(records).set_index("date")

    if not (result["train_end"] < result.index).all():
        raise RuntimeError("Look-ahead bias detected")

    return result
