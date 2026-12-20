import pandas as pd
import numpy as np

from analysis import load, metrics, ROOT
from backtesting import walk_forward


def run_sensitivity():
    r, a = load()
    records = []

    for strategy in ["gmv", "equal", "money_market"]:
        for frequency in [1, 3, 6, 12]:
            for cost in [0, 5, 10, 25, 50, 100]:

                b = walk_forward(
                    r,
                    strategy=strategy,
                    min_train=24,
                    rebalance_every=frequency,
                    cost_bps=cost
                )

                gross = metrics(b.gross_return)
                net = metrics(b.net_return)

                records.append({
                    "strategy": strategy,
                    "rebalance_months": frequency,
                    "cost_bps": cost,
                    "gross_CAGR": gross["CAGR"],
                    "net_CAGR": net["CAGR"],
                    "annual_vol": net["annual_vol"],
                    "max_drawdown": net["max_drawdown"],
                    "total_turnover": b.turnover.sum(),
                    "final_wealth": b.wealth.iloc[-1],
                    "annual_cost_drag":
                        gross["CAGR"] - net["CAGR"]
                })

    result = pd.DataFrame(records)

    assert len(result) == 72

    assert np.isfinite(
        result.select_dtypes(include="number")
    ).all().all()

    assert (
        result.annual_cost_drag >= -1e-12
    ).all()

    for _, group in result.groupby(
        ["strategy", "rebalance_months"]
    ):
        group = group.sort_values("cost_bps")

        assert (
            group.net_CAGR.diff().dropna() <= 1e-12
        ).all()

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)

    result.to_csv(
        out / "backtest_sensitivity.csv",
        index=False
    )

    print("\n=== NET CAGR BY TRANSACTION COST ===")

    print(result.pivot(
        index=["strategy", "rebalance_months"],
        columns="cost_bps",
        values="net_CAGR"
    ).mul(100).round(3))

    print("\nScenarios:", len(result))
    print("SENSITIVITY VALIDATION: SUCCESS")

    return result


if __name__ == "__main__":
    run_sensitivity()
