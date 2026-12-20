import numpy as np
import pandas as pd

from analysis import run, load, ROOT
from risk_analytics import (
    historical_risk,
    risk_contribution,
    bootstrap_simulation
)
from stress_testing import run_stress
from backtest_sensitivity import run_sensitivity


def main():
    tables = run()
    returns, assumptions = load()
    weights = tables["weights"]

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)

    risk_records = []
    attribution = []
    simulations = {}

    for name in weights.columns:
        w = weights[name]
        r = returns[w.index] @ w

        risk = historical_risk(r)

        contribution, diversification = (
            risk_contribution(returns, w)
        )

        terminal, simulation = bootstrap_simulation(
            r,
            simulations=10000,
            horizon=12,
            seed=42
        )

        risk_records.append({
            "portfolio": name,
            **risk,
            "diversification_ratio": diversification,
            **simulation
        })

        contribution.index.name = "asset"
        contribution["portfolio"] = name

        attribution.append(
            contribution.reset_index()
        )

        simulations[name] = terminal

    risk_table = pd.DataFrame(risk_records)
    attribution_table = pd.concat(
        attribution, ignore_index=True
    )

    simulation_table = pd.DataFrame(simulations)

    risk_table.to_csv(
        out / "portfolio_risk_summary.csv",
        index=False
    )

    attribution_table.to_csv(
        out / "risk_attribution.csv",
        index=False
    )

    simulation_table.to_csv(
        out / "bootstrap_simulations.csv",
        index=False
    )

    stress, stress_attribution = run_stress()
    sensitivity = run_sensitivity()

    assert len(risk_table) == 3
    assert len(attribution_table) == 27
    assert simulation_table.shape == (10000, 3)
    assert len(stress) == 18
    assert len(sensitivity) == 72

    assert np.isfinite(
        risk_table.select_dtypes(include="number")
    ).all().all()

    assert np.allclose(
        attribution_table.groupby(
            "portfolio"
        ).risk_share.sum(),
        1
    )

    print("\n=== INTEGRATED PIPELINE ===")
    print("Portfolios:", len(risk_table))
    print("Risk attribution rows:", len(attribution_table))
    print("Bootstrap outcomes:", simulation_table.size)
    print("Stress combinations:", len(stress))
    print("Sensitivity scenarios:", len(sensitivity))
    print("INTEGRATED PIPELINE: SUCCESS")


if __name__ == "__main__":
    main()
