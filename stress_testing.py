from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

ASSETS = [
    "MM", "OFZ", "CORP", "INFL", "EQ",
    "GOLD", "SMID", "HY", "REAL_ESTATE"
]


def build_scenarios():
    scenarios = pd.DataFrame(
        [
            [0, .02, -.05, .01, -.30, .05, -.40, -.15, -.15],
            [0, -.15, -.12, -.08, -.15, -.05, -.20, -.10, -.20],
            [0, .03, -.20, 0, -.20, .08, -.30, -.35, -.15],
            [0, -.12, -.10, .05, -.10, .20, -.15, -.12, -.05],
            [0, 0, 0, 0, 0, -.20, 0, 0, 0],
            [0, -.15, -.20, -.08, -.35, -.10, -.45, -.30, -.25]
        ],
        index=[
            "Equity crash",
            "Rate shock",
            "Credit crisis",
            "Inflation shock",
            "Gold correction",
            "Combined crisis"
        ],
        columns=ASSETS
    )

    return scenarios


def evaluate_stress(weights, scenarios):

    if not weights.index.is_unique:
        raise ValueError("Duplicate assets in weights")

    if not scenarios.columns.is_unique:
        raise ValueError("Duplicate scenario assets")

    if not scenarios.index.is_unique:
        raise ValueError("Duplicate scenarios")

    if set(weights.index) != set(scenarios.columns):
        raise ValueError("Asset mismatch")

    weights = weights.reindex(scenarios.columns).astype(float)
    scenarios = scenarios.astype(float)

    if not np.isfinite(weights).all():
        raise ValueError("Invalid weights")

    if (weights < -1e-8).any():
        raise ValueError("Negative weights")

    if not np.isclose(weights.sum(), 1, atol=1e-7, rtol=0):
        raise ValueError("Weights must sum to one")

    if not np.isfinite(scenarios.to_numpy()).all():
        raise ValueError("Invalid scenario returns")

    if (scenarios < -1).any().any():
        raise ValueError("Invalid asset loss")

    contributions = scenarios.mul(weights, axis=1)
    portfolio_returns = contributions.sum(axis=1)

    summary = pd.DataFrame({
        "portfolio_return": portfolio_returns,
        "portfolio_loss": -portfolio_returns,
        "capital_remaining": 1 + portfolio_returns
    })

    return summary, contributions


def run_stress():

    weights = pd.read_csv(
        ROOT / "reports/weights.csv",
        index_col=0
    )

    scenarios = build_scenarios()

    summaries = []
    details = []

    for portfolio in weights.columns:

        summary, contributions = evaluate_stress(
            weights[portfolio], scenarios
        )

        summary["portfolio"] = portfolio
        summary.index.name = "scenario"
        summaries.append(summary.reset_index())

        contributions["portfolio"] = portfolio
        contributions.index.name = "scenario"
        details.append(contributions.reset_index())

    results = pd.concat(summaries, ignore_index=True)
    attribution = pd.concat(details, ignore_index=True)

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)

    scenarios.to_csv(out / "stress_scenarios.csv")
    results.to_csv(out / "stress_results.csv", index=False)
    attribution.to_csv(
        out / "stress_attribution.csv", index=False
    )

    assert len(results) == len(scenarios) * len(weights.columns)

    assert np.allclose(
        attribution[ASSETS].sum(axis=1),
        results["portfolio_return"]
    )

    print("=== PORTFOLIO STRESS RETURNS (%) ===")

    print(
        results.pivot(
            index="scenario",
            columns="portfolio",
            values="portfolio_return"
        ).mul(100).round(2).to_string()
    )

    print("\n=== WORST SCENARIO BY PORTFOLIO ===")

    worst = results.loc[
        results.groupby("portfolio")[
            "portfolio_return"
        ].idxmin()
    ]

    print(worst.to_string(index=False))

    print("\nScenarios:", len(scenarios))
    print("Portfolio-scenario combinations:", len(results))
    print("STRESS TESTING INITIAL VALIDATION: SUCCESS")

    return results, attribution


if __name__ == "__main__":
    run_stress()
