import numpy as np
import pandas as pd


def validate_returns(returns):
    r = np.asarray(returns, dtype=float)

    if r.ndim != 1 or len(r) < 2:
        raise ValueError("Insufficient return observations")

    if not np.isfinite(r).all():
        raise ValueError("Nonfinite returns")

    if (r <= -1).any():
        raise ValueError("Invalid simple returns")

    return r


def historical_risk(returns, confidence=0.95):
    r = validate_returns(returns)

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level")

    losses = np.sort(-r)[::-1]

    var = np.quantile(
        losses, confidence
    )

    tail_mass = len(r) * (1 - confidence)
    k = int(np.floor(tail_mass))
    fraction = tail_mass - k

    tail_sum = losses[:k].sum()

    if fraction > 0:
        tail_sum += fraction * losses[k]

    es = tail_sum / tail_mass

    wealth = np.r_[1.0, np.cumprod(1 + r)]
    peaks = np.maximum.accumulate(wealth)
    drawdown = wealth / peaks - 1

    return {
        "observations": len(r),
        "CAGR": wealth[-1] ** (12 / len(r)) - 1,
        "annual_volatility": r.std(ddof=1) * np.sqrt(12),
        "monthly_VaR": var,
        "monthly_ES": es,
        "max_drawdown": drawdown.min(),
        "loss_frequency": np.mean(r < 0),
        "worst_month": r.min(),
        "best_month": r.max()
    }


def risk_contribution(returns, weights):
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("Expected DataFrame")

    if not returns.columns.is_unique:
        raise ValueError("Duplicate assets")

    if not isinstance(weights, pd.Series):
        raise TypeError("Expected labeled weights")

    if not weights.index.is_unique:
        raise ValueError("Duplicate weight labels")

    if set(weights.index) != set(returns.columns):
        raise ValueError("Asset mismatch")

    x = returns.to_numpy(dtype=float)
    w = weights.reindex(returns.columns).to_numpy(dtype=float)

    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Invalid return observations")

    if (x <= -1).any():
        raise ValueError("Invalid asset returns")

    if not np.isfinite(w).all():
        raise ValueError("Invalid weights")

    if (w < -1e-8).any() or not np.isclose(w.sum(), 1):
        raise ValueError("Invalid portfolio weights")

    cov = returns.cov().to_numpy() * 12

    portfolio_vol = np.sqrt(w @ cov @ w)

    if portfolio_vol <= 1e-12:
        raise ValueError("Zero portfolio volatility")

    marginal = cov @ w / portfolio_vol
    component = w * marginal
    contribution = component / portfolio_vol

    asset_vol = np.sqrt(np.diag(cov))

    result = pd.DataFrame({
        "weight": w,
        "asset_volatility": asset_vol,
        "marginal_risk": marginal,
        "component_risk": component,
        "risk_share": contribution
    }, index=returns.columns)

    assert np.isclose(
        component.sum(), portfolio_vol
    )

    assert np.isclose(
        contribution.sum(), 1
    )

    diversification_ratio = (
        w @ asset_vol / portfolio_vol
    )

    return result, diversification_ratio


def bootstrap_simulation(
    returns,
    simulations=10000,
    horizon=12,
    seed=42
):
    r = validate_returns(returns)

    if simulations < 1 or horizon < 1:
        raise ValueError("Invalid simulation parameters")

    rng = np.random.default_rng(seed)

    draws = rng.choice(
        r,
        size=(simulations, horizon),
        replace=True
    )

    terminal = np.prod(1 + draws, axis=1) - 1

    summary = {
        "p05": np.quantile(terminal, 0.05),
        "median": np.median(terminal),
        "p95": np.quantile(terminal, 0.95),
        "mean": terminal.mean(),
        "loss_probability": np.mean(terminal < 0),
        "probability_loss_over_10pct": np.mean(
            terminal < -0.10
        )
    }

    return terminal, summary
