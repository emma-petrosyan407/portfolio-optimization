import numpy as np
from scipy.optimize import minimize

# Assumed annual risk-free rate, not a live market rate.
RF = 0.1406
TOL = 1e-7


def optimize(mu, cov, kind="min", target=None, rf=RF):
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)

    if mu.ndim != 1 or len(mu) == 0:
        raise ValueError("Invalid expected returns")

    n = len(mu)

    if cov.shape != (n, n):
        raise ValueError("Invalid covariance dimensions")

    if not np.isfinite(mu).all():
        raise ValueError("Nonfinite expected returns")

    if not np.isfinite(cov).all():
        raise ValueError("Nonfinite covariance")

    if not np.isfinite(rf):
        raise ValueError("Invalid risk-free rate")

    if not np.allclose(cov, cov.T, atol=1e-10):
        raise ValueError("Covariance must be symmetric")

    if np.linalg.eigvalsh(cov).min() < -1e-10:
        raise ValueError("Covariance must be PSD")

    if kind not in ("min", "sharpe"):
        raise ValueError("Unknown optimization objective")

    if kind == "sharpe":
        if np.linalg.eigvalsh(cov).min() <= 1e-12:
            raise ValueError("Sharpe requires positive definite covariance")

        if mu.max() <= rf:
            raise ValueError("No positive expected excess return")

    def variance(w):
        return float(w @ cov @ w)

    def negative_sharpe(w):
        return -(w @ mu - rf) / np.sqrt(
            max(variance(w), 1e-15)
        )

    objective = (
        variance if kind == "min"
        else negative_sharpe
    )

    def variance_gradient(w):
        return 2 * cov @ w

    def sharpe_gradient(w):
        v = max(variance(w), 1e-15)
        excess = w @ mu - rf
        return (
            -mu / np.sqrt(v)
            + excess * (cov @ w) / v**1.5
        )

    gradient = (
        variance_gradient if kind == "min"
        else sharpe_gradient
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda w: w.sum() - 1,
            "jac": lambda w: np.ones(n)
        }
    ]

    x0 = np.ones(n) / n

    if target is not None:
        target = float(target)

        if not np.isfinite(target):
            raise ValueError("Invalid target")

        low, high = mu.min(), mu.max()

        if target < low - TOL or target > high + TOL:
            raise ValueError("Infeasible target return")

        if high - low > 1e-12:
            alpha = np.clip(
                (target - low) / (high - low), 0, 1
            )

            x0 = np.zeros(n)
            x0[np.argmin(mu)] = 1 - alpha
            x0[np.argmax(mu)] += alpha

            constraints.append({
                "type": "eq",
                "fun": lambda w: w @ mu - target,
                "jac": lambda w: mu
            })

    result = minimize(
        objective,
        x0,
        jac=gradient,
        bounds=[(0, 1)] * n,
        constraints=constraints,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 1000}
    )

    w = result.x

    if not result.success:
        raise RuntimeError(result.message)

    if not np.isfinite(w).all():
        raise RuntimeError("Nonfinite weights")

    if abs(w.sum() - 1) > TOL:
        raise RuntimeError("Invalid weight sum")

    if w.min() < -TOL or w.max() > 1 + TOL:
        raise RuntimeError("Weight bounds violated")

    if target is not None:
        if abs(w @ mu - target) > TOL:
            raise RuntimeError("Target return violated")

    return w
