from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
data = root / "data"
data.mkdir(exist_ok=True)

rng = np.random.default_rng(42)

assets = [
    "MM", "OFZ", "CORP", "INFL", "EQ",
    "GOLD", "SMID", "HY", "REAL_ESTATE"
]

mu = np.array([
    .14, .12, .15, .11, .18,
    .13, .20, .17, .12
])

vol = np.array([
    .015, .12, .08, .10, .25,
    .24, .32, .16, .15
])

weights = [
    .15, .20, .20, .10, .10,
    .10, .03, .07, .05
]

common = rng.normal(size=(60, 1))
individual = rng.normal(size=(60, 9))

returns = mu / 12 + vol / np.sqrt(12) * (
    .4 * common + np.sqrt(.84) * individual
)

levels = np.vstack([
    np.ones(9) * 100,
    100 * np.cumprod(1 + returns, axis=0)
])

df = pd.DataFrame(
    levels,
    columns=assets,
    index=pd.date_range(
        "2021-11-30", periods=61, freq="ME"
    )
)

df.index.name = "date"
df.to_csv(data / "levels.csv")

pd.DataFrame({
    "asset": assets,
    "expected_return": mu,
    "case_weight": weights
}).to_csv(data / "assumptions.csv", index=False)

assert np.isclose(sum(weights), 1)
assert (df > 0).all().all()

print("SYNTHETIC DEMO DATA: SUCCESS")
