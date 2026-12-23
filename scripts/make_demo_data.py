"""Generate a small SYNTHETIC telecom dataset for the public demo.
Every distribution here is invented; nothing is derived from the course data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# add_features() and the app need these columns, so the script checks they exist at the end.
REQUIRED = ["Customer_ID", "churn", "months", "eqpdays", "hnd_price", "uniqsubs",
            "rev_Mean", "mou_Mean", "change_mou", "change_rev",
            "avg3mou", "avg6mou", "avg3qty", "avg6qty", "avg3rev", "avg6rev",
            "drop_blk_Mean", "attempt_Mean", "complete_Mean", "custcare_Mean", "ovrrev_Mean"]

def make(n: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"Customer_ID": np.arange(9_000_001, 9_000_001 + n)})   # cannot clash with real IDs
    d["months"] = rng.integers(1, 60, n)
    d["eqpdays"] = rng.gamma(3, 120, n).astype(int)
    d["hnd_price"] = rng.choice([9.99, 29.99, 79.99, 149.99, 199.99], n)
    d["uniqsubs"] = rng.integers(1, 5, n)
    d["rev_Mean"] = rng.gamma(4, 15, n)
    d["mou_Mean"] = rng.gamma(3, 150, n)

    # Long-window values are centered near the existing overall averages.
    d["avg6mou"] = d["mou_Mean"] * np.exp(rng.normal(0, 0.08, n))
    d["avg3mou"] = d["avg6mou"] * np.exp(rng.normal(0, 0.3, n))

    d["avg6qty"] = rng.gamma(shape=3, scale=20, size=n)
    d["avg3qty"] = d["avg6qty"] * np.exp(rng.normal(0, 0.3, n))

    d["avg6rev"] = d["rev_Mean"] * np.exp(rng.normal(0, 0.08, n))
    d["avg3rev"] = d["avg6rev"] * np.exp(rng.normal(0, 0.3, n))

    # Change from the six-month average to the three-month average, in percent.
    d["change_mou"] = (d["avg3mou"] / d["avg6mou"] - 1) * 100
    d["change_rev"] = (d["avg3rev"] / d["avg6rev"] - 1) * 100

    d["attempt_Mean"] = rng.gamma(shape=2, scale=20, size=n)
    completion_rate = rng.uniform(0.8, 1.0, n)
    d["complete_Mean"] = d["attempt_Mean"] * completion_rate
    d["drop_blk_Mean"] = d["attempt_Mean"] - d["complete_Mean"]

    d["custcare_Mean"] = np.where(
        rng.random(n) < 0.8,
        0,
        rng.integers(1, 4, size=n),
    )
    d["ovrrev_Mean"] = np.where(
        rng.random(n) < 0.85,
        0,
        rng.gamma(shape=2, scale=5, size=n),
    )

    # Around 2% have deliberately missing fields.
    miss = rng.random(n) < 0.02
    d.loc[miss, ["change_mou", "change_rev", "rev_Mean"]] = np.nan

    # Fictional churn mechanism: these weights are illustrative, not factual.
    usage_ratio = d["avg3mou"] / d["avg6mou"]
    score = (
        0.9 * (d["eqpdays"].to_numpy() > 300)
        + 1.2 * (usage_ratio.to_numpy() < 0.8)
        + 0.5 * d["months"].between(12, 18).to_numpy()
        + 0.4 * (d["custcare_Mean"].to_numpy() > 0)
        + 1.5 * miss
        + rng.normal(0, 1, n)
    )

    # Choose an intercept so the average churn probability is about 50%.
    low, high = score.min() - 20, score.max() + 20
    for _ in range(60):
        intercept = (low + high) / 2
        probabilities = 1 / (1 + np.exp(-(score - intercept)))
        if probabilities.mean() > 0.5:
            low = intercept
        else:
            high = intercept

    d["churn"] = rng.binomial(1, probabilities)
    return d

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10_000)   # >= 8,000: train.py samples 2,000 test rows for SHAP
    ap.add_argument("--out", default="demo_data")
    a = ap.parse_args()

    d = make(a.n)
    missing = [c for c in REQUIRED if c not in d.columns]
    assert not missing, f"missing columns: {missing}"
    out = Path(a.out); out.mkdir(exist_ok=True)
    # Split like the real files: usage + target in Record.csv, profile in Client.csv; they merge on Customer_ID.
    record_cols = ["Customer_ID", "churn", "rev_Mean", "mou_Mean", "change_mou", "change_rev", "avg3mou", "avg6mou",
                   "avg3qty", "avg6qty", "avg3rev", "avg6rev", "drop_blk_Mean", "attempt_Mean",
                   "complete_Mean", "custcare_Mean", "ovrrev_Mean"]
    client_cols = ["Customer_ID", "months", "eqpdays", "hnd_price", "uniqsubs"]
    d[record_cols].to_csv(out / "Record.csv", index=False)
    d[client_cols].to_csv(out / "Client.csv", index=False)
    print("rows:", len(d), "| churn share:", round(float(d["churn"].mean()), 3),
          "| missing-usage share:", round(float(d["change_mou"].isna().mean()), 3))