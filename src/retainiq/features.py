"""Feature engineering ported from the assignment notebook (section 5)."""
import numpy as np
import pandas as pd

from .config import ID_COL, SENSITIVE, TARGET


def load_data(data_dir) -> pd.DataFrame:
    """Merge Record.csv and Client.csv on Customer_ID (1:1 join)."""
    from pathlib import Path
    data_dir = Path(data_dir)
    client = pd.read_csv(data_dir / "Client.csv")
    record = pd.read_csv(data_dir / "Record.csv")
    return record.merge(client, on=ID_COL, how="inner")


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["old_handset_300"] = (d["eqpdays"] > 300).astype(int)
    d["handset_age_to_tenure"] = d["eqpdays"] / (d["months"] * 30).replace(0, np.nan)
    d["usage_ratio"] = d["avg3mou"] / d["avg6mou"].replace(0, np.nan)
    d["qty_ratio"] = d["avg3qty"] / d["avg6qty"].replace(0, np.nan)
    d["rev_ratio"] = d["avg3rev"] / d["avg6rev"].replace(0, np.nan)
    d["usage_below_80"] = (d["usage_ratio"] < 0.8).astype(int)
    d["usage_below_50"] = (d["usage_ratio"] < 0.5).astype(int)
    d["old_and_usage_below_80"] = d["old_handset_300"] * d["usage_below_80"]
    d["fail_rate"] = d["drop_blk_Mean"] / d["attempt_Mean"].replace(0, np.nan)
    d["completion_rate"] = d["complete_Mean"] / d["attempt_Mean"].replace(0, np.nan)
    d["care_any"] = (d["custcare_Mean"] > 0).astype(int)
    d["overage_any"] = (d["ovrrev_Mean"] > 0).astype(int)
    d["rev_per_min"] = d["rev_Mean"] / d["mou_Mean"].replace(0, np.nan)
    d["cheap_handset"] = (d["hnd_price"] <= 30).astype(int)
    d["tenure_12_18"] = d["months"].between(12, 18).astype(int)
    return d.replace([np.inf, -np.inf], np.nan)


def model_frame(df: pd.DataFrame):
    """Return (X, y). X = original + engineered columns, WITHOUT sensitive columns."""
    dfe = add_features(df)
    y = dfe[TARGET] if TARGET in dfe else None
    drop = [c for c in [TARGET, ID_COL] + SENSITIVE if c in dfe.columns]
    return dfe.drop(columns=drop), y
