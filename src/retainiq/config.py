"""Central settings. Keep the sensitive-column rule in one place."""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RANDOM_STATE = 42
TARGET = "churn"
ID_COL = "Customer_ID"
# Excluded from the model (fairness / proxy risk). See docs for the ablation result.
SENSITIVE = ["ethnic", "area", "prizm_social_one"]
