"""Central settings. Keep the sensitive-column rule in one place."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEMO = os.environ.get("RETAINIQ_DEMO") == "1"

DATA_DIR = Path(os.environ.get(
    "RETAINIQ_DATA_DIR",
    str(ROOT / ("demo_data" if DEMO else "data")),
))
MODEL_DIR = Path(os.environ.get(
    "RETAINIQ_MODEL_DIR",
    str(ROOT / ("demo_models" if DEMO else "models")),
))

RANDOM_STATE = 42
TARGET = "churn"
ID_COL = "Customer_ID"
# Excluded from the model (fairness / proxy risk). See docs for the ablation result.
SENSITIVE = ["ethnic", "area", "prizm_social_one"]
