"""FastAPI service. Run: PYTHONPATH=src uvicorn api.main:app --reload

Train first:  PYTHONPATH=src python scripts/train.py --data data
"""
import logging
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google.genai import errors as genai_errors

from retainiq import config
from retainiq import model as M
from retainiq.agent import AINotConfigured, ask_with_trace
from retainiq.explain import top_drivers
from retainiq.features import model_frame
from retainiq.rules import MessagePlan, breakeven_save_rate

app = FastAPI(title="RetainIQ prototype", version="0.2.0")


@lru_cache(maxsize=1)
def _load():
    try:
        return M.load(config.MODEL_DIR)
    except FileNotFoundError:
        return None


class BreakEvenRequest(BaseModel):
    chance_of_leaving: float
    monthly_revenue: float
    months_protected: int


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _load() is not None,
        "demo": config.DEMO,
    }


@app.post("/breakeven")
def breakeven(req: BreakEvenRequest):
    try:
        rate = breakeven_save_rate(req.chance_of_leaving, req.monthly_revenue,
                                   req.months_protected, MessagePlan())
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"breakeven_save_rate": rate, "can_break_even": rate <= 1.0}


@app.post("/score")
def score(customer: dict):
    """Body: one customer as raw columns (Record + Client fields). Missing fields are treated as missing."""
    loaded = _load()
    if loaded is None:
        raise HTTPException(503, "model not trained yet: run scripts/train.py")
    model, meta = loaded
    try:
        X, _ = model_frame(pd.DataFrame([customer]))
    except KeyError as e:
        raise HTTPException(422, f"missing required column: {e}")
    X = X.reindex(columns=meta["columns"])
    num_cols = [c for c in meta["columns"] if c not in meta["cat_cols"]]
    X[num_cols] = X[num_cols].apply(pd.to_numeric, errors="coerce")   # None -> NaN, text -> NaN
    for c in meta["cat_cols"]:
        X[c] = X[c].astype(object)
    p = float(model.predict_proba(X)[:, 1][0])
    return {
        "risk_score": round(p, 4),
        "risk_band": M.risk_band(p, meta["band_thresholds"]),
        "top_drivers": top_drivers(model, X, k=5),
        "notes": ["Score is a ranking, not a calibrated real-world probability.",
                  meta["assumption"],
                  "Drivers describe model behaviour, not causes."],
    }
class AskRequest(BaseModel):
    question: str

@app.post("/ask")
def ask_endpoint(req: AskRequest):
    if not req.question.strip() or len(req.question) > 500:
        raise HTTPException(400, "question must contain 1–500 characters")

    try:
        return ask_with_trace(req.question)
    except AINotConfigured:
        logging.exception("AI service is not configured")
        raise HTTPException(
            status_code=503, detail="AI service is not configured."
        )
    except genai_errors.APIError:
        logging.exception("Gemini API request failed")
        raise HTTPException(
            status_code=503, detail="AI service is temporarily unavailable."
        )
    