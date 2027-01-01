"""Churn model ported from the assignment notebook (LightGBM, fold-safe categories).

Discipline kept from the assignment:
  * 70/30 stratified split, random_state=42
  * model chosen and risk bands set on the 70% development part only (5-fold CV)
  * the 30% test part is used once for the final score
  * ethnic, area and prizm_social_one are never used (see config.SENSITIVE)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from .config import MODEL_DIR, RANDOM_STATE
from .features import model_frame

REAL_CHURN = 0.009            # scenario: US carrier monthly churn (assumption, not Company A's rate)
BAND_EDGES = [0.0025, 0.01, 0.05]   # top 0.25%, top 1%, top 5% of ALL real customers
BAND_NAMES = ["Top 0.25%", "Next 0.75% (to top 1%)", "Next 4% (to top 5%)"]
BELOW_TOP_BAND = "Below top 5%"
ALL_BAND_NAMES = [*BAND_NAMES, BELOW_TOP_BAND]


class FoldSafeCategories(BaseEstimator, TransformerMixin):
    """Learns category lists only from the data it is fitted on (no leakage across folds)."""

    def __init__(self, cols):
        self.cols = cols

    @staticmethod
    def _clean(s):
        return s.astype(object).where(s.notna(), "missing").astype(str)

    def fit(self, X, y=None):
        self.cats_ = {c: pd.Index(sorted(self._clean(X[c]).unique())) for c in self.cols}
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            X[c] = pd.Categorical(self._clean(X[c]), categories=self.cats_[c])
        return X


def make_lgbm(cat_cols) -> Pipeline:
    return Pipeline([
        ("cats", FoldSafeCategories(cat_cols)),
        ("clf", LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                               min_child_samples=50, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=RANDOM_STATE,
                               n_jobs=-1, verbose=-1)),
    ])


def split_indices(y):
    return train_test_split(y.index, test_size=0.30, random_state=RANDOM_STATE, stratify=y)


def cv_oof(X_dev, y_dev, cat_cols, n_splits=5):
    """Out-of-fold predictions and per-fold AUCs on the development part."""
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(X_dev))
    aucs = []
    for tr, va in skf.split(X_dev, y_dev):
        m = make_lgbm(cat_cols).fit(X_dev.iloc[tr], y_dev.iloc[tr])
        oof[va] = m.predict_proba(X_dev.iloc[va])[:, 1]
        aucs.append(roc_auc_score(y_dev.iloc[va], oof[va]))
    return oof, np.array(aucs)


def band_thresholds(oof, y_dev, churn=REAL_CHURN):
    """Score cutoffs for the risk bands, from development (out-of-fold) data only.

    Prior-shift rescaling: TPR/FPR of the balanced sample are re-weighted to a real
    population with the given monthly churn rate.
    """
    y = np.asarray(y_dev)
    o = np.argsort(-oof)
    s, ys = oof[o], y[o]
    tpr = np.cumsum(ys) / ys.sum()
    fpr = np.cumsum(1 - ys) / (1 - ys).sum()
    real_share = tpr * churn + fpr * (1 - churn)
    return [float(s[min(int(np.searchsorted(real_share, e)), len(s) - 1)]) for e in BAND_EDGES]


def risk_band(score, thresholds):
    if score >= thresholds[0]:
        return BAND_NAMES[0]
    if score >= thresholds[1]:
        return BAND_NAMES[1]
    if score >= thresholds[2]:
        return BAND_NAMES[2]
    return BELOW_TOP_BAND


def train(df: pd.DataFrame, out_dir=MODEL_DIR):
    """Full workflow. Returns a metrics dict and saves model + metadata."""
    X, y = model_frame(df)
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    idx_tr, idx_te = split_indices(y)
    X_tr, y_tr, X_te, y_te = X.loc[idx_tr], y.loc[idx_tr], X.loc[idx_te], y.loc[idx_te]

    oof, aucs = cv_oof(X_tr, y_tr, cat_cols)
    thr = band_thresholds(oof, y_tr)
    model = make_lgbm(cat_cols).fit(X_tr, y_tr)          # fitted on the development part only
    test_auc = float(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]))

    metrics = {"cv_auc_mean": float(aucs.mean()), "cv_auc_std": float(aucs.std()),
               "test_auc": test_auc, "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
               "band_thresholds": thr, "columns": X.columns.tolist(), "cat_cols": cat_cols,
               "assumption": f"bands assume {REAL_CHURN:.1%} real monthly churn (scenario)"}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "churn_model.joblib")
    (out / "metadata.json").write_text(json.dumps(metrics, indent=2))
    return metrics, model, (X_tr, y_tr, X_te, y_te)


def load(out_dir=MODEL_DIR):
    out = Path(out_dir)
    return joblib.load(out / "churn_model.joblib"), json.loads((out / "metadata.json").read_text())
