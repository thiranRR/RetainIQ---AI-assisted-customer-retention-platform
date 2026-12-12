"""Diagnostics (learning curve, calibration) and SHAP explanations."""
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, learning_curve

from .config import RANDOM_STATE
from .model import make_lgbm


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    return plt


def plot_learning_curve(X_dev, y_dev, cat_cols, path):
    plt = _plt()
    sizes, tr, va = learning_curve(
        make_lgbm(cat_cols), X_dev, y_dev, scoring="roc_auc",
        train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0], n_jobs=1,
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(sizes, tr.mean(1), "o-", label="Training AUC")
    ax.plot(sizes, va.mean(1), "o-", label="Validation AUC")
    ax.fill_between(sizes, va.mean(1) - va.std(1), va.mean(1) + va.std(1), alpha=0.2)
    ax.set_xlabel("Training customers"); ax.set_ylabel("AUC")
    ax.set_title("Learning curve: gap between lines = overfitting", loc="left", fontweight="bold")
    ax.legend(); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)
    return {"train_auc_at_full": float(tr.mean(1)[-1]), "val_auc_at_full": float(va.mean(1)[-1])}


def plot_calibration(y_true, scores, path, n_bins=10):
    plt = _plt()
    frac, mean_pred = calibration_curve(y_true, scores, n_bins=n_bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    ax.plot(mean_pred, frac, "o-", label="LightGBM (test)")
    ax.set_xlabel("Mean predicted score"); ax.set_ylabel("Share who actually churned (sample)")
    ax.set_title("Calibration on the balanced sample", loc="left", fontweight="bold")
    ax.legend(); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)


def _tree_inputs(model, X):
    Xc = model.named_steps["cats"].transform(X)
    return Xc, model.named_steps["clf"]


def shap_values(model, X):
    Xc, clf = _tree_inputs(model, X)
    sv = shap.TreeExplainer(clf).shap_values(Xc)
    if isinstance(sv, list):          # older shap versions: [class0, class1]
        sv = sv[1]
    return Xc, np.asarray(sv)


def plot_shap_summary(model, X_sample, path):
    plt = _plt()
    Xc, sv = shap_values(model, X_sample)
    plt.figure()
    shap.summary_plot(sv, Xc, show=False, max_display=15)
    plt.title("SHAP: what pushes risk up or down", loc="left", fontweight="bold")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def top_drivers(model, row: pd.DataFrame, k=5):
    """Top-k columns pushing this customer's risk up or down (association, not cause)."""
    Xc, sv = shap_values(model, row)
    contrib = pd.Series(sv[0], index=Xc.columns)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:k]
    return [{"column": c, "value": (None if pd.isna(row.iloc[0][c]) else
                                    (row.iloc[0][c].item() if hasattr(row.iloc[0][c], "item") else row.iloc[0][c])),
             "shap": round(float(v), 4), "direction": "raises risk" if v > 0 else "lowers risk"}
            for c, v in top.items()]
