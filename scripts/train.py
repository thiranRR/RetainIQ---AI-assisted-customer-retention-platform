"""Train, evaluate, save the model and write the diagnostic charts.

Usage:  PYTHONPATH=src python scripts/train.py --data data
"""
import argparse
import json

from retainiq.explain import plot_calibration, plot_learning_curve, plot_shap_summary
from retainiq.features import load_data
from retainiq.model import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="models")
    ap.add_argument("--charts", default="charts")
    ap.add_argument("--skip-learning-curve", action="store_true")
    a = ap.parse_args()

    df = load_data(a.data)
    print("data:", df.shape, f"churn share {df['churn'].mean():.1%}")
    metrics, model, (X_tr, y_tr, X_te, y_te) = train(df, a.out)
    print(f"CV AUC {metrics['cv_auc_mean']:.3f} +/- {metrics['cv_auc_std']:.3f} | test AUC {metrics['test_auc']:.3f}")

    from pathlib import Path
    Path(a.charts).mkdir(exist_ok=True)
    plot_calibration(y_te, model.predict_proba(X_te)[:, 1], f"{a.charts}/calibration.png")
    plot_shap_summary(model, X_te.sample(2000, random_state=42), f"{a.charts}/shap_summary.png")
    if not a.skip_learning_curve:
        lc = plot_learning_curve(X_tr, y_tr, metrics["cat_cols"], f"{a.charts}/learning_curve.png")
        print("learning curve at full size:", lc)
        metrics["learning_curve"] = lc
        Path(a.out, "metadata.json").write_text(json.dumps(metrics, indent=2))
    print("band thresholds:", [round(t, 4) for t in metrics["band_thresholds"]])


if __name__ == "__main__":
    main()
