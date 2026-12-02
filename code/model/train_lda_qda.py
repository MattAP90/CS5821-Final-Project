# CS5821 - Machine Learning
# Baseline classifiers for the rating bands: LDA and QDA, compared with the
# final SVR (cut into bands) on the same fixed 100k test games.
#
# Unlike the SVR, LDA / QDA are trained on the band labels directly and give a
# probability per band (Bayes' rule with a Gaussian model of each band's
# inputs), so ROC uses P(band | game) as the score.
#   LDA: one shared covariance for all bands -> straight (linear) boundaries
#   QDA: a covariance per band               -> curved (quadratic) boundaries
# Same inputs and preprocessing as the SVR (median imputer + missing
# indicator, standardized). One model per band set (5 and 3 bands).
#
# QDA's reg_param (shrinks each band's covariance toward the identity; the
# binary inputs make the covariances near-singular) is picked on the
# validation players from common.fit_val_split, never the test players.
# LDA has nothing to tune. Both are then trained on ALL training games.
#
# Outputs: results/month/lda_qda/
#   metrics.json, roc_curves_<k>_bands.png, confusion_matrices_<k>_bands.png
#
# Usage:  python code/model/train_lda_qda.py [--svr results/month/anonymous_svr/final_1000k]

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import PROJECT_ROOT, SVR_DIR, TEST_SAMPLE_FILE, fit_val_split, load
from evaluate_svr import BAND_SETS, band_metrics, band_scores, evaluate_bands, to_band

OUT_DIR = PROJECT_ROOT / "results" / "month" / "lda_qda"
QDA_REG = (0.0, 0.001, 0.01, 0.1, 0.3, 0.6, 0.8, 0.9, 0.95, 1.0)


def make(kind, reg=0.0):
    clf = (LinearDiscriminantAnalysis() if kind == "lda"
           else QuadraticDiscriminantAnalysis(reg_param=reg))
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler(), clf)


def classify(model, X):
    proba = model.predict_proba(X)
    return proba.argmax(axis=1), proba


def tune_qda():
    """reg_param per band set, by macro AUC on the validation players."""
    X_fit, y_fit, X_val, y_val = fit_val_split(val_size=100_000)
    best = {}
    for k, (edges, labels) in BAND_SETS.items():
        print(f"\nQDA reg_param, {k} bands (validation macro AUC):")
        scores = {}
        for reg in QDA_REG:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")   # "variables are collinear"
                    m = make("qda", reg).fit(X_fit, to_band(y_fit, edges))
                    pb, proba = classify(m, X_val)
            except np.linalg.LinAlgError:             # the eco_ one-hot columns sum to 1
                proba = np.array([np.nan])
            if not np.isfinite(proba).all():
                print(f"  {reg:<6g} failed (singular covariance)")
                continue
            scores[reg] = band_metrics(to_band(y_val, edges), pb, proba, labels)["macro_auc"]
            print(f"  {reg:<6g} {scores[reg]:.4f}")
        best[k] = max(scores, key=scores.get)
        print(f"  -> {best[k]:g}")
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--svr", default=str(SVR_DIR / "final_1000k"),
                        help="SVR results folder to compare with")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    qda_reg = tune_qda()

    X_tr, y_tr = load("train")
    X_te, y_te = load("test", X_tr.columns)
    te_idx = np.load(TEST_SAMPLE_FILE)
    X_te, y_te = X_te.iloc[te_idx], y_te[te_idx]
    svr = pd.read_parquet(Path(args.svr) / "test_predictions.parquet")
    assert (svr["test_row"].to_numpy() == te_idx).all(), "SVR scored different test games"
    svr_pred = svr["pred_svr"].to_numpy()
    print(f"\nTraining on all {len(y_tr):,} training games, testing on {len(y_te):,}")

    res = {"train_games": len(y_tr), "test_games": len(y_te), "svr_folder": args.svr,
           "qda_reg_param": {str(k): v for k, v in qda_reg.items()}}
    for k, (edges, labels) in BAND_SETS.items():
        b = to_band(y_te, edges)
        scores, rows = {}, {}
        for name in ("lda", "qda"):
            t0 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = make(name, qda_reg[k]).fit(X_tr, to_band(y_tr, edges))
                pb, proba = classify(m, X_te)
            r = band_metrics(b, pb, proba, labels)
            r["fit_sec"] = round(time.time() - t0, 1)
            rows[name.upper()], scores[name.upper()] = r, proba
        rows["SVR"] = evaluate_bands(y_te, svr_pred, edges, labels)
        scores["SVR"] = band_scores(svr_pred, edges)
        res[f"{k}_bands"] = rows

        print(f"\n=== {k} rating bands "
              f"(always the most common band: {rows['SVR']['always_most_common_band'] * 100:.1f}%)")
        print(pd.DataFrame({n: {"accuracy": r["accuracy"], "within_one_band": r["within_one_band"],
                                "balanced_acc": r["balanced_accuracy"], "macro_auc": r["macro_auc"],
                                **{f"auc {p['band']}": p["auc"] for p in r["per_band"]}}
                            for n, r in rows.items()}).round(3).to_string())
        print("  recall / precision per band:")
        print(pd.DataFrame({n: [f"{p['recall']:.2f} / {p['precision']:.2f}" for p in r["per_band"]]
                            for n, r in rows.items()}, index=labels).to_string())
        plot_roc(b, scores, rows, labels, OUT_DIR / f"roc_curves_{k}_bands.png")
        plot_confusion(rows, labels, OUT_DIR / f"confusion_matrices_{k}_bands.png")

    (OUT_DIR / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"\nSaved to {OUT_DIR}")


def plot_roc(b, scores, rows, labels, path):
    fig, axes = plt.subplots(1, len(labels), figsize=(4 * len(labels), 4.3), sharey=True)
    for i, ax in enumerate(axes):
        for name, s in scores.items():
            fpr, tpr, _ = roc_curve(b == i, s[:, i])
            ax.plot(fpr, tpr, lw=1.4, label=f"{name}  AUC {rows[name]['per_band'][i]['auc']:.3f}")
        ax.plot([0, 1], [0, 1], color="gray", lw=0.8, ls=":")
        ax.set(title=f"{labels[i]} vs the rest", xlabel="False positive rate")
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("True positive rate")
    fig.suptitle(f"ROC curves, {len(labels)} rating bands ({len(b):,} test games)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusion(rows, labels, path):
    k = len(labels)
    fig, axes = plt.subplots(1, len(rows), figsize=(4.2 * len(rows) + 1, 4.6),
                             gridspec_kw={"wspace": 0.55})
    for ax, (name, r) in zip(axes, rows.items()):
        cm = np.array(r["confusion_matrix"], dtype=float)
        cm = cm / cm.sum(axis=1, keepdims=True) * 100        # rows: share of each actual band
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center",
                        color="white" if cm[i, j] > 50 else "black", fontsize=9)
        ax.set(xticks=range(k), yticks=range(k), xticklabels=labels, yticklabels=labels,
               xlabel="Predicted band", title=f"{name}: accuracy {r['accuracy'] * 100:.1f}%")
        ax.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Actual band")
    fig.colorbar(im, ax=axes, label="% of the actual band", shrink=0.8)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
