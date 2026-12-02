# CS5821 - Machine Learning
# Evaluates a trained SVR from its saved test predictions (train_svr.py); no
# retraining. Called by train_svr.py, or run on its own.
#
# 1. Regression: MAE / RMSE / R2 / within +/-50/100/200, by rating band
#    (in metrics.json from train_svr.py; plotted here).
# 2. Rating bands: the predicted rating is cut into bands and scored as a
#    classifier, with two band widths:
#      5 bands (200 points): 1200-1399, 1400-1599, 1600-1799, 1800-1999, 2000+
#      3 bands (400 points): 1200-1599, 1600-1999, 2000+
#    (2400+ would be under 1% of the test games, so it stays in 2000+.)
#    - accuracy (exact band), within one band, balanced accuracy (mean recall)
#    - ROC curve + AUC per band ("this band vs all others") and their average
#      (macro AUC). AUC 0.5 = guessing (the diagonal), 1.0 = perfect.
#      The SVR gives a number, not a score per band, so each band's score is:
#        lowest band: -prediction, top band: +prediction,
#        a middle band: -|prediction - band centre|
#      ROC only uses the ranking of the scores.
#
# Outputs (next to the predictions):
#   band_metrics.json, predicted_vs_actual.png, error_by_rating.png,
#   roc_curves_<k>_bands.png, confusion_matrices.png
#
# Usage:  python code/model/evaluate_svr.py [results/month/anonymous_svr/final_300k]

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from common import ELO_BAND_LABELS, ELO_BANDS, SVR_DIR, summarize

BAND_SETS = {
    5: (ELO_BANDS, ELO_BAND_LABELS),
    3: ([0, 1600, 2000, 4000], ["1200-1599", "1600-1999", "2000+"]),
}


def to_band(elo, edges):
    return pd.cut(np.asarray(elo), edges, labels=False, right=False).astype(int)


def band_scores(pred, edges):
    """One score per band (higher = more like that band)."""
    k = len(edges) - 1
    centres = np.array([(edges[i] + edges[i + 1]) / 2 for i in range(k)])
    s = -np.abs(pred[:, None] - centres[None, :])
    s[:, 0], s[:, -1] = -pred, pred
    return s


def evaluate_bands(y, pred, edges, labels):
    pb = to_band(np.clip(pred, 1200, 3999), edges)    # predictions below 1200 -> lowest band
    return band_metrics(to_band(y, edges), pb, band_scores(pred, edges), labels)


def band_metrics(b, pb, s, labels):
    """b: actual band, pb: predicted band, s: one score per band (used for ROC).
    Also used by train_lda_qda.py, where s = the class probabilities."""
    k = len(labels)
    cm = confusion_matrix(b, pb, labels=range(k))
    recall = cm.diagonal() / cm.sum(axis=1)
    aucs = [roc_auc_score(b == i, s[:, i]) for i in range(k)]
    return {
        "accuracy": float((pb == b).mean()),
        "within_one_band": float((np.abs(pb - b) <= 1).mean()),
        "balanced_accuracy": float(recall.mean()),
        "always_most_common_band": float((b == np.bincount(b).argmax()).mean()),
        "macro_auc": float(np.mean(aucs)),
        "per_band": [{"band": labels[i], "n": int(cm[i].sum()),
                      "recall": round(float(recall[i]), 4),
                      "precision": round(float(cm[i, i] / max(cm[:, i].sum(), 1)), 4),
                      "predicted_share": round(float(cm[:, i].sum() / cm.sum()), 4),
                      "auc": round(float(aucs[i]), 4)} for i in range(k)],
        "confusion_matrix": cm.tolist(),
    }


def run(out_dir):
    out_dir = Path(out_dir)
    d = pd.read_parquet(out_dir / "test_predictions.parquet")
    y, pred = d["actual_elo"].to_numpy(), d["pred_svr"].to_numpy()
    res = {"test_games": len(y)}
    for k, (edges, labels) in BAND_SETS.items():
        r = res[f"{k}_bands"] = evaluate_bands(y, pred, edges, labels)
        print(f"\n=== {k} rating bands: accuracy {r['accuracy'] * 100:.1f}% "
              f"(always the most common band: {r['always_most_common_band'] * 100:.1f}%), "
              f"within one band {r['within_one_band'] * 100:.1f}%, "
              f"balanced accuracy {r['balanced_accuracy'] * 100:.1f}%, macro AUC {r['macro_auc']:.3f}")
        print(pd.DataFrame(r["per_band"]).to_string(index=False))
        plot_roc(y, pred, edges, labels, r, out_dir / f"roc_curves_{k}_bands.png")
    (out_dir / "band_metrics.json").write_text(json.dumps(res, indent=2))
    plot_confusion(res, out_dir / "confusion_matrices.png")
    plot_regression(y, pred, out_dir)
    print(f"\nSaved to {out_dir}")


def plot_roc(y, pred, edges, labels, r, path):
    b, s = to_band(y, edges), band_scores(pred, edges)
    fig, axes = plt.subplots(1, len(labels), figsize=(4 * len(labels), 4.3), sharey=True)
    for i, ax in enumerate(axes):
        fpr, tpr, _ = roc_curve(b == i, s[:, i])
        ax.plot(fpr, tpr, lw=1.6, label=f"SVR  AUC {r['per_band'][i]['auc']:.3f}")
        ax.plot([0, 1], [0, 1], color="gray", lw=0.8, ls=":", label="guessing (AUC 0.5)")
        ax.set(title=f"{labels[i]} vs the rest", xlabel="False positive rate")
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("True positive rate")
    fig.suptitle(f"ROC curves, {len(labels)} rating bands ({len(y):,} test games)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusion(res, path):
    fig, axes = plt.subplots(1, len(BAND_SETS), figsize=(14, 5.2),
                             gridspec_kw={"width_ratios": [5, 3], "wspace": 0.4})
    for ax, (k, (_, labels)) in zip(axes, BAND_SETS.items()):
        r = res[f"{k}_bands"]
        cm = np.array(r["confusion_matrix"], dtype=float)
        cm = cm / cm.sum(axis=1, keepdims=True) * 100        # rows: share of each actual band
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center",
                        color="white" if cm[i, j] > 50 else "black", fontsize=9)
        ax.set(xticks=range(k), yticks=range(k), xticklabels=labels, yticklabels=labels,
               xlabel="Predicted band", ylabel="Actual band",
               title=f"{k} bands: accuracy {r['accuracy'] * 100:.1f}%")
        ax.tick_params(axis="x", rotation=30)
    fig.colorbar(im, ax=axes, label="% of the actual band", shrink=0.8)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_regression(y, pred, out_dir):
    lo, hi = 1200, 2600
    fig, ax = plt.subplots(figsize=(6, 5.5))
    hb = ax.hexbin(y, pred, gridsize=60, bins="log", cmap="viridis", mincnt=1,
                   extent=(lo, hi, lo, hi))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="perfect prediction")
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Actual rating", ylabel="Predicted rating",
           title="SVR, one game per prediction")
    ax.legend(loc="upper left"); fig.colorbar(hb, label="games (log)")
    fig.tight_layout(); fig.savefig(out_dir / "predicted_vs_actual.png", dpi=150); plt.close(fig)

    by = pd.DataFrame(summarize(y, pred)["by_elo"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(by))
    bars = ax.bar(x - 0.2, by["mae"], 0.4, label="MAE")
    ax.bar_label(bars, fmt="%.0f", fontsize=8)
    bars = ax.bar(x + 0.2, by["bias"], 0.4, label="bias (predicted - actual)")
    ax.bar_label(bars, fmt="%.0f", fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set(xticks=x, xticklabels=by["band"], xlabel="Actual rating",
           ylabel="Rating points", title="SVR error by rating band")
    ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "error_by_rating.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", default=str(SVR_DIR / "final_300k"))
    run(parser.parse_args().folder)
