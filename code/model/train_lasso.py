# CS5821 - Machine Learning
# Feature influence with lasso (L1-penalized linear regression), on the same
# 50 inputs and preprocessing as the SVR (median imputer + missing indicator,
# standardized, so every coefficient is in rating points per 1 SD of input).
#
# The lasso path: as the penalty alpha shrinks, features enter the model one
# at a time. Early entry = most useful in a linear fit; entering last or
# never = least useful. Correlated features compete: lasso tends to keep one
# of a group (e.g. acpl vs wpl_mean), so "zeroed" means "redundant given the
# others", not "unrelated to rating". Lasso is linear, so this approximates
# rather than measures what the RBF SVR uses.
#
# alpha is picked on the validation players (common.fit_val_split; a random
# K-fold would put the same player in both folds): the largest alpha whose
# validation MAE is within ALPHA_TOL points of the best, i.e. the simplest
# model that is about as good. Then refit on all training games and scored
# on the fixed 100k test games.
#
# Outputs: results/month/lasso/
#   coefficients.csv, alpha_path.csv, metrics.json, coefficient_path.png
#
# Usage:  python code/model/train_lasso.py

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, lasso_path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import PROJECT_ROOT, TEST_SAMPLE_FILE, fit_val_split, load, report, summarize

OUT_DIR = PROJECT_ROOT / "results" / "month" / "lasso"
N_ALPHAS = 100
ALPHA_TOL = 0.5     # rating points of validation MAE traded for a simpler model


def preprocess():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- path on the fit players, scored on the validation players
    X_fit, y_fit, X_val, y_val = fit_val_split()
    pre = preprocess().fit(X_fit)
    names = pre.get_feature_names_out()
    Xf, Xv = pre.transform(X_fit), pre.transform(X_val)
    y_mean = y_fit.mean()
    print(f"\nLasso path: {len(names)} inputs, {len(y_fit):,} fit / {len(y_val):,} validation games")
    alphas, coefs, _ = lasso_path(Xf, y_fit - y_mean, alphas=N_ALPHAS)   # alphas: large -> small
    err = Xv @ coefs + y_mean - y_val[:, None]
    path = pd.DataFrame({
        "alpha": alphas,
        "n_nonzero": (coefs != 0).sum(axis=0),
        "val_mae": np.abs(err).mean(axis=0),
        "val_r2": 1 - (err ** 2).sum(axis=0) / ((y_val - y_val.mean()) ** 2).sum(),
    })
    best_mae = path["val_mae"].min()
    chosen = path[path["val_mae"] <= best_mae + ALPHA_TOL].iloc[0]       # largest such alpha
    alpha = float(chosen["alpha"])
    print(f"  best validation MAE {best_mae:.2f} ({int(path.loc[path['val_mae'].idxmin(), 'n_nonzero'])} inputs); "
          f"chosen alpha {alpha:.3g}: MAE {chosen['val_mae']:.2f}, {int(chosen['n_nonzero'])} inputs")

    nonzero = coefs != 0
    entered = nonzero.any(axis=1)
    entry_idx = np.where(entered, nonzero.argmax(axis=1), N_ALPHAS)
    del X_fit, X_val, Xf, Xv

    # ---- final model on all training games, scored on the fixed 100k test games
    X_tr, y_tr = load("train")
    X_te, y_te = load("test", X_tr.columns)
    te_idx = np.load(TEST_SAMPLE_FILE)
    X_te, y_te = X_te.iloc[te_idx], y_te[te_idx]
    model = make_pipeline(*(step for _, step in preprocess().steps),
                          Lasso(alpha=alpha)).fit(X_tr, y_tr)
    final_names = model[:-1].get_feature_names_out()
    final_coef = pd.Series(model[-1].coef_, index=final_names)
    pred = model.predict(X_te)
    results = {
        "train_games": len(y_tr), "test_games": len(y_te),
        "alpha": alpha, "alpha_rule": f"largest alpha with validation MAE <= best + {ALPHA_TOL}",
        "n_inputs": len(final_names), "n_nonzero": int((final_coef != 0).sum()),
        "baseline_mean": summarize(y_te, np.full_like(y_te, y_tr.mean())),
        "lasso": summarize(y_te, pred),
    }
    report("baseline (always predict the training mean)", results["baseline_mean"])
    report(f"lasso, alpha {alpha:.3g}, {results['n_nonzero']} of {len(final_names)} inputs",
           results["lasso"])

    # ---- feature table: entry order on the path + final coefficient
    table = pd.DataFrame({
        "feature": names,
        "entry_alpha": [alphas[i] if i < N_ALPHAS else 0.0 for i in entry_idx],
        "entry_order": entry_idx,
    })
    table["coef"] = table["feature"].map(final_coef).fillna(0.0) + 0.0   # + 0.0: no "-0"
    table = (table.assign(abs_coef=table["coef"].abs())
             .sort_values(["entry_order", "abs_coef"], ascending=[True, False])
             .reset_index(drop=True))
    table.insert(1, "rank", np.arange(1, len(table) + 1))
    table = table.drop(columns=["entry_order", "abs_coef"])
    table["selected"] = table["coef"] != 0

    path.to_csv(OUT_DIR / "alpha_path.csv", index=False)
    table.to_csv(OUT_DIR / "coefficients.csv", index=False)
    (OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))

    pd.set_option("display.width", 120)
    print("\nMost influential (first to enter the path):")
    print(table.head(10).to_string(index=False, float_format="%.3g"))
    print("\nLeast influential (last to enter, or never):")
    print(table.tail(15).to_string(index=False, float_format="%.3g"))

    plot(alphas, coefs, names, path, alpha, table, OUT_DIR / "coefficient_path.png")
    print(f"\nSaved to {OUT_DIR}")


def plot(alphas, coefs, names, path, alpha, table, out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 11), gridspec_kw={"width_ratios": [3, 2]})
    top = list(table["feature"].head(8))
    colors = dict(zip(top, plt.cm.tab10.colors))
    for name, c in zip(names, coefs):
        if name in colors:
            ax1.plot(alphas, c, lw=1.6, color=colors[name], label=name, zorder=3)
        else:
            ax1.plot(alphas, c, lw=0.6, color="lightgray")
    ax1.axvline(alpha, color="black", ls="--", lw=0.8, label=f"chosen alpha {alpha:.3g}")
    ax1.set(xscale="log", xlabel="alpha (penalty; smaller = more features)",
            ylabel="coefficient (rating points per 1 SD)", title="Lasso path (fit players)")
    ax1.invert_xaxis()
    ax1.legend(fontsize=8, loc="upper left")
    twin = ax1.twinx()
    twin.plot(path["alpha"], path["val_mae"], color="gray", lw=1, ls=":")
    twin.set_ylabel("validation MAE (dotted)", color="gray")

    t = table.iloc[::-1]
    colors = ["tab:blue" if c > 0 else "tab:red" if c < 0 else "lightgray" for c in t["coef"]]
    ax2.barh(t["feature"], t["coef"], color=colors)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.tick_params(axis="y", labelsize=7)
    ax2.set(xlabel="coefficient (rating points per 1 SD)",
            title="Final coefficients, in order of entry (top = first)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
