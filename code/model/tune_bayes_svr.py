# CS5821 - Machine Learning
# Bayesian optimization of the RBF-kernel SVR settings (C, gamma, epsilon)
# for the final setup: anonymous per-game data, the player's own play only
# (no opponent features, no opening features).
#
# How Bayesian optimization works here:
#   1. Try a few random settings and record the validation MAE of each.
#   2. Fit a Gaussian process (GP) to "settings -> validation MAE". The GP
#      gives a prediction AND an uncertainty for every untried setting.
#   3. Pick the next setting with the highest expected improvement (EI):
#      high where the GP predicts a low error (exploit) or is very unsure
#      (explore).
#   4. Train it, add the result, refit the GP, repeat.
# The search runs on log10(C), log10(gamma), log10(epsilon), scaled to [0, 1].
#
# Everything is scored on VALIDATION players (training players split by player,
# see common.fit_val_split). The test players are not touched.
#
# Each trial trains on --tune-size fit games (small, so a trial takes seconds
# to minutes) and is scored on --val-size validation games.
# Stage 2: the best --top settings are refit on --confirm-size games; the
# winner is written to results/month/anonymous_svr/bayes_opt/best_params.txt
# (read by train_svr.py)
#
# Usage:  python code/model/tune_bayes_svr.py [--trials 40] [--init 8]

import argparse
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from common import BEST_PARAMS_FILE, SEED, fit_val_split, make_svr, sample

OUT_DIR = BEST_PARAMS_FILE.parent

# search box, log10 scale
BOUNDS = np.array([
    [1.0, np.log10(5000)],    # C: 10 .. 5000
    [np.log10(5e-4), np.log10(0.03)],  # gamma: 0.0005 .. 0.03
    [1.0, 2.0],               # epsilon: 10 .. 100
])


def score(params, X_fit, y_fit, X_val, y_val):
    """Train one SVR with these settings, score it on the validation games."""
    t0 = time.time()
    model = make_svr(*params).fit(X_fit, y_fit)
    err = model.predict(X_val) - y_val
    return {"C": params[0], "gamma": params[1], "epsilon": params[2],
            "val_mae": round(float(np.abs(err).mean()), 2),
            "val_r2": round(float(1 - (err ** 2).sum() / ((y_val - y_val.mean()) ** 2).sum()), 4),
            "n_support_vectors": len(model[-1].support_),
            "seconds": round(time.time() - t0)}


def to_params(u):
    """[0,1]^3 -> (C, gamma, epsilon)"""
    logs = BOUNDS[:, 0] + u * (BOUNDS[:, 1] - BOUNDS[:, 0])
    return tuple(float(v) for v in 10 ** logs)


def expected_improvement(gp, cand, best, xi=0.01):
    """EI for MINIMIZING validation MAE (GP works on standardized MAE)."""
    mu, sigma = gp.predict(cand, return_std=True)
    sigma = np.maximum(sigma, 1e-9)
    imp = best - mu - xi
    z = imp / sigma
    return imp * norm.cdf(z) + sigma * norm.pdf(z)


def make_gp(seed):
    kernel = (ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=[0.3] * 3,
                                                        length_scale_bounds=(1e-2, 10), nu=2.5)
              + WhiteKernel(1e-3, (1e-6, 1e-1)))
    return GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=5,
                                    random_state=seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=40, help="total trials incl. random start")
    parser.add_argument("--init", type=int, default=8, help="random starting trials")
    parser.add_argument("--tune-size", type=int, default=15_000)
    parser.add_argument("--confirm-size", type=int, default=50_000)
    parser.add_argument("--val-size", type=int, default=20_000)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--out", default=str(OUT_DIR), help="output folder")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    X_fit, y_fit, X_val, y_val = fit_val_split(args.val_size)
    X_small, y_small = sample(X_fit, y_fit, args.tune_size, SEED)
    print(f"\nBayesian optimization: {len(X_small):,} fit games, {len(X_val):,} validation "
          f"games, {X_fit.shape[1]} inputs", flush=True)

    rng = np.random.default_rng(SEED)
    U, maes, rows = [], [], []

    def run_trial(u, how):
        r = score(to_params(u), X_small, y_small, X_val, y_val)
        U.append(u); maes.append(r["val_mae"])
        rows.append({"trial": len(rows) + 1, "how": how, **r,
                     "best_so_far": min(maes)})
        print(f"  {len(rows):>2} {how:<6} C={r['C']:<7.1f} gamma={r['gamma']:<8.5f} "
              f"eps={r['epsilon']:<5.1f} val MAE {r['val_mae']:6.1f}  "
              f"(best {min(maes):.1f}, {r['seconds']}s)", flush=True)

    for _ in range(args.init):
        run_trial(rng.random(3), "random")

    for _ in range(args.trials - args.init):
        gp = make_gp(SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # GP hyperparameter fit hits bounds sometimes
            gp.fit(np.array(U), np.array(maes))
        cand = rng.random((20_000, 3))
        ei = expected_improvement(gp, cand, min(maes))
        run_trial(cand[np.argmax(ei)], "EI")

    trials = pd.DataFrame(rows)
    trials.to_csv(out_dir / "trials.csv", index=False)
    plot(trials, out_dir)

    # ---------- stage 2: confirm on a larger sample ----------
    X_mid, y_mid = sample(X_fit, y_fit, args.confirm_size, SEED)
    cands = [tuple(r) for r in trials.sort_values("val_mae")[["C", "gamma", "epsilon"]]
             .head(args.top).itertuples(index=False)]
    print(f"\nStage 2: top {args.top} on {len(X_mid):,} fit games", flush=True)
    confirm = []
    for p in cands:
        r = score(p, X_mid, y_mid, X_val, y_val)
        confirm.append(r)
        print(f"  C={r['C']:<7.1f} gamma={r['gamma']:<8.5f} eps={r['epsilon']:<5.1f} "
              f"val MAE {r['val_mae']:6.1f}  R2 {r['val_r2']:.3f}  ({r['seconds']}s)", flush=True)
    confirm = pd.DataFrame(confirm).sort_values("val_mae")
    confirm.to_csv(out_dir / "confirm.csv", index=False)
    best = confirm.iloc[0]
    (out_dir / "best_params.txt").write_text(f"{best.C:.6g},{best.gamma:.6g},{best.epsilon:.6g}")
    print(f"\nBest: C={best.C:.4g}, gamma={best.gamma:.4g}, epsilon={best.epsilon:.4g} "
          f"(val MAE {best.val_mae})")


def plot(t, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = np.where(t["how"] == "random", "tab:gray", "tab:blue")
    ax1.scatter(t["trial"], t["val_mae"], c=colors, s=25)
    ax1.plot(t["trial"], t["best_so_far"], "r-", lw=1.5, label="best so far")
    ax1.scatter([], [], c="tab:gray", label="random start"); ax1.scatter([], [], c="tab:blue",
                                                                        label="chosen by EI")
    ax1.set(xlabel="Trial", ylabel="Validation MAE", title="Bayesian optimization progress")
    ax1.set_ylim(top=min(t["val_mae"].max(), t["val_mae"].min() + 25))
    ax1.legend()
    sc = ax2.scatter(t["C"], t["gamma"], c=t["val_mae"], cmap="viridis_r", s=40,
                     vmax=t["val_mae"].min() + 10)
    b = t.loc[t["val_mae"].idxmin()]
    ax2.scatter([b.C], [b.gamma], marker="*", s=250, c="red", label="best")
    ax2.set(xscale="log", yscale="log", xlabel="C", ylabel="gamma",
            title="Settings tried (color = validation MAE)")
    fig.colorbar(sc, ax=ax2, label="validation MAE"); ax2.legend()
    fig.tight_layout(); fig.savefig(out_dir / "bayes_opt.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
