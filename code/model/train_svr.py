# CS5821 - Machine Learning
# Final model: one RBF-kernel SVR predicting a player's rating from ONE game.
#
# Data: anonymous per-game rows (build_anonymous_dataset.py), the player's own
# play only, eco_letter one-hot encoded (50 inputs). Train and test hold
# different players.
# Settings: the Bayesian-optimization winner (tune_bayes_svr.py), read from
# results/month/anonymous_svr/bayes_opt/best_params.txt.
#
# Kernel SVR training grows much faster than the number of rows (120k games:
# ~3 min, 300k: ~2.3 h, single core), so it is trained on a random sample of
# training games (--train-size). Prediction cost grows with
# (test games x support vectors), so by default it is scored on the fixed 100k
# test games (test_sample_100k.npy); --test-all scores all 641k.
#
# Outputs: results/month/anonymous_svr/final_<N>k/
#   metrics.json, test_predictions.parquet, plus evaluate_svr.py's band
#   metrics and plots
#
# Usage:  python code/model/train_svr.py [--train-size 300000] [--test-all]

import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import (SEED, SVR_DIR, TEST_SAMPLE_FILE, best_params, load, make_svr, report,
                    summarize)
import evaluate_svr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-size", type=int, default=300_000)
    parser.add_argument("--test-all", action="store_true",
                        help="score all test games instead of the fixed 100k")
    parser.add_argument("--params", help="C,gamma,epsilon (default: bayes_opt/best_params.txt)")
    parser.add_argument("--cache-mb", type=int, default=8000,
                        help="libsvm kernel cache in MB; keep well below free RAM")
    parser.add_argument("--jobs", type=int, default=8,
                        help="processes for prediction (training is single-core in libsvm)")
    args = parser.parse_args()
    C, gamma, eps = (tuple(float(v) for v in args.params.split(",")) if args.params
                     else best_params())

    X_tr, y_tr = load("train")
    X_te, y_te = load("test", X_tr.columns)
    tr_idx = np.random.default_rng(SEED).choice(len(X_tr), min(args.train_size, len(X_tr)),
                                                replace=False)
    te_idx = np.arange(len(X_te)) if args.test_all else np.load(TEST_SAMPLE_FILE)
    out_dir = SVR_DIR / (f"final_{len(tr_idx) // 1000}k" + ("_all_test" if args.test_all else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"SVR C={C:g} gamma={gamma:g} epsilon={eps:g}: training on {len(tr_idx):,} games, "
          f"testing on {len(te_idx):,} of {len(X_te):,} test games, {X_tr.shape[1]} inputs",
          flush=True)

    t0 = time.time()
    model = make_svr(C, gamma, eps, cache_size=args.cache_mb).fit(X_tr.iloc[tr_idx], y_tr[tr_idx])
    fit_min = (time.time() - t0) / 60
    print(f"  fit {fit_min:.1f} min, {len(model[-1].support_):,} support vectors", flush=True)
    # prediction is independent per game: split the test games across processes
    chunks = np.array_split(te_idx, args.jobs)
    pred = np.concatenate(Parallel(n_jobs=args.jobs)(
        delayed(model.predict)(X_te.iloc[c]) for c in chunks))
    total_min = (time.time() - t0) / 60
    y = y_te[te_idx]

    results = {
        "train_games": len(tr_idx), "test_games": len(te_idx),
        "params": {"C": C, "gamma": gamma, "epsilon": eps},
        "fit_min": round(fit_min, 1), "total_min": round(total_min, 1),
        "n_support_vectors": len(model[-1].support_),
        "baseline_mean": summarize(y, np.full_like(y, y_tr.mean())),
        "svr": summarize(y, pred),
    }
    report("baseline (always predict the training mean)", results["baseline_mean"])
    report(f"SVR on {len(tr_idx):,} games ({total_min:.1f} min)", results["svr"])
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame({"test_row": te_idx, "actual_elo": y, "pred_svr": pred}).to_parquet(
        out_dir / "test_predictions.parquet", index=False)

    evaluate_svr.run(out_dir)


if __name__ == "__main__":
    main()
