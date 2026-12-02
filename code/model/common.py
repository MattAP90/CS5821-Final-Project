# CS5821 - Machine Learning
# Shared settings and helpers for the SVR pipeline:
#   build_features.py -> build_anonymous_dataset.py -> tune_bayes_svr.py
#   -> train_svr.py -> evaluate_svr.py

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data"
FEATURES_FILE = DATA / "elo_features_month.parquet"       # build_features.py
SVR_DIR = PROJECT_ROOT / "results" / "month" / "anonymous_svr"
BEST_PARAMS_FILE = SVR_DIR / "bayes_opt" / "best_params.txt"   # tune_bayes_svr.py
TEST_SAMPLE_FILE = SVR_DIR / "test_sample_100k.npy"         # the fixed 100k test games

SEED = 42
TEST_PLAYER_FRAC = 0.20
NEW_ACCOUNT_ELO = 1500   # lichess starting rating
MIN_ELO = 1200
SF_CHECKPOINTS = ["sf_eval_5", "sf_eval_10", "sf_eval_15", "sf_eval_20"]
TARGET = "elo"
ID_COLUMNS = ["game_idx", "player"]

ELO_BANDS = [0, 1400, 1600, 1800, 2000, 4000]
ELO_BAND_LABELS = ["1200-1399", "1400-1599", "1600-1799", "1800-1999", "2000+"]
WITHIN = (50, 100, 200)   # share of games predicted within +/- this many points


# ==================================================
# DATA
# ==================================================

def filter_games(df):
    """Keep clean, fully analyzed games only.
      - drop every game that involves a likely new account (a player whose
        first game this month is at exactly 1500, the lichess starting rating)
      - drop any remaining row rated exactly 1500
      - rating 1200+
      - Stockfish eval present at all four checkpoints (moves 5/10/15/20);
        this also drops games that ended before move 20"""
    first = df.sort_values("game_idx").groupby("player")[TARGET].first()
    new_players = set(first.index[first == NEW_ACCOUNT_ELO])
    new_games = set(df.loc[df["player"].isin(new_players), "game_idx"])
    steps = [
        ("games involving a new account", ~df["game_idx"].isin(new_games)),
        (f"rows rated exactly {NEW_ACCOUNT_ELO}", df[TARGET] != NEW_ACCOUNT_ELO),
        (f"rows rated below {MIN_ELO}", df[TARGET] >= MIN_ELO),
        ("rows missing a Stockfish checkpoint", df[SF_CHECKPOINTS].notna().all(axis=1)),
    ]
    keep = pd.Series(True, index=df.index)
    for label, mask in steps:
        print(f"  dropped {(keep & ~mask).sum():>9,} {label}")
        keep &= mask
    print(f"  kept    {keep.sum():>9,} of {len(df):,} rows")
    return df[keep]


def player_split(df, seed=SEED):
    """Split by PLAYER: TEST_PLAYER_FRAC of the players go to the second part
    with all their rows. Rows of the other players from games against one of
    those players are dropped, so no game appears on both sides."""
    rng = np.random.default_rng(seed)
    players = df["player"].unique()
    test_players = set(rng.choice(players, int(len(players) * TEST_PLAYER_FRAC), replace=False))

    is_test = df["player"].isin(test_players)
    test_games = set(df.loc[is_test, "game_idx"])
    train_mask = ~is_test & ~df["game_idx"].isin(test_games)

    dropped = (~is_test & ~train_mask).sum()
    print(f"  players: {len(players) - len(test_players):,} / {len(test_players):,}")
    print(f"  rows:    {train_mask.sum():,} / {is_test.sum():,} "
          f"({dropped:,} rows dropped: games vs players of the second part)")
    return df[train_mask], df[is_test]


def _unused(df):
    # opponent (opp_*) and opening columns, present in data files built by
    # earlier versions of build_features.py / build_anonymous_dataset.py
    opening = {"book_plies", "own_book_moves", "left_book_first", "book_exit_loss",
               "opening_family"}
    return [c for c in df.columns if c.startswith("opp_") or c in opening]


def to_xy(df, columns=None):
    """Model inputs: every feature column, opening family (eco_letter) one-hot
    encoded. Ids and the target are removed. columns: reorder / fill to match."""
    X = df.drop(columns=[c for c in ID_COLUMNS if c in df.columns] + [TARGET] + _unused(df))
    X = pd.get_dummies(X, columns=["eco_letter"], prefix="eco", dtype=float).astype(np.float32)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X, df[TARGET].to_numpy(dtype=float)


def load(name, columns=None):
    """The anonymous train / test file from build_anonymous_dataset.py."""
    return to_xy(pd.read_parquet(DATA / f"elo_features_anonymous_{name}.parquet"), columns)


def sample(X, y, n, seed=SEED):
    idx = np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False)
    return X.iloc[idx], y[idx]


def fit_val_split(val_size=None):
    """For tuning. The anonymous training file has no ids, so the SAME training
    players are rebuilt (same filters, same seed) from the id'd feature file
    and split 80/20 by player into fit / validation. Ids are removed before
    any model sees the data. The test players are never touched.
    val_size: sample this many validation games (None = all)."""
    print("Rebuilding the training players:")
    df = filter_games(pd.read_parquet(FEATURES_FILE))
    train, _ = player_split(df)                  # same split as the anonymous files
    del df
    print("Splitting training players into fit / validation:")
    fit, val = player_split(train, seed=SEED + 1)
    X_fit, y_fit = to_xy(fit)
    X_val, y_val = to_xy(val, X_fit.columns)
    if val_size:
        X_val, y_val = sample(X_val, y_val, val_size)
    return X_fit, y_fit, X_val, y_val


# ==================================================
# MODEL
# ==================================================

def make_svr(C, gamma, epsilon, cache_size=8000):
    """RBF-kernel SVR. Missing values (e.g. no endgame reached) are filled with
    the median plus a "was missing" indicator, then every input is
    standardized: the RBF kernel measures distance between games, so unscaled
    inputs with big numbers (seconds) would drown out the rest.
    cache_size: MB of RAM libsvm may use for kernel values; keep it well below
    free memory or the machine swaps and training crawls."""
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        SVR(kernel="rbf", C=C, gamma=gamma, epsilon=epsilon, cache_size=cache_size),
    )


def best_params():
    """(C, gamma, epsilon) found by tune_bayes_svr.py"""
    return tuple(float(v) for v in BEST_PARAMS_FILE.read_text().split(","))


# ==================================================
# METRICS
# ==================================================

def summarize(y, pred):
    err = pred - y
    by_elo = (pd.DataFrame({"band": pd.cut(y, ELO_BANDS, labels=ELO_BAND_LABELS, right=False),
                            "e": err})
              .groupby("band", observed=True)["e"]
              .agg(n="size", bias="mean", mae=lambda e: e.abs().mean(),
                   **{f"within_{w}": (lambda e, w=w: (e.abs() <= w).mean() * 100) for w in WITHIN}))
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "r2": float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        "median_abs_error": float(np.median(np.abs(err))),
        **{f"within_{w}_pct": float((np.abs(err) <= w).mean() * 100) for w in WITHIN},
        "by_elo": by_elo.round(1).reset_index().to_dict("records"),
    }


def report(name, r):
    print(f"\n=== {name}: MAE {r['mae']:.1f}, RMSE {r['rmse']:.1f}, R2 {r['r2']:.3f}, "
          f"median {r['median_abs_error']:.1f}")
    print("  within +/-50/100/200: " + " / ".join(f"{r[f'within_{w}_pct']:.1f}%" for w in WITHIN))
    print("  by rating band:")
    print(pd.DataFrame(r["by_elo"]).to_string(index=False))
