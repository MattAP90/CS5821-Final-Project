# CS5821 - Machine Learning
# Anonymous per-game dataset: one row per player per game, no usernames,
# no game ids, no grouping of a player's games together.
#
# Each row only describes how one side played one game. The model has to
# judge the rating from that game alone.
#
# The player ids are used ONCE here, before they are removed:
#   - the new-account filter needs a player's first rating of the month
#     (common.filter_games)
#   - the train/test split is made by player (common.player_split), so the
#     same person never appears in both files. Otherwise a player's games in
#     train would teach the model that player's style, and their games in
#     test would score too well.
# Rows are shuffled so file order cannot group a player's games either.
#
# Outputs: data/elo_features_anonymous_train.parquet
#          data/elo_features_anonymous_test.parquet
#   target column: elo   (opening family: eco_letter, still a string)
#
# Usage:  python code/model/build_anonymous_dataset.py

import pandas as pd

from common import DATA, FEATURES_FILE, ID_COLUMNS, SEED, filter_games, player_split


def anonymize(df, seed):
    out = df.drop(columns=ID_COLUMNS)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert not set(ID_COLUMNS) & set(out.columns)
    return out


def main():
    print("Filtering:")
    df = filter_games(pd.read_parquet(FEATURES_FILE))
    print("Splitting by player into train / test (ids are removed afterwards):")
    train, test = player_split(df)
    for name, part, seed in (("train", train, SEED), ("test", test, SEED + 1)):
        anon = anonymize(part, seed)
        path = DATA / f"elo_features_anonymous_{name}.parquet"
        anon.to_parquet(path, index=False)
        print(f"  {name}: {len(anon):,} rows x {anon.shape[1]} columns -> {path.name}")


if __name__ == "__main__":
    main()
