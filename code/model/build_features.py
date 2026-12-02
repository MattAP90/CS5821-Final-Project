# CS5821 - Machine Learning
# Builds the feature table for rating (Elo) prediction.
#
# One row per player per game (so 2 rows per game). The target is that
# player's rating. Only the player's OWN play is described: the opponent's
# rating and play are not features (lichess pairs players of similar
# strength, so they would stand in for the answer).
#
# Input: data/lichess_month_analyzed/  (analyzed_extractor.py)
#   rapid games from the whole month that lichess analyzed, with a Stockfish
#   eval for every move; the move 5/10/15/20 checkpoint evals are read from them.
# Output: data/elo_features_month.parquet
#
# Usage:  python code/model/build_features.py [--sample N]

import argparse
from multiprocessing import Pool

import chess
import numpy as np
import pandas as pd
from tqdm import tqdm

from common import DATA, FEATURES_FILE

MONTH_DIR = DATA / "lichess_month_analyzed"
CHECKPOINT_PLIES = {5: 10, 10: 20, 15: 30, 20: 40}   # move number -> ply

EVAL_CLIP = 1000          # centipawns; also tames the +/-10000 mate scores
FAST_MOVE_SEC = 2         # "instant" moves
EARLY_PLIES = 20          # opening phase = first 10 moves each
ENDGAME_MATERIAL = 26     # non-pawn material (N/B=3, R=5, Q=9) of BOTH sides
                          # at or below this = endgame (start position = 62)
BALANCED_CP = 200         # position "still in play" if |eval| <= 2 pawns
LOW_TIME_FRAC = 0.2       # "time pressure" = under 20% of starting clock

# lichess classifies a move by how much it drops the mover's win % (0-100):
INACCURACY_WP, MISTAKE_WP, BLUNDER_WP = 5, 10, 15

PIECE_VALUE = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
OPENING, MIDDLEGAME, ENDGAME = 0, 1, 2


# ==================================================
# PER-GAME FEATURE EXTRACTION
# ==================================================

def non_pawn_material(board):
    return sum(v * len(board.pieces(p, c)) for p, v in PIECE_VALUE.items()
               for c in (chess.WHITE, chess.BLACK))


def board_features(moves_uci):
    """Replay the game once: per-side move habits, the game phase before each
    ply, and the final state."""
    board = chess.Board()
    stats = {
        side: {"checks": 0, "captures": 0, "castle_ply": np.nan,
               "promotions": 0, "queen_moves_early": 0}
        for side in (chess.WHITE, chess.BLACK)
    }
    phases = np.empty(len(moves_uci), dtype=np.int8)
    for ply, uci in enumerate(moves_uci):
        move = chess.Move.from_uci(uci)
        if non_pawn_material(board) <= ENDGAME_MATERIAL:
            phases[ply] = ENDGAME
        else:
            phases[ply] = OPENING if ply < EARLY_PLIES else MIDDLEGAME
        side = board.turn
        s = stats[side]
        if board.is_capture(move):
            s["captures"] += 1
        if board.is_castling(move) and np.isnan(s["castle_ply"]):
            s["castle_ply"] = ply // 2 + 1  # move number
        if move.promotion:
            s["promotions"] += 1
        if ply < EARLY_PLIES and board.piece_type_at(move.from_square) == chess.QUEEN:
            s["queen_moves_early"] += 1
        if board.gives_check(move):
            s["checks"] += 1
        board.push(move)

    return stats, phases, {
        "checkmate": board.is_checkmate(),
        "loser_to_move": board.turn,  # if checkmate, this side got mated
    }


def clock_features(clocks, side_offset, base, inc):
    """Time-usage features for one side. clocks = seconds left after each ply."""
    own = clocks[side_offset::2]
    if len(own) < 2 or base <= 0:
        return {}
    prev = np.concatenate([[base], own[:-1]])
    think = np.clip(prev - own + inc, 0, None)
    frac_left = own / base
    early = think[: EARLY_PLIES // 2]
    return {
        "think_mean": think.mean(),
        "think_median": np.median(think),
        "think_std": think.std(),
        "think_max_frac": think.max() / base,
        "think_early_mean": early.mean(),
        "fast_move_frac": (think <= FAST_MOVE_SEC).mean(),
        "time_used_frac_move10": 1 - frac_left[min(9, len(own) - 1)],
        "time_used_frac_move20": 1 - frac_left[min(19, len(own) - 1)],
        "min_clock_frac": frac_left.min(),
        "end_clock_frac": frac_left[-1],
        "time_trouble_frac": (frac_left < 0.1).mean(),   # share of own moves
    }


def win_pct(cp):
    """lichess's centipawn -> win % (0-100) curve, from the given side's view."""
    return 50 + 50 * (2 / (1 + np.exp(-0.00368208 * cp)) - 1)


ACCURACY_KEYS = [
    "acpl", "wpl_mean", "accuracy", "inaccuracy_rate", "mistake_rate", "blunder_rate",
    "wpl_opening", "wpl_middlegame", "wpl_endgame",
    "wpl_balanced", "wpl_low_time", "wpl_normal_time",
]


def accuracy_features(evals, side, phases, clocks, base):
    """Accuracy from lichess's per-ply evals (white POV, centipawns after each ply).

    wpl = win-percentage loss: how much a move drops the mover's chance of
    winning. Unlike centipawn loss, going from +9 to +6 costs almost nothing
    (still winning), so it measures mistakes that actually matter.
    """
    out = dict.fromkeys(ACCURACY_KEYS, np.nan)
    n = len(evals)
    if n < 4:
        return out
    sign = 1 if side == chess.WHITE else -1
    cp_after = sign * np.clip(evals, -EVAL_CLIP, EVAL_CLIP)          # mover's view
    cp_before = np.concatenate([[0.0], cp_after[:-1]])
    idx = np.arange(0 if side == chess.WHITE else 1, n, 2)          # this side's plies
    before, after = cp_before[idx], cp_after[idx]
    ok = ~np.isnan(before) & ~np.isnan(after)   # lichess leaves the mating move unscored
    if not ok.any():
        return out
    idx, before, after = idx[ok], before[ok], after[ok]

    cpl = np.clip(before - after, 0, None)
    wpl = np.clip(win_pct(before) - win_pct(after), 0, None)
    acc = np.clip(103.1668 * np.exp(-0.04354 * wpl) - 3.1669, 0, 100)  # lichess formula

    def masked_mean(mask):
        return wpl[mask].mean() if mask.any() else np.nan

    out.update({
        "acpl": cpl.mean(),
        "wpl_mean": wpl.mean(),
        "accuracy": acc.mean(),
        "inaccuracy_rate": ((wpl >= INACCURACY_WP) & (wpl < MISTAKE_WP)).mean(),
        "mistake_rate": ((wpl >= MISTAKE_WP) & (wpl < BLUNDER_WP)).mean(),
        "blunder_rate": (wpl >= BLUNDER_WP).mean(),
        "wpl_opening": masked_mean(phases[idx] == OPENING),
        "wpl_middlegame": masked_mean(phases[idx] == MIDDLEGAME),
        "wpl_endgame": masked_mean(phases[idx] == ENDGAME),
        "wpl_balanced": masked_mean(np.abs(before) <= BALANCED_CP),
    })
    if len(clocks) == n and base > 0:
        # clock BEFORE each of this side's moves = its clock after its previous move
        own_after = clocks[0 if side == chess.WHITE else 1::2]
        own_before = np.concatenate([[base], own_after[:-1]])[ok]
        low = own_before < LOW_TIME_FRAC * base
        out["wpl_low_time"] = masked_mean(low)
        out["wpl_normal_time"] = masked_mean(~low)
    return out


def game_rows(g):
    moves = g["moves"].split()
    base, _, inc = g["time_control"].partition("+")
    base, inc = int(base), int(inc or 0)
    clocks = np.array(g["clocks"].split(), dtype=float) if g["clocks"] else np.array([])
    lc_evals = np.array(g["lc_evals"].split(), dtype=float) if g["lc_evals"] else np.array([])

    stats, phases, final = board_features(moves)
    result = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(g["result"], np.nan)
    eco = g["eco"] or "?"
    time_forfeit = g["termination"] == "Time forfeit"

    rows = []
    for side, name in ((chess.WHITE, "white"), (chess.BLACK, "black")):
        sign = 1 if side == chess.WHITE else -1
        score = result if side == chess.WHITE else 1 - result
        own_moves = max(1, (len(moves) + (side == chess.WHITE)) // 2)
        row = {
            # identifiers / target (not features)
            "game_idx": g["game_idx"],
            "player": g[name],
            "elo": g[f"{name}_elo"],
            # context
            # is_white should carry no rating signal; kept as a sanity check
            "is_white": int(side == chess.WHITE),
            "base_time": base,
            "increment": inc,
            # opening family A-E only; one-hot encode at model time. The ECO
            # number (B20 vs B21) is a label, not a quantity, so it is dropped.
            "eco_letter": eco[0],
            # outcome / game shape
            "score": score,
            "plies": len(moves),
            "lost_on_time": int(time_forfeit and score == 0),
            "won_on_time": int(time_forfeit and score == 1),
            "got_mated": int(final["checkmate"] and final["loser_to_move"] == side),
            "gave_mate": int(final["checkmate"] and final["loser_to_move"] != side),
            # Lost a "Normal" game without being mated. The PGN does not
            # distinguish resigning from abandoning, so this covers both.
            "lost_by_resignation": int(
                score == 0 and not final["checkmate"] and not time_forfeit
                and g["termination"] == "Normal"
            ),
            # move-based; counts that grow with game length become per-move rates
            "checks_rate": stats[side]["checks"] / own_moves,
            "captures_rate": stats[side]["captures"] / own_moves,
            "promotions": stats[side]["promotions"],
            "queen_moves_early": stats[side]["queen_moves_early"],
            "castle_ply": stats[side]["castle_ply"],
            "never_castled": int(np.isnan(stats[side]["castle_ply"])),
        }
        # stockfish checkpoints, from this player's point of view
        cps = []
        for m in (5, 10, 15, 20):
            v = g[f"eval_{m}"]
            v = np.nan if pd.isna(v) else sign * np.clip(v, -EVAL_CLIP, EVAL_CLIP)
            row[f"sf_eval_{m}"] = v
            cps.append(v)
        diffs = np.diff(cps)
        row["sf_worst_swing"] = np.nanmin(diffs) if not np.all(np.isnan(diffs)) else np.nan
        row["sf_best_swing"] = np.nanmax(diffs) if not np.all(np.isnan(diffs)) else np.nan

        row.update(clock_features(clocks, 0 if side == chess.WHITE else 1, base, inc))
        row.update(accuracy_features(lc_evals, side, phases, clocks, base))
        rows.append(row)
    return rows


# ==================================================
# MAIN
# ==================================================

def load_month_part(path):
    games = pd.read_parquet(path).rename(columns={"evals": "lc_evals"})
    ev = games["lc_evals"].str.split()
    for move, ply in CHECKPOINT_PLIES.items():
        games[f"eval_{move}"] = ev.apply(
            lambda e: float(e[ply - 1]) if len(e) >= ply else np.nan)
    return games


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, help="only process N random games of the first part")
    args = parser.parse_args()

    files = sorted(MONTH_DIR.glob("part-*.parquet"))
    frames, offset = [], 0
    with Pool() as pool:
        for i, path in enumerate(files, 1):
            games = load_month_part(path)
            # game_idx = running row number over the sorted parts (chronological)
            games["game_idx"] = np.arange(offset, offset + len(games))
            offset += len(games)
            if args.sample:
                games = games.sample(min(args.sample, len(games)), random_state=0)
            records = games.to_dict("records")
            nested = list(tqdm(pool.imap(game_rows, records, chunksize=500),
                               total=len(records), desc=f"part {i}/{len(files)}"))
            part = pd.DataFrame([r for rows in nested for r in rows])
            num = part.select_dtypes("float64").columns
            part[num] = part[num].astype("float32")      # halves memory
            frames.append(part)
            if args.sample:
                break
    df = pd.concat(frames, ignore_index=True)

    out = FEATURES_FILE
    if args.sample:
        out = out.with_name(out.stem + f"_sample{args.sample}.parquet")
    df.to_parquet(out, index=False)
    print(df.shape)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
