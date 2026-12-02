# CS5821 - Machine Learning
# Extracts rated RAPID games from the WHOLE month that lichess has analyzed
# (every move carries a [%eval]), with both players rated >= MIN_ELO.
#
# Why: the original 250k games were all from one day (Sept 1), so players had
# a median of 2 games. Taking the whole month gives far more games per player,
# and analyzed games come with a Stockfish eval for every move, so we get
# per-move accuracy for every game and need no local Stockfish run.
#
# Output: data/lichess_month_analyzed/part-XXXX.parquet, columns:
#   site, date, utc_time, white, black, white_elo, black_elo, result, eco,
#   opening, time_control, termination, move_count,
#   moves  : space-separated UCI moves
#   clocks : seconds left after each ply (space-separated)
#   evals  : white-POV centipawns after each ply, aligned with moves;
#            mates are +/-10000, "nan" where lichess gave no eval
#            (it omits the eval on the final checkmating move)
#
# Usage:
#   python analyzed_extractor.py                 # full file
#   python analyzed_extractor.py --max-gb 2      # test on first 2 GB (compressed)

import argparse
import io
import re
import time
from multiprocessing import Pool
from pathlib import Path

import chess.pgn
import pandas as pd
import zstandard as zstd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = Path.home() / "lichess_db_standard_rated_2026-09.pgn.zst"
OUTPUT_DIR = PROJECT_ROOT / "data" / "lichess_month_analyzed"

MIN_ELO = 1200
MIN_PLIES = 20
MATE_CP = 10000

READ_BYTES = 64 * 1024 * 1024        # decompressed bytes per read
BATCH_GAMES = 5_000                  # candidates sent to workers at once
PART_GAMES = 200_000                 # games per output parquet file

ELO_RE = re.compile(rb'\[(White|Black)Elo "(\d+)"\]')


# ==================================================
# CHEAP FILTER (main process, on raw bytes)
# ==================================================

def is_candidate(game: bytes) -> bool:
    first_line = game[: game.find(b"\n")]
    if b"Rapid" not in first_line:
        return False
    if b"[%eval" not in game:
        return False
    elos = ELO_RE.findall(game, 0, 2000)
    if len(elos) != 2:
        return False
    return all(int(v) >= MIN_ELO for _, v in elos)


# ==================================================
# FULL PARSE (worker processes)
# ==================================================

def parse_game(text: str):
    game = chess.pgn.read_game(io.StringIO(text))
    if game is None or game.errors:
        return None
    h = game.headers
    moves, clocks, evals = [], [], []
    for node in game.mainline():
        moves.append(node.move.uci())
        c = node.clock()
        clocks.append("nan" if c is None else str(int(round(c))))
        e = node.eval()
        if e is None:
            evals.append("nan")
        else:
            w = e.white()
            evals.append(str(MATE_CP if w.mate() and w.mate() > 0 else
                             -MATE_CP if w.mate() is not None else w.score()))
    if len(moves) < MIN_PLIES:
        return None
    return {
        "site": h.get("Site"), "date": h.get("Date"), "utc_time": h.get("UTCTime"),
        "white": h.get("White"), "black": h.get("Black"),
        "white_elo": int(h.get("WhiteElo")), "black_elo": int(h.get("BlackElo")),
        "result": h.get("Result"), "eco": h.get("ECO"), "opening": h.get("Opening"),
        "time_control": h.get("TimeControl"), "termination": h.get("Termination"),
        "move_count": len(moves),
        "moves": " ".join(moves), "clocks": " ".join(clocks), "evals": " ".join(evals),
    }


def parse_batch(texts):
    out = []
    for t in texts:
        try:
            r = parse_game(t)
        except Exception:
            r = None
        if r is not None:
            out.append(r)
    return out


# ==================================================
# STREAM
# ==================================================

def iter_games(path, max_bytes=None):
    """Yield each game's raw bytes. Games are separated by '\\n\\n[Event '."""
    sep = b"\n\n[Event "
    with open(path, "rb") as fh:
        reader = zstd.ZstdDecompressor().stream_reader(fh)
        buf = b""
        while True:
            if max_bytes and fh.tell() >= max_bytes:
                break
            chunk = reader.read(READ_BYTES)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(sep)
            buf = parts.pop()                  # last piece may be incomplete
            for p in parts:
                yield p if p.startswith(b"[Event ") else b"[Event " + p
            buf = b"[Event " + buf if not buf.startswith(b"[Event ") else buf
        if buf.strip() and not max_bytes:
            yield buf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-gb", type=float, help="stop after this many compressed GB")
    args = parser.parse_args()
    max_bytes = int(args.max_gb * 1e9) if args.max_gb else None

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUTPUT_DIR.glob("part-*.parquet"):
        old.unlink()

    rows, part, scanned, kept = [], 0, 0, 0
    batch, pending = [], []
    t0 = time.time()

    def flush(force=False):
        nonlocal rows, part
        if rows and (force or len(rows) >= PART_GAMES):
            pd.DataFrame(rows).to_parquet(OUTPUT_DIR / f"part-{part:04d}.parquet", index=False)
            part += 1
            rows = []

    with Pool() as pool:
        for raw in iter_games(INPUT_FILE, max_bytes):
            scanned += 1
            if is_candidate(raw):
                batch.append(raw.decode("utf-8", errors="replace"))
                if len(batch) >= BATCH_GAMES:
                    pending.append(pool.apply_async(parse_batch, (batch,)))
                    batch = []
            # collect finished batches; block if workers fall far behind
            while pending and (pending[0].ready() or len(pending) > 40):
                got = pending.pop(0).get()
                rows.extend(got); kept += len(got)
                flush()
            if scanned % 2_000_000 == 0:
                el = time.time() - t0
                print(f"{scanned/1e6:6.0f}M games scanned | {kept:,} kept | "
                      f"{el/60:5.1f} min | date {raw[raw.find(b'[Date ')+7:][:10].decode()}",
                      flush=True)
        if batch:
            pending.append(pool.apply_async(parse_batch, (batch,)))
        for p in pending:
            got = p.get(); rows.extend(got); kept += len(got)
            flush()
    flush(force=True)

    el = time.time() - t0
    print(f"\nDone: {scanned:,} games scanned, {kept:,} kept, {part} parts, {el/60:.1f} min")
    print(f"Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
