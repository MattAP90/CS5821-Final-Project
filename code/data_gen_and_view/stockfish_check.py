import pandas as pd
import chess

PARQUET_FILE = "../../data/lichess_stockfish_checkpoints.parquet"
NUM_GAMES = 5

df = pd.read_parquet(PARQUET_FILE)

for game_num, row in enumerate(
    df.head(NUM_GAMES).itertuples(index=False),
    start=1
):

    print("\n" + "=" * 100)
    print(f"GAME {game_num}")
    print("=" * 100)

    moves = row.moves.split()

    board = chess.Board()

    checkpoints = {
        10: ("eval_5", 5),
        20: ("eval_10", 10),
        30: ("eval_15", 15),
        40: ("eval_20", 20),
    }

    for ply_num, move_uci in enumerate(moves, start=1):

        board.push(chess.Move.from_uci(move_uci))

        if ply_num in checkpoints:

            eval_col, move_num = checkpoints[ply_num]

            print(f"\nMOVE {move_num}")
            print("-" * 60)

            print("Moves:")
            print(" ".join(moves[:ply_num]))

            print("\nFEN:")
            print(board.fen())

            print("\nStored Stockfish Evaluation:")
            print(getattr(row, eval_col))

    print()
