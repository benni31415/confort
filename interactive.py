"""Play against the trained model in the terminal: python interactive.py [path/to/weights.pt]"""
import sys
from pathlib import Path

import numpy as np
import torch

from game.game_state import GameState
from player.confort_player import ConfortPlayer

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "confort.pt"
SYMBOLS = {0: ".", 1: "X", -1: "O"}


def render(state):
    rows = state.vector.transpose()[::-1]
    print()
    for row in rows:
        print(" ".join(SYMBOLS[int(value)] for value in row))
    print(" ".join(str(column) for column in range(8)))


def ask_column(state):
    while True:
        answer = input("Your column (0-7, q to quit): ").strip().lower()
        if answer == "q":
            sys.exit(0)
        if answer not in [str(column) for column in range(8)]:
            print("Please enter a number from 0 to 7.")
        elif state.vector[int(answer), 7] != 0:
            print("That column is full.")
        else:
            return int(answer)


def ask_yes_no(question, default):
    hint = "[Y/n]" if default else "[y/N]"
    while True:
        answer = input(f"{question} {hint}: ").strip().lower()
        if answer == "q":
            sys.exit(0)
        if answer in ("", "y", "n"):
            return default if answer == "" else answer == "y"
        print("Please enter y or n.")


def play(model_player, human_starts):
    """You are X (1), the model is O (-1)."""
    state = GameState()
    human_to_move = human_starts
    print("\nYou start." if human_starts else "\nThe model starts.")

    while True:
        if human_to_move:
            render(state)
            column = ask_column(state)
        else:
            column = int(model_player.select_action(state).action)
            print(f"Model plays column {column}")
        state = GameState(previous_state=state, index=column, red=human_to_move)

        winner = state.determine_winner()
        if winner is not None or np.all(state.vector != 0):
            break
        human_to_move = not human_to_move

    render(state)
    print({1: "You win!", -1: "The model wins.", None: "Draw."}[winner])


def main():
    weights = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_WEIGHTS
    # invert: the model sees its own coins as 1, as in training
    model_player = ConfortPlayer(invert=True)
    model_player.model.load_state_dict(torch.load(weights, map_location="cpu"))

    try:
        while True:
            play(model_player, ask_yes_no("Do you want to start?", default=True))
            if not ask_yes_no("Play again?", default=True):
                break
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
