from random import shuffle
import numpy as np
from game.game_state import GameState
from player.player_base import Decision, Player


class ColumnPlayer(Player):

    def __init__(self, columns=None, invert=False, random=False):
        # Copy so shuffling never changes a list shared with other instances
        self.columns = list(range(8)) if columns is None else list(columns)
        self.invert = invert
        if random:
            shuffle(self.columns)

    # Pick first column that still allows a four-streek
    def select_action(self, state: GameState, debug=False) -> Decision:
        for col in self.columns:
            vec = state.vector[col]
            opponent_coins = [-1] + list(np.where(vec == (1 if self.invert else -1))[0])
            if opponent_coins[-1] <= 3:
                return Decision(col, False)
                
        for col in self.columns:
            if state.vector[col][-1] == 0:
                return Decision(col, False)
            
        return Decision(0, False)