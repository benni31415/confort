import numpy as np
from game_state import GameState
from player.player_base import Decision, Player


class ColumnPlayer(Player):

    def __init__(self, columns = [0, 1, 2, 3, 4, 5, 6, 7], invert=False, random=False):
        self.columns = columns
        self.invert = invert
        if random:
            random.shuffle(self.columns)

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