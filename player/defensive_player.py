import numpy as np
from player.column_player import ColumnPlayer
from player.player_base import Decision, Player


class DefensivePlayer(Player):

    def __init__(self, invert=False):
        self.invert = invert
        self.fallback_player = ColumnPlayer(random=True)

    def select_action(self, state, debug=False):
        for severity in [3, 2]:
            for col in range(8):
                vec = state.vector[col]
                own_coins = [-1] + list(np.where(vec == (-1 if self.invert else 1))[0])
                opponent_coins = [-1] + list(np.where(vec == (1 if self.invert else -1))[0])
                # If column already has a finishable sequence of length severity, block it
                # Obtained via highest opponent coin vs highest own coin
                if own_coins[-1] <= 3:
                    if opponent_coins[-1] >= own_coins[-1] + severity:
                        return Decision(col, False)

        # Select first row that could be exposed
        field_transposed = state.vector.transpose()
        for row in range(8):
            row_content = field_transposed[row]
            own_coins = [-1] + list(np.where(row_content == (-1 if self.invert else 1))[0])
            opponent_coins = [-1] + list(np.where(row_content == (1 if self.invert else -1))[0])

            # If row already has a finishable sequence of length severity, try to block it
            potential_start_index = 0
            for own_coin in own_coins:
                # If own coin is found within 4 slots, it closes a potential streek
                if own_coin < potential_start_index+4:
                    potential_start_index = own_coin+1
            opponent_coins = 0
            if potential_start_index < 5:
                for i in range(potential_start_index, potential_start_index+4):
                    if row_content[i] == (1 if self.invert else -1):
                        opponent_coins += 1

                # If severity level is reached, try to use first possible column
                if opponent_coins >= severity:
                    for j in range(potential_start_index, potential_start_index+4):
                        # Do not use slot if it is occupied
                        if row_content[j] != 0:
                            continue
                        # Do not use slot if it is above an empty slot (coin falls through)
                        if row > 0 and state.vector[j][row-1] == 0:
                            continue
                        return Decision(j, False)
                    if debug:
                        print(f"Detected critical opponent streek in row {row}, but could not close it.")
                    
        # Fallback: Use random column player logic
        return self.fallback_player.select_action(state, False)

