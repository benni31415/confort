import numpy as np
from player.column_player import ColumnPlayer
from player.player_base import Decision, Player


class RowPlayer(Player):

    def __init__(self, invert=False):
        self.invert = invert
        self.fallback_player = ColumnPlayer(random=True)

    def select_action(self, state, debug=False):
        field_transposed = state.vector.transpose()
        # Select first row that can be extended to a winning streek
        for i in range(8):
            row_content = field_transposed[i]
            potential_start_index = 0
            opponent_coins = list(np.where(row_content == (1 if self.invert else -1))[0])
            for op_coin in opponent_coins:
                # If opponent coin is found within 4 slots, it closes a potential streek
                if op_coin < potential_start_index+4:
                    potential_start_index = op_coin+1

            # If less than 4 slots remain in the row, it cannot be won
            if potential_start_index >= 5:
                continue

            # Use first slot of the potential streek that is still empty with the column filled until right below
            first_empty = 0
            for idx in range(potential_start_index, potential_start_index+4):
                if row_content[idx] == 0:
                    if i == 0 or state.vector[idx][i-1] != 0:
                        return Decision(idx, False)
                    if first_empty == 0:
                        first_empty = idx
            # Fallback: Use first empty slot and fill up from below as long as needed
            return Decision(first_empty, False)

        # Fallback: Use random column player logic
        return self.fallback_player.select_action(state, False)

