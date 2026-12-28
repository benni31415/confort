import numpy as np
from player.column_player import ColumnPlayer
from player.defensive_player import DefensivePlayer
from player.row_player import RowPlayer

class OpponentConfiguration():

    def __init__(self, p_column: float, p_column_random: float, p_row: float, p_defensive: float):
        self.p_column = p_column
        self.p_column_random = p_column_random
        self.p_row = p_row
        self.p_defensive = p_defensive

    def sample_opponent(self, invert=True, debug=False):
        factories = [
            lambda: ColumnPlayer(invert=invert),
            lambda: ColumnPlayer(invert=invert, random=True),
            lambda: RowPlayer(invert=invert),
            lambda: DefensivePlayer(invert=invert),
        ]
        names = ["column", "random column", "row", "defensive"]
        probabilities = [self.p_column, self.p_column_random, self.p_row, self.p_defensive]
        index = np.random.choice(len(factories), p=probabilities)
        if debug:
            print(f"Sampled opponent: {names[index]}")
        return factories[index]()

# 5 phases adding more complex opponents and assigning them higher weight
training_configurations = [
    OpponentConfiguration(p_column=1, p_column_random=0, p_row=0, p_defensive=0),
    OpponentConfiguration(p_column=0, p_column_random=1, p_row=0, p_defensive=0),
    OpponentConfiguration(p_column=0, p_column_random=0.3, p_row=0.7, p_defensive=0),
    OpponentConfiguration(p_column=0, p_column_random=0.25, p_row=0.25, p_defensive=0.5),
    OpponentConfiguration(p_column=0, p_column_random=0.1, p_row=0.2, p_defensive=0.7)
]