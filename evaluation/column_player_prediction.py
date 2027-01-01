import numpy as np

from game.game_state import GameState

class ColumnPlayerDataPoint():

    def __init__(self, game_state: GameState, labels: np.array):
        self.game_state = game_state
        self.labels = labels

    def score(self, predictions, tolerance=0, print_vectors=False):
        if print_vectors:
            #print(f"Scenario: {str(self.game_state)}")
            print(f"Labels: {self.labels}")
            print(f"Predictions: {predictions}")
        return np.square(np.maximum(np.abs(self.labels - predictions) - tolerance, 0)).sum()

eval_points = []

# Three opposing points in col1 (10 scenarios)
col1 = [-1, -1, -1, 0, 0, 0, 0, 0]
col1_zeros = [0 for i in range(8)]
col1_single = [1, 0, 0, 0, 0, 0, 0, 0]
col1_double = [1, 1, 0, 0, 0, 0, 0, 0]

eval_sub_points = []
for i in range(10):
    # Start with first column right before losing to yellow
    vec1 = [col1, col1_zeros, col1_zeros, col1_zeros, col1_zeros, col1_zeros, col1_zeros, col1_zeros]
    state = GameState()
    state.vector = np.array(vec1)

    # Now add 3 red moves
    red_started = np.random.randint(2)
    idxes = []
    for j in range(3 if red_started else 2):
        idx = np.random.randint(7)
        # Do not allow 3 coins in the same column for red as that could be won with next move
        if idxes == [idx, idx, idx]:
            break
        state = GameState(previous_state=state, index=idx+1, red=True)
    eval_sub_points.append(ColumnPlayerDataPoint(state, [0, -4, -4, -4, -4, -4, -4, -4]))
eval_points.append(eval_sub_points)

# Red has another finishable column (3 scenarios)
eval_sub_points = []
for i in range(3):
    vec1 = [col1, col1_zeros, col1_zeros, col1_zeros, col1_zeros, col1_zeros, col1_zeros, col1_zeros]
    state = GameState()
    state.vector = np.array(vec1)

    # Now add 3 red moves to same col
    idx = np.random.randint(7)
    for j in range(3):
        state = GameState(previous_state=state, index=idx+1, red=True)
    labels = [1, -4, -4, -4, -4, -4, -4, -4]
    labels[idx+1] = 5
    eval_sub_points.append(ColumnPlayerDataPoint(state, labels))
eval_points.append(eval_sub_points)

# Scenario 1 flipped: Red has first column finishable (3 scenarios)
eval_sub_points = []
for i in range(3):
    # Start with first column right before losing to yellow
    vec1 = [col1, col1_zeros, col1_zeros, col1_zeros, col1_zeros, col1_zeros, col1_zeros, col1_zeros]
    state = GameState()
    state.vector = np.array(vec1)

    # Now add 3 red moves
    learning_player_started = np.random.randint(2)
    idxes = []
    for j in range(3 if learning_player_started else 2):
        idx = np.random.randint(7)
        # Do not allow 3 coins in the same column for red as that could be won with next move
        if idxes == [idx, idx, idx]:
            break
        state = GameState(previous_state=state, index=idx+1, red=True)
    eval_sub_points.append(ColumnPlayerDataPoint(state.invert(), [5, 0, 0, 0, 0, 0, 0, 0]))
eval_points.append(eval_sub_points)

# Column 1 has not been decided (5 scenarios)
for i in range(5):
    pass
