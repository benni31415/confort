import math
import random

import torch
from player.confort_player import ConfortPlayer
from player.player_base import Decision

EPS_START = 0.9
EPS_END = 0.05
EPS_DECAY = 1e5

class LearningConfortPlayer(ConfortPlayer):
    
    def __init__(self):
        self.steps_done = 0
        super(LearningConfortPlayer, self).__init__()

    def select_action(self, state, debug=False):
        # https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
        sample = random.random()
        eps_threshold = EPS_END + (EPS_START - EPS_END) * \
            math.exp(-1. * self.steps_done / EPS_DECAY)
        self.steps_done += 1
        if sample > eps_threshold:
            #print("Using model to sample step")
            with torch.no_grad():
                self.model.eval()
                output = self.model(torch.tensor(state.vector.reshape(1, 1, 8, 8), dtype=torch.float32))
                if debug:
                    print("Predicted rewards:")
                    print(output)
                return Decision(self.chose_from_model_output(output, state), False)
        else:
            if debug:
                print("Using random option")
            output = torch.randn(8)
            return Decision(self.chose_from_model_output(output, state), True)
    