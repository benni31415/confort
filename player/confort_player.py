import numpy as np
import torch
from player.model import DQNetwork
from player.player_base import Decision, Player


class ConfortPlayer(Player):
    
    def __init__(self, invert=False):
        self.model = DQNetwork()
        self.invert = invert


    def chose_from_model_output(self, output, state):
        edge_mask = 1-np.abs(state.vector.reshape(8, 8)[:, 7])
        result = ((output + torch.abs(torch.min(output))) * edge_mask).max(-1).indices.view(1, 1)
        return result
    
    def select_action(self, state, debug=False):
        with torch.no_grad():
            self.model.eval()
            modifier = -1 if self.invert else 1
            output = self.model(modifier * torch.tensor(state.vector.reshape(1, 1, 8, 8), dtype=torch.float64))
            if debug:
                print("Predicted rewards:")
                print(output)
            action = self.chose_from_model_output(output, state)
            return Decision(action, False)
        
    def adapt_model(self, model):
        self.model = model
