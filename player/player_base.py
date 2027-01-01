from dataclasses import dataclass
from game.game_state import GameState

@dataclass
class Decision:
    action: int
    random: bool

class Player:

    def __init__(self):
        pass

    def select_action(self, state: GameState, debug=False) -> Decision:
        return Decision(0, False)
