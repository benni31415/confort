import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from copy import deepcopy
from game_state import GameState
from illegal_action_breach_exception import IllegalActionBreachException
from memory import ReplayMemory
from player.confort_player import ConfortPlayer
from player.learning_confort_player import LearningConfortPlayer
from tqdm import tqdm

BATCH_SIZE = 2048
GAMMA = 0.99
TAU = 0.015
LR = 2e-4

model = None
counterpart = None
memory = None
optimizer = None
steps_done = 0

device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "cpu"
)
    
def determine_batch_loss(rewards, estimated_rewards, actions):
    index = torch.arange(0, BATCH_SIZE)
    # Combination of row index and action (output index) to consider
    index2d = torch.stack([index, actions], axis=0)
    loss_fn = nn.MSELoss()
    return loss_fn(estimated_rewards[tuple(index2d)], rewards.double())

def optimize_model():
    if len(memory) < BATCH_SIZE:
        return
    
    player.model.train()

    # Reserve 10 % of batch size for the latest entries (to counter series of invalid actions)
    recordings = memory.sample(BATCH_SIZE, BATCH_SIZE//10)

    state_vectors = torch.tensor([recording.game_state.vector.flatten() for recording in recordings], dtype=torch.float64)
    actions = torch.tensor([recording.action for recording in recordings])
    rewards = torch.tensor([recording.reward for recording in recordings])

    estimated_rewards = player.model(state_vectors.reshape(len(recordings), 1, 8, 8))
    loss = determine_batch_loss(rewards, estimated_rewards, actions)
    loss.backward()
    optimizer.step()

    illegal_actions = len([recordings[i] for i in range(BATCH_SIZE//10) if np.abs(recordings[i].reward) > 5])
    # Effectively suppressed
    if illegal_actions < -25:
        for i in range(BATCH_SIZE//10):
            if np.abs(recordings[i].reward) > 5:
                print(recordings[i].game_state)
                print(recordings[i].action)
                print(recordings[i].reward)
        raise IllegalActionBreachException(illegal_actions, BATCH_SIZE//10, 25)

def play_game(start=True, debug=False, first_move_random=True):
    state = GameState()

    state_history = []
    actions_taken = []
    
    winning_reward = 1
    losing_reward = -1
    rewards = []

    # Last move rewards are multiplied by an ascending factor
    max_positive_reward = 3

    # Make first move if protagonist (red; player 1) starts
    if start:
        if first_move_random and np.abs(state.vector).sum() == 0:
            action = torch.tensor([[np.random.randint(8)]], device=device, dtype=torch.long)
        else:
            action = player.select_action(state, debug=debug).action
        state_history.append(deepcopy(state))
        actions_taken.append(action)
        state = GameState(previous_state=state, index=action, red=True)
        if debug:
            print(state.vector.transpose()[::-1, :])


    while True:
        # Flip entries to take view of counterpart
        if first_move_random and np.abs(state.vector).sum() == 0:
            counterpart_action = torch.tensor([[np.random.randint(8)]], device=device, dtype=torch.long)
        else:
            with torch.no_grad():
                counterpart.model.eval()
                counterpart_action = counterpart.select_action(state).action
        # Flip entries to take view of counterpart
        state_history.append(deepcopy(state.invert()))
        actions_taken.append(counterpart_action)
        state = GameState(previous_state=state, index=counterpart_action, red=False)
        if debug:
            print(state.vector.transpose()[::-1, :])

        winner = state.determine_winner()
        if winner is not None:
            print("Winner: " + str(winner))
            first_player_won = int(start) if winner == 1 else int(not start)
            # Last few plays are reflected stronger
            rewards = [max(1, (i-len(actions_taken)+max_positive_reward+1))*(winning_reward if (i+1) % 2 == first_player_won else losing_reward) for i in range(len(actions_taken))]
            break

        action = player.select_action(state, debug=debug).action
        state_history.append(deepcopy(state))
        actions_taken.append(action)
        state = GameState(previous_state=state, index=action, red=True)
        if debug:
            print(state.vector.transpose()[::-1, :])

        winner = state.determine_winner()
        if winner is not None:
            print("Winner: " + str(winner))
            first_player_won = int(start) if winner == 1 else int(not start)
            # Last few plays are reflected stronger
            rewards = [max(1, (i-len(actions_taken)+max_positive_reward+1))*(winning_reward if (i+1) % 2 == first_player_won else losing_reward) for i in range(len(actions_taken))]
            break

    # Add experience to memory
    # If last reward was negative, so a player kicked itself out, penalize with -1e5 and ignore path to this ending
    if rewards[-1] == -1 * max_positive_reward:
        memory.push(state_history[-1], actions_taken[-1], -1e5)
    else:
        for i in range(len(actions_taken)):
            if debug:
                print("New Memory")
                print(state_history[i].vector.transpose()[::-1, :])
                print(actions_taken[i])
                print(rewards[i])
            memory.push(state_history[i], actions_taken[i], rewards[i])

def adapt_counterpart():
    counterpart_state_dict = counterpart.model.state_dict()
    protagonist_state_dict = player.model.state_dict()
    for key in protagonist_state_dict:
        counterpart_state_dict[key] = protagonist_state_dict[key]*TAU + counterpart_state_dict[key]*(1-TAU)
    counterpart.model.load_state_dict(counterpart_state_dict)

def train():
    global player
    player = LearningConfortPlayer()

    global counterpart
    counterpart = ConfortPlayer(invert=True)

    global memory
    memory = ReplayMemory(capacity=100_000)

    global optimizer
    optimizer = optim.AdamW(player.model.parameters(), lr=LR, amsgrad=True)

    for i in tqdm(range(5_000)):
        for j in range(50):
            start = np.random.binomial(size=1, n=1, p= 0.5)[0]
            play_game(start=start, debug=False, first_move_random=True)

        try:
            optimize_model()
        except IllegalActionBreachException as e:
            pass

        adapt_counterpart()

    print("Current state:")
    print(f"Steps_done: {str(steps_done)}")
    for i in range(5):
        print("Started new demo game")
        play_game(debug=True, first_move_random=True)
    torch.save(player.model.state_dict(), r"./weights/confort.pt")