import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from copy import deepcopy
from game_state import GameState
from illegal_action_breach_exception import IllegalActionBreachException
from memory import ReplayMemory
from player.column_player import ColumnPlayer
from player.confort_player import ConfortPlayer
from player.learning_confort_player import LearningConfortPlayer
from evaluation.column_player_prediction import eval_points
from tqdm import tqdm
import pandas as pd

BATCH_SIZE = 2048
GAMMA = 0.99
TAU = 0.015
LR = 2e-4

model = None
counterpart = None
memory = None
optimizer = None

device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "cpu"
)
print(f"Using Device: {device}")
    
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

    # Reserve 25 % of batch size for the potentially older entries
    recordings = memory.sample(BATCH_SIZE, BATCH_SIZE//4)

    state_array = np.array([recording.game_state.vector.flatten() for recording in recordings])
    state_vectors = torch.tensor(state_array, dtype=torch.float64)
    actions = torch.tensor([recording.action for recording in recordings])
    rewards = torch.tensor([recording.reward for recording in recordings])

    estimated_rewards = player.model(state_vectors.reshape(len(recordings), 1, 8, 8))
    loss = determine_batch_loss(rewards, estimated_rewards, actions)
    
    optimizer.zero_grad()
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
    max_positive_reward = 5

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
                counterpart_action = counterpart.select_action(state).action
        # Flip entries to take view of counterpart
        state_history.append(deepcopy(state.invert()))
        actions_taken.append(counterpart_action)
        state = GameState(previous_state=state, index=counterpart_action, red=False)
        if debug:
            print(state.vector.transpose()[::-1, :])

        winner = state.determine_winner()
        if winner is not None:
            if debug:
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
            if debug:
                print("Winner: " + str(winner))
            first_player_won = int(start) if winner == 1 else int(not start)
            # Last few plays are reflected stronger
            rewards = [max(1, (i-len(actions_taken)+max_positive_reward+1))*(winning_reward if (i+1) % 2 == first_player_won else losing_reward) for i in range(len(actions_taken))]
            break

    # Add experience to memory
    # If last reward was negative, so a player kicked itself out, penalize with -1e2 and ignore path to this ending
    if rewards[-1] == -1 * max_positive_reward:
        memory.push(state_history[-1], actions_taken[-1], -1e2)
    else:
        for i in range(len(actions_taken)):
            if debug:
                print("New Memory")
                print(state_history[i].vector.transpose()[::-1, :])
                print(actions_taken[i])
                print(rewards[i])
            memory.push(state_history[i], actions_taken[i], rewards[i])

        return winner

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
    counterpart = ColumnPlayer(invert=True)

    global memory
    memory = ReplayMemory(capacity=1_000_000)

    global optimizer
    optimizer = optim.AdamW(player.model.parameters(), lr=LR, amsgrad=True)

    games_won = []
    steps_total = []
    steps_diff = []

    # Phase 1: Play against simple counterpart
    for i in tqdm(range(200)):
        won = 0
        for _j in range(100):
            start = np.random.binomial(size=1, n=1, p= 0.5)[0]
            winner = play_game(start=start, debug=False, first_move_random=True)
            if winner == 1:
                won += 1

            # Learning step after every game
            try:
                optimize_model()
            except IllegalActionBreachException as e:
                pass

        steps = player.steps_done
        games_won.append(won)
        if i == 0:
            new_steps = steps
        else:
            new_steps = steps - steps_total[-1]
        steps_total.append(steps)
        steps_diff.append(new_steps)
        print("Games won " + str(won) + " / 100. Steps: "+ str(steps))

        # Evaluation over known scenarios
        scenario_loss = 0
        sub_scenario_losses = []
        player.model.eval()
        with torch.no_grad():
            for scenario in eval_points:
                sub_scenario_loss = 0
                for sub_scenario in scenario:
                    preds = player.model(torch.tensor(sub_scenario.game_state.vector.reshape(1, 1, 8, 8), dtype=torch.float64))
                    loss = sub_scenario.score(preds.numpy(), tolerance=1, print_vectors=i%50==0)
                    sub_scenario_loss += loss
                    scenario_loss += loss
                sub_scenario_losses.append(float(sub_scenario_loss))
        print(f"Scenario evaluation error: {scenario_loss} ({sub_scenario_losses})")


    stats = pd.DataFrame({"games_won": games_won, "total_steps": steps_total, "new_steps": steps_diff})
    stats.to_csv(r"./stats/training_stats.csv", sep=";")

    print("Current state:")
    for i in range(5):
        print("Started new demo game")
        play_game(debug=True, first_move_random=True)
    torch.save(player.model.state_dict(), r"./weights/confort.pt")