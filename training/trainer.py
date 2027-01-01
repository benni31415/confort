"""Training logic shared by the local script (training.py) and the Azure ML components."""
import random
from collections import deque
from copy import deepcopy
from statistics import mean

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from evaluation.column_player_prediction import eval_points
from game.game_state import GameState
from training.memory import ReplayMemory
from player.confort_player import ConfortPlayer
from player.learning_confort_player import LearningConfortPlayer
from player.model import DQNetwork
from player.player_base import Decision, Player
from training.training_config import training_configurations

BATCH_SIZE = 2048
TAU = 0.015
LR = 2e-4
EPOCHS_PER_PHASE = 200
GAMES_PER_EPOCH = 100
# Stop criterion of the training against itself: allowed drop in games won per 100, and the number
# of evaluations (one per epoch) over which it is averaged
MAX_DROP = 15.0
PATIENCE = 10
# Games won per 100 against the reference at which the model is registered and becomes the reference
PROMOTE_AT = 80.0


class NoisyPlayer(Player):
    """Plays a random legal column with probability epsilon, to vary games against itself."""

    def __init__(self, player, epsilon):
        self.player = player
        self.epsilon = epsilon

    def select_action(self, state, debug=False):
        if random.random() < self.epsilon:
            return Decision(random.choice(np.flatnonzero(state.vector[:, 7] == 0).tolist()), True)
        return self.player.select_action(state, debug)


def play_game(player, opponent, start=True, memory=None, debug=False, opening=()):
    """Plays one game. The player is red (1). Returns 1 or -1 for the winner and 0 for a draw.

    opening is a list of columns to play first. Without it, only the first move is random."""
    state = GameState()
    state_history = []
    actions_taken = []
    # Last move rewards are multiplied by an ascending factor
    max_positive_reward = 5
    red_to_move = bool(start)

    while True:
        if len(actions_taken) < len(opening):
            action = opening[len(actions_taken)]
        # The opening move is random
        elif not actions_taken:
            action = np.random.randint(8)
        else:
            actor = player if red_to_move else opponent
            action = int(actor.select_action(state, debug=debug).action)

        # Store each move from the view of whoever made it
        state_history.append(state if red_to_move else state.invert())
        actions_taken.append(action)
        state = GameState(previous_state=state, index=action, red=red_to_move)
        if debug:
            print(state)

        winner = state.determine_winner()
        if winner is not None or np.all(state.vector != 0):
            break
        red_to_move = not red_to_move

    if debug:
        print("Draw" if winner is None else "Winner: " + str(winner))

    if winner is None:
        winner, rewards = 0, [0] * len(actions_taken)
    else:
        # The last mover wins, unless the move was illegal
        last_mover_won = winner == (1 if red_to_move else -1)
        rewards = []
        for i in range(len(actions_taken)):
            moves_before_end = len(actions_taken) - 1 - i
            won = (moves_before_end % 2 == 0) == last_mover_won
            rewards.append(max(1, max_positive_reward - moves_before_end) * (1 if won else -1))

    if memory is not None:
        # An illegal move is penalized with -1e2 and the path to this ending is ignored
        if rewards[-1] == -max_positive_reward:
            memory.push(state_history[-1], actions_taken[-1], -1e2)
        else:
            for experience in zip(state_history, actions_taken, rewards):
                memory.push(*experience)

    return winner


def evaluation_openings(count, moves=4, seed=0):
    """Fixed random openings. Four moves cannot decide a game."""
    return np.random.default_rng(seed).integers(8, size=(count, moves)).tolist()


def win_rate(model, reference, openings):
    """Games won per 100 by the greedy model against the reference player.

    Each opening is played twice, once with either side to start. As both players are
    deterministic, the result only changes if the model does.
    """
    player = ConfortPlayer()
    player.adapt_model(model)
    results = [play_game(player, reference, start=start, opening=opening)
               for opening in openings for start in (True, False)]
    return 100 * results.count(1) / len(results)


def soft_update(target, source, tau=TAU):
    target_state = target.state_dict()
    for key, value in source.state_dict().items():
        if value.is_floating_point():
            target_state[key] = torch.lerp(target_state[key], value.to(target_state[key].device), tau)
        else:
            target_state[key] = value
    target.load_state_dict(target_state)


def should_stop(rate, recent, baseline, max_drop):
    """Stop on a sustained drop over the recent evaluations, or on a single drop twice as large."""
    sustained = len(recent) == recent.maxlen and mean(recent) < baseline - max_drop
    return sustained or rate < baseline - 2 * max_drop


class Trainer:
    """Games are played on the CPU, where single-board inference is fastest.
    Training steps run on the GPU if there is one."""

    def __init__(self, device=None, memory=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"Using device for training steps: {self.device}")
        self.player = LearningConfortPlayer()
        # On the CPU, player and learner share one model
        self.learner = self.player.model if self.device.type == "cpu" else DQNetwork().to(self.device)
        self._sync_learner()
        self.memory = memory or ReplayMemory()
        self.optimizer = optim.AdamW(self.learner.parameters(), lr=LR, amsgrad=True)

    @property
    def model(self):
        return self.player.model

    def _sync_learner(self):
        if self.learner is not self.player.model:
            self.learner.load_state_dict(self.player.model.state_dict())

    def load_model(self, state_dict):
        self.player.model.load_state_dict(state_dict)
        self._sync_learner()

    def optimize_model(self):
        if len(self.memory) < BATCH_SIZE:
            return

        self.learner.train()

        # Reserve 25 % of batch size for the potentially older entries
        states, actions, rewards = self.memory.sample(BATCH_SIZE, BATCH_SIZE // 4)
        states = torch.from_numpy(states).to(self.device, torch.float32).unsqueeze(1)
        actions = torch.from_numpy(actions).to(self.device)
        rewards = torch.from_numpy(rewards).to(self.device)

        estimated_rewards = self.learner(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = nn.functional.mse_loss(estimated_rewards, rewards)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.learner is not self.player.model:
            self.player.model.load_state_dict(self.learner.state_dict())

    def train_game(self, opponent):
        winner = play_game(self.player, opponent, start=np.random.randint(2), memory=self.memory)
        # Learning step after every game
        self.optimize_model()
        return winner

    def scenario_error(self):
        """Evaluation over known scenarios (only meaningful against the column player)."""
        self.model.eval()
        error = 0
        with torch.no_grad():
            for scenario in eval_points:
                for sub_scenario in scenario:
                    state = torch.tensor(sub_scenario.game_state.vector.reshape(1, 1, 8, 8), dtype=torch.float32)
                    error += sub_scenario.score(self.model(state).numpy(), tolerance=1)
        return float(error)

    def save(self, path):
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps_done": self.player.steps_done,
            "memory": self.memory.state_dict(),
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location="cpu")
        self.load_model(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.player.steps_done = checkpoint["steps_done"]
        self.memory.load_state_dict(checkpoint["memory"])


def train_bootstrapping(trainer, epochs_per_phase=EPOCHS_PER_PHASE, games_per_epoch=GAMES_PER_EPOCH,
                     log=lambda metrics, step: None):
    """Trains against the fixed opponent mixes of training_configurations."""
    step = 0
    for phase, config in enumerate(training_configurations):
        print(f"Increasing training level to {phase+1}...")
        for _ in range(epochs_per_phase):
            won = sum(trainer.train_game(config.sample_opponent(invert=True)) == 1
                      for _ in range(games_per_epoch))
            metrics = {"phase": phase + 1, "games_won": 100 * won / games_per_epoch,
                       "total_steps": trainer.player.steps_done}
            if phase == 0:
                metrics["scenario_error"] = trainer.scenario_error()
            log(metrics, step)
            step += 1


def train_against_self(trainer, save_model, register, max_epochs=20000, max_drop=MAX_DROP, patience=PATIENCE,
                       promote_at=PROMOTE_AT, eval_openings=100, games_per_epoch=GAMES_PER_EPOCH,
                       config_share=0.2, counterpart_epsilon=0.05, tau=TAU, log=lambda metrics, step: None):
    """Trains against a slowly following copy of the model.

    After each epoch the model plays a frozen reference, at first a copy of the model it started
    with. Winning at least promote_at per 100 registers the model and makes it the new reference.
    Otherwise it is saved if it wins at least as often as the best one since the reference changed,
    where the reference itself is the first one to beat. The last one saved is registered when
    training ends, whether after max_epochs or by stopping early.

    save_model(model) is called for every saved or promoted model, register(state_dict, tags) for
    every model to register.
    """
    counterpart = ConfortPlayer(invert=True)
    counterpart.model.load_state_dict(trainer.model.state_dict())
    opponent = NoisyPlayer(counterpart, counterpart_epsilon)
    reference = ConfortPlayer(invert=True)
    reference.model.load_state_dict(trainer.model.state_dict())
    openings = evaluation_openings(eval_openings)

    # The win rate of the reference against itself
    baseline = best = win_rate(trainer.model, reference, openings)
    log({"baseline": baseline, "win_rate_eval": baseline, "promotions": 0, "total_steps": trainer.player.steps_done}, 0)
    recent = deque(maxlen=patience)
    # Weights and tags of the best model since the reference changed, to be registered at the end
    saved = None
    promotions = 0
    epochs = 0

    for epoch in range(1, max_epochs + 1):
        won = 0
        for _ in range(games_per_epoch):
            if random.random() < config_share:
                winner = trainer.train_game(training_configurations[-1].sample_opponent(invert=True))
            else:
                winner = trainer.train_game(opponent)
                soft_update(counterpart.model, trainer.model, tau)
            won += winner == 1
        epochs = epoch

        rate = win_rate(trainer.model, reference, openings)
        tags = {"epoch": epoch, "win_rate": rate, "reference": promotions}
        stop = False
        if rate >= promote_at:
            promotions += 1
            save_model(trainer.model)
            register(trainer.model.state_dict(), tags)
            reference.model.load_state_dict(trainer.model.state_dict())
            # Earlier results were against the old reference and cannot be compared anymore
            baseline = best = win_rate(trainer.model, reference, openings)
            recent.clear()
            saved = None
        else:
            recent.append(rate)
            if rate >= best:
                best = rate
                saved = (deepcopy(trainer.model.state_dict()), tags)
                save_model(trainer.model)
            stop = should_stop(rate, recent, baseline, max_drop)
        log({"games_won": 100 * won / games_per_epoch, "win_rate_eval": rate, "win_rate_saved": best,
             "baseline": baseline, "promotions": promotions, "total_steps": trainer.player.steps_done}, epoch)

        if stop:
            print(f"Stopping in epoch {epoch}: win rate {rate} dropped from baseline {baseline}")
            break

    if saved is not None:
        register(*saved)

    return {"promotions": promotions, "epochs": epochs, "stopped_early": epochs < max_epochs}
