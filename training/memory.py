import numpy as np
import torch


class _Buffer:
    """Fixed-size storage for (state, action, reward). Board entries are -1, 0 or 1, so int8 suffices."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.states = np.zeros((capacity, 8, 8), dtype=np.int8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.size = 0

    def write(self, index, state, action, reward):
        self.states[index] = state
        self.actions[index] = action
        self.rewards[index] = reward

    def read(self, indices):
        return self.states[indices], self.actions[indices], self.rewards[indices]

    def state_dict(self):
        # Copies, as saving a view would store the whole preallocated array
        return {name: torch.from_numpy(getattr(self, name)[:self.size].copy())
                for name in ("states", "actions", "rewards")}

    def load_state_dict(self, data):
        self.size = len(data["actions"])
        for name, values in data.items():
            getattr(self, name)[:self.size] = values.numpy()


class ReplayMemory(object):

    def __init__(self, capacity=1_000_000, full_capacity=2_000_000):
        self.recent = _Buffer(capacity)
        # Uniform sample over everything ever pushed (reservoir sampling)
        self.full = _Buffer(full_capacity)
        self.pushed = 0
        self.rng = np.random.default_rng()

    def push(self, game_state, action, reward):
        """Save a transition"""
        entry = (game_state.vector, action, reward)
        self.recent.write(self.pushed % self.recent.capacity, *entry)
        self.recent.size = min(self.recent.size + 1, self.recent.capacity)
        self.pushed += 1

        if self.full.size < self.full.capacity:
            self.full.write(self.full.size, *entry)
            self.full.size += 1
        else:
            index = self.rng.integers(self.pushed)
            if index < self.full.capacity:
                self.full.write(index, *entry)

    def sample(self, batch_size, from_full_set=0):
        """Sample from memory base, reserving from_full_set entries for potentially older records"""
        recent = self.recent.read(self.rng.choice(self.recent.size, batch_size - from_full_set, replace=False))
        older = self.full.read(self.rng.choice(self.full.size, from_full_set, replace=False))
        return tuple(np.concatenate(pair) for pair in zip(recent, older))

    def __len__(self):
        return self.full.size

    def state_dict(self):
        return {"recent": self.recent.state_dict(), "full": self.full.state_dict(), "pushed": self.pushed}

    def load_state_dict(self, data):
        self.recent.load_state_dict(data["recent"])
        self.full.load_state_dict(data["full"])
        self.pushed = data["pushed"]
