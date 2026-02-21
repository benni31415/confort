from collections import deque
import random

from recording import Recording


class ReplayMemory(object):

    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)
        self.full_memory = deque([])

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Recording(*args))
        self.full_memory.append(Recording(*args))

    def sample(self, batch_size, from_full_set=0):
        """Sample from memory base, reserving from_full_set entries for potentially older records"""
        return random.sample(self.memory, batch_size-from_full_set) + random.sample(self.full_memory, from_full_set)

    def __len__(self):
        return len(self.full_memory)
    
    def print(self):
        print(self.memory)