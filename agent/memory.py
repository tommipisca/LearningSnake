"""Replay memory: the agent's diary of past moves and what they led to.

Learning only from the move just made would be slow and unstable, because
consecutive moves are almost identical. Instead the agent stores every move
and regularly learns from a random handful of old ones: this mixes
situations from many games and reuses each experience many times.
"""

import random
from collections import deque
from typing import NamedTuple

import torch

from agent.actions import Action


class Transition(NamedTuple):
    """One move: where the agent was, what it did, what happened."""

    state: torch.Tensor
    action: Action
    reward: float
    next_state: torch.Tensor
    done: bool


type Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class ReplayMemory:
    """Keeps the most recent transitions, up to capacity."""

    def __init__(self, capacity: int = 100_000) -> None:
        # With maxlen, appending to a full deque drops the oldest item.
        self.transitions: deque[Transition] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.transitions)

    def push(self, transition: Transition) -> None:
        self.transitions.append(transition)

    def sample(self, batch_size: int, rng: random.Random) -> Batch:
        """Pick random transitions and stack each field into one tensor.

        Returns (states, actions, rewards, next_states, dones) with shapes
        (B, 11), (B,), (B,), (B, 11), (B,), where B is batch_size or the
        memory size if smaller.
        """
        if not self.transitions:
            raise ValueError("cannot sample from an empty memory")
        picked = rng.sample(self.transitions, min(batch_size, len(self.transitions)))
        # zip(*picked) turns a list of transitions into one tuple per field.
        states, actions, rewards, next_states, dones = zip(*picked)
        return (
            torch.stack(states),
            torch.tensor(actions, dtype=torch.int64),
            torch.tensor(rewards, dtype=torch.float32),
            torch.stack(next_states),
            torch.tensor(dones, dtype=torch.float32),
        )
