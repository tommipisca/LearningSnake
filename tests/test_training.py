"""Tests for training: replay memory, Q-learning step and the learner."""

import random

import pytest
import torch

from agent.actions import Action
from agent.memory import ReplayMemory, Transition
from agent.state import STATE_SIZE


def make_transition(value: float, done: bool = False) -> Transition:
    state = torch.full((STATE_SIZE,), value)
    return Transition(state, Action.STRAIGHT, 1.0, state + 1, done)


def test_memory_forgets_oldest_when_full():
    memory = ReplayMemory(capacity=3)
    for value in range(5):
        memory.push(make_transition(float(value)))
    assert len(memory) == 3
    remembered = {t.state[0].item() for t in memory.transitions}
    assert remembered == {2.0, 3.0, 4.0}


def test_memory_sample_is_stacked_into_batches():
    memory = ReplayMemory(capacity=100)
    for value in range(10):
        memory.push(make_transition(float(value), done=value == 9))
    states, actions, rewards, next_states, dones = memory.sample(4, random.Random(0))
    assert states.shape == next_states.shape == (4, STATE_SIZE)
    assert actions.shape == rewards.shape == dones.shape == (4,)
    assert actions.dtype == torch.int64
    assert rewards.dtype == dones.dtype == torch.float32


def test_memory_sample_never_exceeds_its_size():
    memory = ReplayMemory(capacity=100)
    for value in range(3):
        memory.push(make_transition(float(value)))
    states, *_ = memory.sample(1000, random.Random(0))
    assert states.shape == (3, STATE_SIZE)


def test_sampling_an_empty_memory_raises():
    with pytest.raises(ValueError):
        ReplayMemory(capacity=10).sample(5, random.Random(0))
