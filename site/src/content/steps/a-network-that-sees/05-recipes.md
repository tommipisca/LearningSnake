---
title: A recipe for each network
file: agent/learner.py
run: python -c "from agent.learner import RECIPES; print(RECIPES['cnn'])"
expect: "Recipe(memory_size=50000, batch_size=32, lr=0.0005, exploration_games=200, replay_every_step=True, target_sync=1000, loss_fn=<class 'torch.nn.modules.loss.SmoothL1Loss'>)"
---

Trained with the recipe of course 3, the convolutional network does not
learn at all: after 250 games it still averages under one point. A picture
network needs the **classic DQN recipe**:

| | Small network | Convolutional network |
| --- | --- | --- |
| Learns from | each move, then 1,000 old moves per game | 32 random old moves at every step |
| Target network | no | synced every 1,000 steps |
| Loss | squared error | Huber |
| Learning rate | 0.001 | 0.0005 |
| Exploration | 100 games | 200 games |

Learning from a random batch at every step mixes moments from many games,
which gives the steadier gradients a bigger network needs. It only starts
once the memory holds 1,000 moves, so the first batches are not the same
few moves over and over.

Each recipe is a `NamedTuple`, so the learner reads its settings by name.
Replace `agent/learner.py`:

```python file=agent/learner.py!
"""The learning agent: it plays, remembers every move and learns from them.

At first the network knows nothing, so the agent mostly moves at random to
discover what gives rewards (exploration). As games go by it trusts the
network more and more (exploitation). The share of random moves is epsilon.
"""

import random
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from agent.actions import Action, to_direction
from agent.memory import ReplayMemory, Transition
from agent.model import build_net, choose_action, save_model
from agent.trainer import QTrainer
from snake.game import SnakeGame, StepResult

# Learning starts only when the memory holds this many moves, so the first
# batches are not made of the same few moves over and over.
REPLAY_START = 1000


class Recipe(NamedTuple):
    """How a network is trained. Each network has the one that worked best."""

    memory_size: int
    batch_size: int
    lr: float
    exploration_games: int
    # True: learn from a random batch of past moves at every step (classic
    # DQN). False: learn from each move alone, then from a large batch at the
    # end of each game (the recipe of course 3).
    replay_every_step: bool
    target_sync: int | None  # steps between target network updates, None: no target network
    loss_fn: type[nn.Module]


RECIPES = {
    "mlp": Recipe(100_000, 1000, 0.001, 100, False, None, nn.MSELoss),
    "cnn": Recipe(50_000, 32, 0.0005, 200, True, 1000, nn.SmoothL1Loss),
}


class Learner:
    def __init__(
        self,
        seed: int | None = None,
        net: str = "mlp",
        width: int = 20,
        height: int = 20,
        gamma: float = 0.9,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        save_path: Path | None = None,
    ) -> None:
        if seed is not None:
            torch.manual_seed(seed)  # the network's starting weights
        self.rng = random.Random(seed)  # random moves and memory samples
        self.model = build_net(net, width, height)
        recipe = RECIPES[net]
        self.replay_every_step = recipe.replay_every_step
        self.memory = ReplayMemory(recipe.memory_size)
        self.trainer = QTrainer(
            self.model,
            lr=recipe.lr,
            gamma=gamma,
            target_sync=recipe.target_sync,
            loss_fn=recipe.loss_fn(),
        )
        self.batch_size = recipe.batch_size
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.exploration_games = recipe.exploration_games
        self.save_path = save_path
        self.games = 0
        self.scores: list[int] = []
        self.record = 0

    @property
    def epsilon(self) -> float:
        """Probability of a random move: falls linearly, then stays at epsilon_end."""
        progress = min(1.0, self.games / self.exploration_games)
        return self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress

    def act(self, state: torch.Tensor) -> Action:
        """A random action with probability epsilon, otherwise the network's choice."""
        if self.rng.random() < self.epsilon:
            return Action(self.rng.randrange(len(Action)))
        return choose_action(self.model, state)

    def step(self, game: SnakeGame) -> StepResult:
        """Play one move, remember it and learn."""
        # Each network has its own way of seeing the game (observe).
        state = self.model.observe(game)
        action = self.act(state)
        result = game.step(to_direction(action, game.direction))
        next_state = self.model.observe(game)
        self.memory.push(Transition(state, action, result.reward, next_state, result.done))

        if not self.replay_every_step:
            # Short-term learning (course 3): this move alone.
            self.trainer.train_step(
                state.unsqueeze(0),
                torch.tensor([action]),
                torch.tensor([result.reward]),
                next_state.unsqueeze(0),
                torch.tensor([float(result.done)]),
            )
        elif len(self.memory) >= REPLAY_START:
            # Classic DQN: a random batch of past moves at every step. Moves
            # from many games mixed together give steadier gradients than
            # one move at a time, which a convolutional network needs.
            self.trainer.train_step(*self.memory.sample(self.batch_size, self.rng))

        if result.done:
            self._end_game(game)
        return result

    def _end_game(self, game: SnakeGame) -> None:
        if not self.replay_every_step:
            # Long-term learning (course 3): a large random batch of old moves.
            self.trainer.train_step(*self.memory.sample(self.batch_size, self.rng))
        self.games += 1
        self.scores.append(game.score)
        if game.score > self.record:
            self.record = game.score
            if self.save_path is not None:
                save_model(self.model, self.save_path)
        game.reset()
```
