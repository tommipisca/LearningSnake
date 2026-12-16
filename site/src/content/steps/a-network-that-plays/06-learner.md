---
title: Explore, then exploit
file: agent/learner.py
run: python -c "from agent.learner import Learner; l = Learner(seed=0); print(l.epsilon); l.games = 50; print(l.epsilon); l.games = 500; print(l.epsilon)"
expect: "1.0, then 0.505, then 0.010000000000000009: all random at first, half random halfway, almost never random after 100 games. The long tail of digits is ordinary floating point rounding."
---

An untrained network makes bad choices, and if the snake only ever follows
them it never discovers that food is good. So at first the agent plays
**at random** and only slowly starts trusting the network. The share of
random moves is called **epsilon**. It falls from 1 to 0.01 over the first
100 games: **exploration** first, **exploitation** later.

The `Learner` puts everything together. For each move it:

1. looks at the game through the network's `observe`;
2. picks a move, random or the network's choice;
3. plays it and stores the transition in the memory;
4. learns from this single move straight away.

When a game ends it also learns from a large random batch of 1,000 old
moves, and saves the network each time it beats its record, so stopping
the training at any moment still leaves the best network on disk. Create
`agent/learner.py`:

```python file=agent/learner.py
"""The learning agent: it plays, remembers every move and learns from them.

At first the network knows nothing, so the agent mostly moves at random to
discover what gives rewards (exploration). As games go by it trusts the
network more and more (exploitation). The share of random moves is epsilon.
"""

import random
from pathlib import Path

import torch

from agent.actions import Action, to_direction
from agent.memory import ReplayMemory, Transition
from agent.model import QNet, choose_action, save_model
from agent.trainer import QTrainer
from snake.game import SnakeGame, StepResult


class Learner:
    def __init__(
        self,
        seed: int | None = None,
        memory_size: int = 100_000,
        batch_size: int = 1000,
        lr: float = 0.001,
        gamma: float = 0.9,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        exploration_games: int = 100,
        save_path: Path | None = None,
    ) -> None:
        if seed is not None:
            torch.manual_seed(seed)  # the network's starting weights
        self.rng = random.Random(seed)  # random moves and memory samples
        self.model = QNet()
        self.memory = ReplayMemory(memory_size)
        self.trainer = QTrainer(self.model, lr=lr, gamma=gamma)
        self.batch_size = batch_size
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.exploration_games = exploration_games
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
        """Play one move, remember it and learn from it.

        When the move ends the game, also learn from old moves, update the
        statistics and start a new game.
        """
        state = self.model.observe(game)
        action = self.act(state)
        result = game.step(to_direction(action, game.direction))
        next_state = self.model.observe(game)
        self.memory.push(Transition(state, action, result.reward, next_state, result.done))

        # Short-term learning: this single move, as a batch of one.
        self.trainer.train_step(
            state.unsqueeze(0),
            torch.tensor([action]),
            torch.tensor([result.reward]),
            next_state.unsqueeze(0),
            torch.tensor([float(result.done)]),
        )
        if result.done:
            self._end_game(game)
        return result

    def _end_game(self, game: SnakeGame) -> None:
        # Long-term learning: a large random batch of old moves.
        self.trainer.train_step(*self.memory.sample(self.batch_size, self.rng))
        self.games += 1
        self.scores.append(game.score)
        if game.score > self.record:
            self.record = game.score
            # Saving at every new record means that stopping the training
            # at any moment still leaves the best network on disk.
            if self.save_path is not None:
                save_model(self.model, self.save_path)
        game.reset()
```
