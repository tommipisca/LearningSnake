"""The learning agent: it plays, remembers every move and learns from them.

At first the network knows nothing, so the agent mostly moves at random to
discover what gives rewards (exploration). As games go by it trusts the
network more and more (exploitation). The share of random moves is epsilon.
"""

import random
from pathlib import Path
from typing import NamedTuple

import torch

from agent.actions import Action, to_direction
from agent.memory import ReplayMemory, Transition
from agent.model import QNet, choose_action, save_model
from agent.state import get_state
from agent.trainer import QTrainer
from snake.game import SnakeGame, StepResult


class LastMove(NamedTuple):
    """The most recent move, kept so it can be shown while training."""

    action: Action
    random: bool  # chosen at random (exploration) rather than by the network
    error: float  # target - Q-value before learning: how wrong the estimate was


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
        self.last_move: LastMove | None = None
        self._last_was_random = False

    @property
    def epsilon(self) -> float:
        """Probability of a random move: falls linearly, then stays at epsilon_end."""
        progress = min(1.0, self.games / self.exploration_games)
        return self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress

    def act(self, state: torch.Tensor) -> Action:
        """A random action with probability epsilon, otherwise the network's choice."""
        self._last_was_random = self.rng.random() < self.epsilon
        if self._last_was_random:
            return Action(self.rng.randrange(len(Action)))
        return choose_action(self.model, state)

    def step(self, game: SnakeGame) -> StepResult:
        """Play one move, remember it and learn from it.

        When the move ends the game, also learn from a random batch of old
        moves, update the statistics and start a new game.
        """
        state = get_state(game)
        action = self.act(state)
        result = game.step(to_direction(action, game.direction))
        next_state = get_state(game)
        self.memory.push(Transition(state, action, result.reward, next_state, result.done))

        # Short-term learning: this single move, as a batch of one.
        batch = (
            state.unsqueeze(0),
            torch.tensor([action]),
            torch.tensor([result.reward]),
            next_state.unsqueeze(0),
            torch.tensor([float(result.done)]),
        )
        # How wrong the estimate was, measured before learning changes it.
        with torch.no_grad():
            q_before = self.model(state)[action].item()
        target = self.trainer.compute_targets(*batch[2:]).item()
        self.last_move = LastMove(action, self._last_was_random, target - q_before)
        self.trainer.train_step(*batch)

        if result.done:
            self._end_game(game)
        return result

    def _end_game(self, game: SnakeGame) -> None:
        # Long-term learning: a random batch of moves from many games.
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

    def save_checkpoint(self, path: Path) -> None:
        """Save everything needed to continue training later.

        Unlike the model file (weights only, enough to play), a checkpoint
        also keeps the optimizer and the statistics. The replay memory is not
        saved: it is large and refills within a few games.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                # Adam keeps running averages of every weight's gradients;
                # without them it would restart with clumsy first steps.
                "optimizer": self.trainer.optimizer.state_dict(),
                "games": self.games,
                "record": self.record,
                "scores": self.scores,
            },
            path,
        )

    def load_checkpoint(self, path: Path) -> None:
        """Continue from a checkpoint saved by save_checkpoint."""
        checkpoint = torch.load(path, weights_only=True)
        self.model.load_state_dict(checkpoint["model"])
        self.trainer.optimizer.load_state_dict(checkpoint["optimizer"])
        # The number of games also brings epsilon back where it was, because
        # epsilon is computed from it: a resumed agent does not explore again.
        self.games = checkpoint["games"]
        # With the old record, the best model on disk is only replaced by a
        # better one, never by the first lucky game of the new run.
        self.record = checkpoint["record"]
        self.scores = list(checkpoint["scores"])


def train(games: int, seed: int | None = None, save_path: Path | None = None) -> list[int]:
    """Train without a window for a number of games; return every game's score."""
    learner = Learner(seed=seed, save_path=save_path)
    game = SnakeGame(seed=seed)
    while learner.games < games:
        learner.step(game)
    return learner.scores
