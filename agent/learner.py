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

# Checkpoints from before stage 5 have no config: they are all of this kind.
OLD_CONFIG = {"net": "mlp", "width": 20, "height": 20}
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
    # end of each game (the recipe of stage 4).
    replay_every_step: bool
    target_sync: int | None  # steps between target network updates, None: no target network
    loss_fn: type[nn.Module]


RECIPES = {
    "mlp": Recipe(100_000, 1000, 0.001, 100, False, None, nn.MSELoss),
    "cnn": Recipe(50_000, 32, 0.0005, 200, True, 1000, nn.SmoothL1Loss),
}


class LastMove(NamedTuple):
    """The most recent move, kept so it can be shown while training."""

    action: Action
    random: bool  # chosen at random (exploration) rather than by the network
    error: float  # target - Q-value before learning: how wrong the estimate was


class Learner:
    def __init__(
        self,
        seed: int | None = None,
        net: str = "mlp",
        width: int = 20,
        height: int = 20,
        memory_size: int | None = None,
        batch_size: int | None = None,
        lr: float | None = None,
        gamma: float = 0.9,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        exploration_games: int | None = None,
        save_path: Path | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        """Settings left as None come from the network's recipe.

        device is where the network computes: "cpu", "cuda" or "xpu" (see
        agent.device). The game and the replay memory stay on the CPU.
        """
        if seed is not None:
            torch.manual_seed(seed)  # the network's starting weights
        self.rng = random.Random(seed)  # random moves and memory samples
        self.net = net
        self.width = width
        self.height = height
        self.device = torch.device(device)
        # The network moves to the device before the trainer copies it for
        # the target network and gives its weights to the optimizer.
        self.model = build_net(net, width, height).to(self.device)
        recipe = RECIPES[net]
        self.replay_every_step = recipe.replay_every_step
        self.memory = ReplayMemory(memory_size or recipe.memory_size)
        self.trainer = QTrainer(
            self.model,
            lr=lr or recipe.lr,
            gamma=gamma,
            target_sync=recipe.target_sync,
            loss_fn=recipe.loss_fn(),
        )
        self.batch_size = batch_size or recipe.batch_size
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.exploration_games = exploration_games or recipe.exploration_games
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
        """Play one move, remember it and learn.

        When the move ends the game, also update the statistics and start a
        new game.
        """
        # Each network has its own way of seeing the game (observe).
        state = self.model.observe(game)
        action = self.act(state)
        result = game.step(to_direction(action, game.direction))
        next_state = self.model.observe(game)
        self.memory.push(Transition(state, action, result.reward, next_state, result.done))

        # This single move, as a batch of one.
        batch = (
            state.unsqueeze(0),
            torch.tensor([action]),
            torch.tensor([result.reward]),
            next_state.unsqueeze(0),
            torch.tensor([float(result.done)]),
        )
        # How wrong the estimate was, measured before learning changes it.
        with torch.no_grad():
            q_before = self.model(state.to(self.device))[action].item()
        target = self.trainer.compute_targets(*batch[2:]).item()
        self.last_move = LastMove(action, self._last_was_random, target - q_before)

        if not self.replay_every_step:
            # Short-term learning (stage 4): this move alone.
            self.trainer.train_step(*batch)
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
            # Long-term learning (stage 4): a large random batch of old moves.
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

    def config(self) -> dict:
        """Which network, for which board: what a checkpoint must match."""
        return {"net": self.net, "width": self.width, "height": self.height}

    def save_checkpoint(self, path: Path) -> None:
        """Save everything needed to continue training later.

        Unlike the model file (weights only, enough to play), a checkpoint
        also keeps the optimizer and the statistics. The replay memory is not
        saved: it is large and refills within a few games.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.config(),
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

    @classmethod
    def from_checkpoint(cls, path: Path, **options) -> "Learner":
        """A learner that continues from a checkpoint, with the network it names.

        options are the other arguments of Learner (seed, save_path, device, ...).
        A checkpoint saved on a GPU continues on the CPU, and the other way round.
        """
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        learner = cls(**read_config(checkpoint), **options)
        learner._restore(checkpoint)
        return learner

    def load_checkpoint(self, path: Path) -> None:
        """Continue from a checkpoint saved by save_checkpoint."""
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if read_config(checkpoint) != self.config():
            raise ValueError(f"the checkpoint is for another network: {read_config(checkpoint)}")
        self._restore(checkpoint)

    def _restore(self, checkpoint: dict) -> None:
        # load_state_dict copies the saved numbers into the network where it
        # is; the optimizer moves its own state next to the weights too.
        self.model.load_state_dict(checkpoint["model"])
        # The target network starts again as a copy of the restored network.
        self.trainer.target_model.load_state_dict(checkpoint["model"])
        self.trainer.optimizer.load_state_dict(checkpoint["optimizer"])
        # The number of games also brings epsilon back where it was, because
        # epsilon is computed from it: a resumed agent does not explore again.
        self.games = checkpoint["games"]
        # With the old record, the best model on disk is only replaced by a
        # better one, never by the first lucky game of the new run.
        self.record = checkpoint["record"]
        self.scores = list(checkpoint["scores"])


def read_config(checkpoint: dict) -> dict:
    """The config of a checkpoint, also from files of earlier stages."""
    config = dict(checkpoint.get("config", OLD_CONFIG))
    if "board_size" in config:  # stage 5 checkpoints: square boards only
        config["width"] = config["height"] = config.pop("board_size")
    return config


def train(games: int, seed: int | None = None, save_path: Path | None = None) -> list[int]:
    """Train without a window for a number of games; return every game's score."""
    learner = Learner(seed=seed, save_path=save_path)
    game = SnakeGame(seed=seed)
    while learner.games < games:
        learner.step(game)
    return learner.scores
