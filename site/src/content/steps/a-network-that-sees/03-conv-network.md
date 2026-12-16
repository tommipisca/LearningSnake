---
title: Two networks, one file
file: agent/model.py
run: python -c "from agent.model import build_net; from snake.game import SnakeGame; net = build_net('cnn', 10, 10); print(net(net.observe(SnakeGame(10, 10))).shape)"
expect: torch.Size([3]). The convolutional network reads the picture and gives the same three scores as the small one.
---

`ConvQNet` has two parts:

- **convolutions**: 3 layers. The first finds 16 simple patterns, the next
  two combine them into 32. `stride=2` moves the filter two cells at a time,
  halving the picture: 12x12, then 6x6, then 3x3 on a 10x10 board;
- **a head**: the 32 small maps flattened into one long list of numbers,
  then two dense layers down to the three scores.

How many numbers come out of the convolutions depends on the board size.
Rather than work it out by hand, the network passes an empty picture
through them once and counts.

Both networks now live in the same file, and both have `observe`, so the
learner can train either without knowing which one it has. Model files also
change: they now record **which** network they hold, so `load_model` can
rebuild the right one. Files saved in course 3, which hold only the
weights, still load as a small network. Replace all of `agent/model.py`:

```python file=agent/model.py!
"""The agent's networks: they score every action in a given state.

The score of an action is its Q-value: an estimate of how much reward the
agent will collect from now on if it takes that action. Playing well then
means picking the action with the highest Q-value.

There are two networks, each with its own way of seeing the game:
- QNet ("mlp"): 11 hand-picked numbers -> a few dense (Linear) layers.
- ConvQNet ("cnn"): the whole board as a picture -> convolutional layers.
"""

from pathlib import Path

import torch
from torch import nn

from agent.actions import Action
from agent.grid_state import CHANNELS, get_grid_state, grid_side
from agent.state import STATE_SIZE, get_state
from snake.game import SnakeGame

NETS = ("mlp", "cnn")
# The convolutional network learns far faster on a small board: on 20x20,
# a CPU needs hours before it plays well.
DEFAULT_BOARD_SIZE = {"mlp": 20, "cnn": 10}


class QNet(nn.Module):
    """11 state values -> hidden layer -> one Q-value per action."""

    name = "mlp"

    def __init__(self, hidden_size: int = 256) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.layers = nn.Sequential(
            nn.Linear(STATE_SIZE, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, len(Action)),
        )

    def observe(self, game: SnakeGame) -> torch.Tensor:
        """The game as this network sees it: 11 numbers."""
        return get_state(game)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # Works on one state of shape (11,) -> (3,) and on a batch of
        # shape (B, 11) -> (B, 3): Linear layers act on the last dimension.
        return self.layers(state)

    def config(self) -> dict:
        """What is needed to build the same network again."""
        return {"net": self.name, "hidden_size": self.hidden_size}


class ConvQNet(nn.Module):
    """The board as a 3-channel picture -> convolutions -> one Q-value per action.

    A convolution slides a small 3x3 filter over the picture and, at every
    position, measures how much the patch under it looks like the filter.
    The first layer learns 16 filters for simple local patterns (a wall
    just ahead, food next to the head); the next layers combine them into
    larger ones. stride=2 moves the filter two cells at a time, halving the
    picture: 12x12 -> 6x6 -> 3x3 on a 10x10 board.
    """

    name = "cnn"

    def __init__(self, width: int = 10, height: int = 10) -> None:
        super().__init__()
        self.width = width
        self.height = height
        self.convs = nn.Sequential(
            nn.Conv2d(CHANNELS, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        # How many numbers come out of the convolutions? Easiest to find out
        # by passing an empty picture through them once.
        side = grid_side(width, height)
        with torch.no_grad():
            flat_size = self.convs(torch.zeros(CHANNELS, side, side)).numel()
        self.head = nn.Sequential(
            nn.Linear(flat_size, 256),
            nn.ReLU(),
            nn.Linear(256, len(Action)),
        )

    def observe(self, game: SnakeGame) -> torch.Tensor:
        """The game as this network sees it: a (3, side, side) picture."""
        return get_grid_state(game)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        # One picture (3, S, S) -> (3,); a batch (B, 3, S, S) -> (B, 3).
        # Conv2d accepts both. The picture arrives as bytes: convert first.
        features = self.convs(grid.float())
        # flatten the last 3 dimensions (channels, rows, columns) into one
        # long vector per picture, the input the Linear layers expect.
        return self.head(features.flatten(start_dim=-3))

    def config(self) -> dict:
        return {"net": self.name, "width": self.width, "height": self.height}


def build_net(net: str, width: int = 20, height: int = 20) -> nn.Module:
    """A new, untrained network by name, "mlp" or "cnn", for a board of this size."""
    if net == "mlp":
        return QNet()  # 11 numbers, whatever the size of the board
    if net == "cnn":
        return ConvQNet(width, height)
    raise ValueError(f"unknown network {net!r}: choose one of {NETS}")


def choose_action(model: nn.Module, state: torch.Tensor) -> Action:
    """The action with the highest Q-value in this state."""
    with torch.no_grad():
        q_values = model(state)
    # argmax() is the position of the largest value: 0, 1 or 2.
    return Action(q_values.argmax().item())


def save_model(model: QNet | ConvQNet, path: Path) -> None:
    """Save the network's learned numbers, and which network it is."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config(), "weights": model.state_dict()}, path)


def load_model(path: Path) -> QNet | ConvQNet:
    """Rebuild the network saved in path and fill it with its numbers."""
    # weights_only=True: a model file can never run code when loaded.
    saved = torch.load(path, weights_only=True)
    if "weights" not in saved:
        # Course 3 saved only the weights of a standard QNet.
        saved = {"config": {"net": "mlp"}, "weights": saved}
    config = saved["config"]
    if config["net"] == "mlp":
        model = QNet(config.get("hidden_size", 256))
    else:
        model = ConvQNet(config["width"], config["height"])
    model.load_state_dict(saved["weights"])
    model.eval()
    return model
```
