---
title: A network that scores moves
file: agent/model.py
run: python -c "import torch; from agent.model import QNet; torch.manual_seed(0); print(QNet()(torch.zeros(11)))"
expect: "A tensor of three small numbers, one per move. They mean nothing yet: the network is untrained."
---

What should the network output? Not "the best move" directly, but a score
for **each** move: how much reward the snake can expect to collect from now
on if it makes that move. That score is called a **Q-value**, and this
whole method is **Q-learning**. Playing well is then easy: pick the move
with the highest score.

The network is small: 11 inputs, one hidden layer of 256 neurons with ReLU,
3 outputs. It is `TinyNet` from course 2 with different sizes. Create
`agent/model.py`:

```python file=agent/model.py
"""The agent's network: it scores every action in a given state.

The score of an action is its Q-value: an estimate of how much reward the
agent will collect from now on if it takes that action. Playing well then
means picking the action with the highest Q-value.
"""

from pathlib import Path

import torch
from torch import nn

from agent.actions import Action
from agent.state import STATE_SIZE, get_state
from snake.game import SnakeGame


class QNet(nn.Module):
    """11 state values -> hidden layer -> one Q-value per action."""

    def __init__(self, hidden_size: int = 256) -> None:
        super().__init__()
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


def choose_action(model: nn.Module, state: torch.Tensor) -> Action:
    """The action with the highest Q-value in this state."""
    with torch.no_grad():
        q_values = model(state)
    # argmax() is the position of the largest value: 0, 1 or 2.
    return Action(q_values.argmax().item())


def save_model(model: nn.Module, path: Path) -> None:
    """Save the network's learned numbers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_model(path: Path) -> QNet:
    """Rebuild a QNet and fill it with the numbers saved in path."""
    model = QNet()
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model
```

`observe()` lives on the network: each network decides how it sees the
game. It looks like a detail now, but in course 4 a second network will see
it completely differently, and nothing else will have to change.

`choose_action` uses `torch.no_grad()`: picking a move is not learning, so
there is nothing for autograd to record.
