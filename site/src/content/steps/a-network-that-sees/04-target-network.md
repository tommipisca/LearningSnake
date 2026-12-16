---
title: Stop chasing your own shadow
file: agent/trainer.py
run: python -c "import torch; from agent.model import QNet; from agent.trainer import QTrainer; t = QTrainer(QNet(), target_sync=2); print(t.target_model is t.model)"
expect: "False: with target_sync the trainer keeps its own frozen copy of the network."
---

In course 3 the network computes its own targets: reward plus its own
estimate of the next state. Every training step changes the network, so it
also moves what the network is aiming at. It is like chasing your own
shadow. The small network copes; the convolutional one, with far more
weights, keeps overshooting.

The classic fix is a **target network**: a frozen copy that gives the
targets and catches up with the live network only every 1,000 steps. The
targets now hold still long enough to be reached.

The convolutional network also uses a different loss, **Huber**
(`SmoothL1Loss`): like the squared error for small mistakes, but it grows
only linearly for big ones, so one wild estimate cannot yank the weights
around. Replace `agent/trainer.py`:

```python file=agent/trainer.py!
"""One Q-learning step: move the network's Q-values toward better estimates.

The idea (the Bellman equation): the value of a move is the reward it gives
now plus the value of the best move from the next state, discounted by
gamma. The network does not know the true values, but this formula built
from its own current estimates is a little better than its plain guess,
because it contains one real reward. Training on it again and again pulls
the estimates toward the real values.
"""

import copy

import torch
from torch import nn


class QTrainer:
    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.001,
        gamma: float = 0.9,
        target_sync: int | None = None,
        loss_fn: nn.Module | None = None,
    ) -> None:
        self.model = model
        # gamma in [0, 1): how much future rewards count compared with
        # immediate ones. 0.9 means a reward 10 steps away is worth 0.9**10,
        # about a third of the same reward right now.
        self.gamma = gamma
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.loss_fn = loss_fn or nn.MSELoss()
        # The targets come from the network itself, so every step also moves
        # what it is aiming at: like chasing your own shadow. A target
        # network is a frozen copy that gives the targets and catches up
        # with the live network only every target_sync steps. Without
        # target_sync the live network gives its own targets.
        self.target_sync = target_sync
        self.target_model = copy.deepcopy(model) if target_sync else model
        self.steps = 0

    def compute_targets(
        self, rewards: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor
    ) -> torch.Tensor:
        """reward + gamma * best Q-value of the next state, for a batch. Shape (B,)."""
        # The targets are fixed numbers to aim at, not something to train.
        with torch.no_grad():
            best_next = self.target_model(next_states).max(dim=1).values
        # (1 - done) is 0 when the game ended: a finished game has no future.
        return rewards + self.gamma * best_next * (1 - dones)

    def train_step(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
    ) -> float:
        """One gradient step on a batch of transitions; returns the loss.

        Shapes: states and next_states (B, ...) as the network wants them;
        actions, rewards, dones (B,).
        """
        targets = self.compute_targets(rewards, next_states, dones)
        # The network scores all 3 actions, (B, 3); gather keeps, in each
        # row, only the score of the action actually taken -> (B, 1) -> (B,).
        q_taken = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        loss = self.loss_fn(q_taken, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.steps += 1
        if self.target_sync and self.steps % self.target_sync == 0:
            self.target_model.load_state_dict(self.model.state_dict())
        return loss.item()
```
