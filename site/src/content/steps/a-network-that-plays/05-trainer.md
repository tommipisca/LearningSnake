---
title: Learning from a reward
file: agent/trainer.py
run: python check_trainer.py
expect: "Six tensors of three scores. The middle one, the score of move 1, climbs from about -0.1 to about 8 and keeps heading for 10, while the other two barely move."
---

Here is the heart of Q-learning. After a move, the network knows one real
thing: the reward it just got. The **Bellman equation** turns that into a
better estimate of the move's score:

> target = reward + gamma × (best score from the next state)

The network does not know the true scores, but this target contains one
real reward, so it is a little better than the plain guess. Training
towards it again and again pulls every estimate towards the truth.

**gamma** (0.9) says how much the future counts. A reward ten moves away is
worth 0.9¹⁰, about a third of the same reward right now: the snake prefers
food sooner. When the game ends there is no future, so `(1 - done)` cancels
that part.

The training step is the five-line loop from course 2. Create
`agent/trainer.py`:

```python file=agent/trainer.py
"""One Q-learning step: move the network's Q-values toward better estimates.

The idea (the Bellman equation): the value of a move is the reward it gives
now plus the value of the best move from the next state, discounted by
gamma. The network does not know the true values, but this formula built
from its own current estimates is a little better than its plain guess,
because it contains one real reward. Training on it again and again pulls
the estimates toward the real values.
"""

import torch
from torch import nn


class QTrainer:
    def __init__(self, model: nn.Module, lr: float = 0.001, gamma: float = 0.9) -> None:
        self.model = model
        # gamma in [0, 1): how much future rewards count compared with
        # immediate ones. 0.9 means a reward 10 steps away is worth 0.9**10,
        # about a third of the same reward right now.
        self.gamma = gamma
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def compute_targets(
        self, rewards: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor
    ) -> torch.Tensor:
        """reward + gamma * best Q-value of the next state, for a batch. Shape (B,)."""
        # The targets are fixed numbers to aim at, not something to train.
        with torch.no_grad():
            best_next = self.model(next_states).max(dim=1).values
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
        """One gradient step on a batch of transitions; returns the loss."""
        targets = self.compute_targets(rewards, next_states, dones)
        # The network scores all 3 actions, (B, 3); gather keeps, in each
        # row, only the score of the action actually taken -> (B, 1) -> (B,).
        q_taken = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = self.loss_fn(q_taken, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
```

`gather` is the only new tool: the network scores all three moves, and
`gather` keeps, in each row, the score of the move that was actually made.
To see it learn, make `check_trainer.py`. It pretends one move always earns
+10 and the game then ends:

```python file=check_trainer.py
import torch

from agent.model import QNet
from agent.trainer import QTrainer

torch.manual_seed(0)
model = QNet()
trainer = QTrainer(model)
state = torch.zeros(1, 11)
for i in range(200):
    trainer.train_step(state, torch.tensor([1]), torch.tensor([10.0]), state, torch.tensor([1.0]))
    if i % 50 == 0:
        print(model(state[0]).detach())
print(model(state[0]).detach())
```
