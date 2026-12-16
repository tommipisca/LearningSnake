---
title: Break it on purpose
file: lessons/experiments.py
run: python -m lessons.experiments
expect: "Three losses. With ReLU, about 0.000005. Without it, stuck near 0.2: the best a straight line can do. With a learning rate of 1.0, about 0.06: the steps are so big the network keeps jumping past the good weights."
---

The fastest way to understand a network is to change one thing and watch
what happens. This script trains three versions of the tiny network on the
same curve:

- the normal one;
- one with the ReLU layers taken out. Without them, stacking layers is
  pointless: a line of a line of a line is still a line;
- one with a learning rate a hundred times larger.

Create `lessons/experiments.py`:

```python file=lessons/experiments.py
"""Change one thing at a time and watch the loss."""

import torch
from torch import nn

from lessons.lesson4_tiny_network import TinyNet, make_sine_data


def train(model: nn.Module, lr: float, epochs: int = 1000) -> float:
    """The training loop of lesson 4; returns the final loss."""
    x, y = make_sine_data()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def main() -> None:
    torch.manual_seed(0)
    print(f"with ReLU:          {train(TinyNet(), lr=0.01):.6f}")

    torch.manual_seed(0)
    straight = nn.Sequential(nn.Linear(1, 32), nn.Linear(32, 32), nn.Linear(32, 1))
    print(f"without ReLU:       {train(straight, lr=0.01):.6f}")

    torch.manual_seed(0)
    print(f"learning rate 1.0:  {train(TinyNet(), lr=1.0):.6f}")


if __name__ == "__main__":
    main()
```

Keep playing: halve the hidden layers to 8 neurons, or train for 200
epochs instead of 1000. Everything course 3 needs is here: a network class,
a loss, an optimizer and the five-line loop. Only the data will change.
