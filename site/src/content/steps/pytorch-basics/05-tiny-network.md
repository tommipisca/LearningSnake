---
title: A tiny network that learns a curve
file: lessons/lesson4_tiny_network.py
run: python -m lessons.lesson4_tiny_network
expect: "The loss dropping to a few millionths (0.000003), then a chart where the dashed line of the network lies almost exactly on the sine curve. The model is saved to runs/tiny_net.pt."
image: tiny-net.png
imageAlt: A chart of sin(x) from minus pi to pi, with the network's dashed prediction lying on top of it.
---

One neuron draws straight lines and nothing else. Stack layers with a
**non-linear** function between them and the network can bend its output
into almost any shape. The function here is ReLU, `max(0, value)`: simple,
fast, and enough.

`TinyNet` is the first real network: 1 input, two hidden layers of 32
neurons, 1 output. It is a class that inherits from `nn.Module`, the base of
every PyTorch network, and its `forward()` says how an input flows through
the layers. The training loop is the one from lesson 3, with **Adam**
instead of plain SGD: it adapts the step size of every weight on its own and
usually needs less tuning.

The lesson also saves the trained network. A file holds only the learned
numbers, the `state_dict`; loading rebuilds an empty `TinyNet` and fills it
in. Create `lessons/lesson4_tiny_network.py`:

```python file=lessons/lesson4_tiny_network.py
"""Lesson 4: a tiny neural network that learns a curve.

A single neuron can only draw straight lines. Stacking layers with a
non-linear function between them lets a network bend its output into
almost any shape. Here it learns sin(x) from 200 example points.

Run with: python -m lessons.lesson4_tiny_network
"""

import math
from pathlib import Path

import torch
from torch import nn

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


class TinyNet(nn.Module):
    """1 input -> 32 -> 32 -> 1 output, with ReLU between the layers."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),  # max(0, value): the non-linear "bend"
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # forward() says how an input flows through the network.
        # model(x) calls it for us.
        return self.layers(x)


def make_sine_data(n: int = 200) -> tuple[torch.Tensor, torch.Tensor]:
    """n evenly spaced x in [-pi, pi] and y = sin(x), both of shape (n, 1)."""
    x = torch.linspace(-math.pi, math.pi, n).unsqueeze(1)
    return x, torch.sin(x)


def evaluate(model: nn.Module) -> float:
    """Mean squared error of the model on the sine data."""
    x, y = make_sine_data()
    # Only measuring here: no_grad() skips recording for autograd.
    with torch.no_grad():
        return nn.functional.mse_loss(model(x), y).item()


def train_sine(
    epochs: int = 2000, lr: float = 0.01, seed: int = 0, verbose: bool = False
) -> tuple[TinyNet, float]:
    """Train a TinyNet on sin(x); return it with its final loss."""
    torch.manual_seed(seed)
    x, y = make_sine_data()
    model = TinyNet()
    loss_fn = nn.MSELoss()
    # Adam adapts the step size of every parameter on its own: it usually
    # trains faster than plain SGD with less tuning of lr.
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if verbose and epoch % 200 == 0:
            print(f"epoch {epoch:4d}: loss = {loss.item():.6f}")

    return model, evaluate(model)


def save_model(model: nn.Module, path: Path) -> None:
    """Save the model's learned numbers (its state_dict) to a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_model(path: Path) -> TinyNet:
    """Rebuild a TinyNet and fill it with the numbers saved in path."""
    model = TinyNet()
    # weights_only=True refuses anything but plain tensors: loading a file
    # can never run code hidden in it.
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model


def main() -> None:
    import matplotlib.pyplot as plt

    model, loss = train_sine(verbose=True)
    print(f"final loss: {loss:.6f}")

    model_path = RUNS_DIR / "tiny_net.pt"
    save_model(model, model_path)
    print(f"model saved to {model_path}")

    x, y = make_sine_data()
    with torch.no_grad():
        prediction = model(x)

    plt.plot(x, y, label="sin(x)", linewidth=3)
    plt.plot(x, prediction, label="network", linestyle="--")
    plt.title(f"TinyNet after training (loss {loss:.1e})")  # e.g. 3.1e-06
    plt.legend()
    plt.savefig(RUNS_DIR / "tiny_net.png")
    plt.show()


if __name__ == "__main__":
    main()
```

`weights_only=True` makes loading safe: a model file can never run code
hidden in it.
