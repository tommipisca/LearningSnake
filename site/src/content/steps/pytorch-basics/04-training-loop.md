---
title: The training loop
file: lessons/lesson3_linear_regression.py
run: python -m lessons.lesson3_linear_regression
expect: "The loss falling from above 1 to about 0.01, then a learned line close to the true one: about y = 1.97 x + 1.00 against y = 2.000 x + 1.000."
---

Here is the loop every PyTorch training uses, the Snake agent included:

1. **prediction**: run the model on the inputs;
2. **loss**: one number saying how wrong the predictions are;
3. `zero_grad()`: clear the old gradients;
4. `backward()`: compute the new ones;
5. `step()`: nudge every weight downhill.

The data is a cloud of points along the line `y = 2x + 1`, with a little
noise. The model is `nn.Linear(1, 1)`, a single neuron that computes
`weight * x + bias`. It starts with random numbers and has to discover the 2
and the 1 on its own. The **optimizer** (`SGD`, stochastic gradient descent)
does the update of lesson 2 for every parameter of the model at once.

Create `lessons/lesson3_linear_regression.py`:

```python file=lessons/lesson3_linear_regression.py
"""Lesson 3: linear regression and the training loop.

We generate points along the line y = 2x + 1 (plus a little noise) and let
a one-neuron model discover the 2 and the 1 on its own. The loop that does
it is the same one every PyTorch training uses, including the Snake agent:

    prediction -> loss -> zero_grad -> backward -> step

Run with: python -m lessons.lesson3_linear_regression
"""

import torch
from torch import nn

TRUE_WEIGHT = 2.0
TRUE_BIAS = 1.0


def make_data(n: int = 100, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """n points with x in [-1, 1] and y = 2x + 1 + noise, both of shape (n, 1)."""
    # A private generator: the data does not depend on, or change, the
    # global random state that initializes the model.
    generator = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=generator) * 2 - 1  # [0, 1) -> [-1, 1)
    noise = torch.randn(n, 1, generator=generator) * 0.1
    y = TRUE_WEIGHT * x + TRUE_BIAS + noise
    return x, y


def train_linear(
    epochs: int = 200, lr: float = 0.1, seed: int = 0, verbose: bool = False
) -> tuple[float, float]:
    """Fit y = weight * x + bias to the data; return the learned (weight, bias)."""
    torch.manual_seed(seed)  # the model's starting weights are random
    x, y = make_data(seed=seed)

    # nn.Linear(1, 1): one input, one output, computing weight * x + bias.
    # Its weight and bias are parameters: tensors with requires_grad=True.
    model = nn.Linear(1, 1)
    # Mean squared error: the average of (prediction - target) ** 2.
    loss_fn = nn.MSELoss()
    # The optimizer does the "x -= lr * x.grad" of lesson 2 for every
    # parameter of the model. SGD is stochastic gradient descent.
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    for epoch in range(epochs):
        prediction = model(x)  # 1. what the model thinks y is
        loss = loss_fn(prediction, y)  # 2. how wrong it is
        optimizer.zero_grad()  # 3. clear the previous gradients
        loss.backward()  # 4. gradient of the loss for every parameter
        optimizer.step()  # 5. nudge every parameter downhill
        if verbose and epoch % 20 == 0:
            print(f"epoch {epoch:3d}: loss = {loss.item():.5f}")

    return model.weight.item(), model.bias.item()


def main() -> None:
    weight, bias = train_linear(verbose=True)
    print(f"\nlearned: y = {weight:.3f} x + {bias:.3f}")
    print(f"true:    y = {TRUE_WEIGHT:.3f} x + {TRUE_BIAS:.3f}")


if __name__ == "__main__":
    main()
```
