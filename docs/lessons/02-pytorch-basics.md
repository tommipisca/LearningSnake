# Lesson 2 – PyTorch basics

Four small scripts in `lessons/`, independent of the game. Each one adds a
single idea; together they contain everything the Snake agent will need.

```powershell
python -m lessons.lesson1_tensors
python -m lessons.lesson2_autograd
python -m lessons.lesson3_linear_regression
python -m lessons.lesson4_tiny_network
```

## 1. Tensors

A tensor is a grid of numbers with any number of dimensions. Networks read,
compute and store everything as tensors, and operations apply to whole
tensors at once, with no Python loops.

- **Shape** is the first thing to check. Most PyTorch bugs are shape bugs.
- `*` multiplies element by element; `@` is the matrix product, which is
  what a network layer computes (weighted sums of its inputs).
- **Broadcasting** stretches dimensions of size 1 to make shapes match.
  It is convenient and dangerous: `(n,) - (n, 1)` silently gives `(n, n)`.
  Keep data and predictions as columns of shape `(n, 1)`.
- `.item()` and `.tolist()` turn tensors back into plain Python values.

## 2. Autograd and gradient descent

With `requires_grad=True` PyTorch records every operation on a tensor.
`loss.backward()` walks that record backwards and stores, in each tensor's
`.grad`, how the loss changes when that tensor changes.

Gradient descent repeats: compute the loss, compute its gradient, take a small
step against the gradient (downhill). Two details matter:

- gradients **add up** across `backward()` calls, so they must be reset
  before each step;
- the **learning rate** sets the step size: too small is slow, too large
  overshoots and can diverge.

## 3. The training loop

Every training in PyTorch, the agent's included, is this loop:

```python
prediction = model(x)          # 1. forward pass
loss = loss_fn(prediction, y)  # 2. how wrong it is
optimizer.zero_grad()          # 3. reset gradients
loss.backward()                # 4. gradients for every parameter
optimizer.step()               # 5. move every parameter downhill
```

- `nn.Linear(inputs, outputs)` holds the parameters (weights and bias).
- `nn.MSELoss()` averages the squared errors.
- The optimizer (`SGD`, `Adam`) updates all `model.parameters()` at once.
- The loss stops falling once only noise is left: a model cannot predict
  randomness.

## 4. Neural networks

A network is a class that inherits from `nn.Module`, builds its layers in
`__init__` and says how data flows through them in `forward`. Linear layers
alone can only draw straight lines; a non-linear function between them
(`nn.ReLU`, which zeroes negative values) lets the network bend its output
into almost any shape.

- `Adam` adapts the step size of each parameter and usually trains faster
  than SGD with less tuning.
- `torch.no_grad()` turns off recording when only measuring or predicting.
- `model.state_dict()` holds the learned numbers: save it with `torch.save`,
  load it into a fresh model with `load_state_dict`, using
  `torch.load(path, weights_only=True)` so a file can never run code.
- `model.eval()` switches a loaded model to inference mode.

## What the Snake agent will reuse

- The state of the game becomes a tensor of shape `(batch, 11)`.
- A small `nn.Module` like `TinyNet`, with 11 inputs and 3 outputs (one
  score per move), picks the move with the highest score.
- The same five-line loop trains it, with `Adam` and `MSELoss`.
- The best model is saved with its `state_dict` and loaded to watch it play.
