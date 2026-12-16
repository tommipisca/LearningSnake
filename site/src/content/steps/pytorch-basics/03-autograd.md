---
title: Autograd, derivatives for free
file: lessons/lesson2_autograd.py
run: python -m lessons.lesson2_autograd
expect: "The derivative 10.0, gradients that add up to 20.0, x creeping towards 3 until final x = 3.000000, and a huge number when the learning rate is too large."
---

A network learns by nudging each of its numbers, its **weights**, in the
direction that makes its error smaller. To know that direction you need the
**derivative** of the error with respect to every weight: which way, and how
steeply, the error changes when that weight changes a little.

Working those out by hand for a network with thousands of weights is out of
the question. PyTorch records every operation you do with a tensor created
with `requires_grad=True`, and `backward()` walks back through the record to
compute all the derivatives at once. This is **autograd**.

With derivatives you can do **gradient descent**: take a small step
downhill, again and again. The size of the step is the **learning rate**.
Section 4 shows what happens when it is too large: every step overshoots
further than the last.

Create `lessons/lesson2_autograd.py`:

```python file=lessons/lesson2_autograd.py
"""Lesson 2: autograd, PyTorch's automatic derivatives.

The derivative of a function tells which way, and how steeply, its value
changes when the input changes a little. Training a network means nudging
every weight in the direction that makes the error smaller, so we need the
derivative of the error with respect to every weight. PyTorch computes all
of them for us: this is called autograd.

Run with: python -m lessons.lesson2_autograd
"""

import torch


def derivative_at(x: float) -> float:
    """The derivative of x**2 at x, computed by autograd (it should be 2x)."""
    # requires_grad=True asks PyTorch to record every operation done with
    # this tensor, so it can later work backwards through them.
    x_tensor = torch.tensor(x, requires_grad=True)
    y = x_tensor**2
    # backward() computes dy/dx and stores it in x_tensor.grad.
    y.backward()
    return x_tensor.grad.item()


def minimize_parabola(
    start: float = 0.0, lr: float = 0.1, steps: int = 100, verbose: bool = False
) -> float:
    """Find the x that minimizes (x - 3)**2 by gradient descent.

    lr (learning rate) is the size of each step: too small and it crawls,
    too large and it jumps past the minimum.
    """
    x = torch.tensor(start, requires_grad=True)
    for step in range(steps):
        loss = (x - 3) ** 2
        if verbose and step % 10 == 0:
            print(f"step {step:3d}: x = {x.item():.4f}, loss = {loss.item():.6f}")
        loss.backward()
        # Updating x must not itself be recorded by autograd: no_grad()
        # switches the recording off for this block.
        with torch.no_grad():
            # The gradient points uphill, so step the opposite way.
            x -= lr * x.grad
        # Gradients add up across backward() calls: reset before the next one.
        x.grad.zero_()
    return x.item()


def main() -> None:
    print("=== 1. A derivative ===")
    print("d/dx of x**2 at x = 5:", derivative_at(5.0), "(expected 2 * 5 = 10)")

    print("\n=== 2. Gradients accumulate ===")
    x = torch.tensor(5.0, requires_grad=True)
    (x**2).backward()
    print("after one backward():", x.grad.item())
    (x**2).backward()
    print("after a second backward():", x.grad.item(), "<- added up, hence zero_()")

    print("\n=== 3. Gradient descent on (x - 3)**2 ===")
    final_x = minimize_parabola(verbose=True)
    print(f"final x = {final_x:.6f} (the minimum is at 3)")

    print("\n=== 4. Learning rate too large ===")
    # With lr = 1.1 every step overshoots further than the last one.
    print(f"lr = 1.1 after 20 steps: x = {minimize_parabola(lr=1.1, steps=20):.1f}")


if __name__ == "__main__":
    main()
```

Note the two chores in the loop: `torch.no_grad()` so the update itself is
not recorded, and `grad.zero_()` because gradients add up across calls.
The next lesson hands both to PyTorch.
