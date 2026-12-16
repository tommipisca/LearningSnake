---
title: Tensors, the numbers networks are made of
file: lessons/lesson1_tensors.py
run: python -m lessons.lesson1_tensors
expect: "Eight numbered sections. Check two things: a * b gives [10., 40., 90.] (element by element), and (3,) - (3, 1) has shape torch.Size([3, 3])."
---

A **tensor** is a grid of numbers with any number of dimensions: a single
number, a list (a vector), a table (a matrix), or more. Everything a network
reads, computes and learns is stored in tensors. The 11 numbers that will
describe the Snake game in course 3 are a tensor of shape `(11,)`; the board
as a picture in course 4 is one of shape `(3, 12, 12)`.

Three ideas in this lesson come back all the time:

- **shape**: how many numbers along each dimension. Most bugs in network
  code are shape bugs, so print shapes whenever something looks odd;
- **the matrix product** `@`: every output is a weighted sum of all the
  inputs. That is exactly what one layer of a network computes;
- **broadcasting**: when shapes differ, PyTorch stretches dimensions of size
  1 to match. Handy, and a classic trap, shown in section 5.

Create `lessons/lesson1_tensors.py`:

```python file=lessons/lesson1_tensors.py
"""Lesson 1: tensors, the basic data type of PyTorch.

A tensor is a grid of numbers with any number of dimensions: a single
number, a list (vector), a table (matrix) or more. Everything a neural
network reads, computes and learns is stored in tensors.

Run with: python -m lessons.lesson1_tensors
"""

import torch


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    # Random numbers are repeatable once the seed is fixed.
    torch.manual_seed(0)

    section("1. Creating tensors")
    from_list = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    print("from a list:\n", from_list)
    print("zeros:\n", torch.zeros(2, 3))
    print("random in [0, 1):\n", torch.rand(2, 3))
    print("a range:", torch.arange(5))

    section("2. Shape and type")
    print("shape:", from_list.shape)  # 2 rows, 3 columns
    print("dimensions:", from_list.ndim)
    print("type of from_list:", from_list.dtype)  # decimals: float32
    print("type of arange:", torch.arange(5).dtype)  # whole numbers: int64

    section("3. Element-wise operations")
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([10.0, 20.0, 30.0])
    print("a + b =", a + b)
    print("a * b =", a * b)  # element by element, not a matrix product
    print("a ** 2 =", a**2)
    print("sum:", a.sum(), "mean:", a.mean())

    section("4. Matrix product")
    # (2 x 3) @ (3 x 1) -> (2 x 1). This is what a neural network layer
    # computes: every output is a weighted sum of all the inputs.
    weights = torch.tensor([[0.5], [1.0], [-1.0]])
    print("from_list @ weights =\n", from_list @ weights)

    section("5. Broadcasting")
    # When shapes differ, PyTorch stretches dimensions of size 1 to match.
    column = torch.tensor([[1.0], [2.0], [3.0]])  # shape (3, 1)
    row = torch.tensor([[10.0, 20.0]])  # shape (1, 2)
    print("column + row =\n", column + row)  # shape (3, 2)
    # The classic trap: shape (3,) minus shape (3, 1) silently gives (3, 3),
    # not (3,). Always check shapes when comparing predictions with targets.
    flat = torch.tensor([1.0, 2.0, 3.0])
    print("(3,) - (3, 1) has shape", (flat - column).shape)

    section("6. Indexing and reshaping")
    print("first row:", from_list[0])
    print("second column:", from_list[:, 1])
    print("reshaped to (3, 2):\n", from_list.reshape(3, 2))
    print("(3,) unsqueezed to (3, 1):", flat.unsqueeze(1).shape)

    section("7. Back to plain Python")
    print("a single value with .item():", a.sum().item())
    print("a list with .tolist():", a.tolist())

    section("8. Device")
    # Tensors live on a device: the processor (cpu) or a graphics card.
    print("device of a:", a.device)
    print("NVIDIA GPU (cuda) available:", torch.cuda.is_available())
    print("Intel GPU (xpu) available:", torch.xpu.is_available())


if __name__ == "__main__":
    main()
```
