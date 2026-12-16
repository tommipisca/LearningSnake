---
title: What a convolution sees
file: conv_demo.py
run: python conv_demo.py
expect: "A 12 by 12 grid. The 1s mark every cell with an obstacle right above it: the whole second row under the top wall, the side walls, and one cell just below the snake's body segment."
---

A dense layer, like the ones of course 3, connects every input to every
neuron. Given a picture it would have to learn separately that a wall above
the head is dangerous in each of the 144 positions where the head could be.

A **convolution** works differently. It slides a small filter, 3 by 3
cells, over the whole picture and, at every position, measures how much the
patch under it looks like the filter. The same 9 numbers are used
everywhere, so a pattern learned in one place is recognised in all of them.

To see it, set a filter by hand: a single 1 in the cell above the centre.
Wherever there is an obstacle right above a cell, the filter answers 1.
Create `conv_demo.py`:

```python file=conv_demo.py
"""One convolution filter, set by hand: it answers 1 under every obstacle."""

import torch
from torch import nn

from agent.grid_state import OBSTACLE, get_grid_state
from snake.game import SnakeGame

picture = get_grid_state(SnakeGame(10, 10, seed=0)).float()  # (3, 12, 12)

# One channel in, one channel out, a 3x3 filter. padding=1 keeps the size.
conv = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
with torch.no_grad():
    conv.weight.zero_()
    conv.weight[0, 0, 0, 1] = 1.0  # [out, in, row, column]: the cell above

response = conv(picture[OBSTACLE].unsqueeze(0))  # (1, 12, 12)
print(response[0].int())
```

Your network will have 16 filters in its first layer and will learn their
numbers by itself, through the same training as course 3. Some will become
"wall ahead", some "food to the right", and some patterns no human would
think of. Later layers combine them into larger ones.
