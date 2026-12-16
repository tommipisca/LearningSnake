---
title: The board as a picture
file: agent/grid_state.py
run: python -c "from agent.grid_state import get_grid_state; from snake.game import SnakeGame; print(get_grid_state(SnakeGame(10, 10, seed=0))[0])"
expect: "The obstacle channel: a 12 by 12 grid with a frame of 1s all around (the wall) and a single 1 inside, the middle segment of the snake. The head has its own channel, and the tail is left out because it moves away on the next step. The snake starts heading right, but the picture is turned so the body sits below the head."
---

The small network of course 3 sees 11 numbers and nothing else, so it
walks into dead ends it cannot see. This course gives a network the
**whole board**, as a picture, and lets it work out for itself what
matters.

The picture is a tensor of shape `(3, side, side)`. Like the red, green and
blue of a photo it has three **channels**, but each with its own meaning:
obstacles, the head, the food. A cell is 1 where the thing is and 0
elsewhere. Three details make it much easier to learn from:

- **a border of wall** all around, so the walls are part of the picture;
- **always square**: a rectangular board would sit in a corner of a square
  and the rest would be wall. This course sticks to square boards;
- **turned so the snake always heads up**. Straight is then always up and
  right is always right, so the network does not have to learn every
  situation four times, once per heading.

The picture is stored as `uint8`, one byte per cell instead of four: the
replay memory holds 50,000 of them. Create `agent/grid_state.py`:

```python file=agent/grid_state.py
"""What the convolutional network sees: the whole board as a small picture.

The picture has 3 channels, like the red, green and blue of a photo, but
each with its own meaning: obstacles, the head, the food. A cell is 1 where
the thing is and 0 elsewhere.

Three details make the picture easier to learn from:
- A border of wall cells all around, so the network sees the walls.
- The picture is always square: a rectangular board sits in its top-left
  corner and the space left over is wall. A square keeps its shape when
  turned, so the network always gets pictures of the same size.
- The picture is turned so the snake always heads up. "Straight" is then
  always up, "turn right" always right: the network does not have to learn
  every situation four times, once per heading.
"""

import torch

from snake.game import Direction, SnakeGame

OBSTACLE, HEAD, FOOD = 0, 1, 2  # channel numbers
CHANNELS = 3


def grid_side(width: int, height: int) -> int:
    """Side of the square picture: the longer side of the board plus one wall cell on each side."""
    return max(width, height) + 2


def get_grid_state(game: SnakeGame) -> torch.Tensor:
    """The board as a (3, side, side) tensor of 0s and 1s, heading up.

    uint8 (one byte per cell) instead of float32 (four bytes) keeps the
    replay memory four times smaller; the network converts to floats.
    """
    side = grid_side(game.width, game.height)
    grid = torch.zeros(CHANNELS, side, side, dtype=torch.uint8)

    # Wall everywhere, then the board cleared out of it. A tensor is indexed
    # [channel, row, column], and row = y, column = x; every position moves
    # by one because of the wall border.
    grid[OBSTACLE] = 1
    grid[OBSTACLE, 1 : game.height + 1, 1 : game.width + 1] = 0
    head, *body = game.snake
    for x, y in body[:-1]:  # the tail leaves its cell in the next step
        grid[OBSTACLE, y + 1, x + 1] = 1
    grid[HEAD, head[1] + 1, head[0] + 1] = 1
    if game.food is not None:
        grid[FOOD, game.food[1] + 1, game.food[0] + 1] = 1

    # rot90 turns the picture a quarter turn anticlockwise, k times.
    # Directions are listed clockwise from UP, so heading RIGHT (1) needs
    # one anticlockwise turn to point up, DOWN (2) two, LEFT (3) three.
    turns = list(Direction).index(game.direction)
    return torch.rot90(grid, k=turns, dims=(1, 2))
```

A tensor is indexed `[channel, row, column]`, and a row is `y` and a column
is `x`, so cell `(x, y)` lands at `[c, y + 1, x + 1]`: the `+ 1` skips the
wall border. `torch.rot90` turns the picture a quarter turn, `k` times.
