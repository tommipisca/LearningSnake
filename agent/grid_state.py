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
