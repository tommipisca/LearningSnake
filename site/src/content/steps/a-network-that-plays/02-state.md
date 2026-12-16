---
title: The game as 11 numbers
file: agent/state.py
run: python -c "from agent.state import get_state; from snake.game import SnakeGame; print(get_state(SnakeGame(seed=1)))"
expect: "A tensor of 11 ones and zeros. The fifth (moving right) is 1, because every game starts heading right."
---

A network reads numbers, not pixels or snakes, so the game has to be
described as numbers. You could hand it the whole board; course 4 does
exactly that. Here you'll hand it **11 carefully chosen yes-or-no
questions**, answered with 1 or 0:

| Numbers | Question |
| --- | --- |
| 3 | Is there danger straight ahead, to the right, to the left? |
| 4 | Am I moving left, right, up, down? (exactly one is 1) |
| 4 | Is the food to my left, right, above, below? |

That is all the network will ever see. It cannot see its own body beyond
the next cell, so it will sometimes trap itself in a dead end, and you'll
watch it happen. That limit is what course 4 removes.

The danger checks reuse the game's own `is_collision`, with one subtlety:
the cell the tail is leaving is safe, as you saw in course 1. Create
`agent/state.py`:

```python file=agent/state.py
"""What the agent sees: the game reduced to 11 numbers, each 0 or 1."""

import torch

from agent.actions import Action, to_direction
from snake.game import Direction, Point, SnakeGame

# The meaning of each position in the state tensor, in order.
STATE_LABELS = (
    # Would the move kill the snake? Relative to its heading.
    "danger_straight",
    "danger_right",
    "danger_left",
    # Where the snake is heading (exactly one of these is 1).
    "moving_left",
    "moving_right",
    "moving_up",
    "moving_down",
    # Where the food is, compared with the head.
    "food_left",
    "food_right",
    "food_up",
    "food_down",
)
STATE_SIZE = len(STATE_LABELS)


def _is_danger(game: SnakeGame, point: Point) -> bool:
    """True if moving the head to point ends the game."""
    # The tail leaves its cell in the same step, so moving there is safe.
    # (Food is never on the tail, so the snake is not growing on that move.)
    return game.is_collision(point) and point != game.snake[-1]


def get_state(game: SnakeGame) -> torch.Tensor:
    """The current state of the game as a float32 tensor of shape (11,)."""
    head_x, head_y = game.snake[0]

    def cell_after(action: Action) -> Point:
        direction = to_direction(action, game.direction)
        return head_x + direction.dx, head_y + direction.dy

    # With no food left (the grid is full) all food flags are 0.
    food_x, food_y = game.food if game.food is not None else (head_x, head_y)

    values = [
        _is_danger(game, cell_after(Action.STRAIGHT)),
        _is_danger(game, cell_after(Action.TURN_RIGHT)),
        _is_danger(game, cell_after(Action.TURN_LEFT)),
        game.direction is Direction.LEFT,
        game.direction is Direction.RIGHT,
        game.direction is Direction.UP,
        game.direction is Direction.DOWN,
        food_x < head_x,
        food_x > head_x,
        food_y < head_y,  # y grows downwards, so smaller y is higher up
        food_y > head_y,
    ]
    # True/False become 1.0/0.0: networks compute with numbers only.
    return torch.tensor(values, dtype=torch.float32)
```

`STATE_LABELS` is not needed for the network itself; it gives each number a
name, handy when you print a state and wonder what it means.
