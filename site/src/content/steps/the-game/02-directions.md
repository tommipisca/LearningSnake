---
title: Directions that know their opposite
file: snake/game.py
run: python -c "from snake.game import Direction; print(Direction.UP.opposite())"
expect: Direction.DOWN
---

Before any snake, the game needs a grid and a way to move on it. A cell is a
pair `(x, y)`: `(0, 0)` is the top-left corner, `x` grows to the right and
`y` grows **downwards**, as on every screen.

A direction is then just how much `x` and `y` change in one step. An `Enum`
gives the four directions names, and each one stores its `(dx, dy)` as its
value. The order matters: listed clockwise, turning right is one step
forward in the list and turning left one step back. The network will rely on
that in course 3.

Create `snake/game.py` with this:

```python file=snake/game.py
"""Pure Snake game logic, with no graphics.

Keeping this module free of pygame lets an agent play thousands of games
per minute without opening a window.
"""

import random
from collections import deque
from enum import Enum
from typing import NamedTuple, Sequence

# A cell on the grid as (x, y). (0, 0) is the top-left corner; y grows downwards.
type Point = tuple[int, int]

REWARD_FOOD = 10.0
REWARD_DEATH = -10.0


class Direction(Enum):
    """The four absolute directions, listed clockwise."""

    UP = (0, -1)
    RIGHT = (1, 0)
    DOWN = (0, 1)
    LEFT = (-1, 0)

    @property
    def dx(self) -> int:
        return self.value[0]

    @property
    def dy(self) -> int:
        return self.value[1]

    def opposite(self) -> "Direction":
        return Direction((-self.dx, -self.dy))
```

`opposite()` flips both numbers and looks the result up: `Direction((0, 1))`
finds the member whose value is `(0, 1)`, which is `DOWN`. The snake will
use it to refuse a U-turn into its own neck.

`REWARD_FOOD` and `REWARD_DEATH` mean nothing to a human player. They are
what a network will learn from: +10 for eating, -10 for dying. They live
here, in the rules, because they are part of the game the network plays.
