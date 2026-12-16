---
title: Three moves instead of four
file: agent/actions.py
run: python -c "from agent.actions import Action, to_direction; from snake.game import Direction; print(to_direction(Action.TURN_LEFT, Direction.UP))"
expect: Direction.LEFT. Turning left while heading up means heading left.
---

The network will play through the same `step()` you wrote in course 1.
What it has to decide is the move, and the first design choice is how to
describe moves.

The game thinks in four absolute directions: up, right, down, left. The
network gets three **relative** moves instead, seen from the snake's head:
straight, turn right, turn left. Two advantages:

- three outputs instead of four, so less to learn;
- no move means "go back", so the network cannot even choose the deadly
  U-turn.

Remember the clockwise order of `Direction` from course 1? Turning right is
one step forward in that list, turning left one step back, and `% 4` wraps
around from `LEFT` to `UP`. Make an `agent` package next to `snake`, with an
empty `agent/__init__.py`, then create `agent/actions.py`:

```python file=agent/actions.py
"""The agent's three moves, relative to where the snake is heading."""

from enum import IntEnum

from snake.game import Direction

# Directions in clockwise order, as Direction lists them.
_CLOCKWISE = list(Direction)


class Action(IntEnum):
    """A move seen from the snake's head.

    Relative moves have two advantages over the four absolute directions:
    the network only has 3 outputs instead of 4, and it can never choose
    the deadly U-turn because no action means "go back".

    IntEnum members are also plain integers, so an Action can be used
    directly as the index of the network's output.
    """

    STRAIGHT = 0
    TURN_RIGHT = 1
    TURN_LEFT = 2


def to_direction(action: Action, current: Direction) -> Direction:
    """The absolute direction the snake takes after the action."""
    index = _CLOCKWISE.index(current)
    if action is Action.TURN_RIGHT:
        index += 1  # one step clockwise
    elif action is Action.TURN_LEFT:
        index -= 1  # one step counter-clockwise
    # % 4 wraps around: after LEFT comes UP again, before UP comes LEFT.
    return _CLOCKWISE[index % len(_CLOCKWISE)]
```

`IntEnum` members are also plain integers: `Action.TURN_LEFT` is 2. That
lets an action be used directly as the position of its score in the
network's output.
