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
