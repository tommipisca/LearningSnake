"""Tests for the agent: actions, state, network and playing."""

import pytest

from agent.actions import Action, to_direction
from snake.game import Direction


@pytest.mark.parametrize(
    "current, right, left",
    [
        (Direction.UP, Direction.RIGHT, Direction.LEFT),
        (Direction.RIGHT, Direction.DOWN, Direction.UP),
        (Direction.DOWN, Direction.LEFT, Direction.RIGHT),
        (Direction.LEFT, Direction.UP, Direction.DOWN),
    ],
)
def test_relative_actions(current, right, left):
    assert to_direction(Action.STRAIGHT, current) is current
    assert to_direction(Action.TURN_RIGHT, current) is right
    assert to_direction(Action.TURN_LEFT, current) is left


@pytest.mark.parametrize("current", list(Direction))
def test_no_action_reverses(current):
    for action in Action:
        assert to_direction(action, current) is not current.opposite()
