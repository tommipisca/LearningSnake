"""Tests for the keyboard turn buffer in snake/controls.py."""

from snake.controls import TurnQueue
from snake.game import Direction, SnakeGame


def test_turn_is_returned_once():
    turns = TurnQueue()
    turns.push(Direction.UP, current=Direction.RIGHT)
    assert turns.pop() is Direction.UP
    assert turns.pop() is None


def test_opposite_of_current_is_ignored():
    turns = TurnQueue()
    turns.push(Direction.LEFT, current=Direction.RIGHT)
    assert turns.pop() is None


def test_same_as_current_is_ignored():
    turns = TurnQueue()
    turns.push(Direction.RIGHT, current=Direction.RIGHT)
    assert turns.pop() is None


def test_quick_up_then_left_becomes_two_turns():
    # Moving right, the player presses up and left within one frame.
    # Each turn must be applied on its own step, never left directly.
    turns = TurnQueue()
    turns.push(Direction.UP, current=Direction.RIGHT)
    turns.push(Direction.LEFT, current=Direction.RIGHT)
    assert turns.pop() is Direction.UP
    assert turns.pop() is Direction.LEFT


def test_quick_turns_never_kill_the_snake():
    game = SnakeGame(20, 20, seed=0)
    turns = TurnQueue()
    turns.push(Direction.UP, current=game.direction)
    turns.push(Direction.LEFT, current=game.direction)
    assert not game.step(turns.pop()).done
    assert not game.step(turns.pop()).done
    assert game.snake[0] == (9, 9)


def test_queue_is_limited():
    turns = TurnQueue(max_size=2)
    for direction in (Direction.UP, Direction.LEFT, Direction.DOWN):
        turns.push(direction, current=Direction.RIGHT)
    assert turns.pop() is Direction.UP
    assert turns.pop() is Direction.LEFT
    assert turns.pop() is None


def test_clear_empties_the_queue():
    turns = TurnQueue()
    turns.push(Direction.UP, current=Direction.RIGHT)
    turns.clear()
    assert turns.pop() is None
