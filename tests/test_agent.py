"""Tests for the agent: actions, state, network and playing."""

import pytest
import torch

from agent.actions import Action, to_direction
from agent.model import QNet, choose_action, load_model, save_model
from agent.state import STATE_LABELS, STATE_SIZE, get_state
from snake.game import Direction, SnakeGame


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


def state_of(game):
    """The state as a {label: value} dict, easier to read in assertions."""
    return dict(zip(STATE_LABELS, get_state(game).tolist()))


def test_state_shape_and_type():
    state = get_state(SnakeGame(20, 20, seed=0))
    assert state.shape == (STATE_SIZE,) == (11,)
    assert state.dtype == torch.float32


def test_direction_is_one_hot():
    state = state_of(SnakeGame(20, 20, seed=0))  # starts moving right
    assert state["moving_right"] == 1
    assert state["moving_left"] + state["moving_up"] + state["moving_down"] == 0


def test_food_flags():
    game = SnakeGame(20, 20, seed=0)  # head at (10, 10)
    game.food = (3, 4)  # up and to the left
    state = state_of(game)
    assert (state["food_left"], state["food_right"]) == (1, 0)
    assert (state["food_up"], state["food_down"]) == (1, 0)
    game.food = (15, 10)  # straight to the right
    state = state_of(game)
    assert (state["food_left"], state["food_right"], state["food_up"], state["food_down"]) == (0, 1, 0, 0)


def test_wall_ahead_is_danger_straight():
    game = SnakeGame(20, 20, seed=0)
    game.load_state([(19, 5), (18, 5), (17, 5)], Direction.RIGHT)
    state = state_of(game)
    assert (state["danger_straight"], state["danger_right"], state["danger_left"]) == (1, 0, 0)


def test_danger_sides_follow_the_heading():
    # Moving up along the left wall: the wall is on the snake's left.
    game = SnakeGame(20, 20, seed=0)
    game.load_state([(0, 5), (0, 6), (0, 7)], Direction.UP)
    state = state_of(game)
    assert (state["danger_straight"], state["danger_right"], state["danger_left"]) == (0, 0, 1)


def test_body_is_danger():
    # Moving down; turning right (west, from the snake's point of view)
    # would hit its own body at (4, 5).
    game = SnakeGame(20, 20, seed=0)
    game.load_state([(5, 5), (5, 4), (4, 4), (4, 5), (4, 6)], Direction.DOWN)
    state = state_of(game)
    assert (state["danger_straight"], state["danger_right"], state["danger_left"]) == (0, 1, 0)


def test_tail_is_not_danger():
    # A 2x2 square moving left: turning left (south) enters the tail's cell,
    # which the tail leaves in the same step.
    game = SnakeGame(20, 20, seed=0)
    game.load_state([(5, 5), (6, 5), (6, 6), (5, 6)], Direction.LEFT)
    assert state_of(game)["danger_left"] == 0


def test_network_scores_every_action():
    model = QNet()
    state = get_state(SnakeGame(20, 20, seed=0))
    assert model(state).shape == (len(Action),)


def test_network_works_on_batches():
    model = QNet()
    batch = torch.stack([get_state(SnakeGame(20, 20, seed=s)) for s in range(5)])
    assert batch.shape == (5, STATE_SIZE)
    assert model(batch).shape == (5, len(Action))


def test_choose_action_picks_highest_score():
    torch.manual_seed(0)
    model = QNet()
    state = get_state(SnakeGame(20, 20, seed=0))
    action = choose_action(model, state)
    assert isinstance(action, Action)
    with torch.no_grad():
        assert action == model(state).argmax().item()


def test_saved_network_predicts_the_same(tmp_path):
    torch.manual_seed(0)
    model = QNet()
    path = tmp_path / "model.pt"
    save_model(model, path)
    loaded = load_model(path)
    state = get_state(SnakeGame(20, 20, seed=0))
    with torch.no_grad():
        assert torch.equal(model(state), loaded(state))
