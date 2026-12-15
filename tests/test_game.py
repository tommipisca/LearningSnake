"""Tests for the pure game logic in snake/game.py."""

import pytest

from snake.game import REWARD_DEATH, REWARD_FOOD, Direction, SnakeGame


def test_reset_places_snake_in_center():
    game = SnakeGame(20, 20)
    assert list(game.snake) == [(10, 10), (9, 10), (8, 10)]
    assert game.direction is Direction.RIGHT
    assert game.score == 0
    assert not game.done


def test_step_moves_forward():
    game = SnakeGame(20, 20)
    result = game.step()
    assert game.snake[0] == (11, 10)
    assert len(game.snake) == 3
    assert not result.done
    assert result.reward == 0


def test_turn_changes_direction():
    game = SnakeGame(20, 20)
    game.step(Direction.UP)
    assert game.snake[0] == (10, 9)
    assert game.direction is Direction.UP


def test_opposite_direction_is_ignored():
    game = SnakeGame(20, 20)
    result = game.step(Direction.LEFT)
    assert game.snake[0] == (11, 10)
    assert game.direction is Direction.RIGHT
    assert not result.done


def test_wall_collision_ends_game():
    game = SnakeGame(20, 20)
    for _ in range(9):
        assert not game.step().done
    result = game.step()
    assert result.done
    assert result.reward == REWARD_DEATH
    assert game.done


def test_self_collision_ends_game():
    game = SnakeGame(20, 20)
    # Head at (5, 5) moving left, body curls below it.
    game.load_state([(5, 5), (6, 5), (6, 6), (5, 6), (4, 6)], Direction.LEFT)
    result = game.step(Direction.DOWN)  # (5, 6) is part of the body
    assert result.done
    assert result.reward == REWARD_DEATH


def test_moving_into_vacating_tail_is_legal():
    game = SnakeGame(20, 20)
    # A 2x2 square: the head moves into the cell the tail is leaving.
    game.load_state([(5, 5), (6, 5), (6, 6), (5, 6)], Direction.LEFT)
    result = game.step(Direction.DOWN)
    assert not result.done
    assert list(game.snake) == [(5, 6), (5, 5), (6, 5), (6, 6)]


def test_is_collision():
    game = SnakeGame(20, 20)
    assert game.is_collision((-1, 0))
    assert game.is_collision((20, 5))
    assert game.is_collision((5, 20))
    assert game.is_collision((9, 10))  # body
    assert not game.is_collision((0, 0))


@pytest.mark.parametrize("width, height", [(3, 10), (4, 0)])
def test_invalid_size_raises(width, height):
    with pytest.raises(ValueError):
        SnakeGame(width, height)


def test_food_never_on_snake():
    for seed in range(200):
        game = SnakeGame(20, 20, seed=seed)
        assert game.food is not None
        assert game.food not in game.snake


def test_same_seed_same_food():
    first, second = SnakeGame(20, 20, seed=42), SnakeGame(20, 20, seed=42)
    assert first.food is not None
    assert first.food == second.food


def test_eating_grows_and_scores():
    game = SnakeGame(20, 20, seed=0)
    game.food = (11, 10)
    result = game.step()
    assert result.reward == REWARD_FOOD
    assert result.score == 1
    assert not result.done
    # The tail stays where it was: the snake is one cell longer.
    assert list(game.snake) == [(11, 10), (10, 10), (9, 10), (8, 10)]
    assert game.steps_since_food == 0
    assert game.food is not None
    assert game.food not in game.snake


def test_full_grid_is_a_win():
    game = SnakeGame(4, 1)
    assert game.food == (3, 0)  # the only free cell
    result = game.step()
    assert result.done
    assert result.reward == REWARD_FOOD
    assert game.won
    assert game.food is None


def test_starvation_ends_game():
    game = SnakeGame(20, 20, starvation_factor=1)
    game.food = (0, 0)  # far away, behind the snake
    # The limit is starvation_factor * len(snake) = 3 steps without food.
    for _ in range(3):
        assert not game.step().done
    result = game.step()
    assert result.done
    assert result.reward == REWARD_DEATH


def test_step_after_done_raises():
    game = SnakeGame(4, 1)
    game.step()  # eats the only food and wins
    with pytest.raises(RuntimeError):
        game.step()
