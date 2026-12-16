"""Tests for stage 5: the grid state and the convolutional network."""

import pytest
import torch

from agent.actions import Action, to_direction
from agent.grid_state import FOOD, HEAD, OBSTACLE, get_grid_state
from agent.introspect import snapshot
from agent.learner import REPLAY_START, Learner
from agent.model import ConvQNet, QNet, build_net, load_model, save_model
from agent.play import play_episode
from snake.game import Direction, SnakeGame


def game_with(body, direction, food, size=6, width=None, height=None):
    game = SnakeGame(width or size, height or size, seed=0)
    game.load_state(body, direction)
    game.food = food
    return game


def cells(grid, channel):
    """The (row, column) positions set to 1 in one channel."""
    return {tuple(p) for p in grid[channel].nonzero().tolist()}


def test_grid_shape_and_type():
    grid = get_grid_state(SnakeGame(10, 10, seed=0))
    assert grid.shape == (3, 12, 12)  # one cell of wall on every side
    assert grid.dtype == torch.uint8


def test_walls_and_body_are_obstacles_but_not_the_tail():
    # Heading up: the picture is not rotated, cell (x, y) is at row y+1, column x+1.
    game = game_with([(2, 2), (2, 3), (2, 4)], Direction.UP, food=(5, 0))
    grid = get_grid_state(game)
    border = {(r, c) for r in range(8) for c in range(8) if r in (0, 7) or c in (0, 7)}
    # The head is not an obstacle either: it has its own channel.
    assert cells(grid, OBSTACLE) == border | {(4, 3)}
    assert cells(grid, HEAD) == {(3, 3)}
    assert cells(grid, FOOD) == {(1, 6)}


@pytest.mark.parametrize("direction", list(Direction))
def test_food_ahead_is_always_above_the_head(direction):
    # Whatever the heading, the picture is turned so the snake looks up.
    head = (3, 3)
    behind = (3 - direction.dx, 3 - direction.dy)
    ahead = (3 + 2 * direction.dx, 3 + 2 * direction.dy)
    grid = get_grid_state(game_with([head, behind], direction, food=ahead, size=7))
    (head_row, head_col), = cells(grid, HEAD)
    assert cells(grid, FOOD) == {(head_row - 2, head_col)}


@pytest.mark.parametrize("direction", list(Direction))
def test_food_on_the_right_turn_is_on_the_right(direction):
    right = to_direction(Action.TURN_RIGHT, direction)
    head = (3, 3)
    behind = (3 - direction.dx, 3 - direction.dy)
    food = (3 + 2 * right.dx, 3 + 2 * right.dy)
    grid = get_grid_state(game_with([head, behind], direction, food=food, size=7))
    (head_row, head_col), = cells(grid, HEAD)
    assert cells(grid, FOOD) == {(head_row, head_col + 2)}


def test_rectangular_board_sits_in_a_square_of_wall():
    # A 6x3 board heading up: the picture is 8x8, rows below the board are wall.
    game = game_with([(2, 1), (2, 2)], Direction.UP, food=(5, 0), width=6, height=3)
    grid = get_grid_state(game)
    assert grid.shape == (3, 8, 8)
    board = {(r, c) for r in range(1, 4) for c in range(1, 7)}
    everything = {(r, c) for r in range(8) for c in range(8)}
    # Only 2 cells of snake, and the tail does not count: no body obstacle.
    assert cells(grid, OBSTACLE) == everything - board
    assert cells(grid, FOOD) == {(1, 6)}


@pytest.mark.parametrize("direction", list(Direction))
def test_food_ahead_on_a_rectangular_board(direction):
    head = (3, 2)
    behind = (3 - direction.dx, 2 - direction.dy)
    ahead = (3 + direction.dx, 2 + direction.dy)
    game = game_with([head, behind], direction, food=ahead, width=7, height=5)
    grid = get_grid_state(game)
    (head_row, head_col), = cells(grid, HEAD)
    assert cells(grid, FOOD) == {(head_row - 1, head_col)}


def test_conv_net_scores_one_grid_and_a_batch():
    net = ConvQNet(10, 10)
    grid = get_grid_state(SnakeGame(10, 10, seed=0))
    assert net(grid).shape == (len(Action),)
    assert net(torch.stack([grid] * 5)).shape == (5, len(Action))


def test_each_net_sees_the_game_its_own_way():
    game = SnakeGame(10, 10, seed=0)
    assert QNet().observe(game).shape == (11,)
    assert ConvQNet(10, 10).observe(game).shape == (3, 12, 12)


def test_build_net_by_name():
    assert isinstance(build_net("mlp", 20), QNet)
    assert isinstance(build_net("cnn", 12, 6), ConvQNet)
    with pytest.raises(ValueError):
        build_net("rnn", 20)


def test_model_file_remembers_which_net(tmp_path):
    torch.manual_seed(0)
    net = ConvQNet(8, 8)
    save_model(net, tmp_path / "cnn.pt")
    loaded = load_model(tmp_path / "cnn.pt")
    assert isinstance(loaded, ConvQNet) and (loaded.width, loaded.height) == (8, 8)
    grid = get_grid_state(SnakeGame(8, 8, seed=0))
    assert torch.equal(loaded(grid), net(grid))


def test_conv_net_on_a_rectangular_board(tmp_path):
    net = ConvQNet(12, 6)
    grid = get_grid_state(SnakeGame(12, 6, seed=0))
    assert grid.shape == (3, 14, 14)
    assert net(grid).shape == (len(Action),)
    save_model(net, tmp_path / "wide.pt")
    loaded = load_model(tmp_path / "wide.pt")
    assert (loaded.width, loaded.height) == (12, 6)


def test_stage_5_conv_model_files_still_load(tmp_path):
    # Stage 5 saved square boards as "board_size".
    net = ConvQNet(8, 8)
    torch.save({"config": {"net": "cnn", "board_size": 8}, "weights": net.state_dict()}, tmp_path / "c.pt")
    loaded = load_model(tmp_path / "c.pt")
    assert (loaded.width, loaded.height) == (8, 8)


def test_old_model_files_still_load(tmp_path):
    # Stage 3 and 4 saved the bare state_dict of a QNet.
    net = QNet()
    torch.save(net.state_dict(), tmp_path / "old.pt")
    assert isinstance(load_model(tmp_path / "old.pt"), QNet)


def test_conv_net_plays_a_whole_game():
    torch.manual_seed(0)
    score = play_episode(ConvQNet(8, 8), SnakeGame(8, 8, seed=0))
    assert score >= 0


def test_learner_trains_the_conv_net():
    learner = Learner(seed=0, net="cnn", width=8, height=8, batch_size=32)
    game = SnakeGame(8, 8, seed=0)
    while learner.games < 2:
        learner.step(game)
    assert isinstance(learner.model, ConvQNet)
    assert len(learner.memory) > 0


def test_checkpoint_brings_back_the_right_net(tmp_path):
    learner = Learner(seed=0, net="cnn", width=8, height=8, batch_size=32)
    game = SnakeGame(8, 8, seed=0)
    while learner.games < 1:
        learner.step(game)
    learner.save_checkpoint(tmp_path / "c.pt")

    resumed = Learner.from_checkpoint(tmp_path / "c.pt", seed=3)
    assert isinstance(resumed.model, ConvQNet) and (resumed.width, resumed.height) == (8, 8)
    assert resumed.games == 1
    with pytest.raises(ValueError, match="another network"):
        Learner(net="mlp").load_checkpoint(tmp_path / "c.pt")


def test_conv_snapshot_matches_the_network():
    torch.manual_seed(0)
    net = ConvQNet(8, 8)
    grid = get_grid_state(SnakeGame(8, 8, seed=0))
    snap = snapshot(net, grid)
    with torch.no_grad():
        assert torch.allclose(snap.q_values, net(grid))
    assert [tuple(m.shape) for m in snap.feature_maps] == [(16, 10, 10), (32, 5, 5), (32, 3, 3)]
    assert all((m >= 0).all() for m in snap.feature_maps)  # after ReLU


def test_conv_net_learns_from_a_batch_at_every_step():
    learner = Learner(seed=0, net="cnn", width=8, height=8)
    assert learner.replay_every_step and learner.batch_size == 32
    game = SnakeGame(8, 8, seed=0)
    for _ in range(REPLAY_START - 1):
        learner.step(game)
    assert learner.trainer.steps == 0  # not enough moves remembered yet
    learner.step(game)
    learner.step(game)
    assert learner.trainer.steps == 2  # one batch per step from now on


@pytest.mark.slow
def test_conv_net_training_improves_the_score():
    torch.set_num_threads(1)  # as train.py does: much faster for small networks
    learner = Learner(seed=0, net="cnn", width=10, height=10)
    game = SnakeGame(10, 10, seed=0)
    while learner.games < 400:
        learner.step(game)
    first, last = learner.scores[:50], learner.scores[-50:]
    assert sum(last) / 50 > sum(first) / 50 + 3


def test_stage_5_checkpoints_still_resume(tmp_path):
    learner = Learner(seed=0, net="cnn", width=8, height=8)
    checkpoint = {
        "config": {"net": "cnn", "board_size": 8},  # how stage 5 wrote it
        "model": learner.model.state_dict(),
        "optimizer": learner.trainer.optimizer.state_dict(),
        "games": 5,
        "record": 2,
        "scores": [0, 1, 2, 0, 1],
    }
    torch.save(checkpoint, tmp_path / "c.pt")
    resumed = Learner.from_checkpoint(tmp_path / "c.pt")
    assert (resumed.net, resumed.width, resumed.height, resumed.games) == ("cnn", 8, 8, 5)
