import pytest

from agent.learner import Learner
from snake.game import SnakeGame
from train import checkpoint_path, prepare_learner


def test_checkpoint_sits_next_to_the_model(tmp_path):
    assert checkpoint_path(tmp_path / "model.pt") == tmp_path / "model_checkpoint.pt"


def test_fresh_run_refuses_to_overwrite_a_model(tmp_path):
    out = tmp_path / "model.pt"
    out.write_bytes(b"trained weights")
    with pytest.raises(SystemExit, match="--resume"):
        prepare_learner(out, resume=False, seed=0)


def test_resume_needs_a_checkpoint(tmp_path):
    with pytest.raises(SystemExit, match="no checkpoint"):
        prepare_learner(tmp_path / "model.pt", resume=True, seed=0)


def test_resume_continues_from_the_checkpoint(tmp_path):
    out = tmp_path / "model.pt"
    learner = Learner(seed=0)
    game = SnakeGame(seed=0)
    while learner.games < 2:
        learner.step(game)
    learner.save_checkpoint(checkpoint_path(out))

    resumed = prepare_learner(out, resume=True, seed=0)
    assert resumed.games == 2
    assert resumed.save_path == out


def test_fresh_run_starts_from_zero(tmp_path):
    learner = prepare_learner(tmp_path / "model.pt", resume=False, seed=0)
    assert learner.games == 0


def test_fresh_run_builds_the_chosen_net(tmp_path):
    learner = prepare_learner(tmp_path / "cnn.pt", resume=False, seed=0, net="cnn", size=8)
    assert (learner.net, learner.board_size) == ("cnn", 8)


def test_resume_refuses_another_net(tmp_path):
    out = tmp_path / "model.pt"
    Learner(seed=0).save_checkpoint(checkpoint_path(out))
    with pytest.raises(SystemExit, match="leave out --net"):
        prepare_learner(out, resume=True, seed=0, net="cnn")
