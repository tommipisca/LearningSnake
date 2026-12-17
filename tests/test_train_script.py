import pytest

from agent.learner import Learner
from snake.game import SnakeGame
from train import checkpoint_path, games_goal, parse_args, prepare_learner, should_resume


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
    learner = prepare_learner(tmp_path / "cnn.pt", resume=False, seed=0, net="cnn", size=(8, 6))
    assert (learner.net, learner.width, learner.height) == ("cnn", 8, 6)


def test_resume_refuses_another_net(tmp_path):
    out = tmp_path / "model.pt"
    Learner(seed=0).save_checkpoint(checkpoint_path(out))
    with pytest.raises(SystemExit, match="leave out --net"):
        prepare_learner(out, resume=True, seed=0, net="cnn")


def test_total_resumes_by_itself_when_there_is_a_checkpoint(tmp_path):
    out = tmp_path / "model.pt"
    assert not should_resume(out, resume=False, total=500)  # nothing to continue yet
    Learner(seed=0).save_checkpoint(checkpoint_path(out))
    assert should_resume(out, resume=False, total=500)
    assert not should_resume(out, resume=False, total=None)  # --games needs --resume


@pytest.mark.parametrize(
    "played, games, total, goal",
    [
        (0, None, None, 300),  # default: 300 games
        (100, 50, None, 150),  # --games adds games
        (100, None, 250, 250),  # --total is the total
        (400, None, 250, 400),  # already past it: nothing to do
    ],
)
def test_games_goal(played, games, total, goal):
    assert games_goal(played, games, total) == goal


def test_games_and_total_cannot_go_together():
    with pytest.raises(SystemExit):
        parse_args(["--games", "10", "--total", "100"])


def test_size_option_gives_width_and_height():
    assert parse_args(["--size", "12"]).size == (12, 12)
    assert parse_args(["--size", "30", "15"]).size == (30, 15)
    assert parse_args([]).size is None


def test_device_defaults_to_the_cpu():
    assert parse_args([]).device == "cpu"


def test_device_can_be_chosen():
    assert parse_args(["--device", "auto"]).device == "auto"


def test_a_new_learner_goes_to_the_chosen_device(tmp_path):
    learner = prepare_learner(tmp_path / "model.pt", resume=False, seed=0, device="cpu")
    assert learner.device.type == "cpu"
    assert next(learner.model.parameters()).device.type == "cpu"
