"""Tests for training: replay memory, Q-learning step and the learner."""

import random

import pytest
import torch

from agent.actions import Action
from agent.memory import ReplayMemory, Transition
from agent.learner import Learner, train
from agent.model import QNet, choose_action
from agent.state import STATE_SIZE, get_state
from agent.trainer import QTrainer
from snake.game import SnakeGame
from viz.training_window import moving_average


def make_transition(value: float, done: bool = False) -> Transition:
    state = torch.full((STATE_SIZE,), value)
    return Transition(state, Action.STRAIGHT, 1.0, state + 1, done)


def test_memory_forgets_oldest_when_full():
    memory = ReplayMemory(capacity=3)
    for value in range(5):
        memory.push(make_transition(float(value)))
    assert len(memory) == 3
    remembered = {t.state[0].item() for t in memory.transitions}
    assert remembered == {2.0, 3.0, 4.0}


def test_memory_sample_is_stacked_into_batches():
    memory = ReplayMemory(capacity=100)
    for value in range(10):
        memory.push(make_transition(float(value), done=value == 9))
    states, actions, rewards, next_states, dones = memory.sample(4, random.Random(0))
    assert states.shape == next_states.shape == (4, STATE_SIZE)
    assert actions.shape == rewards.shape == dones.shape == (4,)
    assert actions.dtype == torch.int64
    assert rewards.dtype == dones.dtype == torch.float32


def test_memory_sample_never_exceeds_its_size():
    memory = ReplayMemory(capacity=100)
    for value in range(3):
        memory.push(make_transition(float(value)))
    states, *_ = memory.sample(1000, random.Random(0))
    assert states.shape == (3, STATE_SIZE)


def test_sampling_an_empty_memory_raises():
    with pytest.raises(ValueError):
        ReplayMemory(capacity=10).sample(5, random.Random(0))


def test_targets_ignore_the_future_after_game_over():
    torch.manual_seed(0)
    model = QNet()
    trainer = QTrainer(model, gamma=0.9)
    next_states = torch.rand(2, STATE_SIZE)
    rewards = torch.tensor([10.0, 10.0])
    dones = torch.tensor([1.0, 0.0])
    targets = trainer.compute_targets(rewards, next_states, dones)
    with torch.no_grad():
        best_next = model(next_states).max(dim=1).values
    assert targets.shape == (2,)
    assert targets[0] == 10.0  # the game ended: nothing comes after
    assert torch.isclose(targets[1], 10.0 + 0.9 * best_next[1])


def test_train_step_moves_q_value_toward_target():
    torch.manual_seed(0)
    model = QNet()
    trainer = QTrainer(model, lr=0.001)
    state = torch.rand(1, STATE_SIZE)
    action = torch.tensor([Action.TURN_LEFT])
    reward = torch.tensor([10.0])
    done = torch.tensor([1.0])

    def q_value() -> float:
        with torch.no_grad():
            return model(state)[0, Action.TURN_LEFT].item()

    before = abs(q_value() - 10.0)
    for _ in range(100):
        loss = trainer.train_step(state, action, reward, state, done)
    assert isinstance(loss, float)
    assert abs(q_value() - 10.0) < before / 10


def test_epsilon_decreases_linearly_then_stays():
    learner = Learner(seed=0, epsilon_start=1.0, epsilon_end=0.01, exploration_games=100)
    assert learner.epsilon == 1.0
    learner.games = 50
    assert learner.epsilon == pytest.approx(0.505)
    for games in (100, 500):
        learner.games = games
        assert learner.epsilon == pytest.approx(0.01)


def test_act_explores_when_epsilon_is_high():
    learner = Learner(seed=0, epsilon_start=1.0)
    state = get_state(SnakeGame(seed=0))
    assert {learner.act(state) for _ in range(100)} == set(Action)


def test_act_follows_the_network_when_epsilon_is_zero():
    learner = Learner(seed=0, epsilon_start=0.0, epsilon_end=0.0)
    state = get_state(SnakeGame(seed=0))
    assert learner.act(state) == choose_action(learner.model, state)


def test_a_finished_game_is_counted_and_restarted():
    learner = Learner(seed=0)
    game = SnakeGame(seed=0)
    steps = 0
    while learner.games == 0:
        learner.step(game)
        steps += 1
    assert len(learner.scores) == 1
    assert len(learner.memory) == steps
    assert not game.done  # already reset for the next game


def test_new_record_saves_the_model(tmp_path):
    path = tmp_path / "best.pt"
    learner = Learner(seed=0, save_path=path)
    learner.act = lambda state: Action.STRAIGHT
    game = SnakeGame(4, 1)  # going straight eats the only food and wins
    learner.step(game)
    assert learner.record == 1
    assert path.exists()


def test_train_is_repeatable():
    assert train(games=3, seed=1) == train(games=3, seed=1)


@pytest.mark.slow
def test_training_improves_the_score():
    scores = train(games=150, seed=0)
    first, last = scores[:30], scores[-30:]
    assert sum(last) / len(last) > sum(first) / len(first) + 5


def test_moving_average():
    assert moving_average([1, 2, 3, 4], window=2) == [1.0, 1.5, 2.5, 3.5]
    assert moving_average([], window=5) == []


def test_last_move_records_action_and_error():
    learner = Learner(seed=0, epsilon_start=0.0, epsilon_end=0.0)
    game = SnakeGame(4, 1)  # going straight eats the only food and wins
    learner.model.layers[-1].bias.data[Action.STRAIGHT] = 100.0  # make the network pick it
    state = get_state(game)
    with torch.no_grad():
        q_before = learner.model(state)[Action.STRAIGHT].item()
    learner.step(game)
    move = learner.last_move
    assert move.action is Action.STRAIGHT
    assert move.random is False
    # The game ended with +10, so the target is exactly 10.
    assert move.error == pytest.approx(10.0 - q_before)


def test_random_moves_are_flagged():
    learner = Learner(seed=0, epsilon_start=1.0)
    game = SnakeGame(seed=0)
    learner.step(game)
    assert learner.last_move.random is True


def play_games(learner: Learner, game: SnakeGame, games: int) -> None:
    while learner.games < games:
        learner.step(game)


def test_checkpoint_restores_everything(tmp_path):
    learner = Learner(seed=0)
    play_games(learner, SnakeGame(seed=0), 3)
    path = tmp_path / "model_checkpoint.pt"
    learner.save_checkpoint(path)

    restored = Learner(seed=1)  # different starting weights
    restored.load_checkpoint(path)
    for saved, loaded in zip(learner.model.parameters(), restored.model.parameters()):
        assert torch.equal(saved, loaded)
    assert (restored.games, restored.record, restored.scores) == (3, learner.record, learner.scores)
    assert restored.epsilon == learner.epsilon
    # Adam's running averages come back too, not only the weights.
    saved_state = learner.trainer.optimizer.state_dict()["state"][0]["exp_avg"]
    loaded_state = restored.trainer.optimizer.state_dict()["state"][0]["exp_avg"]
    assert torch.equal(saved_state, loaded_state)


def test_resumed_learner_keeps_counting(tmp_path):
    learner = Learner(seed=0)
    play_games(learner, SnakeGame(seed=0), 2)
    learner.save_checkpoint(tmp_path / "c.pt")

    resumed = Learner(seed=0)
    resumed.load_checkpoint(tmp_path / "c.pt")
    play_games(resumed, SnakeGame(seed=0), 3)
    assert len(resumed.scores) == 3
    assert resumed.scores[:2] == learner.scores


def batch_of_two():
    states = torch.rand(2, STATE_SIZE)
    return states, torch.tensor([0, 1]), torch.tensor([1.0, 0.0]), torch.rand(2, STATE_SIZE), torch.zeros(2)


def test_target_network_stays_frozen_between_syncs():
    torch.manual_seed(0)
    model = QNet()
    trainer = QTrainer(model, target_sync=3)
    batch = batch_of_two()
    before = trainer.compute_targets(*batch[2:])
    trainer.train_step(*batch)
    trainer.train_step(*batch)
    # The live network has changed, the targets have not.
    assert torch.equal(trainer.compute_targets(*batch[2:]), before)
    trainer.train_step(*batch)  # third step: the target catches up
    for live, frozen in zip(model.parameters(), trainer.target_model.parameters()):
        assert torch.equal(live, frozen)


def test_without_target_sync_the_live_network_gives_the_targets():
    trainer = QTrainer(QNet())
    assert trainer.target_model is trainer.model
