"""Choosing where the networks compute, and computing there.

The tests marked gpu run on every graphics card PyTorch can see: on a
computer without one they are skipped.
"""

import pytest
import torch

from agent.device import DEVICES, accelerators, device_name, pick_device
from agent.introspect import snapshot
from agent.learner import Learner
from agent.model import choose_action, load_model, save_model
from snake.game import SnakeGame


def no_gpu(monkeypatch, cuda=False, xpu=False):
    """Pretend which graphics cards PyTorch can see."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    if hasattr(torch, "xpu"):
        monkeypatch.setattr(torch.xpu, "is_available", lambda: xpu)


def test_cpu_is_always_there():
    assert pick_device("cpu") == torch.device("cpu")


def test_auto_falls_back_to_the_cpu(monkeypatch):
    no_gpu(monkeypatch)
    assert pick_device("auto") == torch.device("cpu")
    assert accelerators() == []


def test_auto_prefers_an_nvidia_gpu(monkeypatch):
    no_gpu(monkeypatch, cuda=True)
    assert pick_device("auto") == torch.device("cuda")


@pytest.mark.skipif(not hasattr(torch, "xpu"), reason="this PyTorch has no XPU support at all")
def test_auto_finds_an_intel_gpu(monkeypatch):
    no_gpu(monkeypatch, xpu=True)
    assert pick_device("auto") == torch.device("xpu")


@pytest.mark.parametrize("name, hint", [("cuda", "CUDA build"), ("xpu", "XPU build")])
def test_a_missing_gpu_says_what_to_install(monkeypatch, name, hint):
    no_gpu(monkeypatch)
    with pytest.raises(SystemExit, match=hint):
        pick_device(name)


def test_an_unknown_device_is_refused():
    with pytest.raises(ValueError, match="tpu"):
        pick_device("tpu")


def test_every_choice_is_listed():
    assert DEVICES == ("cpu", "cuda", "xpu", "auto")


def test_the_cpu_has_a_name():
    assert device_name(torch.device("cpu")) == "cpu"


# ---------- on a real graphics card ----------

gpus = pytest.mark.parametrize("gpu", accelerators() or [pytest.param("none", marks=pytest.mark.skip("no GPU"))])


@gpus
@pytest.mark.parametrize("net, size", [("mlp", 20), ("cnn", 6)])
def test_training_runs_on_the_gpu(gpu, net, size):
    learner = Learner(seed=0, net=net, width=size, height=size, device=gpu, batch_size=8)
    game = SnakeGame(size, size, seed=0)
    while learner.games < 3:
        learner.step(game)
    # Enough moves in memory for the convolutional network's batches too.
    for _ in range(1200):
        learner.step(game)
    assert all(p.device.type == gpu for p in learner.model.parameters())
    assert learner.scores


@gpus
def test_a_gpu_model_plays_and_loads_on_the_cpu(gpu, tmp_path):
    learner = Learner(seed=0, device=gpu)
    game = SnakeGame(seed=0)
    state = learner.model.observe(game)  # made on the CPU, like every state
    assert choose_action(learner.model, state) in range(3)
    snap = snapshot(learner.model, state)
    assert snap.q_values.device.type == "cpu"  # ready to be drawn

    save_model(learner.model, tmp_path / "model.pt")
    model = load_model(tmp_path / "model.pt")  # a computer without a GPU
    assert next(model.parameters()).device.type == "cpu"


@gpus
def test_a_gpu_checkpoint_resumes_on_the_cpu(gpu, tmp_path):
    learner = Learner(seed=0, device=gpu)
    game = SnakeGame(seed=0)
    while learner.games < 2:
        learner.step(game)
    learner.save_checkpoint(tmp_path / "checkpoint.pt")

    resumed = Learner.from_checkpoint(tmp_path / "checkpoint.pt", seed=0)
    resumed.step(SnakeGame(seed=0))
    assert resumed.games == 2
    assert next(resumed.model.parameters()).device.type == "cpu"
