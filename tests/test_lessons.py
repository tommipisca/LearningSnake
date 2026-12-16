"""Tests for the PyTorch lessons in lessons/."""

import torch

from lessons import (
    lesson1_tensors,
    lesson2_autograd,
    lesson3_linear_regression,
    lesson4_tiny_network,
)


def test_lesson1_runs(capsys):
    lesson1_tensors.main()
    output = capsys.readouterr().out
    assert "1. Creating tensors" in output
    assert "Device" in output


def test_derivative_of_square():
    # d/dx of x**2 is 2x, so at x = 5 it is 10.
    assert lesson2_autograd.derivative_at(5.0) == 10.0


def test_gradient_descent_finds_minimum():
    # (x - 3)**2 is smallest at x = 3.
    assert abs(lesson2_autograd.minimize_parabola() - 3.0) < 1e-3


def test_gradient_descent_without_steps_stays_put():
    assert lesson2_autograd.minimize_parabola(start=0.0, steps=0) == 0.0


def test_linear_data_has_column_shape():
    # Shape (n, 1), not (n,): see the broadcasting trap in lesson 1.
    x, y = lesson3_linear_regression.make_data(50)
    assert x.shape == (50, 1)
    assert y.shape == (50, 1)


def test_linear_regression_learns_slope_and_intercept():
    weight, bias = lesson3_linear_regression.train_linear()
    assert abs(weight - 2.0) < 0.1
    assert abs(bias - 1.0) < 0.1


def test_linear_regression_is_repeatable():
    assert lesson3_linear_regression.train_linear(seed=7) == lesson3_linear_regression.train_linear(seed=7)


def test_sine_data_has_column_shape():
    x, y = lesson4_tiny_network.make_sine_data()
    assert x.shape == (200, 1)
    assert y.shape == (200, 1)


def test_untrained_network_is_bad():
    # Without training the network is useless: this is what training fixes.
    torch.manual_seed(0)
    model = lesson4_tiny_network.TinyNet()
    assert lesson4_tiny_network.evaluate(model) > 0.1


def test_tiny_network_learns_sine():
    _, loss = lesson4_tiny_network.train_sine()
    assert loss < 0.01


def test_tiny_network_is_repeatable():
    _, first = lesson4_tiny_network.train_sine(epochs=50, seed=3)
    _, second = lesson4_tiny_network.train_sine(epochs=50, seed=3)
    assert first == second


def test_saved_model_predicts_the_same(tmp_path):
    model, _ = lesson4_tiny_network.train_sine(epochs=50)
    path = tmp_path / "tiny_net.pt"
    lesson4_tiny_network.save_model(model, path)
    loaded = lesson4_tiny_network.load_model(path)
    x, _ = lesson4_tiny_network.make_sine_data()
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))
