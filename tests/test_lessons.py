"""Tests for the PyTorch lessons in lessons/."""

from lessons import lesson1_tensors, lesson2_autograd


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
