"""Tests for the PyTorch lessons in lessons/."""

from lessons import lesson1_tensors


def test_lesson1_runs(capsys):
    lesson1_tensors.main()
    output = capsys.readouterr().out
    assert "1. Creating tensors" in output
    assert "Device" in output
