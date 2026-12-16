"""Tests for the --size option shared by play.py, watch.py and train.py."""

import argparse

import pytest

from snake.cli import add_size_option, read_size


def parse(*argv):
    parser = argparse.ArgumentParser()
    add_size_option(parser)
    args = parser.parse_args(argv)
    return read_size(parser, args.size)


def test_no_size_means_the_default():
    assert parse() is None


def test_one_number_makes_a_square_board():
    assert parse("--size", "15") == (15, 15)


def test_two_numbers_are_width_and_height():
    assert parse("--size", "10", "20") == (10, 20)


def test_three_numbers_are_refused():
    with pytest.raises(SystemExit):
        parse("--size", "1", "2", "3")


def test_too_small_boards_are_refused():
    with pytest.raises(SystemExit):
        parse("--size", "3", "10")
