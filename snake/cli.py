"""The --size option, shared by play.py, watch.py and train.py.

    --size 15       a 15 x 15 board
    --size 30 15    a board 30 cells wide and 15 high
"""

import argparse

MIN_SIDE = 4  # the snake starts 3 cells long, lying across the board


def add_size_option(parser: argparse.ArgumentParser, default: str = "20") -> None:
    # nargs="+": one or more numbers, collected in a list. argparse cannot
    # say "one or two", so read_size checks that.
    parser.add_argument(
        "--size",
        type=int,
        nargs="+",
        metavar="N",
        help=f"board size: one number for N x N, two for WIDTH HEIGHT (default {default})",
    )


def read_size(parser: argparse.ArgumentParser, values: list[int] | None) -> tuple[int, int] | None:
    """(width, height) from the --size numbers, or None if --size was not given."""
    if values is None:
        return None
    if len(values) > 2:
        parser.error("--size takes one number (a square board) or two (width and height)")
    width, height = values if len(values) == 2 else (values[0], values[0])
    if min(width, height) < MIN_SIDE:
        parser.error(f"--size: the board needs at least {MIN_SIDE} cells on each side")
    return width, height
