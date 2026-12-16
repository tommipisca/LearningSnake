---
title: Pin the rules down with tests
file: tests/test_game.py
run: python -m pytest -q
expect: "5 passed, in well under a second."
---

Playing proves the game works today. Tests prove it keeps working when you
change things, and the next courses will build a lot on top of `game.py`.
Each test sets up a position with `load_state`, makes a move and checks one
rule. Install pytest and create a `tests` folder:

```sh
pip install pytest
mkdir tests
```

Then `tests/test_game.py`:

```python file=tests/test_game.py
from snake.game import REWARD_DEATH, REWARD_FOOD, Direction, SnakeGame


def test_moving_keeps_the_length():
    game = SnakeGame(seed=0)
    game.step()
    assert len(game.snake) == 3
    assert game.snake[0] == (11, 10)


def test_eating_grows_and_scores():
    game = SnakeGame(seed=0)
    game.food = (11, 10)  # right in front of the head
    result = game.step()
    assert result.reward == REWARD_FOOD
    assert len(game.snake) == 4
    assert game.score == 1


def test_the_wall_ends_the_game():
    game = SnakeGame(width=5, height=5, seed=0)
    game.load_state([(4, 2), (3, 2), (2, 2)], Direction.RIGHT)
    result = game.step()
    assert result.done and result.reward == REWARD_DEATH


def test_the_head_may_follow_the_tail():
    game = SnakeGame(seed=0)
    # A square: the head moves into the cell the tail is leaving.
    game.load_state([(5, 5), (5, 6), (4, 6), (4, 5)], Direction.UP)
    game.food = (0, 0)
    assert not game.step(Direction.LEFT).done


def test_a_u_turn_is_ignored():
    game = SnakeGame(seed=0)
    game.step(Direction.LEFT)
    assert game.direction is Direction.RIGHT
```

Run the tests from the project folder, so Python finds the `snake` package.
Every time you touch the rules, run them again.

That is the whole game, in about 200 lines. The finished version in the
repository adds a `--size` option for other board shapes. Next, before any
network can play it, you need the tool that builds networks: PyTorch.
