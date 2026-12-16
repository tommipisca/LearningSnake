"""Letting a network play: look at the state, pick an action, take a step."""

from torch import nn

from agent.actions import to_direction
from agent.model import choose_action
from agent.state import get_state
from snake.game import SnakeGame, StepResult


def play_step(model: nn.Module, game: SnakeGame) -> StepResult:
    """One step of the game, with the move chosen by the network."""
    action = choose_action(model, get_state(game))
    return game.step(to_direction(action, game.direction))


def play_episode(model: nn.Module, game: SnakeGame) -> int:
    """Play one whole game, without a window; return the final score.

    Every game ends: the snake dies, fills the grid, or hits the
    starvation limit of SnakeGame.
    """
    while not game.done:
        play_step(model, game)
    return game.score
