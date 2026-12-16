"""The training window: the board, the network deciding, and the progress so far.

    +--------------+--------------------------------+
    |    board     |   network: inputs -> hidden    |
    |              |            -> move scores      |
    +--------------+--------------------------------+
    |  status and numbers   |   score chart         |
    +-----------------------+-----------------------+
"""

import time
from collections.abc import Sequence
from typing import NamedTuple

import pygame

from agent.introspect import ConvSnapshot, NetworkSnapshot
from agent.learner import LastMove
from snake.game import SnakeGame
from snake.render import (
    BACKGROUND,
    DIM_TEXT,
    FOOD,
    GRID_LINE,
    HUD_HEIGHT,
    SNAKE_HEAD,
    TEXT,
    Renderer,
    default_cell_size,
)
from viz.conv_view import CONV_WIDTH, ConvView
from viz.network_view import NetworkView, heat

NETWORK_WIDTH = 660
PANEL_MIN_HEIGHT = 480  # the network views need this much, even next to a wide, low board
STRIP_HEIGHT = 150
STRIP_BACKGROUND = (32, 33, 58)
SCORE_LINE = (88, 90, 130)
AVERAGE_WINDOW = 50  # games in the moving average
MOVE_FLASH_SECONDS = 0.35
BATCH_FLASH_SECONDS = 1.2


class TrainingStats(NamedTuple):
    """The numbers the window shows, provided by the training loop."""

    games: int
    total_games: int
    record: int
    scores: Sequence[int]
    epsilon: float
    watching: bool
    steps_per_second: float
    finished: bool


def moving_average(values: Sequence[float], window: int) -> list[float]:
    """The mean of the last `window` values (fewer at the start), at every position."""
    averages = []
    total = 0.0
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]  # drop the value leaving the window
        averages.append(total / min(i + 1, window))
    return averages


class TrainingWindow(Renderer):
    def __init__(self, game: SnakeGame, batch_size: int | None, net: str = "mlp") -> None:
        # Each network has its own view, of its own width.
        view_class, view_width = (ConvView, CONV_WIDTH) if net == "cnn" else (NetworkView, NETWORK_WIDTH)
        cell_size = default_cell_size(game.width, game.height)
        board_height = game.height * cell_size + HUD_HEIGHT
        panel_height = max(board_height, PANEL_MIN_HEIGHT)
        extra_height = panel_height - board_height + STRIP_HEIGHT
        super().__init__(game, cell_size, extra_width=view_width, extra_height=extra_height)
        self.network_view = view_class(
            pygame.Rect(self.board_rect.right, 0, view_width, panel_height),
            self.font,
            self.small_font,
            batch_size,
        )
        self.strip_rect = pygame.Rect(0, panel_height, self.screen.get_width(), STRIP_HEIGHT)
        self.stats: TrainingStats | None = None
        self.snapshot: NetworkSnapshot | ConvSnapshot | None = None
        self.last_move: LastMove | None = None
        self._move_flash_at = 0.0
        self._batch_flash_at = 0.0
        self._games_seen = 0

    def show(self, stats: TrainingStats, snap: NetworkSnapshot | ConvSnapshot, last_move: LastMove | None) -> None:
        """Draw a frame with the latest numbers, starting flashes when something was learned."""
        now = time.perf_counter()
        # Flashes only while watching: at full speed the agent learns
        # thousands of times a second and everything would flash nonstop.
        if stats.watching:
            if last_move is not None and last_move is not self.last_move:
                self._move_flash_at = now
            # Only a learner that learns from a batch at the end of a game
            # has a batch_size here; the classic DQN learns at every step.
            if stats.games > self._games_seen and self.network_view.batch_size:
                self._batch_flash_at = now
        self._games_seen = stats.games
        self.stats, self.snapshot, self.last_move = stats, snap, last_move
        self.draw()

    def _flash(self, started: float, duration: float) -> float:
        """1 when a flash starts, fading to 0 after duration seconds."""
        return max(0.0, 1 - (time.perf_counter() - started) / duration)

    def _draw_panel(self) -> None:
        if self.stats is None or self.snapshot is None:
            return
        watching = self.stats.watching
        self.network_view.draw(
            self.screen,
            self.snapshot,
            self.last_move if watching else None,
            self._flash(self._move_flash_at, MOVE_FLASH_SECONDS) if watching else 0.0,
            self._flash(self._batch_flash_at, BATCH_FLASH_SECONDS) if watching else 0.0,
        )
        self._draw_strip()

    def _draw_strip(self) -> None:
        stats = self.stats
        strip = self.strip_rect
        pygame.draw.rect(self.screen, STRIP_BACKGROUND, strip)
        left, top = strip.left + 24, strip.top + 18

        if stats.finished:
            status, color = "Training finished", SNAKE_HEAD
        elif stats.watching:
            status, color = "Watching the network play", heat(0.9)
        else:
            status, color = "Training at full speed", FOOD
        self.screen.blit(self.font.render(status, True, color), (left, top))
        hint = "V switches between watching and full speed, Esc stops"
        self.screen.blit(self.small_font.render(hint, True, DIM_TEXT), (left, top + 32))

        recent = stats.scores[-AVERAGE_WINDOW:]
        average = sum(recent) / len(recent) if recent else 0.0
        numbers = [
            f"Game {stats.games} of {stats.total_games}",
            f"Record {stats.record}",
            f"Average {average:.1f} over the last {AVERAGE_WINDOW} games",
            f"Random moves {stats.epsilon:.0%}",
        ]
        if not stats.finished:
            numbers.append(f"{stats.steps_per_second:,.0f} moves per second")
        for i, text in enumerate(numbers):
            column, row = divmod(i, 3)
            position = (left + column * 250, top + 66 + row * 22)
            self.screen.blit(self.small_font.render(text, True, TEXT), position)

        chart = pygame.Rect(strip.left + 590, strip.top + 18, strip.width - 614, strip.height - 46)
        self._draw_chart(chart, stats.scores)

    def _draw_chart(self, area: pygame.Rect, scores: Sequence[int]) -> None:
        """Every game's score (dim) and the moving average (bright)."""
        pygame.draw.rect(self.screen, BACKGROUND, area)
        pygame.draw.rect(self.screen, GRID_LINE, area, width=1)
        label = self.small_font.render(
            f"Score per game, and its average over {AVERAGE_WINDOW} games", True, DIM_TEXT
        )
        self.screen.blit(label, (area.left, area.bottom + 4))
        if len(scores) < 2:
            return

        top = max(max(scores), 1)
        top_label = self.small_font.render(str(top), True, DIM_TEXT)
        self.screen.blit(top_label, (area.left + 6, area.top + 4))

        def to_points(values: Sequence[float]) -> list[tuple[float, float]]:
            # Game i goes from the left edge (first game) to the right edge
            # (last game); a score goes from the bottom (0) to the top (record).
            last = len(values) - 1
            return [
                (area.left + area.width * i / last, area.bottom - area.height * v / top)
                for i, v in enumerate(values)
            ]

        pygame.draw.lines(self.screen, SCORE_LINE, False, to_points(scores))
        pygame.draw.lines(
            self.screen, heat(0.85), False, to_points(moving_average(scores, AVERAGE_WINDOW)), 2
        )

