"""Drawing a SnakeGame with pygame. The game logic never imports this."""

import pygame

from snake.game import SnakeGame

# Colors as (red, green, blue), each from 0 to 255.
BACKGROUND = (25, 26, 46)  # deep indigo
GRID_LINE = (36, 38, 64)
SNAKE_BODY = (196, 186, 160)  # bone
SNAKE_HEAD = (240, 233, 214)
FOOD = (252, 165, 10)  # amber: the colour of reward, as in the network view
TEXT = (232, 230, 240)
DIM_TEXT = (138, 140, 170)
OVERLAY = (0, 0, 0, 160)  # the 4th value is transparency (alpha)

HUD_HEIGHT = 40  # space above the grid for the score
BOARD_PIXELS = 440  # the longer side of the board, whatever its number of cells


def default_cell_size(width: int, height: int) -> int:
    """Cell size that gives the board about BOARD_PIXELS on its longer side."""
    return max(4, BOARD_PIXELS // max(width, height))


def load_font(size: int) -> pygame.font.Font:
    """Bahnschrift (a technical sans that ships with Windows) or pygame's own font."""
    path = pygame.font.match_font("bahnschrift")
    return pygame.font.Font(path, size) if path else pygame.font.Font(None, size + 6)


class Renderer:
    """Opens a window and draws the current state of a game on demand.

    Subclasses can ask for extra room to the right of and below the board
    and fill it in _draw_panel().
    """

    def __init__(
        self,
        game: SnakeGame,
        cell_size: int | None = None,
        extra_width: int = 0,
        extra_height: int = 0,
    ) -> None:
        pygame.init()
        self.game = game
        self.cell_size = cell_size or default_cell_size(game.width, game.height)
        cell_size = self.cell_size
        self.board_rect = pygame.Rect(
            0, 0, game.width * cell_size, game.height * cell_size + HUD_HEIGHT
        )
        self.screen = pygame.display.set_mode(
            (self.board_rect.width + extra_width, self.board_rect.height + extra_height)
        )
        pygame.display.set_caption("LearningSnake")
        self.font = load_font(24)
        self.small_font = load_font(17)

    def _cell_rect(self, x: int, y: int) -> pygame.Rect:
        """The on-screen rectangle of grid cell (x, y), with a 1px gap."""
        size = self.cell_size
        return pygame.Rect(x * size + 1, y * size + 1 + HUD_HEIGHT, size - 2, size - 2)

    def draw(self) -> None:
        """Draw the whole frame and show it."""
        game = self.game
        self.screen.fill(BACKGROUND)

        # Faint lines between cells make positions easier to read.
        size = self.cell_size
        bottom = HUD_HEIGHT + game.height * size
        for x in range(game.width + 1):
            pygame.draw.line(self.screen, GRID_LINE, (x * size, HUD_HEIGHT), (x * size, bottom))
        for y in range(game.height + 1):
            pixel_y = HUD_HEIGHT + y * size
            pygame.draw.line(self.screen, GRID_LINE, (0, pixel_y), (game.width * size, pixel_y))

        if game.food is not None:
            pygame.draw.ellipse(self.screen, FOOD, self._cell_rect(*game.food))

        # Draw the body first and the head last, so the head is always on top.
        for x, y in list(game.snake)[1:]:
            pygame.draw.rect(self.screen, SNAKE_BODY, self._cell_rect(x, y), border_radius=4)
        pygame.draw.rect(self.screen, SNAKE_HEAD, self._cell_rect(*game.snake[0]), border_radius=6)

        score = self.font.render(f"Score {game.score}", True, TEXT)
        self.screen.blit(score, (12, (HUD_HEIGHT - score.get_height()) // 2))

        if game.done:
            self._draw_game_over()

        self._draw_panel()
        pygame.display.flip()

    def _draw_panel(self) -> None:
        """Draw the extra room: nothing here, subclasses fill it in."""

    def _draw_game_over(self) -> None:
        """Dim the board and show the end-of-game message."""
        # A surface with SRCALPHA can be semi-transparent.
        shade = pygame.Surface(self.board_rect.size, pygame.SRCALPHA)
        shade.fill(OVERLAY)
        self.screen.blit(shade, self.board_rect.topleft)

        title = self.font.render("You win!" if self.game.won else "Game over", True, TEXT)
        hint = self.small_font.render("R to restart, Esc to quit", True, TEXT)
        center_x, center_y = self.board_rect.center
        self.screen.blit(title, title.get_rect(center=(center_x, center_y - 15)))
        self.screen.blit(hint, hint.get_rect(center=(center_x, center_y + 15)))

    def close(self) -> None:
        pygame.quit()
