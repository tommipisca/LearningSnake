---
title: Draw the board
file: snake/render.py
run: python -c "from snake.game import SnakeGame; from snake.render import Renderer; import pygame; r = Renderer(SnakeGame()); r.draw(); pygame.time.wait(2000); r.close()"
expect: A window with a dark grid, a three-cell snake in the middle and one amber food cell, which closes after two seconds.
---

Now the game gets a face. Drawing lives in its own module that **reads** a
`SnakeGame` and never changes it, and `game.py` never imports pygame. That
split is what will let the network play thousands of games without opening
a window: drawing every frame would make training many times slower.

pygame draws onto a `Surface`, the window's picture, and shows it all at
once with `display.flip()`. Every frame repaints everything from scratch:
fill the background, draw the grid lines, the food, the body, then the head
on top. Create `snake/render.py`:

```python file=snake/render.py
"""Drawing a SnakeGame with pygame. The game logic never imports this."""

import pygame

from snake.game import SnakeGame

# Colors as (red, green, blue), each from 0 to 255.
BACKGROUND = (25, 26, 46)  # deep indigo
GRID_LINE = (36, 38, 64)
SNAKE_BODY = (196, 186, 160)  # bone
SNAKE_HEAD = (240, 233, 214)
FOOD = (252, 165, 10)  # amber
TEXT = (232, 230, 240)
OVERLAY = (0, 0, 0, 160)  # the 4th value is transparency (alpha)

HUD_HEIGHT = 40  # space above the grid for the score


class Renderer:
    """Opens a window and draws the current state of a game on demand."""

    def __init__(self, game: SnakeGame, cell_size: int = 22) -> None:
        pygame.init()
        self.game = game
        self.cell_size = cell_size
        self.board_rect = pygame.Rect(
            0, 0, game.width * cell_size, game.height * cell_size + HUD_HEIGHT
        )
        self.screen = pygame.display.set_mode(self.board_rect.size)
        pygame.display.set_caption("LearningSnake")
        self.font = pygame.font.Font(None, 30)
        self.small_font = pygame.font.Font(None, 23)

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

        # The body first and the head last, so the head is always on top.
        for x, y in list(game.snake)[1:]:
            pygame.draw.rect(self.screen, SNAKE_BODY, self._cell_rect(x, y), border_radius=4)
        pygame.draw.rect(self.screen, SNAKE_HEAD, self._cell_rect(*game.snake[0]), border_radius=6)

        score = self.font.render(f"Score {game.score}", True, TEXT)
        self.screen.blit(score, (12, (HUD_HEIGHT - score.get_height()) // 2))

        if game.done:
            self._draw_game_over()
        pygame.display.flip()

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
```

`_cell_rect` turns grid coordinates into pixels. Shrinking every cell by one
pixel on each side leaves a thin gap between body segments, so you can
count them.
