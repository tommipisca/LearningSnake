"""Drawing the convolutional network as it decides.

From left to right: the picture it sees (turned so the snake heads up),
the feature maps of its first two layers, and the move scores. A feature
map is what one filter found at every position of the picture: bright
where its pattern is present.
"""

import pygame
import torch

from agent.grid_state import FOOD, HEAD, OBSTACLE
from agent.introspect import ConvSnapshot
from agent.learner import LastMove
from snake.render import BACKGROUND, DIM_TEXT, FOOD as FOOD_COLOR, SNAKE_BODY, SNAKE_HEAD
from viz.network_view import IDLE, NetworkView, heat

CONV_WIDTH = 720
PICTURE_SIZE = 132  # pixels of the input picture, whatever the board size
TILE = 30  # pixels of one feature map
TILE_GAP = 5
TILE_COLUMNS = 8
SHOWN_LAYERS = 2  # the third layer's maps are too small to read

# The heat colours of 256 levels, as a table: colouring a whole feature map
# is then one indexing operation instead of a Python loop over its cells.
HEAT_TABLE = torch.tensor([heat(i / 255) for i in range(256)], dtype=torch.uint8)
IDLE_COLOR = torch.tensor(IDLE, dtype=torch.uint8)


def to_surface(colors: torch.Tensor, size: int) -> pygame.Surface:
    """A (rows, columns, 3) tensor of colours as a square image of size pixels."""
    rows, columns, _ = colors.shape
    image = pygame.image.frombuffer(colors.contiguous().numpy().tobytes(), (columns, rows), "RGB")
    # scale keeps cells sharp: each cell becomes a block of identical pixels.
    return pygame.transform.scale(image, (size, size))


def heat_map(values: torch.Tensor, top: float) -> torch.Tensor:
    """Colours for a feature map: hotter for larger values, IDLE where 0."""
    levels = (values / top * 255).clamp(0, 255).long()
    colors = HEAT_TABLE[levels]  # (rows, columns, 3)
    colors[values <= 0] = IDLE_COLOR
    return colors


class ConvView(NetworkView):
    """Reuses the move scores of NetworkView; draws the rest differently."""

    def _layout(self) -> None:
        left = self.rect.left + 24
        middle = self.rect.top + self.rect.height / 2
        self.picture_pos = (left, middle - PICTURE_SIZE / 2 - 20)
        # One block of tiles per layer, one under the other, centred as a whole.
        heights = [filters // TILE_COLUMNS * (TILE + TILE_GAP) - TILE_GAP for filters in (16, 32)]
        block_gap = 44  # room for the caption of the next block
        y = middle - (sum(heights[:SHOWN_LAYERS]) + block_gap * (SHOWN_LAYERS - 1)) / 2 + 10
        tiles_left = left + PICTURE_SIZE + 36
        self.blocks = []
        for height in heights[:SHOWN_LAYERS]:
            self.blocks.append((tiles_left, y))
            y += height + block_gap
        x = self.rect.right - 196
        self.output_points = [(x, middle + (i - 1) * 70) for i in range(3)]

    def draw(
        self,
        screen: pygame.Surface,
        snap: ConvSnapshot,
        last_move: LastMove | None,
        move_flash: float,
        batch_flash: float,
    ) -> None:
        self._draw_picture(screen, snap.inputs)
        for (left, top), maps, name in zip(self.blocks, snap.feature_maps, ("First", "Second")):
            caption = f"{name} layer: {len(maps)} filters"
            screen.blit(self.small_font.render(caption, True, DIM_TEXT), (left, top - 26))
            self._draw_maps(screen, maps, left, top)
        self._draw_outputs(screen, snap.q_values, last_move, move_flash, batch_flash)
        caption = self.small_font.render("Score of each move", True, DIM_TEXT)
        x, y = self.output_points[0]
        screen.blit(caption, caption.get_rect(midbottom=(x + 60, y - 50)))

    def _draw_picture(self, screen: pygame.Surface, grid: torch.Tensor) -> None:
        """The three channels in the game's own colours, on one picture."""
        side = grid.shape[1]
        colors = torch.tensor(BACKGROUND, dtype=torch.uint8).repeat(side, side, 1)
        for channel, color in ((OBSTACLE, SNAKE_BODY), (FOOD, FOOD_COLOR), (HEAD, SNAKE_HEAD)):
            colors[grid[channel] == 1] = torch.tensor(color, dtype=torch.uint8)
        x, y = self.picture_pos
        screen.blit(self.small_font.render("What it sees", True, DIM_TEXT), (x, y - 26))
        screen.blit(to_surface(colors, PICTURE_SIZE), (x, y))
        for i, line in enumerate(("Turned so the", "snake heads up")):
            note = self.small_font.render(line, True, DIM_TEXT)
            screen.blit(note, (x, y + PICTURE_SIZE + 10 + i * 20))

    def _draw_maps(self, screen: pygame.Surface, maps: torch.Tensor, left: int, top: int) -> None:
        # One scale for the whole layer, so maps can be compared with each other.
        top_value = max(maps.max().item(), 1e-6)
        for i, values in enumerate(maps):
            row, column = divmod(i, TILE_COLUMNS)
            position = (left + column * (TILE + TILE_GAP), top + row * (TILE + TILE_GAP))
            screen.blit(to_surface(heat_map(values, top_value), TILE), position)
