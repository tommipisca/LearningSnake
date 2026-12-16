"""Drawing the network as it decides: inputs, hidden neurons, move scores.

Colours follow brain-imaging heat maps: the more a neuron or a connection
pushes a value up, the hotter it glows (violet, red, amber, pale yellow).
Connections that push a value down are drawn in a cool steel blue.
"""

import pygame
import torch

from agent.actions import Action
from agent.introspect import NetworkSnapshot
from agent.learner import LastMove
from snake.render import DIM_TEXT, FOOD, GRID_LINE, TEXT

# Heat ramp from cold to hot, as (position, colour).
HEAT = [
    (0.00, (58, 22, 102)),
    (0.35, (150, 34, 106)),
    (0.65, (226, 86, 52)),
    (0.85, (252, 165, 10)),
    (1.00, (252, 245, 170)),
]
COOL = (96, 140, 190)  # negative contributions
IDLE = (46, 48, 82)  # a neuron or input that is off

INPUT_NAMES = [
    "Danger ahead", "Danger right", "Danger left",
    "Heading left", "Heading right", "Heading up", "Heading down",
    "Food to the left", "Food to the right", "Food above", "Food below",
]  # fmt: skip
INPUT_GROUPS = (3, 4, 4)  # danger, heading, food: drawn with gaps between
ACTION_NAMES = {Action.STRAIGHT: "Straight", Action.TURN_RIGHT: "Turn right", Action.TURN_LEFT: "Turn left"}

HIDDEN_COLUMNS = 8  # the 256 hidden neurons as a block of 8 x 32 dots
HIDDEN_PITCH = 12
MAX_INPUT_LINKS = 90  # strongest connections drawn per layer
MAX_OUTPUT_LINKS = 60


def heat(value: float) -> tuple[int, int, int]:
    """The heat colour for a value in [0, 1]."""
    value = min(max(value, 0.0), 1.0)
    for (low, low_color), (high, high_color) in zip(HEAT, HEAT[1:]):
        if value <= high:
            t = (value - low) / (high - low)
            return tuple(round(a + (b - a) * t) for a, b in zip(low_color, high_color))
    return HEAT[-1][1]


class NetworkView:
    def __init__(
        self,
        rect: pygame.Rect,
        font: pygame.font.Font,
        small_font: pygame.font.Font,
        batch_size: int | None,
    ) -> None:
        self.rect = rect
        self.font = font
        self.small_font = small_font
        self.batch_size = batch_size
        self._layout()

    def _layout(self) -> None:
        """Fix where every node sits; only colours change from frame to frame."""
        top, height = self.rect.top + 70, self.rect.height - 100
        # Inputs: 11 nodes in three groups, centred vertically.
        step, gap = 28, 18
        inputs_height = step * (sum(INPUT_GROUPS) - 1) + gap * (len(INPUT_GROUPS) - 1)
        y = top + (height - inputs_height) / 2
        x = self.rect.left + 170
        self.input_points = []
        for size in INPUT_GROUPS:
            for _ in range(size):
                self.input_points.append((x, y))
                y += step
            y += gap  # the next group starts after an extra gap
        # Hidden: a block of dots in the middle.
        rows = 256 // HIDDEN_COLUMNS
        block_top = top + (height - HIDDEN_PITCH * (rows - 1)) / 2
        block_left = self.rect.left + 300
        self.hidden_points = [
            (block_left + (i % HIDDEN_COLUMNS) * HIDDEN_PITCH, block_top + (i // HIDDEN_COLUMNS) * HIDDEN_PITCH)
            for i in range(256)
        ]
        # Outputs: three nodes on the right, with room for their scores.
        x = self.rect.right - 210
        middle = top + height / 2
        self.output_points = [(x, middle + (i - 1) * 70) for i in range(len(Action))]

    def draw(
        self,
        screen: pygame.Surface,
        snap: NetworkSnapshot,
        last_move: LastMove | None,
        move_flash: float,
        batch_flash: float,
    ) -> None:
        """Draw one frame. The flashes are intensities in [0, 1] that fade over time."""
        self._draw_captions(screen)
        links = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        self._draw_links(links, snap.input_to_hidden, self.input_points, self.hidden_points, MAX_INPUT_LINKS)
        self._draw_links(links, snap.hidden_to_output, self.hidden_points, self.output_points, MAX_OUTPUT_LINKS)
        screen.blit(links, (0, 0))
        self._draw_inputs(screen, snap.inputs)
        self._draw_hidden(screen, snap.hidden)
        self._draw_outputs(screen, snap.q_values, last_move, move_flash, batch_flash)

    def _draw_captions(self, screen: pygame.Surface) -> None:
        y = self.rect.top + 20
        for text, x in (
            ("What it sees", self.input_points[0][0] - 60),
            ("256 hidden neurons", self.hidden_points[0][0] + HIDDEN_PITCH * (HIDDEN_COLUMNS - 1) / 2),
            ("Score of each move", self.output_points[0][0] + 60),
        ):
            surface = self.small_font.render(text, True, DIM_TEXT)
            screen.blit(surface, surface.get_rect(midtop=(x, y)))

    def _draw_links(
        self,
        surface: pygame.Surface,
        contributions: torch.Tensor,
        sources: list[tuple[float, float]],
        targets: list[tuple[float, float]],
        limit: int,
    ) -> None:
        """Draw the strongest connections; contributions[target, source]."""
        flat = contributions.flatten()
        strength = flat.abs()
        biggest = strength.max().item()
        if biggest == 0:
            return
        count = min(limit, int((strength > 0).sum()))
        values, indices = strength.topk(count)
        sources_count = contributions.shape[1]
        # Weakest first, so the strongest are drawn on top.
        for value, index in zip(values.flip(0).tolist(), indices.flip(0).tolist()):
            target, source = divmod(index, sources_count)
            share = value / biggest
            color = heat(0.35 + 0.65 * share) if flat[index] > 0 else COOL
            alpha = round(30 + 200 * share)
            pygame.draw.line(
                surface, (*color, alpha), sources[source], targets[target], 2 if share > 0.6 else 1
            )

    def _draw_inputs(self, screen: pygame.Surface, inputs: torch.Tensor) -> None:
        for (x, y), name, value in zip(self.input_points, INPUT_NAMES, inputs.tolist()):
            on = value > 0.5
            if on:
                pygame.draw.circle(screen, heat(0.9), (x, y), 7)
            else:
                pygame.draw.circle(screen, IDLE, (x, y), 7, width=2)
            label = self.small_font.render(name, True, TEXT if on else DIM_TEXT)
            screen.blit(label, label.get_rect(midright=(x - 14, y)))

    def _draw_hidden(self, screen: pygame.Surface, hidden: torch.Tensor) -> None:
        values = hidden.tolist()
        top = max(max(values), 1e-6)
        for (x, y), value in zip(self.hidden_points, values):
            if value <= 0:
                pygame.draw.circle(screen, IDLE, (x, y), 2)
            else:
                share = value / top
                pygame.draw.circle(screen, heat(0.2 + 0.8 * share), (x, y), 2 + round(2 * share))

    def _draw_outputs(
        self,
        screen: pygame.Surface,
        q_values: torch.Tensor,
        last_move: LastMove | None,
        move_flash: float,
        batch_flash: float,
    ) -> None:
        scores = q_values.tolist()
        best = max(range(len(scores)), key=scores.__getitem__)
        largest = max(max(abs(s) for s in scores), 1e-6)
        for action, (x, y), score in zip(Action, self.output_points, scores):
            chosen = last_move is not None and last_move.action == action
            # A learning flash: a halo that fades, on the move just learned
            # from, or on every move after learning from a batch.
            flash = max(batch_flash, move_flash if chosen else 0.0)
            if flash > 0:
                halo = pygame.Surface((80, 80), pygame.SRCALPHA)
                pygame.draw.circle(halo, (*FOOD, round(150 * flash)), (40, 40), 14 + round(22 * flash))
                screen.blit(halo, (x - 40, y - 40))
            pygame.draw.circle(screen, heat(0.9) if action == best else IDLE, (x, y), 11)
            if chosen:
                pygame.draw.circle(screen, TEXT, (x, y), 15, width=2)

            name = self.font.render(ACTION_NAMES[action], True, TEXT if chosen else DIM_TEXT)
            screen.blit(name, (x + 24, y - 24))
            # The score as a bar: warm to the right if positive, cool if negative.
            bar = pygame.Rect(x + 24, y + 6, round(110 * abs(score) / largest), 8)
            pygame.draw.rect(screen, GRID_LINE, (x + 24, y + 6, 110, 8))
            pygame.draw.rect(screen, heat(0.75) if score >= 0 else COOL, bar)
            value = self.small_font.render(f"{score:+.2f}", True, DIM_TEXT)
            screen.blit(value, (x + 142, y + 1))

            if chosen and last_move.random:
                tag = self.small_font.render("random move", True, COOL)
                screen.blit(tag, (x + 24, y + 18))
            elif chosen and move_flash > 0:
                error = self.small_font.render(f"estimate off by {last_move.error:+.2f}", True, FOOD)
                screen.blit(error, (x + 24, y + 18))

        if batch_flash > 0:
            text = f"Game over: learning from {self.batch_size:,} past moves"
            caption = self.small_font.render(text, True, FOOD)
            caption.set_alpha(round(255 * batch_flash))
            screen.blit(caption, caption.get_rect(midbottom=(self.rect.centerx, self.rect.bottom - 8)))
