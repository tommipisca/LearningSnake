"""Pure Snake game logic, with no graphics.

Keeping this module free of pygame lets an agent play thousands of games
per minute without opening a window.
"""

import random
from collections import deque
from enum import Enum
from typing import NamedTuple, Sequence

# A cell on the grid as (x, y). (0, 0) is the top-left corner; y grows downwards.
type Point = tuple[int, int]

REWARD_FOOD = 10.0
REWARD_DEATH = -10.0


class Direction(Enum):
    """The four absolute directions, listed clockwise.

    The clockwise order matters: an agent can turn right by moving one
    position forward in this list, and turn left by moving one back.
    """

    UP = (0, -1)
    RIGHT = (1, 0)
    DOWN = (0, 1)
    LEFT = (-1, 0)

    @property
    def dx(self) -> int:
        return self.value[0]

    @property
    def dy(self) -> int:
        return self.value[1]

    def opposite(self) -> "Direction":
        return Direction((-self.dx, -self.dy))


class StepResult(NamedTuple):
    """What a single step of the game produced."""

    reward: float
    done: bool
    score: int


class SnakeGame:
    """The state and rules of one Snake game on a width x height grid."""

    def __init__(
        self,
        width: int = 20,
        height: int = 20,
        seed: int | None = None,
        starvation_factor: int = 100,
    ) -> None:
        # The snake starts 3 cells long with its head in the middle,
        # so the grid must be at least 4 cells wide.
        if width < 4 or height < 1:
            raise ValueError(f"grid must be at least 4x1, got {width}x{height}")
        self.width = width
        self.height = height
        self.starvation_factor = starvation_factor
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        """Start a new game: a 3-cell snake in the center, moving right."""
        head_x, head_y = self.width // 2, self.height // 2
        self.load_state(
            [(head_x, head_y), (head_x - 1, head_y), (head_x - 2, head_y)],
            Direction.RIGHT,
        )

    def load_state(self, body: Sequence[Point], direction: Direction) -> None:
        """Put the game in a specific position: body[0] is the head.

        Used by reset() and handy for tests and experiments.
        """
        # The deque holds the cells in order (head first) and lets us add
        # a new head and drop the tail in constant time.
        self.snake: deque[Point] = deque(body)
        # The set holds the same cells, so "is this cell part of the
        # snake?" is answered in constant time instead of scanning the deque.
        self.occupied: set[Point] = set(body)
        self.direction = direction
        self.score = 0
        self.done = False
        self.won = False
        self.steps_since_food = 0
        self.food: Point | None = self._place_food()

    def _place_food(self) -> Point | None:
        """Pick a random free cell, or None if the snake fills the grid."""
        # Building the list of free cells costs one pass over the grid,
        # but it only happens when food is eaten, not on every step.
        free = [
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in self.occupied
        ]
        return self.rng.choice(free) if free else None

    def is_collision(self, point: Point) -> bool:
        """True if the point is outside the grid or on the snake."""
        x, y = point
        outside = not (0 <= x < self.width and 0 <= y < self.height)
        return outside or point in self.occupied

    def step(self, direction: Direction | None = None) -> StepResult:
        """Advance the game by one cell.

        direction=None keeps going straight. A direction opposite to the
        current one is ignored: the snake cannot reverse into itself.
        """
        if self.done:
            raise RuntimeError("the game is over: call reset() to play again")

        if direction is not None and direction is not self.direction.opposite():
            self.direction = direction

        head_x, head_y = self.snake[0]
        new_head = (head_x + self.direction.dx, head_y + self.direction.dy)
        eating = new_head == self.food

        # When not eating, move the tail first: the cell it leaves is free
        # for the head in this same step. When eating, the tail stays put
        # and that is exactly how the snake grows by one cell.
        if not eating:
            tail = self.snake.pop()
            self.occupied.remove(tail)

        if self.is_collision(new_head):
            # Food is never on the snake or outside the grid, so a collision
            # implies we were not eating and a tail was removed: put it back
            # so the final position stays drawable.
            self.snake.append(tail)
            self.occupied.add(tail)
            return self._end(REWARD_DEATH)

        self.snake.appendleft(new_head)
        self.occupied.add(new_head)

        if eating:
            self.score += 1
            self.steps_since_food = 0
            self.food = self._place_food()
            if self.food is None:
                # No free cell left: the snake fills the whole grid.
                self.won = True
                return self._end(REWARD_FOOD)
            return StepResult(REWARD_FOOD, False, self.score)

        # A snake that wanders without eating would make a game last
        # forever: stop it once it exceeds a limit that grows with its length.
        self.steps_since_food += 1
        if self.steps_since_food > self.starvation_factor * len(self.snake):
            return self._end(REWARD_DEATH)
        return StepResult(0.0, False, self.score)

    def _end(self, reward: float) -> StepResult:
        """Mark the game as over and report the final step."""
        self.done = True
        return StepResult(reward, True, self.score)
