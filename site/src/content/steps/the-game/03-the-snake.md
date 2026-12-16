---
title: A snake, some food, and a fresh start
file: snake/game.py
run: python -c "from snake.game import SnakeGame; g = SnakeGame(seed=1); print(list(g.snake), g.food)"
expect: "[(10, 10), (9, 10), (8, 10)] and a food cell somewhere else on the board, the same one every time thanks to the seed."
---

The game itself is a class that holds everything about one game: the size
of the board, where the snake is, where the food is, the score.

Two containers hold the snake, and both are there for speed:

- a `deque` (double-ended queue) keeps the cells in order, head first. Adding
  a new head at the front and dropping the tail at the back both take the
  same tiny time, however long the snake is;
- a `set` holds the same cells, so "is this cell part of the snake?" is one
  lookup instead of a walk along the whole body.

A network will play hundreds of thousands of steps, so these small choices
add up. Add the class below the `Direction` enum:

```python file=snake/game.py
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
        """Put the game in a specific position: body[0] is the head."""
        self.snake: deque[Point] = deque(body)
        self.occupied: set[Point] = set(body)
        self.direction = direction
        self.score = 0
        self.done = False
        self.won = False
        self.steps_since_food = 0
        self.food: Point | None = self._place_food()

    def _place_food(self) -> Point | None:
        """Pick a random free cell, or None if the snake fills the grid."""
        free = [
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in self.occupied
        ]
        return self.rng.choice(free) if free else None
```

The game has its own random generator, `random.Random(seed)`. With a seed
the food appears in the same places every time, which makes tests and
experiments repeatable; without one, every game is different.

`load_state` can put the snake anywhere. `reset` uses it for the starting
position, and later you'll use it to set up tricky positions on purpose.
