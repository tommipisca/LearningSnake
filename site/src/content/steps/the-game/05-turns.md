---
title: Keep quick key presses
file: snake/controls.py
run: python -c "from snake.controls import TurnQueue; from snake.game import Direction as D; q = TurnQueue(); q.push(D.UP, current=D.RIGHT); q.push(D.DOWN, current=D.RIGHT); q.push(D.LEFT, current=D.RIGHT); print(q.pop(), q.pop(), q.pop())"
expect: Direction.UP Direction.LEFT None. The DOWN was dropped because it would have reversed the UP before it.
---

The game moves ten times a second, but your fingers are faster. Press up
and then left within one tenth of a second and a naive game keeps only the
last key: the snake turns left straight into its own neck.

A small queue fixes it. Each key press is stored, and the game applies at
most one per step. Every new turn is checked against the **last queued**
one, because that is the direction the snake will be moving in when it
applies. Create `snake/controls.py`:

```python file=snake/controls.py
"""Buffering of player turns between game steps (no pygame needed)."""

from collections import deque

from snake.game import Direction


class TurnQueue:
    """Holds the turns the player pressed, applying at most one per step."""

    def __init__(self, max_size: int = 2) -> None:
        self.max_size = max_size
        self._turns: deque[Direction] = deque()

    def push(self, direction: Direction, current: Direction) -> None:
        """Queue a turn, unless it is pointless or would reverse the snake.

        current is the direction the snake is moving in right now.
        """
        last = self._turns[-1] if self._turns else current
        if direction is last or direction is last.opposite():
            return
        if len(self._turns) < self.max_size:
            self._turns.append(direction)

    def pop(self) -> Direction | None:
        """The next turn to apply, or None to keep going straight."""
        return self._turns.popleft() if self._turns else None

    def clear(self) -> None:
        self._turns.clear()
```

Two turns of memory are enough for any real key combination; a longer queue
would make the snake feel laggy, still turning from keys pressed long ago.
