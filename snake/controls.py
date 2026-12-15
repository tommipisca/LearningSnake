"""Buffering of player turns between game steps (no pygame needed)."""

from collections import deque

from snake.game import Direction


class TurnQueue:
    """Holds the turns the player pressed, applying at most one per step.

    The game advances only a few times per second, but the player can press
    several keys in between. Applying them one per step keeps quick
    sequences (up, then left) working, and checking each new turn against
    the previous one means the snake can never reverse into itself.
    """

    def __init__(self, max_size: int = 2) -> None:
        self.max_size = max_size
        self._turns: deque[Direction] = deque()

    def push(self, direction: Direction, current: Direction) -> None:
        """Queue a turn, unless it is pointless or would reverse the snake.

        current is the direction the snake is moving in right now.
        """
        # A new turn is checked against the last queued one, because that is
        # the direction the snake will be moving in when this turn applies.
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
