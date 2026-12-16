---
title: Move one cell at a time
file: snake/game.py
run: python check_step.py
expect: "Three lines: the snake moves right twice with reward 0.0, then the third StepResult has reward -10.0 and done=True: it hit the wall."
---

Snake is a sequence of identical moments: the head moves one cell, and then
one of three things has happened. The snake ate, it died, or nothing
special. `step()` plays one such moment and reports which with a
`StepResult`: the reward, whether the game is over, and the score.

This `reset()` / `step()` pair is the standard shape of a reinforcement
learning **environment**: something looks at the game, picks a direction,
calls `step`, and learns from the reward. Today that something is you at
the keyboard; in course 3 it will be a network.

The trickiest line is the tail. If the snake is not eating, its tail leaves
its cell in this same step, so the head may move into it. When it eats, the
tail stays put, and that is the whole trick of growing by one cell. Add
these methods inside `SnakeGame`, below `_place_food`:

```python file=snake/game.py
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
            # Put the tail back so the final position stays drawable.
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
```

The **starvation** rule looks odd for a human game. It is there for the
network: early on it may learn to circle forever without dying or eating,
and a game that never ends teaches nothing.

To try it without a window, make a small script `check_step.py` next to the
`snake` folder. It puts a snake two cells from the right wall, then steps
until it crashes:

```python file=check_step.py
from snake.game import Direction, SnakeGame

game = SnakeGame(width=6, height=4, seed=0)
game.load_state([(3, 1), (2, 1), (1, 1)], Direction.RIGHT)
game.food = (0, 3)  # out of the way
while not game.done:
    result = game.step()
    print(list(game.snake), result)
```
