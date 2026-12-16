---
title: Play it
file: play.py
run: python play.py
expect: The game, moving on its own to the right. Arrows or WASD steer, R restarts after a game over, Esc quits.
image: game.png
imageAlt: The Snake window, a bone-coloured snake on a dark indigo grid, an amber food cell and the score at the top.
---

The last piece is the **game loop**, the heart of every real-time game. It
repeats three things for as long as the window is open:

1. read everything the player did since the last frame;
2. advance the game by one step, applying at most one queued turn;
3. draw, then wait, so the game runs at a steady pace.

`pygame.time.Clock().tick(10)` does the waiting: it sleeps just long enough
for the loop to run ten times a second, however fast your computer is.
Create `play.py` in the project folder, next to `snake/`:

```python file=play.py
"""Play Snake with the keyboard: arrows or WASD, R to restart, Esc to quit."""

import pygame

from snake.controls import TurnQueue
from snake.game import Direction, SnakeGame
from snake.render import Renderer

STEPS_PER_SECOND = 10

KEY_TO_DIRECTION = {
    pygame.K_UP: Direction.UP,
    pygame.K_w: Direction.UP,
    pygame.K_RIGHT: Direction.RIGHT,
    pygame.K_d: Direction.RIGHT,
    pygame.K_DOWN: Direction.DOWN,
    pygame.K_s: Direction.DOWN,
    pygame.K_LEFT: Direction.LEFT,
    pygame.K_a: Direction.LEFT,
}


def main() -> None:
    game = SnakeGame()
    renderer = Renderer(game)
    clock = pygame.time.Clock()
    turns = TurnQueue()

    running = True
    while running:
        # 1. Read everything the player did since the last frame.
        for event in pygame.event.get():
            if event.type == pygame.QUIT:  # the window's close button
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    game.reset()
                    turns.clear()
                elif event.key in KEY_TO_DIRECTION:
                    turns.push(KEY_TO_DIRECTION[event.key], current=game.direction)

        # 2. Advance the game by one step, applying at most one turn.
        if not game.done:
            game.step(turns.pop())

        # 3. Draw, then wait so the game runs at STEPS_PER_SECOND.
        renderer.draw()
        clock.tick(STEPS_PER_SECOND)

    renderer.close()


if __name__ == "__main__":
    main()
```

`if __name__ == "__main__"` runs `main()` only when you start the file
directly, not when another file imports it. Play a few games: try a quick
up-then-left and feel the turn queue keep both.
