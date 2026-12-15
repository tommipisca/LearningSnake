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
