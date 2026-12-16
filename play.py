"""Play Snake with the keyboard: arrows or WASD, R to restart, Esc to quit.

    python play.py               a 20 x 20 board
    python play.py --size 15     a 15 x 15 board
    python play.py --size 30 15  30 cells wide, 15 high
"""

import argparse

import pygame

from snake.cli import add_size_option, read_size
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


def parse_size() -> tuple[int, int]:
    parser = argparse.ArgumentParser(description="Play Snake with the keyboard.")
    add_size_option(parser)
    return read_size(parser, parser.parse_args().size) or (20, 20)


def main() -> None:
    width, height = parse_size()
    game = SnakeGame(width, height)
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
