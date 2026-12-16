---
title: Watch it play
file: watch.py
run: python watch.py
expect: "Your trained snake playing on its own: heading for the food, turning away from walls, and now and then coiling into a dead end it cannot see."
image: watch-mlp.png
imageAlt: The game window with the network playing, score 10, the snake turning towards the food.
---

The model file holds the trained network. Watching it play needs only the
pieces you already have: load it, and in the game loop ask it for the move
instead of reading the keyboard. Create `watch.py`:

```python file=watch.py
"""Watch a trained network play: R starts a new game, Esc quits.

    python watch.py                        the model in runs/model.pt
    python watch.py --model runs/long.pt --speed 20
"""

import argparse
from pathlib import Path

import pygame

from agent.actions import to_direction
from agent.model import choose_action, load_model
from snake.game import SnakeGame
from snake.render import Renderer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch the network play Snake.")
    parser.add_argument("--model", type=Path, default=Path("runs/model.pt"), help="saved network")
    parser.add_argument("--speed", type=int, default=10, help="steps per second")
    parser.add_argument("--seed", type=int, default=None, help="seed for the food positions")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_model(args.model)
    game = SnakeGame(seed=args.seed)
    renderer = Renderer(game)
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                game.reset()

        # The network looks at the game and picks the move: no keyboard.
        if not game.done:
            action = choose_action(model, model.observe(game))
            game.step(to_direction(action, game.direction))

        renderer.draw()
        clock.tick(args.speed)

    renderer.close()


if __name__ == "__main__":
    main()
```

Look at how it dies. Mostly it is the same death: the snake curls into a
pocket of its own body with no way out. It never saw it coming, because its
11 numbers only describe the cells right next to its head. It cannot
plan around a body it cannot see.

The repository's version of this course goes further: a training window
where you watch the network learn, with its neurons lighting up for each
move, and checkpoints to continue a training later. The next course goes
deeper instead: a network that sees the whole board.
