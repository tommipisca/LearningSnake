---
title: Watch it, and compare
file: watch.py
run: python watch.py --model runs/cnn.pt
expect: "The convolutional network playing on its 10x10 board. Watch for moments when it turns away from a pocket of its own body before reaching it: something the small network could not see."
image: watch-cnn.png
imageAlt: The game window on a 10 by 10 board, with the convolutional network playing.
---

The model file says which network it holds, so `watch.py` only needs to
know the board size: the convolutional network plays only on the size it
learned on, while the small network's 11 numbers mean the same on any board.
Replace `watch.py`:

```python file=watch.py!
"""Watch a trained network play: R starts a new game, Esc quits.

    python watch.py                        the model in runs/model.pt
    python watch.py --model runs/long.pt --speed 20
"""

import argparse
from pathlib import Path

import pygame

from agent.actions import to_direction
from agent.model import ConvQNet, choose_action, load_model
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
    # The convolutional network only plays on the board size it learned on;
    # the 11 numbers of the small network mean the same on any board.
    width, height = (model.width, model.height) if isinstance(model, ConvQNet) else (20, 20)
    game = SnakeGame(width, height, seed=args.seed)
    renderer = Renderer(game, cell_size=440 // max(width, height))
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

Then try both side by side:

```sh
python watch.py --model runs/model.pt
python watch.py --model runs/cnn.pt
```

Neither network is finished. The small one is limited by what it can see;
the convolutional one by how long you let it train. Train it for 2,000
games, try a 12x12 board, change the number of filters: you now know every
piece well enough to experiment. The repository's version adds a training
window that shows the feature maps of the convolutions lighting up as the
network plays.
