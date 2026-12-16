"""Watch the network play Snake in a window.

    python watch.py                      an untrained network (random moves)
    python watch.py --model runs/x.pt    a network saved by training

R restarts, Esc quits.
"""

import argparse
from pathlib import Path

import pygame
import torch

from agent.model import QNet, load_model
from agent.play import play_step
from snake.game import SnakeGame
from snake.render import Renderer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch the network play Snake.")
    parser.add_argument("--model", type=Path, help="saved network to load (default: untrained)")
    parser.add_argument("--seed", type=int, default=None, help="seed for the food positions")
    parser.add_argument("--speed", type=int, default=10, help="steps per second")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.model is not None:
        model = load_model(args.model)
        print(f"loaded {args.model}")
    else:
        torch.manual_seed(0)
        model = QNet()
        print("no --model given: watching an untrained network")

    game = SnakeGame(seed=args.seed)
    renderer = Renderer(game)
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    game.reset()

        if not game.done:
            play_step(model, game)

        renderer.draw()
        clock.tick(args.speed)

    renderer.close()


if __name__ == "__main__":
    main()
