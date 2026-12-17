"""Watch the network play Snake in a window.

    python watch.py                      an untrained network (random moves)
    python watch.py --net cnn            an untrained convolutional network
    python watch.py --model runs/x.pt    a network saved by training
    python watch.py --device cuda        the network on an NVIDIA GPU (xpu: Intel Arc)

A saved model file knows which network it holds, and the convolutional
network also knows its board size: no need to repeat them.

R restarts, Esc quits.
"""

import argparse
from pathlib import Path

import pygame
import torch

from agent.device import DEVICES, device_name, pick_device
from agent.model import DEFAULT_BOARD_SIZE, NETS, ConvQNet, build_net, load_model
from agent.play import play_step
from snake.game import SnakeGame
from snake.cli import add_size_option, read_size
from snake.render import Renderer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch the network play Snake.")
    parser.add_argument("--model", type=Path, help="saved network to load (default: untrained)")
    parser.add_argument("--seed", type=int, default=None, help="seed for the food positions")
    parser.add_argument("--speed", type=int, default=10, help="steps per second")
    parser.add_argument("--net", choices=NETS, default="mlp", help="network to build without --model")
    add_size_option(parser, default="20 for mlp, 10 for cnn")
    parser.add_argument("--device", choices=DEVICES, default="cpu", help="where the network computes: cpu (default), cuda (NVIDIA), xpu (Intel Arc), auto (a GPU if there is one)")
    args = parser.parse_args()
    args.size = read_size(parser, args.size)  # (width, height) or None
    return args


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)
    if args.model is not None:
        model = load_model(args.model, device)
        print(f"loaded {args.model} on {device_name(device)}")
    else:
        torch.manual_seed(0)
        side = DEFAULT_BOARD_SIZE[args.net]
        model = build_net(args.net, *(args.size or (side, side))).to(device)
        print(f"no --model given: watching an untrained {args.net} network on {device_name(device)}")

    if isinstance(model, ConvQNet):
        # The convolutional network only plays on the board size it learned on.
        if args.size not in (None, (model.width, model.height)):
            raise SystemExit(f"this network plays on a {model.width}x{model.height} board: leave out --size")
        width, height = model.width, model.height
    else:
        # The 11 numbers mean the same on any board: any size works.
        side = DEFAULT_BOARD_SIZE["mlp"]
        width, height = args.size or (side, side)
    game = SnakeGame(width, height, seed=args.seed)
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
