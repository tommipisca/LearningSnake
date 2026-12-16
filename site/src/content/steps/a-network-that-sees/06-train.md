---
title: Train the network that sees
file: train.py
run: python train.py --net cnn --games 600 --out runs/cnn.pt
expect: "Almost nothing for the first 200 games: means below 2 while it explores and fills its memory. Then it starts to play, more slowly than the small network did. By game 600, means around 10 to 15 and a record near 30, on a board of 100 cells."
image: training-chart-cnn.png
imageAlt: A chart of the score of every game over 600 games. The average stays near zero for 200 games, then rises steadily to about 14, with single games reaching 30.
---

`train.py` gets two options: `--net` picks the network, `--size` the board.
The convolutional network trains on a **10x10** board by default. It learns
far more slowly than the small one, and on 20x20 a laptop would need hours
before it plays well. Replace `train.py`:

```python file=train.py!
"""Train the Snake agent, without a window.

    python train.py                                       the small network, 20x20 board
    python train.py --net cnn --games 600 --out runs/cnn.pt  the convolutional one, 10x10
"""

import argparse
from pathlib import Path

import torch

from agent.learner import Learner
from agent.model import DEFAULT_BOARD_SIZE, NETS
from snake.game import SnakeGame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Snake agent.")
    parser.add_argument("--games", type=int, default=300, help="games to play")
    parser.add_argument("--seed", type=int, default=None, help="seed for a repeatable run")
    parser.add_argument("--out", type=Path, default=Path("runs/model.pt"), help="best model file")
    parser.add_argument("--net", choices=NETS, default="mlp", help="which network learns")
    parser.add_argument("--size", type=int, help="side of the board (default: 20 for mlp, 10 for cnn)")
    return parser.parse_args()


def save_chart(scores: list[int], path: Path) -> None:
    """Every game's score, and the average of the last 50."""
    import matplotlib

    matplotlib.use("Agg")  # draw to a file, no window
    import matplotlib.pyplot as plt

    averages = [sum(scores[max(0, i - 49) : i + 1]) / len(scores[max(0, i - 49) : i + 1]) for i in range(len(scores))]
    plt.plot(scores, alpha=0.4, label="score")
    plt.plot(averages, linewidth=2, label="average of the last 50")
    plt.xlabel("game")
    plt.legend()
    plt.savefig(path)


def main() -> None:
    args = parse_args()
    # These networks are small: splitting their sums across many processor
    # threads costs more in coordination than it saves. One thread is faster.
    torch.set_num_threads(1)
    size = args.size or DEFAULT_BOARD_SIZE[args.net]
    learner = Learner(seed=args.seed, net=args.net, width=size, height=size, save_path=args.out)
    game = SnakeGame(size, size, seed=args.seed)

    while learner.games < args.games:
        result = learner.step(game)
        if result.done and learner.games % 10 == 0:
            recent = learner.scores[-10:]
            print(
                f"game {learner.games:4d}: mean of last 10 = {sum(recent) / len(recent):5.1f}, "
                f"record = {learner.record}, random moves = {learner.epsilon:.0%}"
            )

    chart = args.out.with_name(f"{args.out.stem}_scores.png")
    save_chart(learner.scores, chart)
    print(f"best model in {args.out}, chart in {chart}")


if __name__ == "__main__":
    main()
```

Each move costs more than in course 3: a batch of 32 pictures goes through
the convolutions at every step. 600 games take ten to fifteen minutes on
a laptop. The one-thread setting matters even more here: with all of a
laptop's 16 threads, the same training took more than twice as long.
