---
title: Train it
file: train.py
run: python train.py
expect: "A line every 10 games. For the first 100 or so the mean stays near 0, while most moves are still random. Then it climbs fast: after 150 games, means between 20 and 25 and records in the 40s are typical. Your numbers will differ: every run is different."
image: training-chart.png
imageAlt: A chart of the score of every game over 300 games. The average stays near zero for 100 games, climbs steeply until game 170 and then levels off around 23, with single games reaching 48.
---

The training script plays games without a window until it reaches the
number you asked for, printing how it is going every 10 games. At the end it
draws a chart of all the scores next to the model file.

One line deserves a note: `torch.set_num_threads(1)`. PyTorch normally
splits its sums across all your processor's cores. For a network this small
the coordination costs more than it saves, and one thread trains almost
twice as fast. Create `train.py` in the project folder:

```python file=train.py
"""Train the Snake agent, without a window.

    python train.py                                 300 games, best model in runs/model.pt
    python train.py --games 600 --out runs/long.pt  longer, into another file
"""

import argparse
from pathlib import Path

import torch

from agent.learner import Learner
from snake.game import SnakeGame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Snake agent.")
    parser.add_argument("--games", type=int, default=300, help="games to play")
    parser.add_argument("--seed", type=int, default=None, help="seed for a repeatable run")
    parser.add_argument("--out", type=Path, default=Path("runs/model.pt"), help="best model file")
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
    learner = Learner(seed=args.seed, save_path=args.out)
    game = SnakeGame(seed=args.seed)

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

300 games take three or four minutes. Watch the "random moves" column fall while the
mean climbs: that is the network taking over from chance. If you stop it
with Ctrl+C, the best network so far is already in `runs/model.pt`.
