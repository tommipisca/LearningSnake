"""Train the agent, with a window that shows its progress.

    python train.py                  300 games, with the training window
    python train.py --games 500 --seed 1 --out runs/model.pt
    python train.py --no-window      no window, progress printed instead
    python train.py --resume         300 more games for runs/model.pt
    python train.py --total 1000     up to 1000 games in all, resuming if possible
    python train.py --net cnn --out runs/cnn.pt   the convolutional network, 10x10 board
    python train.py --device cuda    on an NVIDIA graphics card (xpu: Intel Arc)

In the window, V switches between full-speed training and watching the
network play at a visible speed. Training is the same either way: only
the speed and the drawing change. Esc stops (the best network is saved
at every new record, so nothing is lost).

Next to the model file (runs/model.pt) the run leaves a checkpoint
(runs/model_checkpoint.pt), used by --resume, and a chart of every score
(runs/model_scores.png).
"""

import argparse
import time
from pathlib import Path

import torch

from agent.device import DEVICES, device_name, pick_device
from agent.introspect import snapshot
from agent.learner import Learner
from agent.model import DEFAULT_BOARD_SIZE, NETS
from snake.cli import add_size_option, read_size
from snake.game import SnakeGame

WATCH_SPEED = 15  # steps per second while watching
FAST_FRAME = 0.2  # seconds of training between redraws at full speed


DEFAULT_GAMES = 300


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line options; argv=None reads them from the command line."""
    parser = argparse.ArgumentParser(description="Train the Snake agent.")
    # Two ways to say how long to train: only one can be given.
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--games", type=int, help=f"games to play in this run (default {DEFAULT_GAMES})")
    length.add_argument(
        "--total", type=int, help="games to reach in all, continuing the checkpoint if there is one"
    )
    parser.add_argument("--seed", type=int, default=None, help="seed for a repeatable run")
    parser.add_argument("--out", type=Path, default=Path("runs/model.pt"), help="best model file")
    parser.add_argument("--no-window", action="store_true", help="train without a window")
    parser.add_argument("--resume", action="store_true", help="continue the training of --out")
    parser.add_argument("--net", choices=NETS, help="mlp: 11 numbers (default); cnn: the whole grid")
    add_size_option(parser, default="20 for mlp, 10 for cnn")
    parser.add_argument("--device", choices=DEVICES, default="cpu", help="where the network computes: cpu (default), cuda (NVIDIA), xpu (Intel Arc), auto (a GPU if there is one)")
    args = parser.parse_args(argv)
    args.size = read_size(parser, args.size)  # (width, height) or None
    return args


def should_resume(out: Path, resume: bool, total: int | None) -> bool:
    """--resume continues a training; so does --total, when there is one to continue."""
    return resume or (total is not None and checkpoint_path(out).exists())


def games_goal(played: int, games: int | None, total: int | None) -> int:
    """How many games the learner must have played when this run ends."""
    if total is not None:
        return max(total, played)
    # --games counts the games of this run, on top of any already played.
    return played + (games or DEFAULT_GAMES)


def checkpoint_path(out: Path) -> Path:
    """runs/model.pt -> runs/model_checkpoint.pt"""
    return out.with_name(f"{out.stem}_checkpoint.pt")


def chart_path(out: Path) -> Path:
    """runs/model.pt -> runs/model_scores.png"""
    return out.with_name(f"{out.stem}_scores.png")


def prepare_learner(
    out: Path,
    resume: bool,
    seed: int | None,
    net: str | None = None,
    size: tuple[int, int] | None = None,
    device: torch.device | str = "cpu",
) -> Learner:
    """A new learner, or one that continues from the checkpoint of out.

    A new run never replaces an existing model: hours of training would be
    lost at the first game that scores a point. A resumed run takes its
    network and board size from the checkpoint.
    """
    checkpoint = checkpoint_path(out)
    if resume:
        if not checkpoint.exists():
            raise SystemExit(f"There is no checkpoint at {checkpoint}: train without --resume first.")
        learner = Learner.from_checkpoint(checkpoint, seed=seed, save_path=out, device=device)
        if net not in (None, learner.net) or size not in (None, (learner.width, learner.height)):
            raise SystemExit(
                f"{out} is a {learner.net} network for a {learner.width}x{learner.height} "
                "board: leave out --net and --size to continue it."
            )
        return learner
    if out.exists() or checkpoint.exists():
        raise SystemExit(
            f"{out} already exists. Continue its training with --resume, "
            "or train a new network with --out and another file name."
        )
    net = net or "mlp"
    side = DEFAULT_BOARD_SIZE[net]
    width, height = size or (side, side)
    return Learner(seed=seed, net=net, width=width, height=height, save_path=out, device=device)


def save_chart(scores: list[int], path: Path) -> None:
    """Save the scores and their moving average as an image."""
    import matplotlib

    from viz.training_window import AVERAGE_WINDOW, moving_average

    matplotlib.use("Agg")  # draw to a file only, never open a window
    import matplotlib.pyplot as plt

    plt.figure(figsize=(9, 5))
    plt.plot(scores, alpha=0.4, label="score")
    plt.plot(moving_average(scores, AVERAGE_WINDOW), linewidth=2, label=f"mean of last {AVERAGE_WINDOW}")
    plt.xlabel("game")
    plt.ylabel("score")
    plt.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def train_without_window(learner: Learner, game: SnakeGame, total_games: int) -> None:
    while learner.games < total_games:
        result = learner.step(game)
        if result.done and learner.games % 10 == 0:
            recent = learner.scores[-10:]
            print(
                f"game {learner.games:4d}: mean of last 10 = {sum(recent) / 10:5.1f}, "
                f"record = {learner.record}, random moves = {learner.epsilon:.0%}"
            )


def train_with_window(learner: Learner, game: SnakeGame, total_games: int) -> None:
    # Only needed here, so --no-window works without a display.
    import pygame

    from viz.training_window import TrainingStats, TrainingWindow

    end_of_game_batch = None if learner.replay_every_step else learner.batch_size
    window = TrainingWindow(game, end_of_game_batch, learner.net)
    clock = pygame.time.Clock()
    watching = False
    running = True
    steps_per_second = 0.0
    snap = snapshot(learner.model, learner.model.observe(game))

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_v:
                    watching = not watching

        finished = learner.games >= total_games
        if not finished:
            start, steps = time.perf_counter(), 0
            if watching:
                # Look inside the network on the state it is about to act on,
                # so the picture matches the move it makes.
                snap = snapshot(learner.model, learner.model.observe(game))
                learner.step(game)
                # One step per frame: the speed is set by clock.tick below.
                steps_per_second = WATCH_SPEED
            else:
                # Many steps between two redraws: the training runs at full
                # speed and the window still answers keys a few times a second.
                while time.perf_counter() - start < FAST_FRAME and learner.games < total_games:
                    learner.step(game)
                    steps += 1
                steps_per_second = steps / max(time.perf_counter() - start, 1e-9)
                snap = snapshot(learner.model, learner.model.observe(game))

        stats = TrainingStats(
            games=learner.games,
            total_games=total_games,
            record=learner.record,
            scores=learner.scores,
            epsilon=learner.epsilon,
            watching=watching,
            steps_per_second=0.0 if finished else steps_per_second,
            finished=finished,
        )
        window.show(stats, snap, learner.last_move)
        # While watching (or once finished) wait between frames; at full
        # speed the training itself fills the time.
        if watching or finished:
            clock.tick(WATCH_SPEED)

    window.close()


def main() -> None:
    args = parse_args()
    # Our networks are small: splitting each tiny calculation across all the
    # CPU cores costs more than it saves. Measured on a 16-thread laptop CPU,
    # one thread trains 2.6 times faster, for both networks. With a GPU the
    # CPU still runs the game and prepares every batch.
    torch.set_num_threads(1)
    device = pick_device(args.device)
    resume = should_resume(args.out, args.resume, args.total)
    learner = prepare_learner(args.out, resume, args.seed, args.net, args.size, device)
    total_games = games_goal(learner.games, args.games, args.total)
    if learner.games >= total_games:
        print(f"{args.out} has already played {learner.games} games: nothing to do")
        return
    game = SnakeGame(learner.width, learner.height, seed=args.seed)
    print(f"training on {device_name(device)}")
    if learner.games:
        print(f"continuing after {learner.games} games (record {learner.record})")

    try:
        if args.no_window:
            train_without_window(learner, game, total_games)
        else:
            train_with_window(learner, game, total_games)
    finally:
        # finally runs however the training ends: finished, Esc, window
        # closed or Ctrl+C. Nothing is saved if not even one game ended.
        if learner.scores:
            learner.save_checkpoint(checkpoint_path(args.out))
            save_chart(learner.scores, chart_path(args.out))

    if learner.scores:
        print(f"{learner.games} games, record {learner.record}")
        print(f"best model: {args.out}   chart: {chart_path(args.out)}")
        print(f"watch it play:  python watch.py --model {args.out}")
        print(f"train it more:  python train.py --out {args.out} --total {learner.games + DEFAULT_GAMES}")


if __name__ == "__main__":
    main()
