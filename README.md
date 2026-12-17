# LearningSnake

A step-by-step project to learn PyTorch from scratch by teaching a neural
network to play Snake with reinforcement learning.

**[LearningSnake Academy](https://tommipisca.github.io/LearningSnake/)** turns
this project into four guided courses: build the game, learn the basics of
PyTorch, write the network that plays and then the one that sees the whole
board. Each course has you write the code yourself, step by step.

## Stages

1. **The game** – a complete Snake, playable with the keyboard. *(done)*
2. **PyTorch basics** – tensors, gradients and a tiny network, apart from the game. *(done)*
3. **The network looks at the game** – turning the game state into numbers and choosing a move. *(done)*
4. **Training** – rewards, Deep Q-Learning and a live view of the network learning. *(done)*
   - **4b. Resuming** – checkpoints, to continue a training where it stopped. *(done)*
5. **Advanced** – a convolutional network that sees the whole grid, selectable with `--net cnn`. *(done)*
6. **Graphics cards** – training and playing on an NVIDIA (CUDA) or Intel Arc (XPU) GPU with `--device`. *(done)*

Notes on the concepts of each stage are in [docs/lessons](docs/lessons).

## Setup

Requires Python 3.14 from [python.org](https://www.python.org/) (on Windows,
not the MSYS2 build: PyTorch does not support it).

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Graphics cards (optional)

Everything runs on the processor, and for these small networks that is
also the fastest. To use a graphics card, replace PyTorch with the build
for it, after the steps above:

```powershell
# NVIDIA: cu132, or cu134 with a recent driver (pytorch.org, Get Started, says which)
pip install torch --index-url https://download.pytorch.org/whl/cu132 --force-reinstall
# Intel Arc and other Intel GPUs
pip install torch --index-url https://download.pytorch.org/whl/xpu --force-reinstall
```

Check that PyTorch sees the card, then add `--device` to `train.py` or
`watch.py` (see [lesson 6](docs/lessons/06-graphics-cards.md)):

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.xpu.is_available())"
python train.py --device cuda    # or xpu, or auto
```

A network trained on a graphics card plays and keeps training on a
computer without one, and the other way round.

## Play

```powershell
python play.py
python play.py --size 15
python play.py --size 30 15
```

Arrows or WASD to steer, R to restart, Esc to quit.

`--size` works the same in `play.py`, `train.py` and `watch.py`: one number
for a square board (`--size 15` is 15x15), two for width and height
(`--size 30 15` is 30 cells wide and 15 high). Each side needs at least 4
cells.

## Lessons

```powershell
python -m lessons.lesson1_tensors
python -m lessons.lesson2_autograd
python -m lessons.lesson3_linear_regression
python -m lessons.lesson4_tiny_network
```

Lesson 4 saves its model and chart in `runs/` (not tracked by git).

## Train the network

```powershell
python train.py
python train.py --games 500 --seed 1 --out runs/model.pt
python train.py --no-window
python train.py --resume --games 200
python train.py --total 1000
```

The window shows the game, the network deciding each move and the scores
so far. V switches between full-speed training and watching the network
play; Esc stops. The best network is saved at every new record
(`runs/model.pt`), with a chart of all scores (`runs/model_scores.png`).

`--resume` continues the training of `--out` from where it stopped, saved in
`runs/model_checkpoint.pt`; `--games` then counts the games to add.
`--total` gives the number of games to reach in all instead: it continues
the checkpoint if there is one and starts a new training if not, so the
same command can be run again and again. To keep
a trained network safe, a new run never overwrites an existing model: start
a fresh one under another name with `--out`.

Two networks can be trained, each seeing the game its own way:

```powershell
python train.py --net mlp                     # 11 numbers (the default)
python train.py --net cnn --out runs/cnn.pt   # the whole grid, as a picture (10x10)
```

The convolutional network learns more slowly, so its board is 10x10 unless
`--size` says otherwise, for example `--size 12 8`.

## Watch the network play

```powershell
python watch.py --model runs/model.pt
python watch.py --model runs/model.pt --seed 1 --speed 20
python watch.py --model runs/cnn.pt
```

A model file remembers which network it holds and, for the convolutional
one, the board size. The small network sees the same 11 numbers on any
board, so `--size` lets it play on a board other than the one it learned on. Without `--model` the network is untrained and plays
badly (`--net cnn` for an untrained convolutional one). R to restart, Esc to quit.

## Tests

```powershell
pytest            # fast tests
pytest -m slow    # real trainings of both networks, about five minutes
```

With a GPU build of PyTorch, the tests in `tests/test_device.py` also train
on the graphics card; without one they are skipped.

## Project layout

```
snake/game.py      game rules and state, no graphics
snake/controls.py  buffering of keyboard turns
snake/render.py    drawing with pygame
snake/cli.py       the --size option
play.py            keyboard play
agent/actions.py   the three relative moves
agent/state.py     the game as 11 numbers
agent/grid_state.py  the game as a picture, for the convolutional network
agent/model.py     the two Q-networks
agent/device.py    where the networks compute: cpu, cuda or xpu
agent/play.py      the network playing without a window
agent/memory.py    replay memory of past moves
agent/trainer.py   one Q-learning step
agent/learner.py   the agent that explores, plays and learns
agent/introspect.py  the network's inner values, for drawing
viz/               the training window and the views of the two networks
train.py           train the network
watch.py           watch the network play
lessons/           stand-alone PyTorch lessons
tests/             automated tests of the game, the agent and the lessons
docs/lessons/      notes on the concepts of each stage
site/              the academy website (Astro)
```

## The academy site

The site lives in `site/` and is published on GitHub Pages by
`.github/workflows/pages.yml` at every push to `main` that changes it. It
needs Node.js 22 or later.

```powershell
cd site
npm install
npm run dev          # http://localhost:4321/LearningSnake/
npm test             # the site's own tests
npm run build        # type check and build into site/dist
npm run check-links  # every link of the build points to a real page
```

The courses are Markdown files in `site/src/content/steps/<course>/`, one
per step.
