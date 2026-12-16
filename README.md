# LearningSnake

A step-by-step project to learn PyTorch from scratch by teaching a neural
network to play Snake with reinforcement learning.

## Stages

1. **The game** – a complete Snake, playable with the keyboard. *(done)*
2. **PyTorch basics** – tensors, gradients and a tiny network, apart from the game. *(done)*
3. **The network looks at the game** – turning the game state into numbers and choosing a move. *(done)*
4. **Training** – rewards, Deep Q-Learning and a chart of the score going up.
5. **Advanced** – a convolutional network that sees the whole grid.

Notes on the concepts of each stage are in [docs/lessons](docs/lessons).

## Setup

Requires Python 3.14 from [python.org](https://www.python.org/) (on Windows,
not the MSYS2 build: PyTorch does not support it).

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Play

```powershell
python play.py
```

Arrows or WASD to steer, R to restart, Esc to quit.

## Lessons

```powershell
python -m lessons.lesson1_tensors
python -m lessons.lesson2_autograd
python -m lessons.lesson3_linear_regression
python -m lessons.lesson4_tiny_network
```

Lesson 4 saves its model and chart in `runs/` (not tracked by git).

## Watch the network play

```powershell
python watch.py
python watch.py --model runs/model.pt --seed 1 --speed 20
```

Without `--model` the network is untrained and plays badly. R to restart, Esc to quit.

## Tests

```powershell
pytest
```

## Project layout

```
snake/game.py      game rules and state, no graphics
snake/controls.py  buffering of keyboard turns
snake/render.py    drawing with pygame
play.py            keyboard play
agent/actions.py   the three relative moves
agent/state.py     the game as 11 numbers
agent/model.py     the Q-network
agent/play.py      the network playing without a window
watch.py           watch the network play
lessons/           stand-alone PyTorch lessons
tests/             automated tests of the game and the lessons
docs/lessons/      notes on the concepts of each stage
```
