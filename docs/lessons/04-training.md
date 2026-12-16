# Lesson 4 – Training with Deep Q-Learning

The network from stage 3 learns to play. Nobody tells it the right move: it
only gets rewards (+10 for food, -10 for dying) and must work out which moves
lead to them.

```powershell
python train.py                       # training window, 300 games
python train.py --no-window           # faster, progress printed
python watch.py --model runs/model.pt # watch the best network play
```

In the window, **V** switches between full-speed training and watching the
network play at a visible speed. Training is identical either way.

## The Q-learning target

A Q-value estimates the reward collected from now on after a move. The
network does not know the true values, but it can build a better guess
from its own estimates plus one real reward (the Bellman equation):

```
target = reward + gamma * (best Q-value of the next state)
```

If the game ended, there is no next state: the target is just the reward.
`gamma` (0.9) makes rewards further away count less, so the agent prefers
food sooner rather than later. Each learning step moves `Q(state, move)`
toward its target with the same five-line loop as lesson 3 (`agent/trainer.py`).

## Exploration: epsilon

An untrained network would repeat the same arbitrary move forever and never
discover food. So at first the agent moves at random (epsilon = 100% random
moves), and the share of random moves falls linearly to 1% over 100 games.
Random moves gather experience; the network's moves use it.

## Replay memory

Every move is stored as `(state, move, reward, next state, game over)`
(`agent/memory.py`). The agent learns twice:

- right after each move, from that move alone;
- at the end of each game, from 1,000 moves picked at random from the
  last 100,000.

Random old moves mix situations from many games, so the network does not
over-fit to the last few seconds of play, and every experience is reused
many times.

## What the training looks like

The first ~100 games score almost nothing: the moves are mostly random. As
epsilon falls the network takes over, and the average climbs quickly; after
150 games it is typically 20 to 30, with records around 40. Scores stay
uneven from game to game: food positions differ, and the agent still traps
itself because it only sees one cell around its head.

The best network is saved at every new record, so stopping early never
loses it. The chart of all scores is saved next to it as `model_scores.png`.

## Reading the network view

- **What it sees**: the 11 inputs; lit ones are 1.
- **256 hidden neurons**: brighter and larger means more active.
- **Score of each move**: the three Q-values. The hottest node is the move
  the network prefers; a ring marks the move actually made, tagged
  "random move" when epsilon chose it.
- **Lines**: only the strongest contributions (weight × value) are drawn.
  Warm lines push a value up, blue lines push it down.
- **Flashes**: a halo on a move means the agent just learned from it; the
  number is how far off its estimate was. At the end of a game a caption
  shows the agent learning from a batch of past moves.
