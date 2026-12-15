# Lesson 1 – The game

No machine learning yet: this stage builds the world the agent will live in.
How it is built decides how easy the next stages will be.

## Logic and drawing are separate

`snake/game.py` knows the rules and nothing about windows. `snake/render.py`
only draws whatever state it is given. The reason is speed: training needs
tens of thousands of games, and drawing each frame would make that orders of
magnitude slower. The agent will play "blind" in `game.py`, and we will open
a window only to watch it.

## The `reset` / `step` interface

Every game is driven by two calls:

- `reset()` starts a new game.
- `step(direction)` moves the snake one cell and returns a `StepResult`:
  - `reward`: +10 for eating, -10 for dying, 0 otherwise;
  - `done`: whether the game is over;
  - `score`: the food eaten so far.

This is the standard shape of a reinforcement learning environment: the agent
looks at the state, picks an action, calls `step`, and learns from the reward.
Today the keyboard picks the action; in stage 4 the network will.

## Rewards already shape behavior

The rewards mean nothing to a human player, but they are all an agent will
ever know about the goal. +10 says "food is good", -10 says "dying is bad".
The starvation limit (a game ends after `100 * length` steps without food)
exists for the agent: an untrained network would otherwise circle forever.

## Seeds make randomness repeatable

`SnakeGame(seed=42)` uses its own random generator. The same seed always gives
the same sequence of food positions, so a game, or a whole training run, can
be repeated exactly. This matters when comparing two versions of the agent:
differences should come from the agent, not from luck.

## Data structures chosen for speed

The snake is stored twice:

- a `deque` keeps the cells in order (head first): adding a head and dropping
  the tail are instant;
- a `set` holds the same cells: "is this cell part of the snake?" is
  answered instantly instead of scanning the whole body.

That question is asked on every step, and the agent will ask it even more
often to sense danger around the head.

## Turning without reversing

The game ignores a direction opposite to the current one. The keyboard adds a
second safeguard: `TurnQueue` applies at most one turn per step and checks
each new turn against the previous one, so pressing "up" then "left" quickly
while moving right makes two turns instead of a deadly U-turn.
