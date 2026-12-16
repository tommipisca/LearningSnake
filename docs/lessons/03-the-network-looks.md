# Lesson 3 – The network looks at the game

The game and PyTorch meet: the game becomes numbers, a network scores the
possible moves, and the snake follows the best score. Nothing is learned
yet, so the snake plays badly; stage 4 trains it.

```powershell
python watch.py
```

## Relative actions

The agent does not choose among up, down, left and right. It chooses among
three moves seen from the head: **straight**, **turn right**, **turn left**
(`agent/actions.py`). This removes the deadly U-turn from the options and
leaves the network one output fewer. Since `Direction` lists directions
clockwise, turning right is one step forward in that list and turning left
one step back, wrapping around with `% 4`.

## The state: 11 numbers

`agent/state.py` turns a game into a tensor of 11 values, each 0 or 1:

| Positions | Meaning |
|---|---|
| 0–2 | danger if going straight, right, left (relative to the heading) |
| 3–6 | heading left, right, up, down (exactly one is 1) |
| 7–10 | food is to the left, right, above, below the head |

The network never sees the grid, only these 11 answers. That is why it
learns fast, and also why a long snake can trap itself: it cannot see what
lies more than one cell away. Stage 5 gives it the whole grid.

The tail's cell is not a danger: the tail leaves it in the same step, so the
head can follow it safely. Getting such details right matters, because the
network can only be as smart as what it is shown.

## Q-values

`QNet` (`agent/model.py`) maps the 11 values to 3 numbers, one per action:
`Linear(11, 256) → ReLU → Linear(256, 3)`. Each output is meant to be the
action's **Q-value**: how much reward the agent expects to collect from now
on if it takes that action. Playing is then just picking the largest one
(`argmax`).

An untrained network outputs arbitrary Q-values, so its choices are
arbitrary too, and often the same move again and again: watching it, the
snake usually circles until the starvation limit ends the game. Training
(stage 4) adjusts the weights until the Q-values match the rewards the game
actually gives.

## Batches

The same network accepts one state `(11,)` or many at once `(B, 11)`, because
linear layers act on the last dimension. Training will feed it batches of
remembered situations, which is much faster than one at a time.

## Playing without a window

`agent/play.py` repeats *state → choose → step*. `play_step` makes one move
(used by `watch.py` at every frame); `play_episode` plays a whole game
headless and returns the score (used by training to measure progress).
