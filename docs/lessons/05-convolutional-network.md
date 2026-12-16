# Lesson 5 – A network that sees the whole grid

The network of stages 3 and 4 sees 11 numbers that we chose for it: danger
in three directions, heading, food direction. It plays well, but it cannot
see anything we left out. For example, it cannot tell that a turn leads
into a dead end closed by its own body.

Stage 5 adds a second network that gets the whole board, as a picture, and
has to find out by itself what matters. Both networks are available:

```powershell
python train.py --net mlp                               # 11 numbers (default)
python train.py --net cnn --out runs/cnn.pt             # the whole grid, 10x10
python watch.py --model runs/cnn.pt
```

"mlp" (multi-layer perceptron) is the usual name for a network made only of
Linear layers. "cnn" (convolutional neural network) is one that starts with
convolutional layers. The game, the replay memory, the Q-learning step,
the window and the chart are shared. What changes is the eyes, the first
layers, and, as it turned out, the way of learning (see "A different
recipe" below).

## The picture

`agent/grid_state.py` turns the board into a tensor of shape
`(3, side, side)`. It is like a colour photo, which has 3 channels (red,
green, blue), but here each channel has its own meaning:

| Channel | 1 where there is |
|---|---|
| 0 obstacle | a wall or the body (not the tail: it moves away in the same step) |
| 1 head | the head |
| 2 food | the food |

- **Walls.** A border of wall cells goes all around, so the walls are part
  of the picture.
- **Always square.** A rectangular board (for example `--size 12 8`) sits
  in the top-left corner of a square picture, and the space left over is
  wall. A square keeps its shape when it is turned; a 12x8 rectangle would
  become 8x12, and the network needs pictures of one fixed size. The side
  of the picture is the longer side of the board plus 2.
- **Turned to head up.** The picture is rotated with `torch.rot90` so the
  snake always heads up. The moves are relative (straight, right, left), so
  "straight" is then always up and "right" always right. Without the turn,
  the network would have to learn every situation four times, once per
  heading.
- **Stored as bytes.** The picture is stored as `uint8` (1 byte per cell)
  instead of `float32` (4 bytes). The replay memory holds 100,000 moves of
  two pictures each, so this matters. The network converts to floats when
  it reads them.

Each network has an `observe(game)` method. The learner, `play_step` and
the window only call `model.observe(game)` and never need to know which
network they have.

## Convolutions

A `Linear` layer connects every input to every neuron, so it has no idea
that two cells are next to each other. A **convolution** (`nn.Conv2d`)
instead slides a small filter, here 3×3 cells, over the picture. At every
position it multiplies the filter by the patch underneath and adds up the
results. Where the patch looks like the filter, the result is large.

- **Each filter is learned.** At first the filters are random; training
  shapes them into useful patterns, such as "wall right in front of the
  head" or "food just to the left".
- **The same filter everywhere.** The filter has only 3×3×channels weights,
  shared across all positions. A pattern learned in one corner works
  everywhere, with very few weights.
- **Feature maps.** A filter slid over the whole picture gives a new
  picture, its **feature map**: bright where the pattern is. 16 filters
  give 16 maps.
- **stride=2.** The filter moves two cells at a time, so the map is half
  as wide. Each layer looks at a larger area of the board with a coarser
  view: on a 20×20 board, 22×22 becomes 11×11 and then 6×6.
- **padding=1.** An extra ring of zeros around the picture, so a 3×3 filter
  can also be centred on the edge cells.

```
picture (3, 22, 22)
 -> Conv2d 3->16, 3x3            -> ReLU -> (16, 22, 22)
 -> Conv2d 16->32, 3x3, stride 2 -> ReLU -> (32, 11, 11)
 -> Conv2d 32->32, 3x3, stride 2 -> ReLU -> (32, 6, 6)
 -> flatten                              -> 1,152 numbers
 -> Linear 1152->256 -> ReLU -> Linear 256->3   (one Q-value per move)
```

`flatten(start_dim=-3)` turns the last three dimensions (channels, rows,
columns) into one long vector, the input a Linear layer expects. It works
for one picture `(3, S, S)` and for a batch `(B, 3, S, S)` alike.

`ConvQNet` finds the 1,152 by passing an empty picture through the
convolutions once in `__init__`. This is simpler, and safer, than working
it out by hand for every board size.

## A different recipe

The first try trained the convolutional network exactly like the small
one: learn from each move alone, then from 1,000 old moves at the end of
each game. It did not work. After 250 games on a 10x10 board the average
score was 0.4, and on 20x20 it stayed at 0.

The fix was the recipe DeepMind used to learn Atari games from the screen
(the "classic" DQN). `agent/learner.py` keeps one recipe per network in
`RECIPES`:

| | mlp (stage 4) | cnn (classic DQN) |
|---|---|---|
| learns from | each move, plus 1,000 moves at game end | 32 random old moves, at every step |
| target network | no | yes, updated every 1,000 steps |
| loss | MSE | Huber (`SmoothL1Loss`) |
| learning rate | 0.001 | 0.0005 |
| exploration | 100 games | 200 games |
| memory | 100,000 moves | 50,000 moves |

- **A batch at every step.** A single move is a very noisy lesson. A batch
  of moves from many games, at every step, gives a steadier direction to
  the many weights of the convolutional network. Learning starts only once
  1,000 moves are remembered, so the first batches are not the same few
  moves again and again.
- **A target network.** The target `reward + gamma * best Q(next)` comes
  from the network itself, so every learning step also moves the target:
  like chasing your own shadow. `QTrainer` can keep a frozen copy of the
  network, the target network, that computes the targets and catches up
  with the live network only every 1,000 steps. The target stays still
  long enough to be reached.
- **Huber loss.** Like MSE for small errors, but it grows only linearly for
  large ones. A few very wrong estimates then cannot produce huge gradients
  that throw the weights off.
- **Smaller learning rate, longer exploration.** The convolutional network
  needs smaller steps and more random games before its own choices are
  worth following.

With this recipe, on a 10x10 board, the average starts climbing after about
200 games. In two runs of 600 games it ended between 14 and 20, with records
of 30 and 34: a snake filling a third of the board. On 20x20 the picture is four times larger and the
games much longer: after 100 games the average was still 0.4, so learning
there would take hours. That is why the convolutional network uses a 10x10
board unless `--size` says otherwise.

## One thread

PyTorch splits each calculation across all the CPU cores. That pays off
for large networks. Ours are so small that coordinating 16 threads costs
more than the work itself. Measured on this laptop:

| | 16 threads | 1 thread |
|---|---|---|
| mlp | 410 steps/s | 1,067 steps/s |
| cnn | 58 steps/s | 152 steps/s |

So `train.py` calls `torch.set_num_threads(1)`: 600 games of the
convolutional network take 6 minutes instead of 12.

The number of threads also changes the order in which numbers are added up,
and so the last digits of the results. With the same seed, a run on one
thread and a run on 16 threads drift apart and end with different scores.

## Model files

A model file now stores which network it holds next to its weights:
`{"config": {"net": "cnn", "width": 10, "height": 10}, "weights": ...}`.
`load_model` rebuilds the right network, so `watch.py` needs only
`--model`. A convolutional network plays only on the board it learned on.
The small network sees 11 numbers that mean the same on any board, so it
can also play on another size. Files from stages 3 and 4, with weights only, still load as
"mlp". Checkpoints remember the network too: `--resume` continues with the
right one.

## The window

With `--net cnn` the training window shows, from left to right:

- **What it sees.** The picture as the network receives it, turned.
- **The feature maps.** The maps of the first two layers, each as a small
  heat map. Watch how some filters light up only near the head, the food or
  the walls.
- **The move scores.** The same as for the other network, with the
  learning flashes.
