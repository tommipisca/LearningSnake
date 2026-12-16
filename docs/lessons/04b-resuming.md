# Lesson 4b – Resuming a training

A training run ends, but the network could still improve. Continuing it is
not the same as starting again:

```powershell
python train.py --games 300            # a first run
python train.py --resume --games 200   # 200 more games for runs/model.pt
```

## Model file and checkpoint

A run leaves two files next to each other:

- `runs/model.pt`, the **model**: only the weights of the best network.
  Enough to play with it (`watch.py`).
- `runs/model_checkpoint.pt`, the **checkpoint**: everything needed to
  continue training (`Learner.save_checkpoint`).

The checkpoint is a dictionary saved with `torch.save`:

| Key | Why it is needed |
|---|---|
| `model` | the weights of the network at the end of the run |
| `optimizer` | Adam's running averages of every weight's gradients |
| `games` | the games played so far |
| `record` | the best score so far |
| `scores` | every game's score, for the chart and the averages |

- **The optimizer.** Adam adapts the step size of each weight from the
  history of its gradients. Without that history it would restart with
  clumsy first steps.
- **The games.** Epsilon is computed from the number of games played, so
  restoring it means the resumed agent does not go back to random moves.
- **The record.** It protects the best model: `runs/model.pt` is replaced
  only by a network that beats the old record.
- **What is left out.** The replay memory (100,000 moves) is not saved. It
  is large, and it refills within a few games.

The checkpoint holds the network as it was **at the end** of the run, which
can be a little worse than the best one in `model.pt`. That is normal:
training continues from the latest state, not from the luckiest moment.

## Saving however the run ends

`train.py` saves the checkpoint in a `finally` block. Python runs it however
the `try` block ends: training finished, Esc, window closed, or even Ctrl+C.

## Safety

A new run never overwrites an existing model: `train.py` stops with a
message. Continue the old network with `--resume`, or train a new one under
another name with `--out runs/other.pt`.
