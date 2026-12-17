# Lesson 6 – Training on a graphics card

A graphics card (GPU) does thousands of small multiplications at the same
time: exactly what a network needs. PyTorch calls the place where a tensor
lives and is computed its **device**:

| Device | Hardware | PyTorch build |
|---|---|---|
| `cpu` | the processor | any |
| `cuda` | an NVIDIA graphics card | the CUDA build |
| `xpu` | an Intel graphics card, such as Arc | the XPU build |

```powershell
python train.py --device cuda              # NVIDIA
python train.py --device xpu               # Intel Arc
python train.py --device auto              # a GPU if there is one, else the CPU
python watch.py --model runs/model.pt --device xpu
```

The default stays `cpu`: for these networks it is the fastest, as the
measurements below show.

## Moving tensors

A tensor is created on the CPU and moved with `.to(device)`. A network moves
the same way: `model.to(device)` moves all its weights. The one rule is that
**the inputs of a layer must be on the same device as its weights**,
otherwise PyTorch stops with an error. So in this project:

- the game, its states and the replay memory stay on the CPU;
- the network, the target network and Adam's state live on the device;
- every state or batch is moved with `.to(device)` just before it goes
  through the network (`choose_action`, `QTrainer`);
- what the training window draws comes back with `.cpu()`.

`agent/device.py` picks the device and finds it from a network's weights
(`model_device`), so the rest of the code never has to be told.

## Files that travel

A tensor saved with `torch.save` remembers its device: a model trained on a
GPU would refuse to load on a computer without one. `load_model` and the
checkpoints load with `map_location="cpu"` and then move the network where
it is wanted, so a file trained on a friend's NVIDIA card plays on your
laptop and the other way round.

## Why the GPU is not always faster

Each step of our training is tiny: one state of 11 numbers, or a batch of
32 small pictures. Sending it to the graphics card, starting the work there
and bringing the answer back (`.item()` waits for the GPU to finish) costs
more than the multiplications themselves. A GPU pays off when each step
carries a lot of work: bigger networks, bigger pictures, bigger batches.

## Measured

Training steps per second on a laptop (Intel Core Ultra 7 155H) with its
integrated Intel Arc graphics, PyTorch 2.16 XPU build. Three rounds of
measurements; the laptop slows down as it heats up, so the numbers move
between rounds, but the comparison holds:

| Network | Board | CPU | Arc (`xpu`) |
|---|---|---|---|
| small (`mlp`) | 20x20 | 670–700 | 105–120 |
| convolutional (`cnn`) | 10x10 | 45–110 | 33–70 |
| convolutional (`cnn`) | 20x20 | 26–50 | 30–72 |

The small network is about six times faster on the CPU. The convolutional
one is faster on the CPU on its usual 10x10 board, and about even or a
little faster on the GPU at 20x20, where each picture is four times bigger.
An integrated GPU shares the memory and the power budget of the processor;
a dedicated NVIDIA card has its own, so it should do better on the bigger
boards, but it pays the same cost to start each tiny step.

## Tests

`tests/test_device.py` trains, saves and resumes on every graphics card
PyTorch can see. Without one, those tests are skipped and the rest still
check how the device is chosen.
