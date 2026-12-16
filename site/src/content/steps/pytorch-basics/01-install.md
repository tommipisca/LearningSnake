---
title: Install PyTorch
run: python -c "import torch; print(torch.__version__, torch.rand(3))"
expect: "A version such as 2.15.0+cpu, then a tensor of three random numbers between 0 and 1."
---

PyTorch is the library that builds and trains neural networks. In the same
project and virtual environment as course 1, install it together with
matplotlib, which draws charts:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib
```

The `--index-url` asks for the **CPU** build. It is a few hundred megabytes
instead of a few gigabytes, and everything in these courses trains in
minutes on an ordinary processor. If you have an NVIDIA graphics card and
want to use it later, the PyTorch website lists the other builds.

The lessons of this course live in their own package, next to `snake`:

```sh
mkdir lessons
# Windows (PowerShell)
New-Item lessons/__init__.py
# macOS and Linux
touch lessons/__init__.py
```

Each lesson is a script you run as a module, `python -m lessons.<name>`,
from the project folder. It prints what it does, section by section: read
the code and the output side by side.
