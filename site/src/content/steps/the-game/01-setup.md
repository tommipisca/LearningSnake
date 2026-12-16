---
title: Set up Python and pygame
run: python -c "import pygame; print(pygame.version.ver)"
expect: The pygame greeting, then a version number such as 2.5.8.
---

Everything in these courses runs on your own computer. Make a folder for the
project, open a terminal in it and create a **virtual environment**: a
private copy of Python for this project, so the libraries you install here
cannot clash with anything else on your machine.

```sh
mkdir learning-snake
cd learning-snake
python -m venv .venv
```

Turn it on. You'll do this every time you open a new terminal for the
project; the prompt then starts with `(.venv)`.

```sh
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS and Linux
source .venv/bin/activate
```

Now install **pygame-ce**, the community edition of pygame. It opens a
window, draws shapes and reads the keyboard: everything a small game needs.

```sh
pip install pygame-ce
```

Last, make the two folders the game will live in. The empty
`__init__.py` file turns a folder into a **package**, so Python can import
`snake.game` from it.

```sh
mkdir snake
# Windows (PowerShell)
New-Item snake/__init__.py
# macOS and Linux
touch snake/__init__.py
```
