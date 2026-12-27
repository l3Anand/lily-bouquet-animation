# Lily & Rose Nocturne

A self-contained procedural bouquet animation built with Python and Pygame. It uses
no image or audio assets: lilies, roses, leaves, wrapping, ribbon, particles, a
butterfly, bloom timing, and camera movements are drawn at runtime.

## Setup

```powers
python -m pip install -r requirements.txt
python main.py
```

Python 3.10 or newer is recommended.

## Controls

| Key | Action |
| --- | --- |
| Space | Pause/resume |
| R | Restart the loop |
| S | Save `bouquet_frame.png` |
| F | Toggle fullscreen |
| Q / Esc | Quit |

## Options

```powers
python main.py --width 1280 --height 720 --fps 60
python main.py --fullscreen
```

For a short automated render check:

```powers
python main.py --frames 120
```

Export PNG frames for video editing:

```powers
python main.py --export frames --width 1280 --height 720
```

Press `Q` or `Esc` to stop exporting. The `--frames` option can be combined with
`--export` to create a fixed number of frames.
