# Lily Bouquet — Nocturne

A self-contained portrait animation of a lush lily-and-rose bouquet, drawn from
scratch with Python and Pygame. The black-background scene is shaded as colored
character cells: a particle stream assembles the bouquet, lilies unfurl, the view
rotates and cuts to flower close-ups, and a blue morpho drifts through the scene.
All flowers, leaves, paper, ribbon, light, and particles are procedural; there
are no image or audio assets.

## Setup

```powershell
python -m pip install -r requirements.txt
python main.py
```

Python 3.10 or newer is recommended. The animation begins with a four-second
particle reveal, followed by an eleven-second looping camera and bloom sequence.

## Controls

| Key | Action |
| --- | --- |
| Space | Pause/resume |
| R | Restart the reveal |
| S | Save `bouquet_frame.png` |
| F | Toggle fullscreen |
| Q / Esc | Quit |

## Options

```powershell
python main.py --width 1280 --height 720 --fps 60
python main.py --fullscreen
```

For a bounded render check or a preview starting at a particular moment:

```powershell
python main.py --frames 120 --export frames
python main.py --start-at 7
```

Export PNG frames for video editing. Stop with `Q` or `Esc`; combine `--export`
with `--frames` to write a fixed count and exit automatically.

```powershell
python main.py --export frames --width 1280 --height 720
```
