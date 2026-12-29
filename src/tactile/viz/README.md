# viz

Plotting and animation helpers for tactile recordings.

| Function | What it shows |
|---|---|
| `animate_recording` | The whole hand as an animated heatmap |
| `visualize_pad_over_time` | One pad as an animated heatmap, next to a graph of its pressure over time |
| `pads_to_image` | Turns one frame into a hand-shaped 2D array (used by `animate_recording`) |

All three are in `tactile.viz.animate_recording`. They need the default frame shape: 20 pads of 10x10 sensors.

## Getting some frames

The examples below use this short synthetic recording of a press on the index fingertip:

```python
from tactile.generator.dataset_generator import ContactEvent, DatasetGenerator
from tactile.hand_layout import Pad

fs = 30.0
press = ContactEvent(pad=Pad.INDEX_TIP, start=0.5, duration=2, intensity=3000, size=2)
frames = DatasetGenerator().generate_data(90, fs=fs, events=[press])
```

To use a saved recording instead (`run1.npz` is a file in the repo's `data/` folder):

```python
from tactile.data_format import load_recording

recording = load_recording("run1.npz")
frames, fs = recording["frames"], recording["fs"]
```

## Whole hand

```python
from tactile.viz.animate_recording import animate_recording

animate_recording(frames, fs, name="Index finger press", show_outline=True)
```

The window has a Pause/Play button and a slider for moving through the frames.

- `name`: title above the heatmap (optional).
- `show_outline`: draws the outline of a hand over the pads. Off by default.
- `show=False`: returns the animation without opening a window. Store it in a variable, or Python deletes it before it plays.

`VIZ_GRID` in `tactile/hand_layout.py` sets where each pad is drawn, and `HAND_OUTLINE` below it is the outline. If you move a pad in one, update the other. Both are a rough hand shape (palm side, thumb on the left), not real measurements.

## One pad

```python
from tactile.viz.animate_recording import visualize_pad_over_time

visualize_pad_over_time(frames, fs, pad=Pad.INDEX_TIP, save_path="index_tip.gif")
```

This opens a window if it can. If matplotlib is using `Agg` (see below), it saves a GIF to `save_path` instead, or to `pad_pressure.gif` if you don't give one. `save_path` does nothing when a window opens.

To try it on the built-in example contacts, run this from the repo root:

```bash
python scripts/visualize_contacts.py sliding
```

The docstring at the top of the script lists the other contacts.

## One frame as an image

```python
from tactile.viz.animate_recording import pads_to_image

image = pads_to_image(frames[30])  # shape (50, 70): 5 rows x 7 columns of 10x10 pads
```

## Showing plots in a window

`plt.show()` needs a GUI toolkit. If you get

```
UserWarning: FigureCanvasAgg is non-interactive, and thus cannot be shown
```

then matplotlib couldn't find one and fell back to `Agg`, which only renders to files. Install Tk for the Python your venv was built from (no reinstall of the venv needed):

| Platform | Fix |
|---|---|
| Linux (Ubuntu/Debian/Pop!_OS) | `sudo apt install python3-tk` |
| Mac, Homebrew Python | `brew install python-tk@3.11` (match your Python version) |
| Mac/Windows, python.org installer | Included by default (Windows: the "tcl/tk and IDLE" option) |
| conda | Included |

In tests, use `matplotlib.use("Agg")` and pass `show=False`. Tests shouldn't open windows.
