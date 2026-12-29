import matplotlib, gc, pytest

matplotlib.use("Agg")  # no GUI windows during tests

import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.path import Path

from tactile.hand_layout import HAND_OUTLINE, NUM_PADS, VIZ_GRID, Pad
from tactile.viz.animate_recording import animate_recording, pads_to_image


def labelled_pads():
    """Each pad filled with its own index, so we can see where it ends up."""
    return np.broadcast_to(np.arange(NUM_PADS)[:, None, None], (NUM_PADS, 10, 10)).copy()

def block(image, row, col):
    return image[row * 10:(row + 1) * 10, col * 10:(col + 1) * 10]

@pytest.mark.filterwarnings("ignore:Animation was deleted without rendering")
def test_animate_recording_runs():
    frames = np.random.randint(0, 4096, size=(5, 20, 10, 10))
    assert isinstance(animate_recording(frames, fs=10, show=False), FuncAnimation)
    gc.collect()

@pytest.mark.filterwarnings("ignore:Animation was deleted without rendering")
@pytest.mark.parametrize("show_outline, n_lines", [(False, 0), (True, 1)])
def test_outline_is_only_drawn_when_asked_for(show_outline, n_lines):
    frames = np.zeros((2, 20, 10, 10), dtype=int)
    anim = animate_recording(frames, fs=10, show=False, show_outline=show_outline)
    heatmap_axes = anim._fig.axes[0]
    assert len(heatmap_axes.lines) == n_lines

def test_hand_outline_goes_around_every_pad():
    """Fails if a pad is moved in VIZ_GRID without updating HAND_OUTLINE."""
    outline = Path(HAND_OUTLINE)
    for row, pads_in_row in enumerate(VIZ_GRID):
        for col, pad in enumerate(pads_in_row):
            if pad is None:
                continue
            # just inside each corner, as a point exactly on the line could count as in or out
            corners = [(col + x, row + y) for x in (0.05, 0.95) for y in (0.05, 0.95)]
            assert outline.contains_points(corners).all(), f"{pad.name} is outside the outline"
