from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider
from tactile import data_format
from tactile.data_format import ADC_MAX, FRAME_SHAPE
from tactile.hand_layout import HAND_OUTLINE, VIZ_GRID

def animate_recording(frames, fs, name=None, show=True, show_outline=False):
    """
    Animate a whole recording as a hand shaped heatmap, with a pause button and a frame slider
    name is an optional title, show_outline=True draws the outline of a hand over the pads
    with show=False, store the returned animation in a variable, otherwise Python deletes it before it plays
    """
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[1:] != FRAME_SHAPE or len(frames) == 0:
        raise ValueError(
            f"animate_recording: expected frames of shape (n_frames, {', '.join(map(str, FRAME_SHAPE))}) "
            f"with n_frames >= 1, given shape: {frames.shape}"
        )

    images = np.array([pads_to_image(frame) for frame in frames])
    n_frames = len(images)

    figure, axes = plt.subplots()
    figure.subplots_adjust(bottom=0.3)
    image = axes.imshow(images[0], cmap="Greens", vmin=0, vmax=ADC_MAX)
    axes.axis("off")
    if name:
        axes.set_title(name)
    if show_outline:
        draw_hand_outline(axes)

    '''progress bar which is also a slider that can be dragged to travel through the video'''
    slider_axes = figure.add_axes([0.15, 0.09, 0.7, 0.04])
    slider = Slider(slider_axes, "Frame", 0, max(n_frames - 1, 1), 
                    valinit=0, valstep=1, valfmt="%d")

    button_axes = figure.add_axes([0.42, 0.01, 0.16, 0.06])
    button = Button(button_axes, "Pause")

    state = {"i": 0, "playing": True}

    def frame_generator():
        '''Reads the current position from state, so scrubbing the
        slider makes playback carry on from wherever it was dragged to'''
        while True:
            yield state["i"]
            state["i"] = (state["i"] + 1) % n_frames

    def show_frame(i):
        image.set_data(images[i])
        slider.eventson = False
        slider.set_val(i)
        slider.eventson = True
    
    def update_im(frame):
        show_frame(frame)
        return ()

    def on_slider(value):
        state["i"] = int(value)
        show_frame(state["i"])
        figure.canvas.draw_idle()

    def on_button(_event):
        if state["playing"]:
            heatmap_animation.pause()
            button.label.set_text("Play")
        else:
            heatmap_animation.resume()
            button.label.set_text("Pause")
        state["playing"] = not state["playing"]
        figure.canvas.draw_idle()

    slider.on_changed(on_slider)
    button.on_clicked(on_button)        
    
    heatmap_animation = animation.FuncAnimation(
        figure, update_im, frames=frame_generator, interval=(1000/fs),
        blit=False, cache_frame_data=False
    )

    '''To avoid the widgets being garbage collected (keeping references)'''
    heatmap_animation._widgets = (slider, button)

    if show:
        plt.show()

    return heatmap_animation


def draw_hand_outline(axes):
    """Draw HAND_OUTLINE over an image made by pads_to_image. It never changes, so it is only drawn once."""
    pad_height, pad_width = FRAME_SHAPE[1:]
    points = np.array(HAND_OUTLINE)

    # grid cells -> pixels. imshow puts the centre of the first pixel at 0,
    # so the image's edge is at -0.5
    x = points[:, 0] * pad_width - 0.5
    y = points[:, 1] * pad_height - 0.5
    axes.plot(x, y, color="black", linewidth=2)

    # the fingertips and wrist go past the image, so make room for them (y is flipped: bottom first)
    axes.set_xlim(x.min() - 1, len(VIZ_GRID[0]) * pad_width - 0.5)
    axes.set_ylim(y.max() + 1, y.min() - 1)


def visualize_pad_over_time(frames, fs, pad, adc_max=4095, save_path=None, show=True):
    """Animate one pad as a heatmap alongside pressure changing over time."""
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[1:] != (20, 10, 10):
        raise ValueError("frames must have shape (T, 20, 10, 10)")
    if not isinstance(pad, int):
        pad = int(pad)
    if pad < 0 or pad >= 20:
        raise ValueError("pad must be between 0 and 19")
    if not isinstance(fs, (int, float)) or fs <= 0:
        raise ValueError("fs must be a positive sampling rate")

    pad_frames = frames[:, pad]
    times = np.arange(len(frames), dtype=np.float64) / float(fs)
    maximum_pressure = pad_frames.max(axis=(1, 2))
    mean_pressure = pad_frames.mean(axis=(1, 2))

    figure, (heatmap_axes, plot_axes) = plt.subplots(
        1,
        2,
        figsize=(11, 4),
        gridspec_kw={"width_ratios": [1, 1.35]},
    )

    heatmap = heatmap_axes.imshow(
        pad_frames[0],
        vmin=0,
        vmax=adc_max,
        cmap="hot",
        interpolation="nearest",
        origin="upper",
    )
    heatmap_axes.set_title("Pad 10x10 pressure")
    heatmap_axes.set_xlabel("Sensor column")
    heatmap_axes.set_ylabel("Sensor row")
    figure.colorbar(heatmap, ax=heatmap_axes, label="ADC reading")

    plot_axes.plot(times, maximum_pressure, label="Maximum", linewidth=2)
    plot_axes.plot(times, mean_pressure, label="Mean", linewidth=2)
    cursor = plot_axes.axvline(times[0], color="black", linestyle="--", linewidth=1)
    plot_axes.set_xlim(times[0], times[-1])
    plot_axes.set_ylim(0, max(adc_max, int(maximum_pressure.max()) + 1))
    plot_axes.set_xlabel("Time (seconds)")
    plot_axes.set_ylabel("Pressure (ADC)")
    plot_axes.set_title("Pressure over time")
    plot_axes.grid(alpha=0.25)
    plot_axes.legend(loc="upper right")

    def update(frame):
        heatmap.set_data(pad_frames[frame])
        cursor.set_xdata([times[frame]])
        heatmap_axes.set_title(f"Pad pressure at {times[frame]:.2f} s")
        return heatmap, cursor

    heatmap_animation = animation.FuncAnimation(
        figure,
        update,
        frames=len(pad_frames),
        interval=1000 / float(fs),
        blit=False,
    )
    figure.tight_layout()

    backend = plt.get_backend().lower()

    if show:
        if backend == "agg": # If no drawing backend (e.g. im on WSL linux) then just save GIF
            output = Path(save_path or "pad_pressure.gif")
            output.parent.mkdir(parents=True, exist_ok=True)
            heatmap_animation.save(output, writer="pillow", fps=float(fs))
            print(f"Saved GIF animation to {output.resolve()}")
            plt.close(figure)
        else: # Use tkinter 'TkAgg' or 'QtAgg' if available
            plt.show()

    return heatmap_animation

 
def pads_to_image(pads):
    """
    takes a 20x10x10 NumPy array (this represents 20 10x10 grids of sensors)
    and arranges them into a hand shaped 2D image, size of VIZ_GRID
    empty grid cells are left blank
    """
    if pads.shape != FRAME_SHAPE:
        raise ValueError(f"pads_to_image: expected input shape {FRAME_SHAPE}, "f"given shape: {pads.shape}")
    
    pad_height, pad_width = pads.shape[1:]

    grid_rows = len(VIZ_GRID)
    grid_cols = len(VIZ_GRID[0])

    image = np.zeros((grid_rows * pad_height, grid_cols * pad_width), dtype=pads.dtype)

    # place each pad in its corresponding grid cell
    for row, pads_in_row in enumerate(VIZ_GRID):
        for col, pad in enumerate(pads_in_row):
            # skip empty cells
            if pad is None:
                continue
            image[row * pad_height:(row + 1) * pad_height, col * pad_width:(col + 1) * pad_width] = pads[pad]

    return image


if __name__ == "__main__":
    f = data_format.load_recording("testDs.npz")
    frames = f["frames"]
    print(frames)
    animate_recording(frames, 10, name="testDs")
