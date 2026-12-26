"""Generate random tactile contact events without synthesizing recordings."""

from __future__ import annotations

import numpy as np

from tactile.data_format import DEFAULT_FS, FRAME_SHAPE
from tactile.hand_layout import NUM_PADS, Pad

def generate_random_events(
    num_frames: int,
    *,
    fs: float = DEFAULT_FS,
    frame_shape: tuple[int, ...] | None = None,
    adc_max: int = 4095,
    count: int = 3,
    seed: int | None = None,
) -> tuple[ContactEvent, ...]:
    """Return random hold, slide, rotation, and pressure-profile events."""
    from .dataset_generator import ContactEvent
    if not isinstance(num_frames, int) or isinstance(num_frames, bool) or num_frames <= 0:
        raise ValueError("num_frames must be a positive integer")
    if not isinstance(fs, (int, float)) or not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be a positive, finite sampling rate")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a non-negative integer")

    shape = frame_shape or FRAME_SHAPE
    if len(shape) != 3 or shape[0] != NUM_PADS:
        raise ValueError(f"random events require frame_shape ({NUM_PADS}, height, width)")
    _, height, width = shape

    rng = np.random.default_rng(seed)
    recording_duration = num_frames / fs
    if recording_duration <= 0:
        raise ValueError("recording duration must allow at least one frame")

    events = []
    for _ in range(count):
        max_duration = min(0.8, recording_duration)
        pressure_profile = str(rng.choice(("hold", "tapping", "pressing", "easing")))

        if pressure_profile == "tapping":
            max_tap_duration = min(max_duration, 0.15)
            min_tap_duration = min(0.05, max_tap_duration)
            duration = float(rng.uniform(min_tap_duration, max_tap_duration)) if max_tap_duration > min_tap_duration else max_tap_duration
        else:
            min_duration = min(0.15, max_duration)
            duration = float(rng.uniform(min_duration, max_duration)) if max_duration > min_duration else max_duration

        latest_start = max(0.0, recording_duration - duration)
        start = float(rng.uniform(0.0, latest_start)) if latest_start > 0 else 0.0
        center_row = float(rng.uniform(0.0, height - 1))
        center_column = float(rng.uniform(0.0, width - 1))
        contact_type = str(rng.choice(("hold", "sliding", "rotation")))

        end_center = None
        rotation_degrees = 360.0
        rotation_radius = 2.0

        if contact_type == "sliding":
            end_center = (
                float(rng.uniform(0.0, height - 1)),
                float(rng.uniform(0.0, width - 1)),
            )
        elif contact_type == "rotation":
            rotation_degrees = float(rng.choice((-360.0, -180.0, 180.0, 360.0)))
            max_radius = min(
                center_row,
                height - 1 - center_row,
                center_column,
                width - 1 - center_column,
            )
            rotation_radius = float(rng.uniform(0.0, max(0.0, max_radius)))

        events.append(
            ContactEvent(
                pad=Pad(int(rng.integers(NUM_PADS))),
                start=start,
                duration=duration,
                intensity=float(rng.uniform(0.50, 0.80) * adc_max),
                size=float(rng.uniform(0.7, 2.0)),
                center=(center_row, center_column),
                contact_type=contact_type,
                end_center=end_center,
                rotation_degrees=rotation_degrees,
                rotation_radius=rotation_radius,
                pressure_profile=pressure_profile,
            )
        )

    return tuple(events)
