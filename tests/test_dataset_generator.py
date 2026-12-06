"""Unit tests for the generator; mock the unfinished shared storage writer."""

from unittest.mock import patch

import numpy as np
import pytest

from tactile.generator.dataset_generator import ContactEvent, DatasetGenerator
from tactile.generator.random_events import generate_random_events
from tactile.hand_layout import Pad


def test_generate_data_renders_explicit_contact_event():
    event = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=0.1,
        duration=0.4,
        intensity=1000,
        size=1.0,
        center=(5.0, 5.0),
    )

    frames = DatasetGenerator().generate_data(10, fs=10, events=[event], seed=2, noise_std=0)

    assert frames.shape == (10, 20, 10, 10)
    assert frames.dtype == np.uint16
    assert int(frames[0].max()) == 0
    assert int(frames[2, Pad.INDEX_TIP, 5, 5]) > 0
    assert int(frames[2, Pad.INDEX_TIP, 5, 5]) > int(frames[2, Pad.INDEX_TIP, 5, 6])
    assert int(frames[:, :Pad.INDEX_TIP].max()) == 0
    assert int(frames[:, Pad.INDEX_MIDDLE:].max()) == 0
    assert int(frames.max()) <= 4095


def test_generate_data_is_reproducible_for_seed():
    generator = DatasetGenerator()
    first = generator.generate_data(100, seed=123)
    second = generator.generate_data(100, seed=123)
    np.testing.assert_array_equal(first, second)
    

def test_generate_data_applies_ramp_envelope():
    event = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=2 / 32,
        duration=16 / 32,
        intensity=960,
        size=1.0,
        center=(5.0, 5.0),
    )

    frames = DatasetGenerator().generate_data(
        24, fs=32, events=[event], noise_std=0
    )
    center_pressure = frames[:, Pad.INDEX_TIP, 5, 5]

    np.testing.assert_array_equal(
        center_pressure[[2, 3, 4, 5, 6, 15, 16, 17, 18]],
        [0, 300, 600, 900, 960, 900, 600, 300, 0],
    )


@pytest.mark.parametrize(
    ("pressure_profile", "expected_first", "expected_last"),
    [
        ("pressing", 0, 900),
        ("easing", 960, 60),
    ],
)
def test_pressure_profiles_ramp_in_or_out(
    pressure_profile, expected_first, expected_last
):
    event = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=2 / 32,
        duration=16 / 32,
        intensity=960,
        size=1.0,
        center=(5.0, 5.0),
        pressure_profile=pressure_profile,
    )

    frames = DatasetGenerator().generate_data(
        24, fs=32, events=[event], noise_std=0
    )
    center_pressure = frames[:, Pad.INDEX_TIP, 5, 5]

    assert int(center_pressure[2]) == expected_first
    assert int(center_pressure[17]) == expected_last


def test_tapping_pressure_rises_then_falls():
    event = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=2 / 32,
        duration=16 / 32,
        intensity=960,
        size=1.0,
        center=(5.0, 5.0),
        pressure_profile="tapping",
    )

    frames = DatasetGenerator().generate_data(
        24, fs=32, events=[event], noise_std=0
    )
    center_pressure = frames[:, Pad.INDEX_TIP, 5, 5]

    assert int(center_pressure[2]) == 0
    assert int(center_pressure[10]) > int(center_pressure[5])
    assert int(center_pressure[10]) > int(center_pressure[15])


def test_invalid_pressure_profile_is_rejected():
    event = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=0.1,
        duration=0.6,
        intensity=1000,
        pressure_profile="unknown",
    )

    with pytest.raises(ValueError, match="pressure_profile must be"):
        DatasetGenerator().generate_data(10, fs=10, events=[event])


def test_tap_to_slide_sequence_is_composed_over_time():
    tap = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=0.1,
        duration=0.2,
        intensity=800,
        size=1.0,
        center=(2.0, 2.0),
        contact_type="hold",
        pressure_profile="tapping",
    )
    slide = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=0.3,
        duration=0.4,
        intensity=800,
        size=1.0,
        center=(2.0, 2.0),
        end_center=(7.0, 7.0),
        contact_type="sliding",
        pressure_profile="hold",
    )

    frames = DatasetGenerator().generate_data(
        10, fs=10, events=[tap, slide], noise_std=0
    )

    strongest_positions = []
    for frame_index in range(2, 7):
        pad_frame = frames[frame_index, Pad.INDEX_TIP]
        strongest_row, strongest_column = np.unravel_index(
            np.argmax(pad_frame), pad_frame.shape
        )
        strongest_positions.append((strongest_row, strongest_column))

    assert strongest_positions[0] == (2, 2)
    assert strongest_positions[-1] == (6, 6)


def test_pressing_while_sliding_combines_profiles():
    event = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=0.1,
        duration=0.6,
        intensity=1000,
        size=1.0,
        center=(2.0, 2.0),
        end_center=(7.0, 7.0),
        contact_type="sliding",
        pressure_profile="pressing",
    )

    frames = DatasetGenerator().generate_data(
        10, fs=10, events=[event], noise_std=0
    )

    center_pressure = frames[:, Pad.INDEX_TIP].max(axis=(1, 2))
    strongest_positions = []
    for frame_index in range(2, 7):
        pad_frame = frames[frame_index, Pad.INDEX_TIP]
        strongest_row, strongest_column = np.unravel_index(
            np.argmax(pad_frame), pad_frame.shape
        )
        strongest_positions.append((strongest_row, strongest_column))

    assert center_pressure[2] < center_pressure[4] < center_pressure[6]
    assert strongest_positions[0][0] <= strongest_positions[-1][0]
    assert strongest_positions[0][1] <= strongest_positions[-1][1]


def test_tap_to_rotation_sequence_is_composed_over_time():
    tap = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=0.1,
        duration=0.2,
        intensity=800,
        size=1.0,
        center=(5.0, 5.0),
        contact_type="hold",
        pressure_profile="tapping",
    )
    rotation = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=0.3,
        duration=0.4,
        intensity=800,
        size=1.0,
        center=(5.0, 5.0),
        contact_type="rotation",
        rotation_degrees=180.0,
        rotation_radius=2.0,
        pressure_profile="hold",
    )

    frames = DatasetGenerator().generate_data(
        10, fs=10, events=[tap, rotation], noise_std=0
    )

    tap_row, tap_column = np.unravel_index(
        np.argmax(frames[2, Pad.INDEX_TIP]), (10, 10)
    )
    rotation_positions = []
    for frame_index in range(4, 7):
        pad_frame = frames[frame_index, Pad.INDEX_TIP]
        row, column = np.unravel_index(np.argmax(pad_frame), pad_frame.shape)
        rotation_positions.append((row, column))

    assert (tap_row, tap_column) == (5, 5)
    assert rotation_positions[0][1] > rotation_positions[-1][1]


def test_hold_keeps_patch_at_same_center():
    event = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=0.1,
        duration=0.6,
        intensity=1000,
        size=1.0,
        center=(5.0, 5.0),
        contact_type="hold",
    )

    frames = DatasetGenerator().generate_data(
        10, fs=10, events=[event], noise_std=0
    )

    for frame_index in range(2, 7):
        pad_frame = frames[frame_index, Pad.INDEX_TIP]
        strongest_row, strongest_column = np.unravel_index(
            np.argmax(pad_frame), pad_frame.shape
        )
        assert (strongest_row, strongest_column) == (5, 5)


def test_sliding_moves_patch_from_start_to_end():
    event = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=0.1,
        duration=0.6,
        intensity=1000,
        size=1.0,
        center=(2.0, 2.0),
        contact_type="sliding",
        end_center=(7.0, 7.0),
    )

    frames = DatasetGenerator().generate_data(
        10, fs=10, events=[event], noise_std=0
    )

    strongest_positions = []
    for frame_index in range(2, 7):
        pad_frame = frames[frame_index, Pad.INDEX_TIP]
        strongest_row, strongest_column = np.unravel_index(
            np.argmax(pad_frame), pad_frame.shape
        )
        strongest_positions.append((strongest_row, strongest_column))

    assert strongest_positions[0] == (3, 3)
    assert strongest_positions[-1] == (6, 6)
    assert all( # checks if center row-column mvoes from (2,2) to (7,7)
        strongest_positions[index][0] <= strongest_positions[index + 1][0]
        and strongest_positions[index][1] <= strongest_positions[index + 1][1]
        for index in range(len(strongest_positions) - 1)
    )


def test_rotation_moves_patch_around_center():
    event = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=0.1,
        duration=0.6,
        intensity=1000,
        size=0.8,
        center=(5.0, 5.0),
        contact_type="rotation",
        rotation_degrees=180.0,
        rotation_radius=2.0,
    )

    frames = DatasetGenerator().generate_data(
        10, fs=10, events=[event], noise_std=0
    )

    strongest_positions = []
    for frame_index in range(2, 7):
        pad_frame = frames[frame_index, Pad.INDEX_TIP]
        strongest_row, strongest_column = np.unravel_index(
            np.argmax(pad_frame), pad_frame.shape
        )
        strongest_positions.append((strongest_row, strongest_column))

    assert strongest_positions[0] == (6, 7)
    assert strongest_positions[2] == (7, 5)
    assert strongest_positions[-1] == (6, 3)
    assert strongest_positions[0][1] > strongest_positions[2][1] > strongest_positions[-1][1]


def test_sliding_requires_end_center():
    event = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=0.1,
        duration=0.6,
        intensity=1000,
        contact_type="sliding",
    )

    with pytest.raises(ValueError, match="require end_center"):
        DatasetGenerator().generate_data(10, fs=10, events=[event])


def test_invalid_contact_type_is_rejected():
    event = ContactEvent(
        pad=Pad.INDEX_TIP,
        start=0.1,
        duration=0.6,
        intensity=1000,
        contact_type="tapping",
    )

    with pytest.raises(ValueError, match="contact_type must be"):
        DatasetGenerator().generate_data(10, fs=10, events=[event])


def test_random_events_include_motion_and_pressure_choices():
    events = generate_random_events(
        100,
        fs=100,
        frame_shape=(20, 10, 10),
        adc_max=4095,
        count=100,
        seed=123,
    )

    assert len(events) == 100
    assert {event.contact_type for event in events} <= {"hold", "sliding", "rotation"}
    assert {event.pressure_profile for event in events} <= {"hold", "tapping", "pressing", "easing"}
    assert any(event.contact_type == "sliding" and event.end_center is not None for event in events)
    assert any(event.contact_type == "rotation" for event in events)
    assert any(event.pressure_profile == "tapping" for event in events)


def test_generate_data_accepts_no_events_and_optional_path():
    generator = DatasetGenerator()
    frames = generator.generate_data(20, fs=10, seed=123, noise_std=0)

    assert frames.shape == (20, 20, 10, 10)
    assert int(frames.max()) == 0


def test_week_one_frames_are_accepted():
    frames = np.zeros((30, 20, 10, 5), dtype=np.uint16)
    assert DatasetGenerator(frame_shape=(20, 10, 5)).validate_frames(frames).shape == frames.shape


def test_repository_default_layout_is_accepted():
    frames = np.zeros((2, 20, 10, 10), dtype=np.uint16)
    assert DatasetGenerator().validate_frames(frames).shape == frames.shape


def test_invalid_shape_is_rejected():
    with pytest.raises(ValueError, match="expected frame shape"):
        DatasetGenerator((20, 10, 5)).validate_frames(np.zeros((2, 20, 10, 10), dtype=np.uint16))


@pytest.mark.parametrize("value", [-1, 4096])
def test_invalid_reading_is_rejected(value):
    with pytest.raises(ValueError, match="sensor readings"):
        DatasetGenerator().validate_frames(np.full((2, 3), value, dtype=np.int32))


def test_float_readings_are_rejected():
    with pytest.raises(TypeError, match="integer"):
        DatasetGenerator().validate_frames(np.zeros((2, 3), dtype=float))


def test_empty_recording_is_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        DatasetGenerator().validate_frames(np.zeros((0, 20, 10, 5), dtype=np.uint16))


def test_save_delegates_to_shared_writer():
    frames = np.ones((3, 20, 10, 5), dtype=np.int32)
    with patch("tactile.generator.dataset_generator.data_format.save_recording") as writer:
        DatasetGenerator((20, 10, 5)).save_dataset(frames, "sample.npz", fs=30, meta={"source": "synthetic"})
    writer.assert_called_once()
    args, kwargs = writer.call_args
    assert args[0] == "sample.npz"
    np.testing.assert_array_equal(args[1], frames)
    assert args[1].dtype == np.uint16
    assert kwargs == {"fs": 30.0, "meta": {"source": "synthetic"}}


def test_invalid_sampling_rate_is_rejected():
    with pytest.raises(ValueError, match="sampling rate"):
        DatasetGenerator().save_dataset(np.ones((2, 3), dtype=np.uint16), "test.npz", fs=0)


def test_invalid_metadata_is_rejected():
    with pytest.raises(TypeError, match="mapping"):
        DatasetGenerator().save_dataset(np.ones((2, 3), dtype=np.uint16), "test.npz", meta="not a dict")
