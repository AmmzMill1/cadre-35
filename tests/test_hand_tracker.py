"""Deterministic Phase 03 tracking and display integration tests."""

from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import mediapipe as mp
import numpy as np
import pytest

import config
from src.application import run
from src.camera import CameraError
from src.hand_tracker import HAND_CONNECTIONS, HandTracker, HandTrackingError, normalized_to_pixel
from src.renderer import LiveWindow


def points(x=0.25, y=0.75, z=-0.1):
    return [SimpleNamespace(x=x, y=y, z=z) for _ in range(21)]


def category(name, score):
    return [SimpleNamespace(category_name=name, score=score)]


def result(hands=(), world=(), handedness=()):
    return mp.tasks.vision.HandLandmarkerResult(list(handedness), list(hands), list(world))


@pytest.fixture
def model(tmp_path, monkeypatch):
    path = tmp_path / "hand_landmarker.task"
    path.write_bytes(b"mock task")
    detector = Mock()
    detector.detect_for_video.return_value = result()
    create = Mock(return_value=detector)
    monkeypatch.setattr(mp.tasks.vision.HandLandmarker, "create_from_options", create)
    return path, detector, create


def test_creates_once_in_cpu_video_mode_with_configured_thresholds(model):
    path, detector, create = model
    frame = np.zeros((12, 16, 3), dtype=np.uint8)
    with HandTracker(path) as tracker:
        tracker.track(frame, captured_at=1.0)
        tracker.track(frame, captured_at=1.001)
    create.assert_called_once()
    options = create.call_args.args[0]
    assert options.running_mode is mp.tasks.vision.RunningMode.VIDEO
    assert options.base_options.delegate is mp.tasks.BaseOptions.Delegate.CPU
    assert options.base_options.model_asset_path == str(path)
    assert options.num_hands == config.MAX_HANDS == 2
    assert options.min_hand_detection_confidence == config.MIN_DETECTION_CONFIDENCE
    assert options.min_hand_presence_confidence == config.MIN_PRESENCE_CONFIDENCE
    assert options.min_tracking_confidence == config.MIN_TRACKING_CONFIDENCE
    assert detector.detect_for_video.call_count == 2
    detector.close.assert_called_once()


def test_missing_model_has_actionable_error(model, tmp_path):
    _, _, create = model
    with pytest.raises(HandTrackingError, match="Hand tracking model missing"):
        with HandTracker(tmp_path / "missing.task"):
            pytest.fail("A missing model cannot start a session")
    create.assert_not_called()


def test_corrupted_model_initialization_has_actionable_error(model):
    path, _, create = model
    create.side_effect = ValueError("bad task bytes")
    with pytest.raises(HandTrackingError, match="Verify that the local model is valid"):
        with HandTracker(path):
            pytest.fail("A corrupt model cannot start a session")


def test_empty_single_two_occluded_and_reordered_results(model):
    path, detector, _ = model
    left, right = points(0.25), points(0.75)
    world = points(0.01, -0.02, 0.03)
    labels = [category("Left", 0.93), category("Right", 0.85)]
    detector.detect_for_video.side_effect = [
        result(),
        result([left], [world], labels[:1]),
        result([left, right], [world, world], labels),
        result([right], handedness=labels[1:]),
        result([right, left], handedness=labels[::-1]),
    ]
    frame = np.zeros((80, 120, 3), dtype=np.uint8)
    with HandTracker(path) as tracker:
        frames = [tracker.track(frame, captured_at=index / 30) for index in range(5)]
    assert [len(frame_result.hands) for frame_result in frames] == [0, 1, 2, 1, 2]
    hand = frames[1].hands[0]
    assert len(hand.normalized) == len(hand.pixels) == len(hand.world) == 21
    assert hand.normalized[0] == (0.25, 0.75, -0.1)
    assert hand.pixels[0] == (30, 60)
    assert hand.world[0] == (0.01, -0.02, 0.03)
    assert (hand.handedness, hand.handedness_score) == ("Left", 0.93)
    assert [hand.pixels[0] for hand in frames[-1].hands] == [(90, 60), (30, 60)]
    assert frames[-1].hands[0].world is None


def test_bad_landmarks_drop_only_the_invalid_hand_and_invalid_optional_data_is_absent(model):
    path, detector, _ = model
    invalid = points()
    invalid[-1].z = float("nan")
    bad_world = points()
    bad_world[0].x = None
    detector.detect_for_video.return_value = result(
        [invalid, points()], [points(), bad_world], [category("Left", 1), category("Right", float("nan"))],
    )
    with HandTracker(path) as tracker:
        tracking = tracker.track(np.zeros((6, 8, 3), dtype=np.uint8), captured_at=2)
    assert len(tracking.hands) == 1
    assert tracking.hands[0].handedness is None
    assert tracking.hands[0].handedness_score is None
    assert tracking.hands[0].world is None


def test_conversion_includes_edges_preserves_offscreen_points_and_scales_with_frame_size():
    assert normalized_to_pixel(1, 1, 30, 80) == (29, 79)
    assert normalized_to_pixel(-0.25, 1.25, 40, 80) == (-10, 100)
    assert normalized_to_pixel(0.5, 0.25, 1280, 720) == (640, 180)
    assert normalized_to_pixel(0.5, 0.25, 640, 360) == (320, 90)


def test_rgb_conversion_preserves_bgr_and_timestamps_strictly_increase(model):
    path, detector, _ = model
    bgr = np.array([[[3, 9, 27], [40, 50, 60]]], dtype=np.uint8)
    expected = bgr.copy()
    with HandTracker(path) as tracker:
        results = [tracker.track(bgr, captured_at=time) for time in (2.0, 2.0001, 2.0008, 2.05)]
    assert [frame.timestamp_ms for frame in results] == [2000, 2001, 2002, 2050]
    assert results[0].captured_at == 2.0
    assert [call.args[1] for call in detector.detect_for_video.call_args_list] == [2000, 2001, 2002, 2050]
    np.testing.assert_array_equal(detector.detect_for_video.call_args.args[0].numpy_view(), expected[:, :, ::-1])
    np.testing.assert_array_equal(bgr, expected)


@pytest.mark.parametrize("mirror", [False, True])
def test_tracker_sees_exact_display_orientation_before_graphics(model, monkeypatch, mirror):
    path, detector, _ = model
    frame = np.zeros((10, 20, 3), dtype=np.uint8)
    frame[6, 15] = (10, 100, 200)
    detector.detect_for_video.return_value = result([points(0.25, 0.6)] if mirror else [points(0.75, 0.6)])
    camera = Mock()
    camera.read_driver_fps.return_value = 30.0
    camera_context = Mock(__enter__=Mock(return_value=camera), __exit__=Mock(return_value=False))
    window = Mock()
    window.poll_key.side_effect = [ord("d"), ord("q")]
    window.is_open.return_value = True
    window_context = Mock(__enter__=Mock(return_value=window), __exit__=Mock(return_value=False))
    camera.read.side_effect = lambda: frame.copy()
    monkeypatch.setattr("src.application.Camera", Mock(return_value=camera_context))
    monkeypatch.setattr("src.application.LiveWindow", Mock(return_value=window_context))
    monkeypatch.setattr(config, "MODEL_PATH", path)
    monkeypatch.setattr(config, "DEBUG_MODE", False)
    run(config.CameraSettings(mirror=mirror))
    expected = frame[:, ::-1] if mirror else frame
    np.testing.assert_array_equal(detector.detect_for_video.call_args.args[0].numpy_view(), expected[:, :, ::-1])
    np.testing.assert_array_equal(window.show.call_args.args[0], expected)
    assert "tracking" not in window.show.call_args_list[0].kwargs
    assert window.show.call_args.kwargs["tracking"].hands[0].pixels[0] == ((5 if mirror else 15), 6)
    assert detector.detect_for_video.call_count == 2
    detector.close.assert_called_once()


@pytest.mark.parametrize(("swap", "left", "right"), [(False, "Left", "Right"), (True, "Right", "Left")])
def test_diagnostic_renderer_corrects_only_handedness_labels(model, monkeypatch, swap, left, right):
    path, detector, _ = model
    detector.detect_for_video.return_value = result(
        [points(), points(0.75, 0.5)], handedness=[category("Left", 0.9), category("Right", 0.83)],
    )
    frame = np.zeros((100, 180, 3), dtype=np.uint8)
    with HandTracker(path) as tracker:
        tracking = tracker.track(frame, captured_at=1)
    line, circle, label = Mock(), Mock(), Mock()
    monkeypatch.setattr(cv2, "line", line)
    monkeypatch.setattr(cv2, "circle", circle)
    monkeypatch.setattr(cv2, "imshow", Mock())
    monkeypatch.setattr("src.renderer._label", label)
    monkeypatch.setattr(config, "SWAP_HANDEDNESS", swap)
    LiveWindow().show(frame)
    assert not line.called and not circle.called
    LiveWindow().show(frame, tracking=tracking, diagnostics=("Hands 1",))
    assert line.call_count == 2 * len(HAND_CONNECTIONS)
    assert circle.call_count == 42
    assert sum(call.args[2] == 2 for call in circle.call_args_list) == 10
    assert [call.args[1] for call in circle.call_args_list] == [
        pixel for hand in tracking.hands for pixel in hand.pixels
    ]
    assert [(hand.handedness, hand.handedness_score) for hand in tracking.hands] == [
        ("Left", 0.9), ("Right", 0.83),
    ]
    assert [call.args[1] for call in label.call_args_list if " hand " in call.args[1]] == [
        f"{left} hand 90%", f"{right} hand 83%",
    ]


def test_unknown_handedness_stays_unknown_when_swapped(model):
    path, detector, _ = model
    detector.detect_for_video.return_value = result([points()])
    with HandTracker(path) as tracker:
        tracking = tracker.track(np.zeros((100, 180, 3), dtype=np.uint8), captured_at=1)
    assert tracking.hands[0].anatomical_handedness(swap=True) is None
    assert tracking.hands[0].handedness_score is None


@pytest.mark.parametrize("disconnect", [False, True])
def test_inference_failure_or_disconnect_closes_model_camera_and_window(model, monkeypatch, disconnect):
    path, detector, _ = model
    camera = Mock()
    camera.read_driver_fps.return_value = 30.0
    camera.read.return_value = np.zeros((12, 16, 3), dtype=np.uint8)
    if disconnect:
        camera.read.side_effect = CameraError("Camera stopped.")
    else:
        detector.detect_for_video.side_effect = RuntimeError("native inference failed")
    camera_context = Mock(__enter__=Mock(return_value=camera), __exit__=Mock(return_value=False))
    window_context = Mock(__enter__=Mock(return_value=Mock()), __exit__=Mock(return_value=False))
    monkeypatch.setattr("src.application.Camera", Mock(return_value=camera_context))
    monkeypatch.setattr("src.application.LiveWindow", Mock(return_value=window_context))
    monkeypatch.setattr(config, "MODEL_PATH", path)
    expected_error = CameraError if disconnect else HandTrackingError
    with pytest.raises(expected_error):
        run(config.CameraSettings())
    detector.close.assert_called_once()
    camera_context.__exit__.assert_called_once()
    window_context.__exit__.assert_called_once()
