"""Synthetic Phase 04 poses in the oriented image plane."""

from dataclasses import replace
from math import cos, radians, sin
from unittest.mock import Mock

import numpy as np
import pytest

import config
from src.application import run
from src.gesture_detector import evaluate_hand
from src.hand_tracker import TrackedHand, TrackingFrame
from src.renderer import LiveWindow

FRAME = (1280, 720)


def pose(*, angle=90, index_pip_bend=0, index_dip_bend=0, thumb_bend=0, extended=(),
         index_scale=1.0, thumb_scale=1.0):
    def move(start, direction, length):
        theta = radians(direction)
        return start[0] + length * sin(theta), start[1] - length * cos(theta)

    thumb_mcp = (42, 26)
    thumb_ip = move(thumb_mcp, angle, 28 * thumb_scale)
    index_mcp = (26, 0)
    index_pip = move(index_mcp, 0, 28 * index_scale)
    index_dip = move(index_pip, index_pip_bend, 23 * index_scale)
    landmarks = [
        (0, 100), (24, 48), thumb_mcp, thumb_ip, move(thumb_ip, angle + thumb_bend, 28 * thumb_scale),
        index_mcp, index_pip, index_dip, move(index_dip, index_pip_bend + index_dip_bend, 20 * index_scale),
    ]
    for finger, x in enumerate((0, -24, -46)):
        landmarks.extend(
            [(x, 0), (x, -26), (x, -48), (x, -68)]
            if finger in extended else [(x, 0), (x, -18), (x + 10, -23), (x + 13, -6)]
        )
    return landmarks


def hand(points=None, *, raw="Left", mirror=False, scale=1.0, rotation=0, size=FRAME):
    points = pose() if points is None else points
    width, height = size
    theta = radians(rotation)
    normalized = []
    for x, y in points:
        x = -x if mirror else x
        px = (x * cos(theta) - y * sin(theta)) * scale
        py = (x * sin(theta) + y * cos(theta)) * scale
        normalized.append((0.5 + px / width, 0.5 + py / height, 0.0))
    return TrackedHand(tuple(normalized), (), None, raw, 0.93)


def evaluate(points=None, **kwargs):
    return evaluate_hand(hand(points, **kwargs), frame_size=kwargs.get("size", FRAME), timestamp_ms=1234)


def pinch_pose():
    landmarks = pose(angle=25, index_pip_bend=45, index_scale=0.75)
    landmarks[4] = landmarks[8]
    return landmarks


@pytest.mark.parametrize(("raw", "mirror", "anatomical"), [("Right", True, "Left"), ("Left", False, "Right")])
def test_valid_left_and_right_l_shapes(raw, mirror, anatomical, monkeypatch):
    monkeypatch.setattr(config, "SWAP_HANDEDNESS", True)
    result = evaluate(raw=raw, mirror=mirror)
    assert result.valid and result.handedness == anatomical
    assert result.timestamp_ms == 1234
    assert result.thumb_index_angle == pytest.approx(90)
    assert result.index.joint_angles == pytest.approx((180, 180))
    assert result.thumb.joint_angles[-1] == pytest.approx(180)
    assert result.remaining_ok
    assert result.index_direction == pytest.approx((0, -1))
    assert result.thumb_direction == pytest.approx((-1 if mirror else 1, 0))


def test_imperfect_l_and_relaxed_finger_are_allowed_under_wrist_rotation():
    landmarks = pose(angle=81, index_pip_bend=16, index_dip_bend=-14, thumb_bend=15)
    landmarks[10:13] = [(0, -17), (4, -34), (10, -45)]
    result = evaluate(landmarks, rotation=27, raw=None)
    assert result.valid and result.handedness is None
    assert result.thumb_index_angle != pytest.approx(90)


@pytest.mark.parametrize(("description", "landmarks", "reason"), [
    ("open palm", pose(extended=(0, 1, 2)), "Other fingers extended"),
    ("closed fist", pose(index_pip_bend=85, index_dip_bend=75, thumb_bend=100), "Index bent"),
    ("pointing", pose(thumb_bend=100), "Thumb bent"),
    ("thumbs up", pose(index_pip_bend=75, index_dip_bend=75), "Index bent"),
    ("peace sign", pose(extended=(0,), thumb_bend=100), "Other fingers extended"),
    ("peace sign with flared thumb", pose(extended=(0,)), "Other fingers extended"),
    ("pinch", pinch_pose(), "Tips too close"),
    ("short thumb", pose(thumb_scale=0.4), "Thumb reach short"),
    ("short index", pose(index_scale=0.5), "Index reach short"),
])
def test_nongestures_are_rejected(description, landmarks, reason):
    result = evaluate(landmarks)
    assert not result.valid, description
    assert reason in result.reasons


@pytest.mark.parametrize(("angle", "reason"), [
    (59.9, "L angle too narrow"), (60, None), (60.1, None),
    (119.9, None), (120, None), (120.1, "L angle too wide"),
])
def test_l_angle_inclusive_boundaries(angle, reason):
    result = evaluate(pose(angle=angle))
    assert result.thumb_index_angle == pytest.approx(angle)
    assert result.valid == (reason is None)
    if reason:
        assert reason in result.reasons


@pytest.mark.parametrize(("bend", "inside", "outside", "digit"), [
    ("index_pip_bend", 25, 25.2, "index"),
    ("index_dip_bend", 30, 30.2, "index"),
    ("thumb_bend", 35, 35.2, "thumb"),
])
def test_joint_angle_inclusive_boundaries(bend, inside, outside, digit):
    assert getattr(evaluate(pose(**{bend: inside})), digit).extended
    assert not getattr(evaluate(pose(**{bend: outside})), digit).extended


def test_configurable_ratio_and_remaining_finger_limits(monkeypatch):
    baseline = evaluate()
    monkeypatch.setattr(config, "THUMB_INDEX_MCP_MIN_RATIO", baseline.thumb_to_index_mcp_ratio)
    assert evaluate().thumb.extended
    monkeypatch.setattr(config, "THUMB_INDEX_MCP_MIN_RATIO", baseline.thumb_to_index_mcp_ratio + 0.0001)
    assert not evaluate().thumb.extended
    monkeypatch.setattr(config, "MAX_EXTENDED_OTHER_FINGERS", 1)
    assert evaluate(pose(extended=(0,))).remaining_ok
    assert not evaluate(pose(extended=(0, 1))).remaining_ok


def test_projected_scale_and_frame_aspect_do_not_change_geometric_decision():
    reference = evaluate()
    for size in ((1920, 1080), (640, 480), (720, 1280)):
        for scale in (0.35, 1.0, 2.0):
            candidate = evaluate(size=size, scale=scale)
            assert candidate.valid
            assert candidate.thumb_index_angle == pytest.approx(reference.thumb_index_angle)
            assert candidate.tip_separation_ratio == pytest.approx(reference.tip_separation_ratio)


def test_invalid_landmarks_and_degenerate_geometry_are_rejected_safely():
    original = hand()
    for points in (original.normalized[:-1], ((float("nan"), 0.4, 0.2),) + original.normalized[1:]):
        assert evaluate_hand(replace(original, normalized=points), frame_size=FRAME, timestamp_ms=1).reasons == (
            "Invalid landmarks",
        )
    landmarks = pose()
    landmarks[9] = landmarks[0]
    assert "Palm projection too small" in evaluate(landmarks).reasons
    landmarks = pose()
    landmarks[6] = landmarks[5]
    assert "Unreliable joint geometry" in evaluate(landmarks).reasons
    assert evaluate(scale=0.00001).valid is False


def test_two_hands_evaluated_independently_even_when_diagnostics_hidden(monkeypatch):
    tracker = Mock()
    tracker.track.return_value = TrackingFrame(
        (hand(), hand(pose(extended=(0, 1, 2)), mirror=True)), 1.0, 1000, 0.020,
    )
    camera = Mock()
    camera.read.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
    camera.read_driver_fps.return_value = 30.0
    window = Mock()
    window.poll_key.side_effect = [ord("d"), ord("q")]
    window.is_open.return_value = True
    for target, wrapped in (("Camera", camera), ("HandTracker", tracker), ("LiveWindow", window)):
        context = Mock()
        context.__enter__ = Mock(return_value=wrapped)
        context.__exit__ = Mock(return_value=False)
        monkeypatch.setattr(f"src.application.{target}", Mock(return_value=context))
    detector = Mock(wraps=evaluate_hand)
    monkeypatch.setattr("src.application.evaluate_hand", detector)
    monkeypatch.setattr(config, "DEBUG_MODE", False)
    run(config.CameraSettings())
    assert detector.call_count == 4
    assert "gestures" not in window.show.call_args_list[0].kwargs
    gestures = window.show.call_args.kwargs["gestures"]
    assert [item.valid for item in gestures] == [True, False]
    assert {item.timestamp_ms for item in gestures} == {1000}


def test_renderer_labels_validity_angles_status_and_reasons_without_overlap(monkeypatch):
    label = Mock()
    monkeypatch.setattr("src.renderer._label", label)
    monkeypatch.setattr("cv2.imshow", Mock())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    LiveWindow().show(frame, diagnostics=("Tracking",), gestures=(evaluate(), evaluate(pose(extended=(0,)))))
    text = [call.args[1] for call in label.call_args_list]
    assert any("Right hand" in row and "L SHAPE: VALID" in row and "90 deg" in row for row in text)
    assert any("L SHAPE: INVALID" in row for row in text)
    assert any("Index extended" in row and "Thumb extended" in row and "Others relaxed" in row for row in text)
    assert "Other fingers extended" in text
    baselines = [call.args[2][1] for call in label.call_args_list]
    assert baselines == sorted(set(baselines))
