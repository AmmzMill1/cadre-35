"""Deterministic projected-pair geometry and renderer regressions."""

from dataclasses import replace
from math import cos, radians, sin

import numpy as np
import pytest

import config
from src.framing import evaluate_framing
from src.geometry import Rectangle, estimate_virtual_corner
from src.gesture_detector import GestureEvaluation, evaluate_hand
from src.hand_tracker import TrackedHand
from src.renderer import LiveWindow
from test_gesture_detector import pose

SIZE = (1280, 720)
STAMP = 25
NW, NE, SW, SE = (-1, -1), (1, -1), (-1, 1), (1, 1)


def projected_l(corner, inward, *, label=None, angle=0, index_horizontal=False):
    x, y = corner
    theta = radians(angle)

    def rotate(a, b):
        return a * cos(theta) - b * sin(theta), a * sin(theta) + b * cos(theta)

    horizontal = rotate(inward[0], 0)
    vertical = rotate(0, inward[1])
    thumb, index = (vertical, horizontal) if index_horizontal else (horizontal, vertical)
    return GestureEvaluation(
        STAMP, label, (), thumb_direction=thumb, index_direction=index, palm_scale=60,
        thumb_mcp=(x + 10 * thumb[0], y + 10 * thumb[1]), index_mcp=(x + 10 * index[0], y + 10 * index[1]),
    )


def frame(gestures, size=SIZE):
    return evaluate_framing(gestures, frame_size=size, timestamp_ms=STAMP)


def pair(first=(300, 250), second=(800, 560)):
    return projected_l(first, SE), projected_l(second, NW)


def tracked_l(corner, inward, label, *, size=SIZE):
    x, y = corner
    sx, sy = inward
    # The synthetic hand's thumb points right, index up and projected axis intersection is (26, 26).
    points = [(x + sx * (px - 26), y - sy * (py - 26)) for px, py in pose()]
    normalized = tuple((px / size[0], py / size[1], 0.0) for px, py in points)
    return TrackedHand(normalized, tuple((round(px), round(py)) for px, py in points), None, label, 0.95)


@pytest.mark.parametrize(
    "first, second, first_rays, second_rays, roles",
    [
        ((300, 250), (800, 560), SE, NW, ("TL", "BR")),
        ((800, 250), (300, 560), SW, NE, ("TR", "BL")),
    ],
)
@pytest.mark.parametrize("labels", [("Left", "Right"), ("Right", "Left"), ("Left", "Left"), (None, None)])
def test_both_diagonals_are_geometric_and_order_independent(first, second, first_rays, second_rays, roles, labels):
    hands = (tracked_l(first, first_rays, labels[0]), tracked_l(second, second_rays, labels[1]))
    gestures = tuple(evaluate_hand(hand, frame_size=SIZE, timestamp_ms=STAMP) for hand in hands)
    result = frame(gestures)
    assert result.valid and result.reason is None and result.timestamp_ms == STAMP
    assert tuple(corner.role for corner in result.corners) == roles
    assert result.raw_rectangle == result.rectangle
    assert result.rectangle.center == pytest.approx((550, 405))
    assert frame(gestures[::-1]) == result


@pytest.mark.parametrize("rays", [(SE, SE), (NW, SE), (NE, SW)])
def test_same_direction_outward_and_incorrect_diagonal_rejected(rays):
    result = frame((projected_l((300, 250), rays[0]), projected_l((800, 560), rays[1])))
    assert result.valid_hand_count == 2
    assert not result.valid and "interior" in result.reason


@pytest.mark.parametrize(
    "positions, reason",
    [
        (((300, 250), (800, 250)), "vertically"),
        (((300, 250), (300, 560)), "horizontally"),
        (((300, 250), (427.9, 480)), "horizontally"),
        (((300, 250), (800, 321.9)), "vertically"),
        (((300, 250), (300, 250)), "horizontally"),
    ],
)
def test_adjacent_degenerate_and_under_minimum_frames_rejected(positions, reason):
    result = frame(pair(*positions))
    assert not result.valid and reason in result.reason


def test_inclusive_minimum_dimensions_and_configurable_threshold(monkeypatch):
    poses = pair((300, 250), (428, 322))
    assert frame(poses).valid
    monkeypatch.setattr(config, "MIN_FRAME_WIDTH_RATIO", 0.11)
    assert not frame(poses).valid


@pytest.mark.parametrize("offset, expected", [(34.9, True), (35, True), (35.1, False), (-35.1, False)])
def test_axis_tolerance_boundaries_and_horizontal_index(offset, expected):
    result = frame((
        projected_l((300, 250), SE, angle=offset, index_horizontal=True),
        projected_l((800, 560), NW, angle=-offset),
    ))
    assert result.valid == expected
    if not expected:
        assert "horizontally" in result.reason


def test_one_invalid_single_and_no_hands_clear_the_frame():
    valid = pair()
    for gestures, count in ((valid[:1], 1), ((), 0), ((valid[0], replace(valid[1], reasons=("Index bent",))), 1)):
        assert frame(valid).rectangle is not None
        result = frame(gestures)
        assert result.valid_hand_count == count and result.rectangle is None
    assert "different frames" in frame((valid[0], replace(valid[1], timestamp_ms=24))).reason


def test_virtual_corner_intersection_and_mcp_fallbacks():
    corner = estimate_virtual_corner((10, 20), (30, 40), (1, 0), (0, -1), 50)
    assert corner.point == (30, 20) and not corner.used_fallback
    for direction in ((1, -0.001), (0.8, 0.6)):
        fallback = estimate_virtual_corner((10, 20), (30, 40), (1, 0), direction, 20)
        assert fallback.point == (20, 30) and fallback.used_fallback


@pytest.mark.parametrize("bad", [(float("nan"), 2), (2, float("inf"))])
def test_invalid_coordinates_and_degenerate_axes_are_rejected(bad):
    assert estimate_virtual_corner(bad, (2, 3), (1, 0), (0, 1), 10) is None
    assert estimate_virtual_corner((1, 2), (2, 3), (0, 0), (0, 1), 10) is None
    assert estimate_virtual_corner((1, 2), (2, 3), (1, 0), (0, 1), 0) is None
    first, second = pair()
    assert not frame((replace(first, thumb_mcp=bad), second)).valid
    assert not frame((first, second), size=(0, 720)).valid


@pytest.mark.parametrize(
    "width,height,label",
    [(400, 200, "Unsupported"), (200, 300, "Portrait"), (200, 200, "Square"), (170, 200, "Square"), (230, 200, "Square")],
)
def test_rectangle_dimensions_bounds_corners_and_composition(width, height, label):
    rectangle = frame(pair((200, 200), (200 + width, 200 + height))).rectangle
    assert (rectangle.width, rectangle.height) == (width, height)
    assert rectangle.aspect_ratio == pytest.approx(width / height)
    assert rectangle.composition == label
    assert rectangle.corners == ((200, 200), (200 + width, 200), (200 + width, 200 + height), (200, 200 + height))


def test_translation_expansion_contraction_and_one_axis_changes():
    original = frame(pair()).rectangle
    expanded = frame(pair((300, 250), (900, 610))).rectangle
    contracted = frame(pair((300, 250), (700, 500))).rectangle
    wider = frame(pair((300, 250), (900, 560))).rectangle
    taller = frame(pair((300, 250), (800, 610))).rectangle
    assert expanded.width > original.width > contracted.width
    assert expanded.height > original.height > contracted.height
    assert wider.height == original.height and wider.aspect_ratio > original.aspect_ratio
    assert taller.width == original.width and taller.aspect_ratio < original.aspect_ratio
    for dx, dy in ((20, 0), (0, 40)):
        translated = frame(pair((300 + dx, 250 + dy), (800 + dx, 560 + dy))).rectangle
        assert translated.center == (original.center[0] + dx, original.center[1] + dy)
        assert (translated.width, translated.height) == (original.width, original.height)


def test_minor_overshoot_is_clipped_with_raw_measurements_retained():
    result = frame(pair((-15, -18), (1292, 725)))
    assert result.raw_rectangle == Rectangle(-15, -18, 1292, 725)
    assert result.rectangle == Rectangle(0, 0, 1279, 719)
    assert frame(pair((-70, 250), (800, 560))).reason == "Virtual corner too far outside preview"
    assert not frame(pair((-40, 250), (100, 500))).valid  # Visible width is too small.


def test_live_outline_is_green_and_transparent_with_diagnostics_off(monkeypatch):
    preview = np.full((720, 1280, 3), 42, dtype=np.uint8)
    before = preview.copy()
    monkeypatch.setattr("cv2.imshow", lambda *_: None)
    result = frame(pair())
    LiveWindow().show(preview, framing=result)
    assert tuple(preview[250, 500]) == (136, 255, 0)
    np.testing.assert_array_equal(preview[253:557, 303:797], before[253:557, 303:797])
    assert not np.array_equal(preview[248, 500], before[248, 500])  # Anti-aliasing beyond the solid stroke.


def test_diagnostics_include_roles_composition_and_rejection(monkeypatch):
    preview = np.zeros((720, 1280, 3), dtype=np.uint8)
    labels = []
    monkeypatch.setattr("cv2.imshow", lambda *_: None)
    monkeypatch.setattr("src.renderer._label", lambda _frame, label, *_args, **_kwargs: labels.append(label))
    window = LiveWindow()
    window.show(preview, diagnostics=("FPS",), framing=frame(pair()))
    assert any("TL 300,250" in label and "BR 800,560" in label for label in labels)
    assert any("L shapes 2/2" in label and "500x310" in label and "Unsupported" in label for label in labels)
    window.show(preview, diagnostics=("FPS",), framing=frame(()))
    assert any("L shapes 0/2" in label and "Form two valid L shapes" in label for label in labels)


def test_preview_loop_retains_outline_only_during_visual_grace(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from src.application import run
    from src.hand_tracker import TrackingFrame

    hands = (tracked_l((300, 250), SE, "Right"), tracked_l((800, 560), NW, "Left"))
    camera = Mock()
    stamps = iter((1.0, 1.03, 1.06, 1.16, 1.19))
    now = 0.0
    def read():
        nonlocal now
        now = next(stamps)
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    camera.read.side_effect = read
    camera.read_driver_fps.return_value = 30.0
    tracker = Mock()
    tracker.track.side_effect = [
        TrackingFrame(hands, 1.0, 1000, 0.02),
        TrackingFrame(hands, 1.03, 1030, 0.02),
        TrackingFrame(hands[:1], 1.06, 1060, 0.02),
        TrackingFrame(hands[:1], 1.16, 1160, 0.02),
        TrackingFrame(hands, 1.19, 1190, 0.02),
    ]
    for name, instance in (("Camera", camera), ("HandTracker", tracker)):
        monkeypatch.setattr(f"src.application.{name}", Mock(return_value=nullcontext(instance)))
    samples = []
    monkeypatch.setattr(config, "DEBUG_MODE", False)
    monkeypatch.setattr("cv2.namedWindow", Mock())
    monkeypatch.setattr("cv2.resizeWindow", Mock())
    monkeypatch.setattr("cv2.destroyWindow", Mock())
    monkeypatch.setattr("cv2.getWindowProperty", Mock(return_value=1))
    monkeypatch.setattr("cv2.pollKey", Mock(side_effect=[ord("d"), -1, ord("d"), -1, ord("q")]))
    monkeypatch.setattr("cv2.imshow", lambda _name, preview: samples.append(tuple(preview[250, 500])))
    run(config.CameraSettings(), clock=lambda: now)
    assert samples == [(136, 255, 0), (136, 255, 0), (136, 255, 0), (0, 0, 0), (136, 255, 0)]
