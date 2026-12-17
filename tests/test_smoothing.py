"""Deterministic tests of rectangle-only adaptive filtering."""

from math import dist, hypot

import pytest

import config
from src.geometry import Rectangle
from src.smoothing import RectangleSmoother, _reference_alpha

SIZE = (1280, 720)
DIAGONAL = hypot(*SIZE)
ROLES = ("TL", "BR")
START = ((300, 240), (780, 540))


def move(corners, dx, dy):
    return tuple((x + dx, y + dy) for x, y in corners)


def sample(filter_, corners=START, time=0.0, roles=ROLES, size=SIZE):
    return filter_.update(corners, roles, frame_size=size, timestamp=time)


def test_first_sample_passes_raw_geometry_and_does_not_mutate_it():
    filter_ = RectangleSmoother()
    output = sample(filter_)
    assert output.corners == START and output.alphas == (1, 1)
    assert output.rectangle == output.display_bounds == Rectangle(300, 240, 780, 540)
    raw = move(START, 12, 15)
    later = sample(filter_, raw, 1 / 30)
    assert raw == ((312, 255), (792, 555)) and later.corners != raw
    assert output.corners == START


@pytest.mark.parametrize("speed,alpha", [(0.04, 0.25), (0.25, 0.45), (0.45, 0.60), (0.65, 0.75), (1.2, 0.75)])
def test_velocity_selects_interpolated_reference_alpha(speed, alpha):
    filter_ = RectangleSmoother()
    sample(filter_)
    later = sample(filter_, move(START, DIAGONAL * speed / 30, 0), 1 / 30)
    assert later.speeds == pytest.approx((speed, speed))
    assert later.alphas == pytest.approx((alpha, alpha))


@pytest.mark.parametrize("boundary", [config.SMOOTHING_SPEED_SLOW, config.SMOOTHING_SPEED_MEDIUM, config.SMOOTHING_SPEED_FAST])
def test_alpha_changes_continuously_at_thresholds(boundary):
    assert _reference_alpha(boundary - 1e-7) == pytest.approx(_reference_alpha(boundary + 1e-7), abs=1e-6)


def test_stationary_jitter_rms_is_reduced():
    filter_ = RectangleSmoother()
    raw_x, filtered_x = [], []
    for index in range(90):
        raw = move(START, -1 if index % 2 else 1, 0)
        result = sample(filter_, raw, index / 30)
        if index >= 15:
            raw_x.append(raw[0][0] - START[0][0])
            filtered_x.append(result.corners[0][0] - START[0][0])
    assert hypot(*filtered_x) < 0.3 * hypot(*raw_x)


@pytest.mark.parametrize("dx,dy", [(12, 0), (0, -12), (90, 0), (0, 90)])
def test_translation_and_direction_reversal_stay_inside_ema_segment(dx, dy):
    filter_ = RectangleSmoother()
    first = sample(filter_)
    raw = move(START, dx, dy)
    second = sample(filter_, raw, 1 / 30)
    third = sample(filter_, move(START, -dx, -dy), 2 / 30)
    assert second.rectangle.width == pytest.approx(first.rectangle.width)
    assert second.rectangle.height == pytest.approx(first.rectangle.height)
    for anchor, target, moved, reversed_ in zip(START, raw, second.corners, third.corners):
        assert 0 < dist(anchor, moved) < dist(anchor, target)
        assert dist(moved, reversed_) < dist(moved, (2 * anchor[0] - target[0], 2 * anchor[1] - target[1]))


def test_independent_corner_expansion_contraction_and_ratio():
    filter_ = RectangleSmoother()
    initial = sample(filter_)
    expanded = sample(filter_, (START[0], (900, 560)), 1 / 30)
    contracted = sample(filter_, (START[0], (680, 500)), 2 / 30)
    assert expanded.corners[0] == contracted.corners[0] == START[0]
    assert initial.rectangle.width < expanded.rectangle.width and initial.rectangle.height < expanded.rectangle.height
    assert contracted.rectangle.width < expanded.rectangle.width and contracted.rectangle.height < expanded.rectangle.height
    assert expanded.rectangle.aspect_ratio != contracted.rectangle.aspect_ratio


def test_elapsed_interval_uses_reference_time_constant_with_irregular_intervals():
    # A very slow ramp stays in one alpha band. Split the stationary tail into different steps.
    output = []
    for times in ((0.05, 0.10, 0.15, 0.20), (0.05, 0.11, 0.20), (0.05, 0.20)):
        filter_ = RectangleSmoother()
        sample(filter_)
        for time in times:
            state = sample(filter_, move(START, 1, 0), time)
        output.append(state.corners[0][0])
    assert output == pytest.approx([output[0]] * len(output))


@pytest.mark.parametrize("invalid", [0.1, 0.0, float("nan"), float("inf")])
def test_invalid_timestamps_clear_state(invalid):
    filter_ = RectangleSmoother()
    sample(filter_, time=0.1)
    assert sample(filter_, time=invalid) is None
    raw = move(START, 100, 0)
    assert sample(filter_, raw, 0.2).corners == raw


def test_long_interruption_diagonal_switch_and_resolution_change_initialize_immediately():
    filter_ = RectangleSmoother()
    sample(filter_)
    raw = move(START, 100, 0)
    assert sample(filter_, raw, 0.3).corners == raw
    reverse_diagonal = ((800, 190), (480, 500))
    result = sample(filter_, reverse_diagonal, 0.33, ("TR", "BL"))
    assert result.corners == reverse_diagonal and result.alphas == (1, 1)
    new_size = sample(filter_, ((600, 200), (400, 450)), 0.36, ("TR", "BL"), (1000, 600))
    assert new_size.alphas == (1, 1)


def test_reversed_detection_order_does_not_reset_filter():
    filter_ = RectangleSmoother()
    sample(filter_)
    moved = move(START, 10, 0)
    result = sample(filter_, moved[::-1], 1 / 30, ROLES[::-1])
    assert result.roles == ROLES
    assert 0 < result.alphas[0] < 1
    assert START[0][0] < result.corners[0][0] < moved[0][0]


@pytest.mark.parametrize("corners", [((300, 240), (300, 540)), ((300, 240), (200, 540)), ((float("nan"), 240), (800, 540))])
def test_invalid_geometry_is_not_displayed_and_resets(corners):
    filter_ = RectangleSmoother()
    sample(filter_)
    assert sample(filter_, corners, 0.03) is None
    assert sample(filter_, move(START, 100, 0), 0.06).alphas == (1, 1)


def test_clipping_preserves_unclipped_filtered_bounds():
    filter_ = RectangleSmoother()
    output = sample(filter_, ((-20, 100), (800, 725)))
    assert output.rectangle == Rectangle(-20, 100, 800, 725)
    assert output.display_bounds == Rectangle(0, 100, 800, 719)
    assert sample(filter_, ((-100, 100), (800, 725)), 0.03) is None


def test_independent_weights_cannot_squeeze_display_below_minimum():
    filter_ = RectangleSmoother()
    sample(filter_, ((400, 200), (528, 520)), 0)
    # The leading corner has lower measured speed because its prior raw coordinate was farther along.
    for index in range(1, 5):
        output = sample(filter_, ((400 + 5 * index, 200), (528 + 5 * index, 520)), index / 30)
        assert output.display_bounds.width >= 128 - 1e-9
    narrow = sample(filter_, ((470, 200), (598, 520)), 0.2)
    assert narrow.display_bounds.width >= 128 - 1e-9 and narrow.display_bounds.height > 0


def test_reset_reacquire_and_disabled_filter_return_current_rectangle():
    filter_ = RectangleSmoother()
    sample(filter_)
    filter_.reset()
    raw = move(START, 100, 100)
    assert sample(filter_, raw, 0.05).corners == raw
    disabled = RectangleSmoother(enabled=False)
    sample(disabled)
    assert sample(disabled, raw, 0.05).corners == raw


def test_large_remaining_gap_accelerates_settling_without_prediction():
    filter_ = RectangleSmoother()
    sample(filter_)
    raw = move(START, 160, 0)
    moving = sample(filter_, raw, 1 / 30)
    stopped = sample(filter_, raw, 2 / 30)
    assert stopped.speeds == (0, 0)
    assert stopped.alphas[0] > config.SMOOTHING_ALPHA_SLOW
    assert moving.corners[0][0] < stopped.corners[0][0] <= raw[0][0]


def test_bad_tuning_fails_early(monkeypatch):
    monkeypatch.setattr(config, "SMOOTHING_ALPHA_FAST", 1.1)
    with pytest.raises(ValueError, match="smoothing settings"):
        RectangleSmoother()


def test_application_filters_then_clears_old_sample_and_reacquires(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    import cv2
    import numpy as np

    from src.application import run
    from src.hand_tracker import TrackingFrame
    from test_framing import NW, SE, tracked_l

    camera, tracker = Mock(), Mock()
    camera.backend = "synthetic"
    camera.read_driver_fps.return_value = 30
    now = 0.0
    markers = []
    positions = iter((250, 350, 370, 300))
    capture_times = iter((1.0, 1.033, 1.066, 1.32))

    def read():
        nonlocal now
        now = next(capture_times)
        return np.zeros((720, 1280, 3), np.uint8)

    def track(_image, *, captured_at):
        nonlocal now
        top = next(positions)
        if top == 370:
            now += 0.21
        hands = (
            tracked_l((300, top), SE, "Left"),
            tracked_l((800, top + 260), NW, "Right"),
        )
        return TrackingFrame(hands, captured_at, int(captured_at * 1000), now - captured_at)

    camera.read.side_effect = read
    tracker.track.side_effect = track
    for name, instance in (("Camera", camera), ("HandTracker", tracker)):
        monkeypatch.setattr(f"src.application.{name}", Mock(return_value=nullcontext(instance)))
    monkeypatch.setattr(config, "DEBUG_MODE", False)
    monkeypatch.setattr(config, "SMOOTHING_ENABLED", True)
    for name in ("namedWindow", "resizeWindow", "destroyWindow"):
        monkeypatch.setattr(cv2, name, Mock())
    monkeypatch.setattr(cv2, "getWindowProperty", Mock(return_value=1))
    monkeypatch.setattr(cv2, "pollKey", Mock(side_effect=[-1, -1, -1, ord("q")]))
    monkeypatch.setattr(
        cv2, "imshow", lambda _name, image: markers.append(np.flatnonzero(image[:, 550, 1] == 255).tolist()),
    )
    run(config.CameraSettings(), clock=lambda: now)
    assert 250 in markers[0]
    assert 325 in markers[1] and 350 not in markers[1]
    assert markers[2] == []
    assert 300 in markers[3]
