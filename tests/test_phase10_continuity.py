"""Boundary, dropout and render regressions for Phase 10."""

from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.framing import FramingContinuity, evaluate_framing
from src.gesture_detector import evaluate_hand
from src.geometry import Rectangle
from src.hand_tracker import TrackingFrame
from src.renderer import LiveWindow, _draw_hands
from src.state_machine import CaptureMachine, CaptureState
from src.stability import Composition
from test_capture import geometry, update
from test_framing import NW, SE, SIZE, pair, tracked_l
from test_gesture_detector import evaluate, pose


@pytest.mark.parametrize(("change", "maintainable"), [
    ({"index_pip_bend": 27}, True), ({"index_dip_bend": 33}, True), ({"thumb_bend": 38}, True),
    ({"index_pip_bend": 37}, False), ({"thumb_bend": 48}, False), ({"extended": (0,)}, False),
    ({"angle": 53}, False), ({"index_pip_bend": 27, "index_scale": 0.45}, False),
])
def test_only_shallow_flexion_qualifies_for_maintenance(change, maintainable):
    gesture = evaluate(pose(**change))
    assert not gesture.valid and gesture.maintainable is maintainable


def sample(continuity, at, gestures=None, *, stamp=None, fresh=True):
    stamp = round(at * 1000) if stamp is None else stamp
    gestures = pair() if gestures is None else gestures
    return continuity.evaluate(
        tuple(replace(hand, timestamp_ms=stamp) for hand in gestures),
        frame_size=SIZE, timestamp_ms=stamp, observed_at=at, fresh=fresh,
    )


def establish(continuity):
    for at in (0.0, 0.05, 0.11):
        assert sample(continuity, at).valid


def bent_pair():
    first, second = pair()
    return replace(first, reasons=("Index bent",), maintainable=True), second


def test_maintenance_requires_acquisition_and_times_out_without_strict_sample():
    soft = bent_pair()
    assert not sample(FramingContinuity(), 0.0, soft).valid
    continuity = FramingContinuity()
    sample(continuity, 0.0)
    assert not sample(continuity, 0.05, soft).valid
    continuity.reset()
    for at in (0.2, 0.25, 0.31):
        assert sample(continuity, at).valid
    assert sample(continuity, 0.43, soft).maintained
    assert not sample(continuity, 0.47, soft).valid


@pytest.mark.parametrize("failure", ["missing", "stale", "replayed", "jump", "outward"])
def test_maintenance_cannot_bridge_unreliable_geometry_or_missing_hands(failure):
    continuity = FramingContinuity()
    establish(continuity)
    soft = bent_pair()
    options = {}
    if failure == "missing":
        soft = soft[:1]
    elif failure == "stale":
        options["fresh"] = False
    elif failure == "replayed":
        options["stamp"] = 110
    elif failure == "jump":
        first, second = pair((330, 250), (830, 560))
        soft = replace(first, reasons=("Thumb bent",), maintainable=True), second
    else:
        soft = replace(soft[0], thumb_direction=(-1, 0)), soft[1]
    assert not sample(continuity, 0.14, soft, **options).valid
    assert not sample(continuity, 0.17, bent_pair()).valid


def test_periodic_small_thumb_bend_preserves_a_deliberate_capture():
    left = tracked_l((310, 180), SE, "Left")
    right = tracked_l((710, 580), NW, "Right")
    # Same landmark placement as tracked_l, with only the thumb IP bent.
    bent = replace(left, normalized=tuple(
        ((310 + x - 26) / SIZE[0], (180 - y + 26) / SIZE[1], 0)
        for x, y in pose(thumb_bend=37)
    ))
    strict, forgiving = CaptureMachine(), CaptureMachine()
    continuity = FramingContinuity()
    strict_events, forgiving_events = [], []
    for i in range(90):
        now = i / 30
        gestures = tuple(evaluate_hand(hand, frame_size=SIZE, timestamp_ms=i)
                         for hand in (bent if i % 12 == 10 else left, right))
        old = evaluate_framing(gestures, frame_size=SIZE, timestamp_ms=i)
        new = continuity.evaluate(gestures, frame_size=SIZE, timestamp_ms=i, observed_at=now, fresh=True)
        for machine, framing, events in ((strict, old, strict_events), (forgiving, new, forgiving_events)):
            bounds = framing.rectangle
            composition = Composition(framing.raw_rectangle, bounds, bounds, SIZE, ("TL", "BR")) if bounds else None
            update_result = update(machine, now, composition, strict_gesture=not framing.maintained)
            if update_result.event:
                events.append(update_result.event)
    assert not strict_events
    event, = forgiving_events
    assert event.classification == "Square"
    assert event.hold_seconds >= 1.5


def test_maintenance_starts_no_hold_and_can_only_finish_on_strict_sample():
    machine = CaptureMachine()
    for i in range(10):
        state = update(machine, i / 30, geometry(), strict_gesture=False)
        assert state.progress == 0 and state.event is None
    for i in range(10, 59):
        state = update(machine, i / 30, geometry(), strict_gesture=i < 55)
        assert state.event is None
    assert state.progress == 1 and state.state is CaptureState.HOLDING
    assert update(machine, 59 / 30, geometry()).event is not None
    wait = update(machine, 60 / 30, geometry(), strict_gesture=False)
    assert wait.state is CaptureState.WAIT_FOR_RELEASE


def test_maintained_pose_cannot_capture_through_large_movement_or_invalid_ratio():
    machine = CaptureMachine()
    for i in range(20):
        update(machine, i / 30, geometry())
    moved = geometry(Rectangle(330, 100, 830, 600))
    state = update(machine, 20 / 30, moved, strict_gesture=False)
    assert state.progress == 0 and state.reference is None
    for i in range(21, 80):
        state = update(machine, i / 30, geometry(Rectangle(300, 100, 800, 300)), strict_gesture=False)
        assert not state.eligible and state.event is None


def test_many_capture_release_cycles_never_admit_unsupported_attempts():
    machine = CaptureMachine()
    stable = geometry()
    wide = geometry(Rectangle(300, 100, 800, 300))
    events = []
    for i in range(120 * 90):
        cycle, frame = divmod(i, 90)
        composition = (stable if cycle % 2 == 0 else wide) if frame < 65 else None
        result = update(machine, i / 30, composition)
        if result.event:
            events.append((cycle, result.event.capture_id))
    assert events == [(2 * i, i + 1) for i in range(60)]


def test_wrist_labels_have_separate_rows_and_do_not_clamp_into_diagnostics(monkeypatch):
    label = Mock()
    monkeypatch.setattr("src.renderer._label", label)
    hands = (tracked_l((250, 170), SE, "Left"), tracked_l((410, 170), NW, "Right"))
    tracking = TrackingFrame(hands, 0, 0, 0)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    _draw_hands(frame, tracking, first_label_baseline=370)
    first, second = [call.args[2][1] for call in label.call_args_list]
    assert first >= 370 and second - first >= 16
    label.reset_mock()
    _draw_hands(frame[:360], tracking, first_label_baseline=370)
    label.assert_not_called()


def test_diagnostics_drop_old_hold_rows_before_next_numeric_refresh(monkeypatch):
    label = Mock()
    monkeypatch.setattr("src.renderer._label", label)
    monkeypatch.setattr(cv2, "imshow", Mock())
    window = LiveWindow()
    machine = CaptureMachine()
    for i in range(12):
        held = update(machine, i / 30, geometry())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    window.show(frame, capture=held, diagnostics=("Stats",))
    assert any("Reference" in call.args[1] for call in label.call_args_list)
    label.reset_mock()
    state = update(machine, 12 / 30)
    window.show(frame, capture=state, diagnostics=("Stats",), refresh_numbers=False)
    texts = [call.args[1] for call in label.call_args_list]
    assert not any(text.startswith(("Reference", "Raw centre", "Smooth centre")) for text in texts)
    assert any(text.startswith("Hold 0.00") for text in texts)
