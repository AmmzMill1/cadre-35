"""Synthetic fixed-reference stability and capture transitions."""

from dataclasses import FrozenInstanceError

import pytest

import config

from src.geometry import Rectangle
from src.stability import Composition, compare_stability
from src.state_machine import CaptureMachine, CaptureState

SIZE = (1280, 720)
BASE = Rectangle(300, 100, 800, 600)


@pytest.fixture(autouse=True)
def exercise_explicit_two_second_configuration(monkeypatch):
    monkeypatch.setattr(config, "HOLD_DURATION_SECONDS", 2.0)


def geometry(raw=BASE, smoothed=None, *, size=SIZE, roles=("TL", "BR")):
    smooth = raw if smoothed is None else smoothed
    return Composition(raw, smooth, smooth.clipped_to(*size), size, roles)


def moved(dx=0, dy=0):
    return Rectangle(BASE.left + dx, BASE.top + dy, BASE.right + dx, BASE.bottom + dy)


def update(machine, seconds, pose=None, **kwargs):
    return machine.update(pose, observed_at=seconds, now=kwargs.pop("now", seconds), **kwargs)


def capture(machine, start=0, pose=None):
    if pose is None:
        pose = geometry()
    observations = [update(machine, start + i / 8, pose) for i in range(round(config.HOLD_DURATION_SECONDS * 8) + 2)]
    assert not any(result.event for result in observations[:-1])
    result = observations[-1]
    assert result.state is CaptureState.CAPTURED
    assert result.progress == 1.0
    return result.event


@pytest.mark.parametrize("raw,reason", [
    (moved(11), "horizontal"),
    (moved(dy=9), "vertical"),
    (Rectangle(292, 100, 808, 600), "width"),
    (Rectangle(300, 90, 800, 610), "height"),
    (Rectangle(290, 92, 784, 594), "horizontal"),
    (Rectangle(284, 100, 798, 600), "corner"),
])
def test_raw_guard_rejects_movement_even_when_filtered_geometry_is_frozen(raw, reason):
    result = compare_stability(geometry(), geometry(raw, BASE))
    assert result.reason.startswith("Raw ") and reason in result.reason
    assert result.smoothed.corner_pixels == 0


def test_smoothed_guard_and_inclusive_reference_limits():
    initial = geometry()
    assert compare_stability(initial, geometry(moved(10, 8))).stable
    assert compare_stability(initial, geometry(Rectangle(292.5, 95.5, 807.5, 604.5))).stable
    assert compare_stability(initial, geometry(BASE, moved(11))).reason.startswith("Smoothed ")
    assert compare_stability(initial, geometry(Rectangle(287, 91, 793, 597))).reason == "Raw corner moved"


def test_tolerances_scale_per_axis_and_keep_fractional_size_limits():
    size = (640, 360)
    base = Rectangle(150, 100, 400, 250)
    reference = geometry(base, size=size)
    assert compare_stability(reference, geometry(Rectangle(155, 104, 405, 254), size=size)).stable
    assert not compare_stability(reference, geometry(Rectangle(155.1, 104, 405.1, 254), size=size)).stable


def test_activation_then_hold_then_movement_reanchors_not_accumulates():
    machine = CaptureMachine()
    initial = geometry()
    assert update(machine, 0).state is CaptureState.IDLE
    assert update(machine, 0.01, initial).state is CaptureState.IDLE
    assert update(machine, 0.15, initial).state is CaptureState.FRAMING
    holding = update(machine, 0.25, initial)
    assert holding.state is CaptureState.HOLDING and holding.hold_seconds == pytest.approx(0.10)
    assert holding.reference is initial
    moved_pose = geometry(moved(15), BASE)
    rejected = update(machine, 0.35, moved_pose)
    assert rejected.state is CaptureState.FRAMING and rejected.progress == 0
    assert rejected.reference is moved_pose and "Raw horizontal" in rejected.reason
    assert update(machine, 0.45, moved_pose).hold_seconds == pytest.approx(0.10)


@pytest.mark.parametrize("resize", [False, True])
def test_slow_drift_and_continuous_resize_cannot_move_fixed_reference(resize):
    machine = CaptureMachine()
    results = []
    for index in range(155):
        amount = index * 0.6
        raw = Rectangle(300, 100, 800 + amount, 600) if resize else moved(amount)
        results.append(update(machine, index / 30, geometry(raw)))
    assert not any(result.event for result in results)
    assert any(result.assessment is not None and not result.assessment.stable for result in results)


def test_small_jitter_stays_within_reference_and_captures_at_exact_threshold():
    machine = CaptureMachine()
    results = [
        update(machine, i / 8, geometry(moved(i % 3 - 1, i % 2)))
        for i in range(18)
    ]
    assert not any(result.event for result in results[:-1])
    assert results[-1].event.hold_seconds == 2.0


@pytest.mark.parametrize("stamp,now", [(0.25, 0.25), (0.2, 0.3), (float("nan"), 0.35), (0.4, 0.65), (1.0, 0.43)])
def test_bad_or_stale_observation_cancels_an_ongoing_hold(stamp, now):
    machine = CaptureMachine()
    for time in (0, 0.125, 0.25):
        update(machine, time, geometry())
    rejected = update(machine, stamp, geometry(), now=now, allow_visual_grace=True)
    assert not rejected.fresh and not rejected.event and rejected.progress == 0
    assert rejected.state is CaptureState.IDLE and rejected.retained is None


def test_irregular_frame_intervals_and_stalls():
    machine = CaptureMachine()
    observations = [0, 0.125, 0.21, 0.39, 0.48, 0.62, 0.8, 0.96, 1.13, 1.3, 1.42, 1.6, 1.78, 1.9, 2.03]
    assert not any(update(machine, time, geometry()).event for time in observations)
    assert update(machine, 2.125, geometry(), now=2.14).event.timestamp == 2.14
    machine = CaptureMachine()
    for time in observations:
        update(machine, time, geometry())
    restarted = update(machine, 2.35, geometry())
    assert restarted.state is CaptureState.IDLE and not restarted.event


def test_short_loss_only_retains_visual_and_cancels_hold():
    machine = CaptureMachine()
    for time in (0, 0.125, 0.25):
        update(machine, time, geometry())
    missing = update(machine, 0.30, allow_visual_grace=True)
    assert missing.retained == BASE and missing.state is CaptureState.IDLE and missing.progress == 0
    assert update(machine, 0.36, allow_visual_grace=True).retained is None
    assert update(machine, 0.40, geometry(moved(12))).state is CaptureState.IDLE
    assert update(machine, 0.53, geometry(moved(12))).state is CaptureState.FRAMING


def test_capture_is_a_frozen_snapshot_of_current_raw_smoothed_and_clipped_geometry():
    machine = CaptureMachine()
    raw, smoothed = Rectangle(-8, 40, 390, 630), Rectangle(-4, 40, 390, 630)
    original = geometry(raw, smoothed, roles=("TR", "BL"))
    event = capture(machine, pose=original)
    assert event.capture_id == 1 and event.timestamp == 2.125
    assert event.geometry.raw is raw and event.geometry.smoothed is smoothed
    assert event.classification == "Portrait" and event.bounds.left == 0
    assert (event.width, event.height, event.center) == (390, 590, (195, 335))
    assert event.aspect_ratio == pytest.approx(390 / 590)
    update(machine, 2.25, geometry())
    assert event.geometry is original
    with pytest.raises(FrozenInstanceError):
        event.bounds.left = 20
    with pytest.raises(FrozenInstanceError):
        event.capture_id = 9


@pytest.mark.parametrize("bounds,classification", [
    (Rectangle(300, 200, 500, 400), "Square"),
    (Rectangle(300, 200, 500, 500), "Portrait"),
])
def test_capture_classifies_display_bounds(bounds, classification):
    assert capture(CaptureMachine(), pose=geometry(bounds)).classification == classification


@pytest.mark.parametrize("replacement", [
    Rectangle(300, 100, 800, 400),  # Landscape cancels the hold completely.
    Rectangle(300, 100, 650, 600),  # Portrait starts a fresh reference.
])
def test_eligibility_changes_cancel_square_hold(replacement):
    machine = CaptureMachine()
    square = geometry()
    for index in range(12):
        assert update(machine, index / 8, square).event is None
    settling = update(machine, 1.5, geometry(replacement, BASE))
    assert not settling.eligible and settling.progress == 0 and settling.event is None
    changed = geometry(replacement)
    for index in range(1, 12):
        assert update(machine, 1.5 + index / 8, changed).event is None
    if replacement.composition == "Unsupported":
        assert not update(machine, 3.0, changed).eligible
    else:
        for index in range(12, 18):
            assert update(machine, 1.5 + index / 8, changed).event is None
        assert update(machine, 3.75, changed).event.classification == "Portrait"


def test_empty_family_cannot_capture_even_with_a_steady_valid_rectangle():
    machine = CaptureMachine()
    for i in range(32):
        result = update(machine, i / 8, geometry(), available_families=frozenset({"Portrait"}))
        assert result.classification == "Square" and not result.eligible
        assert result.progress == 0 and result.event is None


def test_direct_supported_family_switch_restarts_the_full_hold():
    machine = CaptureMachine()
    for i in range(16):
        update(machine, i / 8, geometry())
    portrait = geometry(Rectangle(300, 100, 650, 600))
    transition = update(machine, 2.0, portrait)
    assert transition.classification == "Portrait" and transition.progress == 0
    for i in range(1, 16):
        assert update(machine, 2.0 + i / 8, portrait).event is None
    assert update(machine, 4.0, portrait).event.classification == "Portrait"


def test_prolonged_pose_and_resizing_after_capture_cannot_duplicate():
    machine = CaptureMachine()
    capture(machine)
    for index in range(18, 18 + 32 * 8):
        pose = geometry(Rectangle(300, 200, 800 + index % 50, 500))
        result = update(machine, index / 8, pose)
        assert result.state is CaptureState.WAIT_FOR_RELEASE and result.event is None
    assert machine.capture_count == 1


def test_brief_loss_unknown_geometry_and_stall_cannot_rearm_then_genuine_release_can():
    machine = CaptureMachine()
    capture(machine)
    assert update(machine, 2.2, allow_visual_grace=True).state is CaptureState.WAIT_FOR_RELEASE
    assert update(machine, 2.3, geometry()).state is CaptureState.WAIT_FOR_RELEASE
    for index in range(19, 28):
        assert update(machine, index / 8, release_observed=False).state is CaptureState.WAIT_FOR_RELEASE
    assert update(machine, 3.5).release_seconds == 0
    assert update(machine, 4.0).release_seconds == 0  # The stall did not count as release.
    assert update(machine, 4.125).state is CaptureState.WAIT_FOR_RELEASE
    assert update(machine, 4.25).state is CaptureState.IDLE
    assert capture(machine, 4.375).capture_id == 2


@pytest.mark.parametrize("time", [0, 0.125, 0.25, 2.125])
def test_reset_during_all_live_states_requires_release_when_pose_is_still_present(time):
    machine = CaptureMachine()
    for index in range(int(time * 8) + 1):
        update(machine, index / 8, geometry())
    machine.reset(gesture_present=True)
    result = update(machine, time + 0.125, geometry())
    assert result.state is CaptureState.WAIT_FOR_RELEASE and not result.confirming
    assert result.progress == 0 and result.reference is None and result.event is None


def test_reset_idle_and_invalid_geometry():
    machine = CaptureMachine()
    machine.reset(gesture_present=False)
    bad = geometry(Rectangle(20, 20, 20, 50))
    state = update(machine, 1.0, bad)
    assert not bad.valid and state.state is CaptureState.IDLE and not state.event


def test_normal_release_starts_new_activation_and_full_hold_even_at_same_coordinates():
    machine = CaptureMachine()
    capture(machine)
    for time in (2.25, 2.375, 2.5):
        state = update(machine, time)
    assert state.state is CaptureState.IDLE
    assert capture(machine, start=2.625).capture_id == 2


def test_capture_confirmation_expires_by_timestamp_and_does_not_reemit():
    machine = CaptureMachine()
    capture(machine)
    early = update(machine, 2.25, geometry())
    assert early.confirming and early.event is None
    update(machine, 2.375, geometry())
    expired = update(machine, 2.5, geometry())
    assert not expired.confirming and expired.event is None
