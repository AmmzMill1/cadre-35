"""Progress and capture feedback on the in-memory preview."""

from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import config
from src.geometry import Rectangle
from src.renderer import LiveWindow, _draw_capture_progress
from src.state_machine import CaptureMachine
from test_capture import BASE, capture, geometry, update
from test_framing import frame, pair


@pytest.mark.parametrize("bounds,y", [(Rectangle(20, 30, 100, 90), 90),
                                      (Rectangle(20, 30, 100, 119), 119),
                                      (Rectangle(20, 0, 100, 119), 119)])
def test_progress_fraction_and_safe_placement(bounds, y):
    image = np.zeros((120, 140, 3), dtype=np.uint8)
    _draw_capture_progress(image, bounds, 0.5)
    assert tuple(image[y, 50]) == config.FRAME_OUTLINE_COLOR_BGR
    assert not image[y, 65].any()
    blank = np.zeros_like(image)
    _draw_capture_progress(blank, bounds, 0)
    assert not blank.any()


@pytest.mark.parametrize("diagnostics", [(), ("FPS",)])
def test_hold_bar_clears_on_loss_while_outline_is_retained(monkeypatch, diagnostics):
    machine = CaptureMachine()
    pose = geometry()
    for i in range(10):
        state = update(machine, i / 8, pose)
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    monkeypatch.setattr(cv2, "imshow", Mock())
    window = LiveWindow()
    framing = frame(pair((300, 100), (800, 600)))
    window.show(image, diagnostics=diagnostics, framing=framing, capture=state)
    assert tuple(image[602, 490]) == config.FRAME_OUTLINE_COLOR_BGR
    assert image[602, 660, 1] < 255
    assert tuple(image[100, 650]) == config.FRAME_OUTLINE_COLOR_BGR

    image.fill(0)
    state = update(machine, 1.17, allow_visual_grace=True)
    window.show(image, diagnostics=diagnostics, capture=state)
    assert tuple(image[100, 650]) == config.FRAME_OUTLINE_COLOR_BGR
    assert image[602, 490, 1] < 255


def test_capture_gesture_alone_does_not_show_success(monkeypatch):
    machine = CaptureMachine()
    capture(machine)
    monkeypatch.setattr(cv2, "imshow", Mock())
    label = Mock()
    monkeypatch.setattr("src.renderer._label", label)
    window = LiveWindow()
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    for time, diagnostics in ((1.75, ()), (1.875, ("FPS",)), (2.0, ("FPS",))):
        label.reset_mock()
        window.show(image, diagnostics=diagnostics, capture=update(machine, time, geometry()))
        assert not any(call.args[1] in {"Captured", "Revealed"} for call in label.call_args_list)


def test_native_loop_emits_one_capture_and_r_blocks_repeat_without_release(monkeypatch, capsys, tmp_path):
    from contextlib import nullcontext

    from src.application import run
    from src.artwork_inventory import Inventory
    from src.hand_tracker import TrackingFrame
    from test_artwork_runtime import synthetic
    artwork = synthetic(tmp_path, "test_poster", category="albums", size=(150, 150))
    monkeypatch.setattr("src.application.load_inventory", lambda: Inventory((artwork,), (), ()))
    from test_framing import NW, SE, tracked_l

    now = -0.125
    frame_index = -1
    captured_frames = []
    samples = []
    hands = (tracked_l((300, 100), SE, "Left"), tracked_l((800, 600), NW, "Right"))
    camera, tracker = Mock(), Mock()
    camera.backend = "synthetic"
    camera.read_driver_fps.return_value = 8.0

    def read():
        nonlocal now, frame_index
        frame_index += 1
        now += 0.125
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def track(image, *, captured_at):
        return TrackingFrame(hands, captured_at, int(captured_at * 1000), 0.0)

    camera.read.side_effect = read
    tracker.track.side_effect = track
    for name, instance in (("Camera", camera), ("HandTracker", tracker)):
        monkeypatch.setattr(f"src.application.{name}", Mock(return_value=nullcontext(instance)))
    monkeypatch.setattr(config, "DEBUG_MODE", False)
    for name in ("namedWindow", "resizeWindow", "destroyWindow"):
        monkeypatch.setattr(cv2, name, Mock())
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    keys = {14: ord("r"), 42: ord("q")}
    monkeypatch.setattr(cv2, "pollKey", lambda: keys.get(frame_index, -1))
    monkeypatch.setattr(cv2, "imshow", lambda _name, image: samples.append(image[602, 490, 1] == 255))
    monkeypatch.setattr("src.renderer._label", lambda _, label, *args, **kwargs:
                        captured_frames.append(frame_index) if label == "Revealed" else None)
    run(config.CameraSettings(), clock=lambda: now)
    assert config.HOLD_DURATION_SECONDS == 1.5
    assert captured_frames == [14]
    assert any(samples[:13]) and not any(samples[13:])
    assert "Capture events 1." in capsys.readouterr().out
