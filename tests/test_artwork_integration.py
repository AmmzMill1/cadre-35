"""Native loop tests with synthetic camera frames, gestures and verified test artwork."""

from contextlib import nullcontext
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import config
from src.application import run
from src.artwork_inventory import Inventory
from src.artwork_manager import ArtworkManager
from src.hand_tracker import TrackingFrame
from test_artwork_runtime import synthetic
from test_framing import NW, SE, tracked_l
from tools.asset_catalog import AssetError


def rig(monkeypatch, tmp_path, poses, keys, *, fail_at=None, submission_error_at=None):
    first = synthetic(tmp_path, "first", size=(170, 150), rgb=(240, 20, 9))
    second = synthetic(tmp_path, "second", category="movies", size=(90, 120), rgb=(12, 35, 240))
    inventory = Inventory((first, second), (), ())
    now = -0.125
    index = -1
    camera, tracker = Mock(), Mock()
    camera.backend = "synthetic"
    camera.read_driver_fps.return_value = 8.0
    camera.read_buffer_size.return_value = None
    samples, prepared_at, history_at_submit, labels = {}, [], {}, []
    initialized = []
    tracer = {}

    def factory(*args, **kwargs):
        manager = ArtworkManager(*args, **kwargs)
        real_prepare = manager.prepare_capture
        initialized.append(manager)

        def prepare(event):
            prepared_at.append(index)
            if index == fail_at:
                raise AssetError("Controlled failure")
            return real_prepare(event)

        monkeypatch.setattr(manager, "prepare_capture", prepare)
        return manager

    def read():
        nonlocal index, now
        index += 1
        now += 0.125
        return np.full((720, 1280, 3), index % 200, dtype=np.uint8)

    def track(image, *, captured_at, **_):
        assert np.all(image == index % 200)  # Even hands behind the displayed art see camera pixels.
        pair = poses.get(index)
        hands = () if pair is None else (tracked_l(pair[0], SE, "Left"), tracked_l(pair[1], NW, "Right"))
        return TrackingFrame(hands, captured_at, int(captured_at * 1000), 0.0)

    def submit(_name, image):
        samples[index] = tuple(tuple(image[y, x]) for x, y in ((260, 310), (620, 390), (480, 390)))
        history_at_submit[index] = initialized[0].recent
        if index == submission_error_at:
            raise cv2.error("Controlled window submission error")

    tracker.track.side_effect = track
    camera.read.side_effect = read
    for name, instance in (("Camera", camera), ("HandTracker", tracker)):
        monkeypatch.setattr(f"src.application.{name}", Mock(return_value=nullcontext(instance)))
    monkeypatch.setattr("src.application.load_inventory", lambda: inventory)
    monkeypatch.setattr("src.application.ArtworkManager", factory)
    monkeypatch.setattr(config, "DEBUG_MODE", False)
    for name in ("namedWindow", "resizeWindow", "destroyWindow"):
        monkeypatch.setattr(cv2, name, Mock())
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(cv2, "pollKey", lambda: keys.get(index, -1))
    monkeypatch.setattr(cv2, "imshow", submit)
    monkeypatch.setattr("src.renderer._label", lambda _, text, *args, **kwargs: labels.append((index, text)))
    tracer.update(samples=samples, prepared_at=prepared_at, history=history_at_submit,
                  labels=labels, initialized=initialized, clock=lambda: now)
    return tracer


def test_live_reveal_persistence_replacement_failure_rearm_and_reset(tmp_path, monkeypatch, capsys):
    first = ((210, 180), (550, 480))
    second = ((400, 200), (670, 560))
    poses = {i: first for i in range(17)}
    poses.update({i: second for i in range(20, 26)})  # Cancel this new hold.
    poses.update({i: second for i in range(29, 43)})
    poses.update({i: first for i in range(46, 77)})   # Attempt replacement, then reset while still holding.
    data = rig(monkeypatch, tmp_path, poses, {22: ord("d"), 24: ord("d"), 60: ord("r"), 76: ord("q")}, fail_at=59)
    run(config.CameraSettings(), clock=data["clock"], profile=True)
    pixels, recent = data["samples"], data["history"]
    assert data["prepared_at"] == [13, 42, 59]
    assert pixels[12][0] == (12, 12, 12) and pixels[13][0] == (13, 13, 13)
    assert 14 < pixels[14][0][2] < 240
    assert recent[13] == () and recent[14] == ("first",)
    assert all(pixels[i][0] == (9, 20, 240) for i in range(15, 43))
    assert pixels[42] == ((9, 20, 240), (42, 42, 42), (9, 20, 240))
    assert 43 < pixels[43][1][0] < 240
    assert pixels[44] == ((44, 44, 44), (240, 35, 12), (240, 35, 12))
    assert recent[42] == ("first",) and recent[43] == ("first", "second")
    assert pixels[59][1] == pixels[60][1] == (240, 35, 12)
    assert pixels[61][1] == (61, 61, 61)
    assert [i for i, text in data["labels"] if text == "Revealed"] == [14, 15, 43, 44]
    assert any(i == 59 and text == "Artwork unavailable" for i, text in data["labels"])
    assert len(data["initialized"]) == 1 and data["initialized"][0].cache.stats.misses == 2
    output = capsys.readouterr().out
    for name in ("Artwork inventory initialization", "Artwork cold decode and verification", "Artwork selection ranking",
                 "Artwork compositing", "Frame processing (locked)", "Frame processing (unlocked)",
                 "Capture-event frame processing", "Artwork presentations 2, failures 1"):
        assert name in output


def test_unsubmitted_frame_does_not_commit_presentation(tmp_path, monkeypatch):
    poses = {i: ((210, 180), (550, 480)) for i in range(14)}
    data = rig(monkeypatch, tmp_path, poses, {}, submission_error_at=13)
    with pytest.raises(cv2.error, match="Controlled window submission"):
        run(config.CameraSettings(), clock=data["clock"])
    assert data["prepared_at"] == [13]
    assert data["initialized"][0].recent == ()


def test_unsupported_frame_leaves_an_existing_reveal_locked(tmp_path, monkeypatch):
    poses = {i: ((210, 180), (550, 480)) for i in range(17)}
    poses.update({i: ((210, 180), (800, 420)) for i in range(24, 52)})
    data = rig(monkeypatch, tmp_path, poses, {51: ord("q")})
    run(config.CameraSettings(), clock=data["clock"])
    assert data["prepared_at"] == [13]
    assert data["samples"][15][0] == data["samples"][51][0] == (9, 20, 240)
