"""Time-based reveals and window controls using synthetic preview input."""

from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import config
from src.application import run
from src.artwork_inventory import Inventory
from src.artwork_manager import ArtworkManager
from src.geometry import Rectangle
from src.locked_artwork import ArtworkReveal
from src.renderer import LiveWindow
from src.state_machine import CaptureMachine, CaptureState
from src.visual_style import DARK, TAGLINE, WORDMARK
from test_artwork_integration import rig
from test_artwork_runtime import synthetic
from test_capture import geometry, update
from test_framing import frame, pair
from test_locked_artwork import event


def test_fade_runs_on_elapsed_time_in_original_bounds_after_release(tmp_path):
    artwork = synthetic(tmp_path, "art", size=(4, 4), rgb=(200, 160, 120))
    now = 7.0
    reveal = ArtworkReveal(ArtworkManager(Inventory((artwork,), (), ())), clock=lambda: now)
    image = np.full((12, 12, 3), 40, dtype=np.uint8)
    candidate = reveal.prepare(event(), (12, 12))
    assert reveal.draw(image, candidate) is candidate and (image == 40).all()
    reveal.submitted(candidate, now)
    assert reveal.transition_bytes == 0
    for elapsed, expected in ((0.05, (60, 70, 80)), (0.1, (80, 100, 120)), (0.2, (120, 160, 200)),
                              (1.3, (120, 160, 200))):
        now = 7 + elapsed
        image.fill(40)
        reveal.draw(image, None)
        intended = np.full_like(image, 40)
        intended[3:7, 2:6] = expected
        np.testing.assert_array_equal(image, intended)
        assert reveal.locked is candidate and candidate.origin == (2, 3)


def test_replacement_dissolves_overlap_and_retires_old_pixels(tmp_path):
    art = synthetic(tmp_path, "mono", size=(4, 4), rgb=(200, 200, 200))
    now = 0.0
    reveal = ArtworkReveal(ArtworkManager(Inventory((art,), (), ())), clock=lambda: now)
    image = np.full((12, 12, 3), 20, dtype=np.uint8)
    first = reveal.prepare(event(), (12, 12))
    reveal.submitted(reveal.draw(image, first), now)
    now = 0.25
    second = reveal.prepare(event(Rectangle(4, 3, 8, 7), identifier=2), (12, 12))
    second = replace(second, prepared=replace(second.prepared, pixels=np.full((4, 4, 3), 100, dtype=np.uint8)))
    assert reveal.draw(image, second) is second
    assert image[4, 2, 0] == 200 and image[4, 7, 0] == 20
    reveal.submitted(second, now)
    assert reveal.transition_bytes == 4 * 4 * 3
    now = 0.35
    image.fill(20)
    reveal.draw(image, None)
    assert tuple(image[4, (2, 4, 7), 0]) == (110, 150, 60)
    now = 0.45
    image.fill(20)
    reveal.draw(image, None)
    assert tuple(image[4, (2, 4, 7), 0]) == (20, 100, 100)
    assert reveal.transition_bytes == 0


def test_repeated_replacement_during_fade_keeps_only_one_outgoing_image_and_reset_cancels(tmp_path):
    art = synthetic(tmp_path, "mono", size=(4, 4))
    now = 0.0
    reveal = ArtworkReveal(ArtworkManager(Inventory((art,), (), ())), clock=lambda: now)
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    for identifier in range(1, 14):
        now += 0.05
        image.fill(0)
        candidate = reveal.prepare(event(identifier=identifier), (12, 12))
        assert reveal.draw(image, candidate) is candidate
        reveal.submitted(candidate, now)
        assert reveal.locked.capture_id == identifier
        assert reveal.transition_bytes == (0 if identifier == 1 else 4 * 4 * 3)
    reveal.reset()
    image.fill(50)
    reveal.draw(image, None)
    assert (image == 50).all() and reveal.transition_bytes == 0 and reveal.locked is None


@pytest.mark.parametrize("classification,label", [("Square", "01 / ALBUM"), ("Portrait", "02 / POSTER"),
                                                   ("Unsupported", "ADJUST FRAME")])
def test_brand_and_composition_labels_stay_in_bounds_and_clean_mode_hides_them(monkeypatch, classification, label):
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    window = LiveWindow()
    text = Mock()
    monkeypatch.setattr("src.renderer._label", text)
    monkeypatch.setattr(cv2, "imshow", Mock())
    framing = frame(pair((900, 15), (1210, 700)))
    state = replace(update(CaptureMachine(), 0, geometry()), classification=classification)
    window.show(image, framing=framing, capture=state, artwork_status="Ready")
    calls = {call.args[1]: call.args[2] for call in text.call_args_list}
    assert {WORDMARK, TAGLINE, label, "Ready"} <= calls.keys()
    assert all(0 < x < 1280 and 0 < y < 720 for x, y in calls.values())
    normal = image.copy()
    text.reset_mock()
    window.presentation = True
    image.fill(0)
    window.show(image, framing=framing, capture=state, diagnostics=("Synthetic",), artwork_status="Ready")
    text.assert_not_called()
    np.testing.assert_array_equal(image, normal)


def test_only_fresh_eligible_hold_draws_progress_on_top_of_locked_artwork(monkeypatch):
    monkeypatch.setattr(cv2, "imshow", Mock())
    window = LiveWindow()
    window.presentation = True
    framing = frame(pair((300, 100), (800, 600)))
    holding = replace(update(CaptureMachine(), 0, geometry()), fresh=True, eligible=True,
                      state=CaptureState.HOLDING, progress=0.999, classification="Square")
    image = np.full((720, 1280, 3), 48, dtype=np.uint8)
    window.show(image, framing=framing, capture=holding)
    assert tuple(image[602, 480]) == config.FRAME_OUTLINE_COLOR_BGR
    assert image[602, 800, 1] < 255
    for rejected in (replace(holding, fresh=False), replace(holding, eligible=False),
                     replace(holding, state=CaptureState.CAPTURED)):
        image.fill(48)
        window.show(image, framing=framing, capture=rejected)
        assert image[602, 480, 1] < 255
        assert tuple(image[600, 480]) == config.FRAME_OUTLINE_COLOR_BGR


def test_native_fullscreen_preserves_ratio_and_reuses_letterbox(monkeypatch):
    window = LiveWindow()
    mode = 0

    def set_property(_window, _property, value):
        nonlocal mode
        mode = value

    display = Mock()
    monkeypatch.setattr(cv2, "imshow", display)
    monkeypatch.setattr(cv2, "setWindowProperty", set_property)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: mode)
    monkeypatch.setattr(cv2, "getWindowImageRect", lambda *_: (0, 0, 800, 600))
    assert window.toggle_fullscreen() and window.fullscreen
    window.presentation = True
    image = np.full((360, 640, 3), 91, dtype=np.uint8)
    window.show(image)
    letterbox = display.call_args.args[1]
    assert abs(letterbox.shape[1] / letterbox.shape[0] - 4 / 3) < 0.01
    assert tuple(letterbox[0, 0]) == DARK
    assert tuple(letterbox[letterbox.shape[0] // 2, 0]) == (91, 91, 91)
    window.show(image)
    assert display.call_args.args[1] is letterbox
    assert window.toggle_fullscreen() and not window.fullscreen
    window.show(image)
    assert display.call_args.args[1] is image


def test_unsupported_fullscreen_is_nonfatal(monkeypatch, caplog):
    window = LiveWindow()
    monkeypatch.setattr(cv2, "setWindowProperty", Mock(side_effect=cv2.error("backend unavailable")))
    assert window.toggle_fullscreen() is False and not window.fullscreen
    assert "Fullscreen is unavailable" in caplog.text


def test_win32_minimized_restore_is_moved_back_to_previous_viewport(monkeypatch):
    window = LiveWindow()
    monkeypatch.setattr(cv2, "getWindowImageRect", Mock(side_effect=[
        (120, 140, 640, 360), (0, 0, 1920, 1080), (-32760, -32737, 304, 281),
    ]))
    monkeypatch.setattr(cv2, "setWindowProperty", Mock())
    monkeypatch.setattr(cv2, "getWindowProperty", Mock(side_effect=[cv2.WINDOW_FULLSCREEN, cv2.WINDOW_NORMAL]))
    resize, move = Mock(), Mock()
    monkeypatch.setattr(cv2, "resizeWindow", resize)
    monkeypatch.setattr(cv2, "moveWindow", move)
    assert window.toggle_fullscreen() and window.toggle_fullscreen()
    resize.assert_called_once_with(config.WINDOW_NAME, 640, 360)
    move.assert_called_once_with(config.WINDOW_NAME, 120, 140)


def test_mode_keys_preserve_hold_diagnostics_and_artwork(monkeypatch, tmp_path):
    poses = {index: ((210, 180), (550, 480)) for index in range(14)}
    samples = rig(monkeypatch, tmp_path, poses, {
        0: ord("d"), 4: ord("H"), 5: ord("h"), 6: ord("d"), 8: ord("f"), 9: ord("F"),
        13: ord("h"), 16: ord("f"), 17: ord("r"), 18: 27,
    })
    fullscreen = Mock(return_value=True)
    monkeypatch.setattr(LiveWindow, "toggle_fullscreen", fullscreen)
    run(config.CameraSettings(), clock=samples["clock"])
    assert samples["prepared_at"] == [13] and fullscreen.call_count == 2
    labels = samples["labels"]
    assert not any(5 <= index <= 13 for index, _ in labels)
    assert any(index == 14 and label == WORDMARK for index, label in labels)
    assert any(index == 14 and "Tracking" in label for index, label in labels)
    assert samples["samples"][15][0] == (9, 20, 240)
    assert samples["samples"][18][0] == (18, 18, 18)
