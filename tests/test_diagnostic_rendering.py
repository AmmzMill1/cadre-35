"""Diagnostic raster caching stays bounded and matches the current preview."""

from dataclasses import replace

import cv2
import numpy as np

from src.hand_tracker import TrackingFrame
from src.renderer import LiveWindow, _label, _text_size, _text_sprite
from test_framing import NW, SE, frame, pair, tracked_l


def test_repeated_text_is_rasterized_once_and_never_retains_preview(monkeypatch):
    from unittest.mock import Mock

    _text_sprite.cache_clear()
    _text_size.cache_clear()
    put = Mock(wraps=cv2.putText)
    monkeypatch.setattr(cv2, "putText", put)
    first = np.full((64, 300, 3), 77, dtype=np.uint8)
    second = np.full_like(first, 99)
    _label(first, "Static diagnostic", (14, 30), 0.52)
    _label(second, "Static diagnostic", (14, 30), 0.52)
    assert put.call_count == 1  # The edge is derived from the cached glyph.
    assert np.any(first[15:32] != 77) and np.any(second[15:32] != 99)
    assert tuple(first[0, 0]) == (77, 77, 77) and tuple(second[0, 0]) == (99, 99, 99)
    _label(second, "Clipped", (275, 5), 0.52)
    for index in range(160):
        _label(second, f"Sample {index}", (14, 30), 0.52)
    assert _text_sprite.cache_info().currsize == 128
    assert _text_size.cache_info().currsize == 128
    _text_sprite.cache_clear()
    _text_size.cache_clear()


def test_numeric_snapshot_is_slow_but_status_skeleton_and_corners_are_current(monkeypatch):
    labels = []
    markers = []
    monkeypatch.setattr("src.renderer._label", lambda _frame, label, *_args, **_kwargs: labels.append(label))
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(cv2, "circle", lambda _frame, point, *_args: markers.append(point))
    preview = np.zeros((720, 1280, 3), dtype=np.uint8)
    window = LiveWindow()
    initial = pair()
    moved = pair((360, 280), (820, 580))
    hands = (tracked_l((360, 280), SE, "Left"), tracked_l((820, 580), NW, "Right"))
    previous_gestures = (replace(initial[0], thumb_index_angle=90), initial[1])
    new_gestures = (replace(moved[0], thumb_index_angle=75, reasons=("Index bent",)), moved[1])
    window.show(preview, diagnostics=("FPS",), gestures=previous_gestures, framing=frame(initial))
    assert any("500x310" in value for value in labels)
    labels.clear()
    markers.clear()
    window.show(
        preview, diagnostics=("FPS",), gestures=new_gestures, framing=frame(new_gestures),
        tracking=TrackingFrame(hands, 0, 25, 0), refresh_numbers=False,
    )
    assert any("INVALID" in value and "90 deg" in value for value in labels)
    assert any("Index bent" in value for value in labels)
    assert any("Opposing invalid" in value for value in labels)
    assert (360, 280) not in markers
    assert set(hands[0].pixels).issubset(markers)
    labels.clear()
    markers.clear()
    window.show(preview, diagnostics=("FPS",), framing=frame(moved), refresh_numbers=False)
    assert (360, 280) in markers and (820, 580) in markers
    assert (300, 250) not in markers
    assert any("500x310" in value for value in labels)
    labels.clear()
    window.show(preview, diagnostics=("FPS",), framing=frame(moved))
    assert any("460x300" in value for value in labels)


def test_smoothing_overlay_distinguishes_raw_and_filtered(monkeypatch):
    import config
    from src.smoothing import RectangleSmoother

    smoother = RectangleSmoother()
    smoother.update(((300, 250), (800, 560)), ("TL", "BR"), frame_size=(1280, 720), timestamp=0)
    raw = frame(pair((380, 300), (880, 610)))
    points = tuple(corner.anchor.point for corner in raw.corners)
    smoothed = smoother.update(points, ("TL", "BR"), frame_size=(1280, 720), timestamp=1 / 30)
    preview = np.zeros((720, 1280, 3), dtype=np.uint8)
    labels = []
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr("src.renderer._label", lambda _frame, text, *_args, **_kwargs: labels.append(text))
    window = LiveWindow()
    window.show(preview, framing=raw, smoothed=smoothed)
    assert tuple(preview[round(smoothed.rectangle.top), 650]) == (136, 255, 0)
    assert not preview[300, 650].any()
    monkeypatch.setattr(config, "DIAGNOSTICS_SHOW_RAW_RECTANGLE", True)
    window.show(preview, diagnostics=("FPS",), framing=raw, smoothed=smoothed, smoothing_seconds=0.00001)
    blue, green, red = preview[300, 650]
    assert blue > green > red > 0  # The one-pixel anti-aliased line blends with the background.
    assert any("Raw 500x310" in line and "Offset" in line and "0.010 ms" in line for line in labels)
