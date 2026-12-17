"""Run repeatable CPU benchmarks with synthetic frames and no camera or window."""

import argparse
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.camera import Camera, orient_camera_frame
from src.framing import evaluate_framing
from src.gesture_detector import evaluate_hand
from src.hand_tracker import HandTracker, TrackedHand, TrackingFrame
from src.performance import PerformanceProfile
from src.renderer import LiveWindow, draw_live_rectangle
import config

WIDTH, HEIGHT = 1280, 720
POSE = (
    (0, 100), (24, 48), (42, 26), (70, 26), (98, 26),
    (26, 0), (26, -28), (26, -51), (26, -71),
    (0, 0), (0, -18), (10, -23), (13, -6),
    (-24, 0), (-24, -18), (-14, -23), (-11, -6),
    (-46, 0), (-46, -18), (-36, -23), (-33, -6),
)


def measure(name, operation, count):
    for index in range(20):
        operation(index)
    samples = []
    for index in range(20, count + 20):
        start = perf_counter()
        operation(index)
        samples.append((perf_counter() - start) * 1000)
    samples.sort()
    print(
        f"{name:28s} mean {sum(samples) / count:8.4f}  median {median(samples):8.4f}  "
        f"p95 {samples[(95 * count - 1) // 100]:8.4f}  "
        f"p99 {samples[(99 * count - 1) // 100]:8.4f}  max {samples[-1]:8.4f} ms",
        flush=True,
    )


def synthetic_hand(center, side, direction, *, center_y=370, direction_y=1):
    pixels = tuple((center + direction * x, center_y + direction_y * y) for x, y in POSE)
    normalized = tuple((x / WIDTH, y / HEIGHT, 0.0) for x, y in pixels)
    return TrackedHand(normalized, pixels, None, side, 0.93)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=240)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    preview = image.copy()
    hands = (synthetic_hand(400, "Left", 1), synthetic_hand(900, "Right", -1))
    tracking = TrackingFrame(hands, 0.0, 0, 0.0)
    window = LiveWindow()

    def evaluate(index):
        return tuple(evaluate_hand(hand, frame_size=(WIDTH, HEIGHT), timestamp_ms=index) for hand in hands)

    def camera_read():
        return True, image

    camera = Camera(config.CameraSettings())
    camera._capture = type("SyntheticCapture", (), {"read": staticmethod(camera_read)})()
    resources = PerformanceProfile(perf_counter(), 30)
    with patch.object(cv2, "imshow", new=lambda *_: None):
        measure("Camera wrapper (fake read)", lambda _: camera.read(), args.frames * 100)
        measure("Two-hand gesture", evaluate, args.frames * 10)
        measure("Draw diagnostics off", lambda _: window.show(preview), args.frames * 10)
        measure(
            "Draw diagnostics on",
            lambda index: window.show(
                preview, diagnostics=("1280x720 | Hands 2", "Preview 30 FPS | Tracking 30 FPS"),
                tracking=tracking, gestures=evaluate(index),
            ),
            args.frames * 10,
        )
        with HandTracker() as tracker:
            def track(index):
                frame = camera.read()
                orient_camera_frame(frame, flip_horizontal=False)
                result = tracker.track(frame, captured_at=index / 30)
                window.show(preview)
                return result

            measure("Blank-frame CPU pipeline", track, args.frames)

    opposing_hands = (
        synthetic_hand(400, "Left", 1, center_y=280, direction_y=-1),
        synthetic_hand(900, "Right", -1, center_y=490),
    )
    opposing = tuple(evaluate_hand(hand, frame_size=(WIDTH, HEIGHT), timestamp_ms=0) for hand in opposing_hands)

    def frame_pair(_index):
        return evaluate_framing(opposing, frame_size=(WIDTH, HEIGHT), timestamp_ms=0)

    result = frame_pair(0)
    if result.rectangle is None:
        raise RuntimeError(f"Synthetic pair should be valid: {result.reason}")

    def draw_pair(index):
        framing = frame_pair(index)
        draw_live_rectangle(preview, framing.rectangle)

    measure("Opposing pair and geometry", frame_pair, args.frames * 10)
    measure("Pair geometry and outline", draw_pair, args.frames * 10)
    labels = ("1280x720 | Hands 2", "Preview 30 FPS | Tracking 30 FPS")
    pair_tracking = TrackingFrame(opposing_hands, 0.0, 0, 0.0)
    with patch.object(cv2, "imshow", new=lambda *_: None):
        measure(
            "Matched diagnostics control",
            lambda _: window.show(preview, diagnostics=labels, tracking=pair_tracking, gestures=opposing),
            args.frames * 10,
        )
        measure(
            "Valid pair with diagnostics",
            lambda index: window.show(
                preview, diagnostics=labels, tracking=pair_tracking, gestures=opposing, framing=frame_pair(index),
            ),
            args.frames * 10,
        )

    profile = PerformanceProfile(perf_counter(), 30)

    def record_profile(_index):
        now = perf_counter()
        for stream, offset in (("Camera read", 0.02), ("Tracking complete", 0.002), ("Preview submit", 0.001)):
            profile.mark(stream, now - offset)
        for name in (
            "Camera read duration", "Orientation", "RGB conversion and image wrapper",
            "MediaPipe inference", "Tracking overhead and landmark extraction",
            "Gesture evaluation (hands present)", "Render and submit (diagnostics on)",
            "Window events", "Frame processing", "Read return to preview submit",
        ):
            profile.record(name, 0.001)
        profile.record_cycle(
            ended_at=now, duration=0.03, read=0.01, inference=0.015, render=0.001,
            events=0.001, diagnostics=True,
        )

    measure("Profile recording only", record_profile, args.frames * 10)
    for line in resources.lines(perf_counter()):
        if line.startswith(("Session ", "Working set", "Process working set")):
            print(line)


if __name__ == "__main__":
    main()
