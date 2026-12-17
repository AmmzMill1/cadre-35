"""Measure preview presentation with synthetic frames and optional reference PNG."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from src.artwork_inventory import Artwork, Inventory
from src.artwork_manager import ArtworkManager
from src.framing import evaluate_framing
from src.geometry import Rectangle
from src.gesture_detector import evaluate_hand
from src.hand_tracker import HandTracker, TrackingFrame
from src.locked_artwork import ArtworkReveal, composite_artwork
from src.personal_library import PERSONAL_SOURCE
from src.renderer import LiveWindow
from src.stability import Composition
from src.state_machine import CaptureEvent, CaptureState, CaptureUpdate
from tools.benchmark_preview import WIDTH, HEIGHT, measure, synthetic_hand

SIZE = (WIDTH, HEIGHT)
DIAGNOSTICS = ("1280x720  |  Hands 2", "Preview 30.0 FPS  |  Tracking 30.0 FPS",
               "Inference 18.15 ms  |  Processing avg 20.49 ms  |  Age 19.20 ms",
               "Personal: 62 albums  |  99 movies  |  55 TV")


def fixture(path: Path, index: int) -> Artwork:
    pixels = np.full((360, 360, 3), (42, 35, 30) if index == 0 else (78, 48, 38), np.uint8)
    for offset in range(0, 300, 30):
        cv2.ellipse(pixels, (180, 180), (25 + offset // 3, 120), offset / 2, 0, 360,
                    (170, 172 - offset // 3, 96 + offset // 4), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), pixels)
    return Artwork(path.stem, "Synthetic composition", "albums", "album_cover", path, 360, 360,
                   sha256(path.read_bytes()).hexdigest(), source=PERSONAL_SOURCE)


def capture(index: int, bounds: Rectangle) -> CaptureEvent:
    composition = Composition(bounds, bounds, bounds, SIZE, ("TL", "BR"))
    return CaptureEvent(index, 0.0, composition, 1.5, "Square")


def reference_panel(path: Path, background, normal, clean, framing, hold, tracking, gestures, reveal, midfade):
    panes = []
    for caption, window, draw_artwork, options in (
        ("NORMAL   /   INTEGRATED HOLD", normal, None, dict(framing=framing, capture=hold)),
        ("REVEAL   /   100 MS", normal, midfade, dict(artwork_status="Revealed")),
        ("CLEAN PRESENTATION", clean, reveal, {}),
        ("DIAGNOSTICS   /   SYNTHETIC INPUT", normal, reveal,
         dict(framing=framing, capture=hold, tracking=tracking, gestures=gestures,
              diagnostics=DIAGNOSTICS, artwork_diagnostics=reveal.diagnostics())),
    ):
        image = background.copy()
        if draw_artwork is not None:
            draw_artwork.draw(image, None)
        window.show(image, **options)
        pane = cv2.copyMakeBorder(image, 56, 0, 0, 0, cv2.BORDER_CONSTANT, value=(17, 17, 17))
        cv2.putText(pane, caption, (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                    (232, 232, 232), 1, cv2.LINE_AA)
        panes.append(pane)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.vstack((np.hstack(panes[:2]), np.hstack(panes[2:])))):
        raise OSError(f"Could not write the synthetic preview to {path}")


def benchmark(args, folder: Path) -> None:
    count = args.frames
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    horizontal = np.linspace(30, 225, WIDTH, dtype=np.uint8)
    background = np.broadcast_to(horizontal[None, :, None], image.shape).copy()
    background[HEIGHT // 2:] = background[HEIGHT // 2:] // 2 + 15
    hands = (synthetic_hand(640, "Left", 1, center_y=135, direction_y=-1),
             synthetic_hand(1100, "Right", -1, center_y=600))
    gestures = tuple(evaluate_hand(hand, frame_size=SIZE, timestamp_ms=0) for hand in hands)
    framing = evaluate_framing(gestures, frame_size=SIZE, timestamp_ms=0)
    if framing.rectangle is None:
        raise RuntimeError(f"Synthetic framing failed: {framing.reason}")
    tracking = TrackingFrame(hands, 0, 0, 0)
    hold = CaptureUpdate(CaptureState.HOLDING, True, True, 0.84, 0.56, 0, 0, None, None, None, None,
                         False, classification=framing.rectangle.composition, eligible=True)
    normal, clean = LiveWindow(), LiveWindow()
    clean.presentation = True
    inventory = Inventory(tuple(fixture(folder / f"geometric_{i}.png", i) for i in range(2)), (), ())
    reveal = ArtworkReveal(ArtworkManager(inventory, seed=11), clock=lambda: 1.0)
    midfade = ArtworkReveal(ArtworkManager(inventory, seed=11), clock=lambda: 1.0)
    first = capture(1, Rectangle(355, 72, 995, 712))
    replacement = capture(2, Rectangle(425, 72, 1065, 712))
    for session in (reveal, midfade):
        session.submitted(session.prepare(first, SIZE), 0.0)
    midfade.submitted(midfade.prepare(replacement, SIZE), 0.9)
    diagnostics = dict(diagnostics=DIAGNOSTICS, tracking=tracking, gestures=gestures,
                       artwork_diagnostics=reveal.diagnostics())

    def draw(index, window, *, artwork=None, debug=False):
        image[:] = background
        if artwork is not None:
            artwork.draw(image, None)
        window.show(image, framing=framing, capture=hold, refresh_numbers=index % 8 == 0,
                    **(diagnostics if debug else {}))

    with patch.object(cv2, "imshow", new=lambda *_: None):
        measure("Fresh-frame copy control", lambda _: np.copyto(image, background), count)
        measure("Normal UI", lambda i: draw(i, normal), count)
        measure("Clean UI", lambda i: draw(i, clean), count)
        measure("Diagnostic UI", lambda i: draw(i, normal, debug=True), count)
        measure("Static 640x640 copy", lambda _: composite_artwork(image, reveal.locked), count)
        measure("Replacement dissolve 640x640", lambda _: midfade.draw(image, None), count)
        measure("Normal UI with locked art", lambda i: draw(i, normal, artwork=reveal), count)
        print(f"Outgoing prepared buffer: {midfade.transition_bytes:,} bytes.", flush=True)
        if not args.skip_model:
            with HandTracker() as tracker:
                def process(index):
                    np.copyto(image, background)
                    tracker.track(image, captured_at=index / 30)
                    evaluated = tuple(evaluate_hand(hand, frame_size=SIZE, timestamp_ms=index) for hand in hands)
                    result = evaluate_framing(evaluated, frame_size=SIZE, timestamp_ms=index)
                    reveal.draw(image, None)
                    normal.show(image, framing=result, capture=hold)

                measure("CPU pipeline and normal UI", process, count)
        if args.preview is not None:
            reference_panel(args.preview, background, normal, clean, framing, hold, tracking, gestures, reveal, midfade)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--preview", type=Path, help="Write a four-panel synthetic PNG.")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    with TemporaryDirectory() as directory:
        benchmark(args, Path(directory))


if __name__ == "__main__":
    main()
