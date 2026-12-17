"""Exercise the offline preview loop at an accelerated nominal camera cadence."""

import argparse
from collections import Counter
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

import config
import src.application as application
from src.artwork_manager import ArtworkManager
from src.hand_tracker import TrackingFrame
from src.locked_artwork import ArtworkReveal
from src.performance import LatencySamples, windows_working_set
from src.renderer import LiveWindow, _text_size, _text_sprite
from tools.benchmark_preview import synthetic_hand


def exercise(frames: int, *, diagnostics: bool, exercise_controls: bool = False) -> None:
    fps = 30
    cycle = 90
    square = (synthetic_hand(400, "Left", 1, center_y=180, direction_y=-1),
              synthetic_hand(900, "Right", -1, center_y=580))
    portrait = (square[0], synthetic_hand(750, "Right", -1, center_y=580))
    wide = (square[0], synthetic_hand(1050, "Right", -1, center_y=450))
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    index = -1
    timings = [LatencySamples() for _ in range(3)]
    preparations = [LatencySamples() for _ in range(3)]
    working_sets = []
    manager = None
    keys, revealed = Counter(), Counter()
    fullscreen = cv2.WINDOW_NORMAL
    started = perf_counter()

    def set_window_property(_name, _property, value):
        nonlocal fullscreen
        fullscreen = value

    def window_viewport(_name):
        return (0, 0, 1600, 1200) if fullscreen == cv2.WINDOW_FULLSCREEN else (0, 0, 1280, 720)

    def make_manager(*args, **kwargs):
        nonlocal manager
        manager = ArtworkManager(*args, seed=35, **kwargs)
        return manager

    class Camera:
        backend = "synthetic"

        def __init__(self, _settings):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            nonlocal index
            index += 1
            image.fill(index % 256)
            return image

        def read_driver_fps(self):
            return float(fps)

        def read_buffer_size(self):
            return None

    class Tracker(Camera):
        def __init__(self, **_):
            pass

        def track(self, _frame, *, captured_at, measure_conversion=False):
            family = index // cycle
            hands = (wide if exercise_controls and family % 10 == 9 else (square, portrait)[family % 2])
            if index % cycle >= 65:
                hands = ()
            conversion = 0.0 if measure_conversion else None
            return TrackingFrame(hands, captured_at, index, 0.0, conversion)

    class Reveal(ArtworkReveal):
        def prepare(self, event, frame_size):
            begin = perf_counter()
            result = super().prepare(event, frame_size)
            preparations[index * 3 // frames].record(perf_counter() - begin)
            return result

        def submitted(self, candidate, timestamp):
            super().submitted(candidate, timestamp)
            revealed[candidate.prepared.target.orientation] += 1

    class Window(LiveWindow):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def size_to_frame(self, *_):
            pass

        def show(self, *args, **kwargs):
            begin = perf_counter()
            super().show(*args, **kwargs)
            timings[min(2, index * 3 // frames)].record(perf_counter() - begin)
            stats = manager.cache.stats
            assert stats.entries <= config.ARTWORK_CACHE_MAX_IMAGES and stats.bytes <= config.ARTWORK_CACHE_MAX_BYTES
            if index % (30 * fps) == 0 or index == frames - 1:
                memory = windows_working_set()
                if memory is not None:
                    working_sets.append((round(index / fps), round(memory[0] / 2**20, 1)))

        def poll_key(self):
            if index >= frames - 1:
                return ord("q")
            if exercise_controls:
                key = {10: "f", 70: "h", 130: "f", 190: "h", 205: "d", 320: "r"}.get(index % 900)
                if key is not None:
                    keys[key] += 1
                    return ord(key)
            return -1

        def is_open(self):
            return True

    print(f"Synthetic camera and tracker, {frames} frames at nominal {fps} FPS. HighGUI submission mocked.")
    with (patch.multiple(application, Camera=Camera, HandTracker=Tracker, LiveWindow=Window,
                         ArtworkManager=make_manager, ArtworkReveal=Reveal),
          patch.object(config, "DEBUG_MODE", diagnostics),
          patch.multiple(cv2, imshow=lambda *_: None, setWindowProperty=set_window_property,
                         getWindowProperty=lambda *_: fullscreen, getWindowImageRect=window_viewport)):
        application.run(config.CameraSettings(), clock=lambda: perf_counter() + index / fps, profile=True)
    for i, samples in enumerate(timings, 1):
        if samples.count:
            print(f"Render third {i}: {samples.summary()}")
        if preparations[i - 1].count:
            print(f"Reveal preparation third {i}: {preparations[i - 1].summary()}")
    print(f"Working set samples (nominal seconds, MiB): {working_sets}")
    print(f"Text caches: {_text_size.cache_info()} and {_text_sprite.cache_info()}")
    if exercise_controls:
        print(f"Scripted controls {dict(keys)}. Presented families {dict(revealed)}.")
    print(f"Actual execution: {perf_counter() - started:.2f} seconds")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=18000)
    parser.add_argument("--no-diagnostics", action="store_true")
    parser.add_argument("--exercise-controls", action="store_true",
                        help="Inject fullscreen, presentation, diagnostics, reset and unsupported frames.")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive.")
    exercise(args.frames, diagnostics=not args.no_diagnostics, exercise_controls=args.exercise_controls)


if __name__ == "__main__":
    main()
