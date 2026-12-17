"""Compare diagnostic and profiler cost at 1280x720 with repeatable inputs."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from benchmark_preview import HEIGHT, WIDTH, synthetic_hand
import config
import src.application as application
from src.hand_tracker import TrackingFrame
from src.performance import LatencySamples
from src.renderer import LiveWindow


def compare(scenario, diagnostics, profile, count):
    valid = (synthetic_hand(400, "Left", 1, center_y=280, direction_y=-1),
             synthetic_hand(900, "Right", -1, center_y=490))
    invalid = (valid[0], synthetic_hand(900, "Right", 1, center_y=490))
    poses = {"one": (valid[:1],), "valid": (valid,), "invalid": (invalid,),
             "rapid": (valid, invalid, valid[:1], valid[::-1])}[scenario]
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    stages = {name: LatencySamples() for name in ("render", "frame interval", "read-to-submit")}
    index = 0
    delivered = previous = 0.0
    warmup = 60

    class Camera:
        backend = "synthetic"
        def __init__(self, settings):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def read(self):
            nonlocal index, delivered
            index += 1
            image.fill(index % 256)
            delivered = perf_counter()
            return image
        def read_driver_fps(self):
            return 30.0
        def read_buffer_size(self):
            return None

    class Tracker(Camera):
        def __init__(self, **_):
            pass
        def track(self, frame, *, captured_at, measure_conversion=False):
            hands = poses[index % len(poses)]
            return TrackingFrame(hands, captured_at, index, 0.0, 0.0 if measure_conversion else None)

    class Window(LiveWindow):
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def size_to_frame(self, *_):
            pass
        def show(self, *args, **kwargs):
            nonlocal previous
            started = perf_counter()
            super().show(*args, **kwargs)
            ended = perf_counter()
            if index > warmup:
                stages["render"].record(ended - started)
                stages["frame interval"].record(ended - previous)
                stages["read-to-submit"].record(ended - delivered)
            previous = ended
        def poll_key(self):
            return ord("q") if index >= count + warmup else -1
        def is_open(self):
            return True

    # Advance the app clock at nominal camera cadence to exercise 4 Hz refresh.
    # Stage statistics above use real wall time and exclude this synthetic advance.
    with patch.multiple(application, Camera=Camera, HandTracker=Tracker, LiveWindow=Window), \
            patch.object(config, "DEBUG_MODE", diagnostics), patch.object(cv2, "imshow", lambda *_: None), \
            redirect_stdout(StringIO()):
        application.run(config.CameraSettings(), clock=lambda: perf_counter() + index / 30, profile=profile)
    print(f"{scenario}, D={int(diagnostics)}, P={int(profile)}", flush=True)
    for name, samples in stages.items():
        print(f"  {name}: {samples.summary()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=1200)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    for scenario in ("one", "valid", "invalid", "rapid"):
        for diagnostics, profile in ((False, False), (True, False), (False, True), (True, True)):
            compare(scenario, diagnostics, profile, args.frames)


if __name__ == "__main__":
    main()
