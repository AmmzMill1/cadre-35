"""Measure jitter, movement lag and CPU overhead without a physical camera."""

from math import dist, pi, sin, sqrt
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.performance import LatencySamples
from src.smoothing import RectangleSmoother

SIZE = (1280, 720)
ROLES = ("TL", "BR")
BASE = (310.0, 240.0)


def corners(dx, dy=0.0):
    x, y = BASE
    return (x + dx, y + dy), (x + 500 + dx, y + 270 + dy)


def rms(values):
    return sqrt(sum(value * value for value in values) / len(values))


def step_stats(fps):
    results = {}
    for enabled in (False, True):
        filter_ = RectangleSmoother(enabled=enabled)
        filter_.update(corners(0), ROLES, frame_size=SIZE, timestamp=0)
        values = [
            filter_.update(corners(160), ROLES, frame_size=SIZE, timestamp=index / fps).corners[0][0] - BASE[0]
            for index in range(1, 2 * fps + 1)
        ]
        half = next(index for index, value in enumerate(values) if value >= 80) / fps
        settled = next(index for index, value in enumerate(values) if value >= 152) / fps
        results[enabled] = (values[0], half * 1000, settled * 1000, max(160 - value for value in values))
    return results


def main():
    samples = LatencySamples()
    raw_jitter, smooth_jitter, raw_tracking, smooth_tracking = [], [], [], []
    max_motion_offset = 0.0
    filter_ = RectangleSmoother()
    fps = 30
    for index in range(360):
        # Four stationary seconds, then horizontal/vertical motion with natural reversals.
        t = index / fps
        motion_t = max(0, t - 4)
        truth = corners(110 * sin(pi * motion_t), 55 * sin(pi * motion_t / 2))
        noisy = tuple(
            (x + 2.0 * sin(index * 1.65 + phase), y + 1.5 * sin(index * 2.05 - phase))
            for (x, y), phase in zip(truth, (0.0, 0.9))
        )
        output = filter_.update(noisy, ROLES, frame_size=SIZE, timestamp=t)
        if index >= 30:
            raw_error = raw_jitter if t < 4 else raw_tracking
            smooth_error = smooth_jitter if t < 4 else smooth_tracking
            raw_error.extend(dist(actual, expected) for actual, expected in zip(noisy, truth))
            smooth_error.extend(dist(actual, expected) for actual, expected in zip(output.corners, truth))
            if t >= 4:
                max_motion_offset = max(max_motion_offset, *(dist(a, b) for a, b in zip(noisy, output.corners)))

    print(f"Stationary 2D RMS jitter: raw {rms(raw_jitter):.3f} px; filtered {rms(smooth_jitter):.3f} px")
    print(f"Moving 2D RMS error to noise-free path: raw {rms(raw_tracking):.3f} px; filtered {rms(smooth_tracking):.3f} px")
    print(f"Moving maximum raw-to-filtered displacement: {max_motion_offset:.3f} px")
    print("160 px step: first displayed movement, 50% delay, 95% settling, maximum offset")
    for fps in (15, 30, 60):
        for enabled, (first, half, settled, offset) in step_stats(fps).items():
            print(f"{fps:2} FPS {'filtered' if enabled else 'raw':8}: {first:.2f} px, {half:.1f} ms, {settled:.1f} ms, {offset:.2f} px")

    filter_ = RectangleSmoother()
    for index in range(10200):
        position = corners(20 * sin(index / 16), 16 * sin(index / 18))
        start = perf_counter()
        filter_.update(position, ROLES, frame_size=SIZE, timestamp=index / 30)
        elapsed = perf_counter() - start
        if index >= 200:
            samples.record(elapsed)
    print(f"Per-update smoothing CPU wall time: {samples.summary()}")


if __name__ == "__main__":
    main()
