"""Benchmark synthetic capture acceptance, cancellation and per-update processing."""

import argparse
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.geometry import Rectangle
from src.performance import LatencySamples
from src.stability import Composition
from src.state_machine import CaptureMachine

SIZE = (1280, 720)
ROLES = ("TL", "BR")
BASE = Rectangle(310, 110, 810, 610)


def pose(x, y, *, frozen=False):
    raw = Rectangle(BASE.left + x, BASE.top + y, BASE.right + x, BASE.bottom + y)
    smooth = BASE if frozen else raw
    return Composition(raw, smooth, smooth, SIZE, ROLES)


def sequence(fps, scenario, *, runs=1):
    samples = LatencySamples()
    events = []
    for _ in range(runs):
        machine = CaptureMachine()
        for index in range(6 * fps):
            now = index / fps
            if scenario == "jitter":
                geometry = pose(index % 3 - 1, index % 2)
            elif scenario == "drift":
                geometry = pose(now * 8, 0, frozen=True)
            elif scenario in ("loss", "gap"):
                interrupted = config.HOLD_DURATION_SECONDS - 0.1 < now < config.HOLD_DURATION_SECONDS + 0.4
                if scenario == "gap" and interrupted:
                    continue
                geometry = None if scenario == "loss" and interrupted else pose(0, 0)
            else:
                geometry = pose(0, 0)
            started = perf_counter()
            state = machine.update(geometry, observed_at=now, now=now)
            samples.record(perf_counter() - started)
            if state.event is not None:
                events.append(state.event.timestamp)
    return events, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hold", type=float, default=config.HOLD_DURATION_SECONDS,
                        help="Override the hold duration for this benchmark process only.")
    args = parser.parse_args()
    if not isfinite(args.hold) or args.hold <= 0:
        parser.error("--hold must be finite and positive.")
    config.HOLD_DURATION_SECONDS = args.hold
    for fps in (15, 30, 60):
        for scenario in ("stationary", "jitter", "drift", "loss", "gap"):
            events, _ = sequence(fps, scenario)
            print(f"{fps:2d} FPS {scenario:10s} capture timestamps: {[round(value, 3) for value in events]}")
    for scenario in ("stationary", "jitter", "drift", "loss"):
        _, samples = sequence(30, scenario, runs=100)
        print(f"{scenario:10s} stability + capture state: {samples.summary()}")


if __name__ == "__main__":
    main()
