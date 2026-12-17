"""Measure static reveal and locked display using synthetic 1280x720 camera frames."""

import argparse
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.artwork_inventory import Inventory, load_inventory
from src.artwork_manager import ArtworkManager
from src.geometry import Rectangle
from src.locked_artwork import ArtworkReveal, composite_artwork
from src.performance import LatencySamples, windows_working_set
from src.renderer import LiveWindow
from src.stability import Composition
from src.state_machine import CaptureEvent

SIZE = (1280, 720)
CASES = {"small square": (240, 240), "large square": (640, 640), "portrait": (480, 700)}


def capture(dimensions, identifier):
    width, height = dimensions
    x, y = (SIZE[0] - width) // 2 + identifier % 2, (SIZE[1] - height) // 2 + identifier % 2
    bounds = Rectangle(x, y, x + width, y + height)
    return CaptureEvent(identifier, perf_counter(), Composition(bounds, bounds, bounds, SIZE, ("TL", "BR")),
                        1.5, bounds.composition)


def render_case(window, frame, reveal, count):
    stages = {name: LatencySamples() for name in ("copy only", "unlocked", "locked", "unlocked D", "locked D")}
    lines = reveal.diagnostics()
    for index in range(count + 20):
        for name, diagnostics, locked in (
            ("unlocked", (), False), ("locked", (), True),
            ("unlocked D", ("Synthetic diagnostics | 1280x720",), False),
            ("locked D", ("Synthetic diagnostics | 1280x720",), True),
        ):
            frame.fill(index % 256)
            started = perf_counter()
            if locked:
                composite_artwork(frame, reveal.locked)
            copied = perf_counter()
            window.show(frame, diagnostics=diagnostics,
                        artwork_diagnostics=lines if diagnostics and locked else ())
            finished = perf_counter()
            if index >= 20:
                stages[name].record(finished - started)
                if name == "locked":
                    stages["copy only"].record(copied - started)
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=int, default=24)
    parser.add_argument("--frames", type=int, default=240)
    args = parser.parse_args()
    if min(args.captures, args.frames) <= 0:
        parser.error("Capture and frame counts must be positive.")
    inventory = load_inventory()
    frame = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)
    window = LiveWindow()
    with patch.object(cv2, "imshow", new=lambda *_: None):
        for name, dimensions in CASES.items():
            stages = {stage: LatencySamples() for stage in (
                "cold prepare", "warm prepare", "cold capture work", "warm capture work",
            )}
            print(f"{name} {dimensions[0]}x{dimensions[1]}", flush=True)
            event = capture(dimensions, 0)
            manager = ArtworkManager(inventory, seed=35)
            if event.classification not in manager.available_families:
                print("Skipped: no personal artwork in this family.")
                continue
            sample = ArtworkReveal(manager).prepare(event, SIZE)
            if sample is None:
                raise RuntimeError("Personal artwork could not be decoded for this benchmark case.")
            asset = sample.prepared.artwork
            # A fixed source gives the cold and warm runs identical decoded pixels.
            pool = Inventory((asset,), (), ())
            steady = ArtworkReveal(ArtworkManager(pool, seed=35))
            steady.manager.cache.get(asset)
            for index in range(args.captures):
                event = capture(dimensions, index + 1)
                for temperature, reveal in (("cold", ArtworkReveal(ArtworkManager(pool, seed=35))), ("warm", steady)):
                    frame.fill(17)
                    started = perf_counter()
                    candidate = reveal.prepare(event, SIZE)
                    stages[f"{temperature} prepare"].record(perf_counter() - started)
                    presented = reveal.draw(frame, candidate)
                    if presented is None:
                        raise RuntimeError("Synthetic capture could not be composited.")
                    window.show(frame)
                    reveal.submitted(presented, perf_counter())
                    stages[f"{temperature} capture work"].record(perf_counter() - started)
            stages.update(render_case(window, frame, steady, args.frames))
            for stage, values in stages.items():
                print(f"  {stage}: {values.summary()}", flush=True)
            print(f"  prepared bytes={steady.locked.prepared.pixels.nbytes}; repeated replacements={steady.presented};"
                  f" decoded cache={steady.manager.cache.stats}", flush=True)
    memory = windows_working_set()
    if memory:
        print(f"Process working set {memory[0] / 2**20:.1f} MiB; OS peak {memory[1] / 2**20:.1f} MiB.")


if __name__ == "__main__":
    main()
