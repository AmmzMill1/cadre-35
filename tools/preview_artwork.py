"""Inspect and benchmark the offline artwork engine without a webcam or exports."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.artwork_images import DecodedCache, decode_artwork
from src.artwork_inventory import Inventory, load_inventory
from src.artwork_manager import ArtworkManager, ArtworkTarget
from src.performance import LatencySamples, windows_working_set
from src.personal_library import PERSONAL_CATEGORIES
from tools.asset_catalog import AssetError

SIZES = {"square": (640, 640), "portrait": (480, 720)}


def show_inventory(inventory, verify):
    counts = Counter()
    for asset in inventory.eligible:
        if verify:
            try:
                decode_artwork(asset)
            except AssetError as error:
                print(f"Unavailable {asset.identifier}: {error}")
                continue
        counts[asset.category] += 1
    print(f"Personal Library: {sum(counts.values())} images")
    for category in PERSONAL_CATEGORIES:
        print(f"  {category:12} {counts[category]}")
    for warning in inventory.warnings:
        print(f"Warning: {warning}")


def benchmark(inventory, inventory_seconds, count):
    print(f"Inventory initialization (metadata and paths): {inventory_seconds * 1000:.3f} ms")
    manager = ArtworkManager(inventory, seed=35)
    for shape, size in SIZES.items():
        if shape.title() not in manager.available_families:
            print(f"{shape}: no personal artwork")
            continue
        target = ArtworkTarget.from_size(*size)
        metrics = {name: LatencySamples() for name in ("ranking", "rank + random choice", "cold decode", "cold decode + fit", "warm lookup", "warm fit",
                                                      "warm select + fit")}
        cold = []
        for index in range(count):
            started = perf_counter()
            manager.rank(target)
            metrics["ranking"].record(perf_counter() - started)
            started = perf_counter()
            manager.select_candidate(target)
            metrics["rank + random choice"].record(perf_counter() - started)
            started = perf_counter()
            result = ArtworkManager(inventory, seed=index).prepare(target)
            metrics["cold decode + fit"].record(perf_counter() - started)
            cold.append(result.artwork)
        asset = cold[0]
        pool = Inventory((asset,), (), ())
        warm = ArtworkManager(pool, seed=35)
        warm.cache.get(asset)
        for _ in range(count):
            started = perf_counter()
            decode_artwork(asset)
            metrics["cold decode"].record(perf_counter() - started)
            started = perf_counter()
            warm.cache.get(asset)
            metrics["warm lookup"].record(perf_counter() - started)
            started = perf_counter()
            warm.prepare_asset(asset, *size)
            metrics["warm fit"].record(perf_counter() - started)
            started = perf_counter()
            warm.prepare(target)
            metrics["warm select + fit"].record(perf_counter() - started)
        print(f"{shape} {size[0]}x{size[1]}")
        for name, samples in metrics.items():
            print(f"  {name}: {samples.summary()}")

    cache = DecodedCache()
    eviction_stage = LatencySamples()
    for asset in inventory.eligible:
        prior = cache.stats.evictions
        started = perf_counter()
        try:
            cache.get(asset)
        except AssetError:
            continue
        duration = perf_counter() - started
        if cache.stats.evictions != prior:
            eviction_stage.record(duration)
    print(f"Cache after sequential candidate requests: {cache.stats}")
    if eviction_stage.count:
        print(f"  Cold decode with eviction: {eviction_stage.summary()}")
    memory = windows_working_set()
    if memory is not None:
        print(f"Process working set at end: {memory[0] / 2**20:.1f} MiB; peak: {memory[1] / 2**20:.1f} MiB.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true", help="Show eligible entries per orientation.")
    parser.add_argument("--verify", action="store_true", help="Read and decode every listed entry for working inventory counts.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--composition", choices=SIZES)
    target.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--simulate-presentation", action="store_true", help="Exercise recent history without actually displaying images.")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.count <= 1000:
        parser.error("--count must be between 1 and 1000.")
    started = perf_counter()
    inventory = load_inventory()
    inventory_seconds = perf_counter() - started
    if args.inventory or args.verify or not (args.composition or args.size or args.benchmark):
        show_inventory(inventory, args.verify)
    try:
        if args.benchmark:
            benchmark(inventory, inventory_seconds, args.count)
        if args.size or args.composition:
            width, height = args.size or SIZES[args.composition]
            manager = ArtworkManager(inventory, seed=args.seed)
            for index in range(args.count):
                result = manager.prepare(ArtworkTarget.from_size(width, height))
                item = result.artwork
                print(f"{index + 1}. {item.identifier} | {item.title} | {item.category}/{item.orientation}"
                      f" | {result.method}, {result.retained_fraction:.1%} retained | {width}x{height}")
                print(f"   {item.rights_status} | {item.source_reference or item.source} | {item.attribution}")
                for failure in result.failures:
                    print(f"   Skipped: {failure}")
                if args.simulate_presentation:
                    manager.commit_presented(result)
            print(f"Cache: {manager.cache.stats}")
    except AssetError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
