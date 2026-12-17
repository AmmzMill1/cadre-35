"""Benchmark offline manifest initialization and metadata selection."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image

from src.artwork_inventory import load_inventory
from src.artwork_manager import ArtworkManager, ArtworkTarget
from src.personal_library import PERSONAL_INDEX, PERSONAL_SOURCE, PERSONAL_STATUS, personal_image_path

RATIOS = (0.55, 0.67, 0.75, 0.80, 0.85, 0.95, 1.0, 1.1, 1.15)


def build_fixture(root: Path, count: int) -> None:
    rows = []
    for index in range(count):
        ratio = RATIOS[index % len(RATIOS)]
        category = "albums" if ratio >= 0.85 else ("movies", "television")[index % 2]
        width, height = round(120 * ratio), 120
        with Image.new("RGB", (width, height), (index % 256, index // 256, 65)) as image:
            buffer = BytesIO()
            image.save(buffer, format="PNG")
        content = buffer.getvalue()
        digest = sha256(content).hexdigest()
        path = root / personal_image_path(digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        rows.append({"id": path.stem, "category": category, "title": f"Sample {index}", "status": PERSONAL_STATUS,
                     "source": PERSONAL_SOURCE, "source_sha256": digest,
                     "width": width, "height": height, "sha256": digest,
                     "local_path": path.relative_to(root).as_posix()})
    (root / PERSONAL_INDEX).write_text(json.dumps({"schema_version": "1.0", "entries": rows}), encoding="utf-8")


def measure(label: str, root: Path | None = None, expected: int | None = None) -> None:
    initialization = []
    for _ in range(7):
        started = perf_counter()
        inventory = load_inventory(root) if root else load_inventory()
        manager = ArtworkManager(inventory, seed=35)
        initialization.append((perf_counter() - started) * 1000)
    if expected is not None and len(inventory.eligible) != expected:
        raise RuntimeError("Synthetic inventory did not load all records.")
    targets = [ArtworkTarget.from_size(round(ratio * 200), 200) for ratio in RATIOS]
    timings = []
    for _ in range(10):
        for target in targets:
            started = perf_counter()
            manager.select_candidate(target)
            timings.append((perf_counter() - started) * 1000)
    p95 = sorted(timings)[round(0.95 * (len(timings) - 1))]
    print(f"{label} {len(inventory.eligible):4d} | init median {median(initialization):7.2f} ms"
          f" | selection median {median(timings):6.3f} ms | selection p95 {p95:6.3f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    measure("Actual")
    for count in (200, 500, 1000):
        with TemporaryDirectory(prefix="cadre_inventory_") as directory:
            root = Path(directory)
            build_fixture(root, count)
            measure("Synthetic", root, count)


if __name__ == "__main__":
    main()
