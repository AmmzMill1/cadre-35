"""Measure coverage using local files verified through the runtime decoder."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import config
from src.artwork_images import DecodedCache
from src.artwork_inventory import Artwork, load_archived_inventory, load_inventory
from src.personal_library import PERSONAL_SOURCE
from tools.asset_catalog import AssetError

BANDS = (
    ("Extremely tall", "< 0.50"),
    ("Tall portrait", "0.50–<0.70"),
    ("Portrait", "0.70–<0.85"),
    ("Square", "0.85–1.15"),
    ("Near landscape", ">1.15–<1.40"),
    ("Landscape", "1.40–<1.60"),
    ("Widescreen", "1.60–<1.90"),
    ("Cinematic", "1.90–2.40"),
    ("Panoramic", ">2.40"),
)


def band(width: int, height: int) -> int:
    ratio = Fraction(width, height)
    for index, (threshold, inclusive) in enumerate((
        (50, False), (70, False), (85, False), (115, True), (140, False),
        (160, False), (190, False), (240, True),
    )):
        boundary = Fraction(threshold, 100)
        if ratio < boundary or (inclusive and ratio == boundary):
            return index
    return len(BANDS) - 1


@dataclass(frozen=True)
class Coverage:
    assets: tuple[Artwork, ...]
    warnings: tuple[str, ...]
    stored_bytes: int
    cache_entries: int
    cache_bytes: int
    cache_evictions: int

    def report(self) -> str:
        groups = [Counter() for _ in BANDS]
        counts = Counter(asset.category for asset in self.assets)
        for asset in self.assets:
            groups[band(asset.width, asset.height)][asset.category] += 1
        ratios = [asset.aspect_ratio for asset in self.assets]
        spread = f"{min(ratios):.4f}–{max(ratios):.4f}" if ratios else "none"
        personal = sum(asset.source == PERSONAL_SOURCE for asset in self.assets)
        lines = [f"Runtime eligible {len(self.assets)}. Aspect ratio span {spread}. "
                 f"Eligible image storage {self.stored_bytes:,} bytes.",
                 f"Managed artworks {len(self.assets) - personal}. Personal Library imports {personal}.",
                 "Categories " + (", ".join(f"{key} {count}" for key, count in sorted(counts.items())) or "none") + ".",
                 f"Decoded LRU after verification {self.cache_entries} images, {self.cache_bytes:,} bytes, "
                 f"{self.cache_evictions} evictions.", "",
                 "| Range | Width / height | Count | Categories |", "|---|---|---:|---|"]
        for (name, boundaries), counts in zip(BANDS, groups):
            detail = ", ".join(f"{key} {count}" for key, count in sorted(counts.items())) or "—"
            lines.append(f"| {name} | {boundaries.replace('<', '&lt;').replace('>', '&gt;')} | {sum(counts.values())} | {detail} |")
        sparse = [name for (name, _), counts in zip(BANDS, groups) if sum(counts.values()) < 5]
        lines.extend(("", "Ranges with fewer than five eligible files " + (", ".join(sparse) or "none") + "."))
        if self.warnings:
            lines.extend(("", "Verification warnings", *[f"- {warning}" for warning in self.warnings]))
        return "\n".join(lines) + "\n"


def measure_coverage(root: Path = config.PROJECT_ROOT, *, manifest_path: Path | None = None,
                     catalog_path: Path | None = None) -> Coverage:
    inventory = (load_archived_inventory(root, manifest_path=manifest_path, catalog_path=catalog_path)
                 if manifest_path is not None else load_inventory(root))
    cache = DecodedCache()
    assets, warnings = [], list(inventory.warnings)
    stored_bytes = 0
    for asset in inventory.eligible:
        try:
            cache.get(asset)
            size = asset.path.stat().st_size
        except (AssetError, OSError) as error:
            warnings.append(f"{asset.identifier}: {error}")
        else:
            assets.append(asset)
            stored_bytes += size
    stats = cache.stats
    return Coverage(tuple(assets), tuple(warnings), stored_bytes, stats.entries, stats.bytes, stats.evictions)
